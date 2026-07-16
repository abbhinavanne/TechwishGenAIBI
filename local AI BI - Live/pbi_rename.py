r"""
Power BI PBIR — Safe Rename Refactor Engine   v1.0
====================================================
Conventions supported:
    camel     camelCase         "totalSalesYtd"
    pascal    PascalCase        "TotalSalesYtd"
    snake     snake_case        "total_sales_ytd"
    upper     UPPER_SNAKE_CASE  "TOTAL_SALES_YTD"
    title     Title Case        "Total Sales Ytd"
    lower     flat lower        "totalsalesytd"

Usage:
    # Preview all measures converted to camelCase (dry run)
    python pbi_rename.py <project> --convention camel --scope measures

    # Apply the conversion
    python pbi_rename.py <project> --convention camel --scope measures --apply

    # Both measures and calc columns, PascalCase
    python pbi_rename.py <project> --convention pascal --scope both --apply

    # Custom rename map (overrides --convention)
    python pbi_rename.py <project> --map renames.json --apply

    # Export a template map you can edit by hand
    python pbi_rename.py <project> --export-map current_names.json

    # Limit renames to specific names
    python pbi_rename.py <project> --convention camel --only "Total Sales" "Margin %"

    # Exclude specific names from renaming
    python pbi_rename.py <project> --convention camel --exclude "KPI Target"

"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Set, Tuple

if sys.version_info < (3, 8):
    print("[ERR] Python 3.8 or higher is required.")
    sys.exit(1)


VERSION = "1.0"


# ── Constants ─────────────────────────────────────────────────────────────

_BINARY_EXTS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".tiff",
    ".pdf", ".zip", ".7z", ".gz", ".tar",
    ".ttf", ".otf", ".woff", ".woff2", ".eot",
    ".mp3", ".mp4", ".wav", ".avi", ".mov",
    ".exe", ".dll", ".so", ".bin",
})

# JSON keys whose string values are DAX expressions (must scan for [Name] refs).
# Kept in sync with pbi_clean_measures.py _DAX_BLOB_KEYS.
_DAX_BLOB_KEYS = frozenset({
    "expression", "filter", "query", "whereCondition",
    "defaultValue", "formula", "condition",
})

# JSON keys whose string values are measure/column query-refs like
# "Table.Column" or "Sales.Total Sales". These are how visuals bind to model.
_QUERY_REF_KEYS = frozenset({
    "queryRef", "Property", "property",
})

# Regex matching model decl lines and references.
RE_MEASURE_START_QUOTED = re.compile(r"^(\t+measure )'((?:[^']|'')+)'")
RE_MEASURE_START_BARE   = re.compile(r"^(\t+measure\s+)([A-Za-z_][A-Za-z0-9_]*)\b")
RE_COLUMN_START_QUOTED  = re.compile(r"^(\t+column )'((?:[^']|'')+)'")
RE_COLUMN_START_BARE    = re.compile(r"^(\t+column\s+)([A-Za-z_][A-Za-z0-9_]*)\b")

RE_TABLE_LEVEL = re.compile(
    r"^\t(column |partition |annotation |measure |hierarchy |calculationGroup)"
)

RE_TABLE_DECL_QUOTED = re.compile(r"^(table )'((?:[^']|'')+)'")
RE_TABLE_DECL_BARE   = re.compile(r"^(table\s+)([A-Za-z_][A-Za-z0-9_]*)\b")

# DAX reference: optional 'Table' prefix, then [Name].
# Group 1 = quoted table (no quotes) or None, group 2 = name.
RE_DAX_REF_FULL = re.compile(r"(?:'((?:[^']|'')+)')?\[([^\]]+)\]")

# Property lines we must update.
RE_SORT_BY_COL = re.compile(r"^(\s*sortByColumn:\s*)('?)([^'\n]+?)('?)\s*$")
RE_REL_FROM    = re.compile(r"^(\s*fromColumn:\s*)(.+?)\s*$")
RE_REL_TO      = re.compile(r"^(\s*toColumn:\s*)(.+?)\s*$")
RE_HIER_COL    = re.compile(r"^(\s*column:\s*)('?)([^'\n]+?)('?)\s*$")

# Identifier used bare in DAX (e.g. `VAR x = [Measure]`). We need to match and
# rewrite these — the expression body is the main surface for measure refs.

# Must-quote characters in a TMDL identifier — if present, the name must be
# wrapped in 'single quotes' (with '' for embedded quote).
_TMDL_BARE_OK = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


# ── Logging ───────────────────────────────────────────────────────────────

LOG_LINES: List[str] = []
SUMMARY_LINES: List[str] = []

_TAG = {
    "INFO":    "   ",
    "OK":      " OK",
    "SKIP":    " --",
    "WARN":    " !!",
    "ERROR":   "ERR",
    "SECTION": ">>>",
    "RENAME":  "REN",
    "PLAN":    "PLN",
}


def log(msg: str, level: str = "INFO", summary: bool = False) -> str:
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{_TAG.get(level, '   ')}] {ts}  {msg}"
    print(line)
    LOG_LINES.append(line)
    if summary:
        SUMMARY_LINES.append(line)
    return line


# ── Low-level IO (atomic, BOM-tolerant) ───────────────────────────────────

def read_text(path: str) -> str:
    """Read text file with BOM tolerance."""
    with open(path, encoding="utf-8-sig") as f:
        return f.read()


def safe_write(path: str, content: str) -> None:
    """Write to .tmp then atomically replace. Preserves trailing newline."""
    if not content.endswith("\n"):
        content += "\n"
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise


def backup_folder(src: str, stamp: str) -> Optional[str]:
    """Copy src next to itself as <src>__backup_<stamp>. Returns dest path."""
    if not os.path.isdir(src):
        return None
    parent = os.path.dirname(os.path.abspath(src))
    base = os.path.basename(os.path.abspath(src))
    dst = os.path.join(parent, f"{base}__backup_{stamp}")
    shutil.copytree(src, dst)
    return dst


# ── TMDL identifier escaping ──────────────────────────────────────────────

def tmdl_quote(name: str) -> str:
    """Render a name as a TMDL declaration identifier.

    Returns the name bare when safe, else wrapped in single quotes with
    embedded ' escaped as ''.
    """
    if _TMDL_BARE_OK.match(name):
        return name
    escaped = name.replace("'", "''")
    return f"'{escaped}'"


def tmdl_quote_for_ref(name: str) -> str:
    """Quote a name for reference use (table name before a DAX [col] ref, or
    the standalone name following keywords like `column:` and `sortByColumn:`).
    """
    return tmdl_quote(name)


# ── Case converters ───────────────────────────────────────────────────────

_WORD_SPLIT_RE = re.compile(
    r"[A-Z]+(?=[A-Z][a-z])"   # run of caps before Camel word: "HTML" in "HTMLParser"
    r"|[A-Z]?[a-z]+"          # lower/Cap-lower word: "Parser", "xml"
    r"|[A-Z]+"                # trailing caps: "XML"
    r"|[0-9]+"                # numbers
)


def _words(name: str) -> List[str]:
    """Split an arbitrary identifier into normalized lowercase word tokens.

    Handles: "Total Sales", "total_sales", "totalSales", "TotalSales",
    "Total Sales YTD", "Margin %", "2023 Plan".
    Non-alphanumeric characters act as separators and are discarded.
    """
    # Replace any run of non-alnum with a single space so regex sees word edges.
    cleaned = re.sub(r"[^A-Za-z0-9]+", " ", name).strip()
    if not cleaned:
        return []
    parts: List[str] = []
    for chunk in cleaned.split(" "):
        if not chunk:
            continue
        parts.extend(m.group(0) for m in _WORD_SPLIT_RE.finditer(chunk))
    return [p.lower() for p in parts if p]


def to_camel(name: str) -> str:
    ws = _words(name)
    if not ws:
        return name
    return ws[0] + "".join(w.capitalize() for w in ws[1:])


def to_pascal(name: str) -> str:
    ws = _words(name)
    return "".join(w.capitalize() for w in ws) if ws else name


def to_snake(name: str) -> str:
    ws = _words(name)
    return "_".join(ws) if ws else name


def to_upper(name: str) -> str:
    return to_snake(name).upper()


def to_title(name: str) -> str:
    ws = _words(name)
    return " ".join(w.capitalize() for w in ws) if ws else name


def to_lower(name: str) -> str:
    ws = _words(name)
    return "".join(ws) if ws else name.lower()


CONVERTERS = {
    "camel":  to_camel,
    "pascal": to_pascal,
    "snake":  to_snake,
    "upper":  to_upper,
    "title":  to_title,
    "lower":  to_lower,
}


# ── Project discovery ────────────────────────────────────────────────────

def find_project(folder: str) -> Tuple[Optional[str], Optional[str]]:
    """Locate .Report and .SemanticModel folders at this level or one deeper."""
    def _extract(path: str) -> Tuple[Optional[str], Optional[str]]:
        r = m = None
        try:
            for sub in os.listdir(path):
                sp = os.path.join(path, sub)
                if not os.path.isdir(sp):
                    continue
                if sub.endswith(".Report"):
                    r = sp
                elif sub.endswith(".SemanticModel"):
                    m = sp
        except PermissionError:
            pass
        return r, m

    r, m = _extract(folder)
    if r and m:
        log(f"Found project at: {folder}", "OK")
        return r, m

    found = []
    try:
        children = sorted(os.listdir(folder))
    except PermissionError:
        log(f"Permission denied reading: {folder}", "ERROR")
        return None, None

    for name in children:
        path = os.path.join(folder, name)
        if not os.path.isdir(path):
            continue
        r, m = _extract(path)
        if r and m:
            found.append((name, r, m))

    if not found:
        return None, None
    if len(found) == 1:
        name, r, m = found[0]
        log(f"Found project: {name}", "OK")
        return r, m

    names = ", ".join(f"'{n}'" for n, _, _ in found)
    raise ValueError(
        f"Found {len(found)} projects in folder: {names}. "
        f"Point the script at a specific project folder, not the parent."
    )


# ── Model inventory ──────────────────────────────────────────────────────

def _table_name_from(content: str) -> Optional[str]:
    for line in content.split("\n"):
        s = line.strip()
        if s.startswith("table "):
            rest = s[len("table "):].strip()
            if rest.startswith("'"):
                end = rest.find("'", 1)
                if end != -1:
                    return rest[1:end].replace("''", "'")
            else:
                parts = rest.split()
                return parts[0] if parts else None
            return None
    return None


def _match_measure_start_name(line: str) -> Optional[str]:
    m = RE_MEASURE_START_QUOTED.match(line)
    if m:
        return m.group(2).replace("''", "'")
    m = RE_MEASURE_START_BARE.match(line)
    if m:
        return m.group(2)
    return None


def _match_column_start_name(line: str) -> Optional[str]:
    m = RE_COLUMN_START_QUOTED.match(line)
    if m:
        return m.group(2).replace("''", "'")
    m = RE_COLUMN_START_BARE.match(line)
    if m:
        return m.group(2)
    return None


def _find_expression_eq(first_line: str) -> int:
    """Position of '=' separating a declaration from its expression. -1 if
    absent (source column) or unreachable (malformed quoting)."""
    eq_idx = first_line.find("=")
    if eq_idx == -1:
        return -1
    if first_line[:eq_idx].count("'") % 2 == 0:
        return eq_idx
    pos = eq_idx
    while pos < len(first_line):
        q = first_line.find("'", pos)
        if q == -1:
            return -1
        if q + 1 < len(first_line) and first_line[q + 1] == "'":
            pos = q + 2
            continue
        return first_line.find("=", q + 1)
    return -1


def _is_calculated_column_block(block_lines: List[str]) -> bool:
    if not block_lines:
        return False
    if _find_expression_eq(block_lines[0]) != -1:
        return True
    for raw in block_lines[1:]:
        s = raw.strip()
        if not s:
            continue
        # Property lines mean no '=' branch was taken: source column.
        if re.match(r"^(formatString|displayFolder|annotation\s|lineageTag|description|"
                    r"isHidden|dataType|dataCategory|kpi|detailRowsDefinition|"
                    r"formatStringDefinition|changedProperty|sortByColumn|"
                    r"summarizeBy)\b", s):
            return False
        if s.startswith("="):
            return True
        return False
    return False


def inventory_model(model_path: str) -> Tuple[Dict[str, str], Dict[str, Tuple[str, str]]]:
    """Scan the SemanticModel and return:
        measures: { measure_name: tmdl_file_path }
        columns:  { "Table|Col": (table_name, col_name, tmdl_file_path, is_calculated) }

    Measure names are unique model-wide by Power BI rules.
    Columns are unique per table.
    """
    measures: Dict[str, str] = {}
    columns: Dict[str, Tuple[str, str, str, bool]] = {}

    definition = os.path.join(model_path, "definition")
    if not os.path.isdir(definition):
        return measures, {}

    for root, _, files in os.walk(definition):
        for fname in files:
            if not fname.endswith(".tmdl"):
                continue
            fpath = os.path.join(root, fname)
            try:
                content = read_text(fpath)
            except OSError:
                continue
            table_name = _table_name_from(content)

            lines = content.split("\n")
            i = 0
            while i < len(lines):
                line = lines[i]
                m_name = _match_measure_start_name(line)
                c_name = _match_column_start_name(line) if m_name is None else None

                if m_name is not None:
                    block = [line]
                    i += 1
                    while i < len(lines):
                        if RE_TABLE_LEVEL.match(lines[i]):
                            break
                        block.append(lines[i])
                        i += 1
                    if m_name not in measures:
                        measures[m_name] = fpath

                elif c_name is not None and table_name:
                    block = [line]
                    i += 1
                    while i < len(lines):
                        if RE_TABLE_LEVEL.match(lines[i]):
                            break
                        block.append(lines[i])
                        i += 1
                    key = f"{table_name}|{c_name}"
                    is_calc = _is_calculated_column_block(block)
                    if key not in columns:
                        columns[key] = (table_name, c_name, fpath, is_calc)

                else:
                    i += 1

    # Repackage columns to the public shape.
    columns_out = {k: (tbl, col, path, is_calc)
                   for k, (tbl, col, path, is_calc) in columns.items()}
    return measures, columns_out


# ── Rename map construction & validation ─────────────────────────────────

def build_auto_rename_map(
    measures: Dict[str, str],
    columns: Dict[str, Tuple[str, str, str, bool]],
    convention: str,
    scope: str,
    only: Optional[Set[str]],
    exclude: Set[str],
    calc_columns_only: bool,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Build a rename map from a convention. Returns (measure_map, column_map).

    measure_map: { old_name: new_name }
    column_map:  { "Table|OldCol": "NewCol" }   (new name is bare)
    """
    convert = CONVERTERS[convention]

    measure_map: Dict[str, str] = {}
    if scope in ("measures", "both"):
        for name in measures:
            if only is not None and name not in only:
                continue
            if name in exclude:
                continue
            new_name = convert(name)
            if new_name and new_name != name:
                measure_map[name] = new_name

    column_map: Dict[str, str] = {}
    if scope in ("columns", "both"):
        for key, (tbl, col, _path, is_calc) in columns.items():
            if calc_columns_only and not is_calc:
                continue
            if only is not None and col not in only:
                continue
            if col in exclude:
                continue
            new_name = convert(col)
            if new_name and new_name != col:
                column_map[key] = new_name

    return measure_map, column_map


def validate_rename_map(
    measure_map: Dict[str, str],
    column_map: Dict[str, str],
    measures: Dict[str, str],
    columns: Dict[str, Tuple[str, str, str, bool]],
) -> List[str]:
    """Return a list of collision errors. Empty list = safe to apply.

    Checks:
      - No two measures end up with the same name (case-insensitive).
      - No two columns in the same table end up with the same name.
      - No new column name equals an existing measure name, nor vice versa,
        UNLESS both sides are being renamed to different targets.
      - No source name missing from the model.
      - No rename to empty string.
    """
    errors: List[str] = []

    for old in measure_map:
        if old not in measures:
            errors.append(f"Measure '{old}' in rename map does not exist in the model.")
    for key in column_map:
        if key not in columns:
            errors.append(f"Column '{key}' in rename map does not exist in the model.")

    for old, new in measure_map.items():
        if not new.strip():
            errors.append(f"Measure '{old}' renamed to empty string.")
    for key, new in column_map.items():
        if not new.strip():
            errors.append(f"Column '{key}' renamed to empty string.")

    # Final measure names after applying the map.
    final_measures: Dict[str, List[str]] = defaultdict(list)
    for name in measures:
        final = measure_map.get(name, name)
        final_measures[final.lower()].append(final)
    for fl, names in final_measures.items():
        if len(set(names)) > 1 or len(names) > 1:
            errors.append(
                f"Measure name collision on '{names[0]}': {len(names)} measures "
                f"would share this name (case-insensitive)."
            )

    # Final column names per table.
    final_cols_per_table: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for key, (tbl, col, _path, _is_calc) in columns.items():
        final = column_map.get(key, col)
        final_cols_per_table[tbl][final.lower()].append(final)
    for tbl, buckets in final_cols_per_table.items():
        for fl, names in buckets.items():
            if len(set(names)) > 1 or len(names) > 1:
                errors.append(
                    f"Column name collision in table '{tbl}' on '{names[0]}': "
                    f"{len(names)} columns would share this name."
                )

    return errors


def load_map_file(path: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    with open(path, encoding="utf-8-sig") as f:
        data = json.load(f)
    m_map = data.get("measures", {}) or {}
    c_map = data.get("columns", {}) or {}
    if not isinstance(m_map, dict) or not isinstance(c_map, dict):
        raise ValueError("Map file must have object-valued 'measures' and 'columns'.")
    # Coerce to str.
    m_map = {str(k): str(v) for k, v in m_map.items()}
    c_map = {str(k): str(v) for k, v in c_map.items()}
    return m_map, c_map


def export_map_template(
    measures: Dict[str, str],
    columns: Dict[str, Tuple[str, str, str, bool]],
    dest: str,
) -> None:
    data = {
        "measures": {name: name for name in sorted(measures)},
        "columns":  {key: col for key, (tbl, col, _p, _c) in sorted(columns.items())},
    }
    safe_write(dest, json.dumps(data, indent=2, ensure_ascii=False))


# ── DAX reference rewriting ──────────────────────────────────────────────

class Rewriter:
    """Holds the rename maps and produces rewriters for different surfaces.

    Name lookups are case-insensitive. Matches return the ORIGINAL old name
    so we use the new name from the map without ambiguity.
    """

    def __init__(
        self,
        measure_map: Dict[str, str],
        column_map: Dict[str, str],
        columns_inventory: Dict[str, Tuple[str, str, str, bool]],
    ):
        self.measure_map = measure_map
        self.column_map = column_map

        # measure_lookup_ci: lowercased old name -> new name
        self._m_lookup = {old.lower(): new for old, new in measure_map.items()}

        # For columns we need lookups by (table, col) AND by bare col.
        # Bare-lookup is ambiguous when two tables have the same column name;
        # in that case bare refs are LEFT ALONE (the model-level scan will
        # hit them through the qualified form, and visual refs use queryRef
        # which is qualified anyway).
        self._col_qualified: Dict[Tuple[str, str], str] = {}
        self._col_bare_count: Dict[str, int] = defaultdict(int)
        self._col_bare_single: Dict[str, str] = {}

        # Which columns in the inventory are calc vs source? We rename source
        # too on request, but bare-ref resolution in DAX works the same way.
        self._all_columns_by_table: Dict[str, Dict[str, str]] = defaultdict(dict)
        # _all_columns_by_table[table_lower][col_lower] = current col name (pre-rename)

        for key, (tbl, col, _p, _c) in columns_inventory.items():
            self._all_columns_by_table[tbl.lower()][col.lower()] = col

        for key, new in column_map.items():
            tbl, old_col = key.split("|", 1)
            self._col_qualified[(tbl.lower(), old_col.lower())] = new
            self._col_bare_count[old_col.lower()] += 1
            self._col_bare_single[old_col.lower()] = new

        # If a bare name is ambiguous (same name across tables), we can still
        # rewrite it IF every table's column with that name is being renamed
        # to the same target. Otherwise leave it bare and rely on qualified.
        self._col_bare_safe: Dict[str, str] = {}
        bare_groups: Dict[str, Set[str]] = defaultdict(set)
        for key, new in column_map.items():
            _tbl, old_col = key.split("|", 1)
            bare_groups[old_col.lower()].add(new)
        for col_lower, news in bare_groups.items():
            if len(news) == 1:
                self._col_bare_safe[col_lower] = next(iter(news))

    # -- Helpers --

    def has_any_change_for_text(self, text: str) -> bool:
        """Fast filter: does this text contain any candidate name? Avoids
        running full regex on unrelated files."""
        if not text:
            return False
        low = text.lower()
        for n in self._m_lookup:
            if n in low:
                return True
        for n in self._col_bare_safe:
            if n in low:
                return True
        return False

    # -- DAX expression rewrite --

    def rewrite_dax(self, text: str, current_table_lower: Optional[str] = None) -> str:
        """Rewrite a chunk of DAX text.

        - Bare [X] resolves to:
            (1) a measure named X — rewritten to the new measure name
            (2) else a calc/source column named X:
                - if current_table_lower is set AND (current_table_lower, X) is
                  in the qualified rename map, rewrite
                - else if X is unambiguous across tables (bare_safe), rewrite
                - else leave alone
        - 'Table'[X] resolves to (table, X) and uses qualified rewrite.
        """
        if not text:
            return text

        def repl(m: re.Match) -> str:
            tbl_raw = m.group(1)
            name_raw = m.group(2).strip()
            name_lower = name_raw.lower()

            if tbl_raw is None:
                # Bare reference: measure first, then column.
                if name_lower in self._m_lookup:
                    return "[" + self._m_lookup[name_lower] + "]"
                # Column via current table context.
                if current_table_lower is not None:
                    qkey = (current_table_lower, name_lower)
                    if qkey in self._col_qualified:
                        return "[" + self._col_qualified[qkey] + "]"
                # Unambiguous bare column.
                if name_lower in self._col_bare_safe:
                    return "[" + self._col_bare_safe[name_lower] + "]"
                return m.group(0)

            # Qualified 'Table'[X]: column rename only (measures don't qualify).
            tbl_unescaped = tbl_raw.replace("''", "'")
            qkey = (tbl_unescaped.lower(), name_lower)
            if qkey in self._col_qualified:
                return f"'{tbl_raw}'[" + self._col_qualified[qkey] + "]"
            return m.group(0)

        return RE_DAX_REF_FULL.sub(repl, text)

    # -- queryRef rewrite (visual bindings) --
    # Form: "Table.Column" or "Table.Measure" — period-separated, unquoted
    # unless Table contains reserved chars, in which case PBI emits different
    # forms. We handle the common dot form; the generic DAX walker catches
    # anything that happens to be inside a DAX blob.

    def rewrite_queryref(self, s: str) -> str:
        if not s or "." not in s:
            return s
        # Split only at the first '.'; table names don't contain '.' in
        # practice, and even if they do Power BI escapes them with quotes.
        tbl, rest = s.split(".", 1)
        rest_stripped = rest.strip()
        # Measure form: "Table.Measure"
        rest_lower = rest_stripped.lower()
        if rest_lower in self._m_lookup:
            return f"{tbl}.{self._m_lookup[rest_lower]}"
        qkey = (tbl.strip().lower(), rest_lower)
        if qkey in self._col_qualified:
            return f"{tbl}.{self._col_qualified[qkey]}"
        return s


# ── TMDL file rewrite ────────────────────────────────────────────────────

class FileChange:
    __slots__ = ("path", "original", "updated", "kind", "items")

    def __init__(self, path: str, original: str, updated: str, kind: str,
                 items: List[str]):
        self.path = path
        self.original = original
        self.updated = updated
        self.kind = kind            # "tmdl" | "json" | "text"
        self.items = items          # human-readable change notes


def rewrite_tmdl_file(fpath: str, content: str, rw: Rewriter) -> Optional[FileChange]:
    """Rewrite a single .tmdl file. Returns a FileChange or None if no change."""
    table_name = _table_name_from(content)
    table_lower = table_name.lower() if table_name else None

    lines = content.split("\n")
    out: List[str] = []
    notes: List[str] = []
    i = 0

    while i < len(lines):
        line = lines[i]
        rewritten_line = line
        m_name = _match_measure_start_name(line)
        c_name = _match_column_start_name(line) if m_name is None else None

        # -- Declaration line --
        if m_name is not None:
            new_m = rw.measure_map.get(m_name)
            if new_m is not None:
                rewritten_line = _replace_decl(line, "measure", m_name, new_m)
                notes.append(f"measure decl: '{m_name}' → '{new_m}'")

            # Rewrite DAX in the post-'=' portion of the decl line itself.
            # (Inline form:  measure 'Foo' = DIVIDE([Bar], [Baz]) )
            rewritten_line = _rewrite_decl_expression(rewritten_line, rw, table_lower)

            # Collect block body and rewrite its DAX separately.
            body: List[str] = []
            i += 1
            while i < len(lines):
                if RE_TABLE_LEVEL.match(lines[i]):
                    break
                body.append(lines[i])
                i += 1

            body_text_before = "\n".join(body)
            new_body_lines, body_notes = _rewrite_body_lines(body, rw, table_lower)
            body_text_after = "\n".join(new_body_lines)
            if body_text_after != body_text_before and \
                    f"measure body refs rewritten in '{m_name}'" not in notes:
                notes.append(f"measure body refs rewritten in '{m_name}'")
            for bn in body_notes:
                if bn not in notes:
                    notes.append(bn)
            out.append(rewritten_line)
            out.extend(new_body_lines)
            continue

        if c_name is not None and table_name is not None:
            qkey = f"{table_name}|{c_name}"
            new_c = rw.column_map.get(qkey)
            if new_c is not None:
                rewritten_line = _replace_decl(line, "column", c_name, new_c)
                notes.append(f"column decl: '{table_name}.{c_name}' → '{new_c}'")

            # Rewrite inline DAX after '=' on the decl line (calc columns).
            rewritten_line = _rewrite_decl_expression(rewritten_line, rw, table_lower)

            body = []
            i += 1
            while i < len(lines):
                if RE_TABLE_LEVEL.match(lines[i]):
                    break
                body.append(lines[i])
                i += 1

            body_text_before = "\n".join(body)
            new_body_lines, body_notes = _rewrite_body_lines(body, rw, table_lower)
            body_text_after = "\n".join(new_body_lines)
            if body_text_after != body_text_before and \
                    f"column body refs rewritten in '{c_name}'" not in notes:
                notes.append(f"column body refs rewritten in '{c_name}'")
            for bn in body_notes:
                if bn not in notes:
                    notes.append(bn)
            out.append(rewritten_line)
            out.extend(new_body_lines)
            continue

        # -- Property lines that reference column names by bare identifier --
        new_line, note = _rewrite_property_line(line, rw, table_lower)
        if note is not None:
            if note not in notes:
                notes.append(note)
            out.append(new_line)
            i += 1
            continue

        # -- Non-declaration, non-property line in a table file: it could be
        # model code (calc table expression, detail rows) — rewrite DAX refs. --
        if line.strip():
            new_line = rw.rewrite_dax(line, table_lower)
            if new_line != line:
                # Avoid noisy per-line notes; one aggregate note per file is fine.
                if not any(n == "misc DAX refs rewritten" for n in notes):
                    notes.append("misc DAX refs rewritten")
            out.append(new_line)
        else:
            out.append(line)
        i += 1

    new_content = "\n".join(out)
    if new_content == content:
        return None
    return FileChange(fpath, content, new_content, "tmdl", notes)


def _rewrite_property_line(
    line: str,
    rw: "Rewriter",
    table_lower: Optional[str],
) -> Tuple[str, Optional[str]]:
    """Rewrite a single property line that may reference a column by name.

    Handles:
      - sortByColumn: <name>
      - column: <name>             (hierarchy level)
      - fromColumn: <qualified-ref>
      - toColumn:   <qualified-ref>

    Returns (new_line, note_or_None). If the line doesn't match any of these
    or no rewrite applies, new_line == line and note is None.
    """
    mp = RE_SORT_BY_COL.match(line)
    if mp and table_lower:
        col_old = mp.group(3).strip()
        qkey = (table_lower, col_old.lower())
        if qkey in rw._col_qualified:
            new_c = rw._col_qualified[qkey]
            new_line = f"{mp.group(1)}{tmdl_quote_for_ref(new_c)}"
            return new_line, f"sortByColumn: '{col_old}' → '{new_c}'"
        return line, None

    mp = RE_HIER_COL.match(line)
    if mp and table_lower:
        col_old = mp.group(3).strip()
        qkey = (table_lower, col_old.lower())
        if qkey in rw._col_qualified:
            new_c = rw._col_qualified[qkey]
            new_line = f"{mp.group(1)}{tmdl_quote_for_ref(new_c)}"
            return new_line, f"hierarchy column: '{col_old}' → '{new_c}'"
        return line, None

    mp = RE_REL_FROM.match(line) or RE_REL_TO.match(line)
    if mp:
        prop = mp.group(1)
        raw_full = mp.group(2)
        raw = raw_full.strip().rstrip(",")
        new_raw = _rewrite_qualified_col_ref(raw, rw)
        if new_raw != raw:
            trailing = "," if raw_full.rstrip().endswith(",") else ""
            new_line = f"{prop}{new_raw}{trailing}"
            return new_line, f"relationship ref: '{raw}' → '{new_raw}'"
        return line, None

    return line, None


def _rewrite_body_lines(
    body_lines: List[str],
    rw: "Rewriter",
    table_lower: Optional[str],
) -> Tuple[List[str], List[str]]:
    """Apply property-line rewrites to every line in a block body, and DAX
    rewrites to anything that's not a property line. Returns (new_lines, notes).
    """
    out: List[str] = []
    notes: List[str] = []
    for raw in body_lines:
        new_line, note = _rewrite_property_line(raw, rw, table_lower)
        if note is not None:
            notes.append(note)
            out.append(new_line)
            continue
        # Not a property line — treat as free-form text, rewrite DAX refs.
        new_line = rw.rewrite_dax(raw, table_lower)
        out.append(new_line)
    return out, notes


def _rewrite_decl_expression(line: str, rw: "Rewriter",
                             table_lower: Optional[str]) -> str:
    """If a declaration line has an inline expression after '=', rewrite
    DAX refs inside that expression. Quote-aware so we don't rewrite inside
    the name portion.
    """
    eq = _find_expression_eq(line)
    if eq == -1:
        return line
    before = line[:eq + 1]     # includes the '='
    after = line[eq + 1:]
    new_after = rw.rewrite_dax(after, table_lower)
    if new_after == after:
        return line
    return before + new_after


def _replace_decl(line: str, kind: str, old_name: str, new_name: str) -> str:
    """Rewrite `\t+measure 'Old Name'` or `\t+measure Old` to the new name
    using whichever quoting the new name requires."""
    new_quoted = tmdl_quote(new_name)
    if kind == "measure":
        m = RE_MEASURE_START_QUOTED.match(line)
        if m:
            prefix = m.group(1)  # "\t+measure "
            rest = line[m.end():]
            return f"{prefix}{new_quoted}{rest}"
        m = RE_MEASURE_START_BARE.match(line)
        if m:
            prefix = m.group(1)
            rest = line[m.end():]
            return f"{prefix}{new_quoted}{rest}"
    else:
        m = RE_COLUMN_START_QUOTED.match(line)
        if m:
            prefix = m.group(1)
            rest = line[m.end():]
            return f"{prefix}{new_quoted}{rest}"
        m = RE_COLUMN_START_BARE.match(line)
        if m:
            prefix = m.group(1)
            rest = line[m.end():]
            return f"{prefix}{new_quoted}{rest}"
    return line


def _rewrite_qualified_col_ref(raw: str, rw: Rewriter) -> str:
    """Rewrite a 'Table'.Col or Table.Col style ref used in relationships."""
    s = raw.strip()
    if not s:
        return raw
    if s.startswith("'"):
        end = s.find("'", 1)
        if end == -1:
            return raw
        tbl = s[1:end].replace("''", "'")
        rest = s[end + 1:]
        if not rest.startswith("."):
            return raw
        col = rest[1:].strip().strip("'")
        qkey = (tbl.lower(), col.lower())
        if qkey in rw._col_qualified:
            new_col = rw._col_qualified[qkey]
            return f"'{tbl.replace(chr(39), chr(39)*2)}'.{tmdl_quote(new_col)}"
        return raw
    if "." not in s:
        return raw
    tbl, col = s.split(".", 1)
    tbl = tbl.strip()
    col = col.strip().strip("'")
    qkey = (tbl.lower(), col.lower())
    if qkey in rw._col_qualified:
        new_col = rw._col_qualified[qkey]
        return f"{tmdl_quote(tbl)}.{tmdl_quote(new_col)}"
    return raw


# ── JSON walker (Report folder) ──────────────────────────────────────────

def _extract_entity(expression_node) -> Optional[str]:
    """Given a PBIR 'Expression' sub-tree, return the Entity (table) name if
    this is a simple SourceRef. Returns None for non-SourceRef expressions.

    Shape:  { "SourceRef": { "Entity": "Fact" } }
    """
    if not isinstance(expression_node, dict):
        return None
    src = expression_node.get("SourceRef")
    if not isinstance(src, dict):
        return None
    ent = src.get("Entity")
    return ent if isinstance(ent, str) else None


def rewrite_json_tree(node, rw: Rewriter) -> Tuple[object, int]:
    """Walk a parsed JSON tree and rewrite:

    1. PBIR STRUCTURAL BINDINGS — the canonical visual-to-model binding shape:

         { "Measure": { "Expression": {"SourceRef": {"Entity": "T"}},
                        "Property": "OldName" } }

       and the same for "Column". The Property value is the measure/column
       name and MUST match the renamed declaration, or the visual breaks
       with "Something's wrong with one or more fields". This is the
       authoritative binding — Power BI reads Property, not queryRef, to
       resolve the reference.

    2. queryRef / nativeQueryRef STRINGS — human-readable synthetic names
       kept in sync with the structural binding. Power BI regenerates these
       on save, but inconsistency between the two can still trigger "field
       not found" errors mid-edit. We rewrite them as a pair so they match.

    3. DAX-BLOB STRINGS — filter/expression/formula values that contain
       [Name] or 'Table'[Name] bracketed references, handled via rewrite_dax.

    Returns (new_tree, change_count).
    """
    changes = 0

    def walk(n):
        nonlocal changes
        if isinstance(n, dict):
            # ── PBIR STRUCTURAL MATCH: Measure / Column binding ──
            # Shapes we handle:
            #   {"Measure": {"Expression": {"SourceRef": {"Entity": "T"}},
            #                "Property": "Name"}}
            #   {"Column":  {"Expression": {"SourceRef": {"Entity": "T"}},
            #                "Property": "Name"}}
            #
            # The Entity can legitimately be an empty string when the visual
            # binds via a synthetic "Measure" home-table (common when a model
            # has a dedicated measures table). Power BI still resolves these
            # by the measure's global name, so for MEASURE bindings we do
            # NOT require a non-empty entity — we look up by Property alone.
            # For COLUMN bindings we DO require an entity because columns are
            # scoped to a table.
            for binding_kind in ("Measure", "Column"):
                inner = n.get(binding_kind)
                if not isinstance(inner, dict):
                    continue
                prop = inner.get("Property")
                if not isinstance(prop, str):
                    continue
                entity = _extract_entity(inner.get("Expression"))

                if binding_kind == "Measure":
                    # Measures are globally unique — entity may be missing
                    # or empty, rely on the name alone.
                    new_name = rw._m_lookup.get(prop.lower())
                else:
                    # Columns require a known entity (table).
                    if not entity:
                        continue
                    qkey = (entity.lower(), prop.lower())
                    new_name = rw._col_qualified.get(qkey)

                if new_name and new_name != prop:
                    inner = {**inner, "Property": new_name}
                    n = {**n, binding_kind: inner}
                    changes += 1

            # ── queryRef / nativeQueryRef pair consistency ──
            if "queryRef" in n and isinstance(n["queryRef"], str):
                new_qr = rw.rewrite_queryref(n["queryRef"])
                if new_qr != n["queryRef"]:
                    n = {**n, "queryRef": new_qr}
                    changes += 1
                    nqr = n.get("nativeQueryRef")
                    if isinstance(nqr, str):
                        low = nqr.lower()
                        if low in rw._m_lookup:
                            n = {**n, "nativeQueryRef": rw._m_lookup[low]}
                            changes += 1
                        elif low in rw._col_bare_safe:
                            n = {**n, "nativeQueryRef": rw._col_bare_safe[low]}
                            changes += 1

            # ── Recurse into children; apply DAX-blob rewrites to
            # magic-key string values. ──
            new_d = {}
            for k, v in n.items():
                if isinstance(v, str) and k in _DAX_BLOB_KEYS:
                    nv = rw.rewrite_dax(v)
                    if nv != v:
                        changes += 1
                    new_d[k] = nv
                else:
                    new_d[k] = walk(v)
            return new_d
        if isinstance(n, list):
            return [walk(x) for x in n]
        return n

    return walk(node), changes


def rewrite_report_file(fpath: str, rw: Rewriter) -> Optional[FileChange]:
    """Rewrite a single file inside the Report folder. Handles .json (parsed
    walk) and falls back to text-level DAX regex for other files."""
    ext = os.path.splitext(fpath)[1].lower()
    if ext in _BINARY_EXTS:
        return None
    try:
        raw = read_text(fpath)
    except (OSError, UnicodeDecodeError):
        return None

    notes: List[str] = []

    # Structured path: JSON files with a parseable tree.
    if ext == ".json":
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            data = None
        if data is not None:
            new_data, nchanges = rewrite_json_tree(data, rw)
            if nchanges > 0:
                new_raw = json.dumps(new_data, indent=2, ensure_ascii=False)
                notes.append(f"{nchanges} JSON value(s) rewritten")
                return FileChange(fpath, raw, new_raw, "json", notes)
        # Fall through to text rewrite for stray refs if JSON parsing failed.

    # Text path: whole-word DAX regex rewrite over the raw content.
    if not rw.has_any_change_for_text(raw):
        return None
    new_raw = rw.rewrite_dax(raw)
    if new_raw == raw:
        return None
    notes.append("text-level DAX refs rewritten")
    return FileChange(fpath, raw, new_raw, "text", notes)


# ── Plan & execute ───────────────────────────────────────────────────────

def build_plan(model_path: str, report_path: str, rw: Rewriter) -> List[FileChange]:
    """Compute every file that would change, without writing anything."""
    plan: List[FileChange] = []

    # SemanticModel
    for root, _, files in os.walk(model_path):
        for fname in files:
            if not fname.endswith(".tmdl"):
                continue
            fpath = os.path.join(root, fname)
            try:
                content = read_text(fpath)
            except OSError:
                continue
            change = rewrite_tmdl_file(fpath, content, rw)
            if change is not None:
                plan.append(change)

    # Report folder
    for root, _, files in os.walk(report_path):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext in _BINARY_EXTS:
                continue
            fpath = os.path.join(root, fname)
            change = rewrite_report_file(fpath, rw)
            if change is not None:
                plan.append(change)

    return plan


def apply_plan(plan: List[FileChange]) -> Tuple[int, int]:
    """Execute all FileChanges atomically. Returns (written, failed)."""
    written = 0
    failed = 0
    for ch in plan:
        try:
            safe_write(ch.path, ch.updated)
            written += 1
        except Exception as e:
            failed += 1
            log(f"Write failed for {ch.path}: {e}", "ERROR")
    return written, failed


# ── Pretty-print plan ────────────────────────────────────────────────────

def print_plan(
    plan: List[FileChange],
    measure_map: Dict[str, str],
    column_map: Dict[str, str],
    project_root: str,
) -> None:
    log("", "INFO")
    log("=" * 72, "SECTION")
    log(f"RENAME PLAN  ({len(plan)} file(s) will change)", "SECTION")
    log("=" * 72, "SECTION")

    if measure_map:
        log("", "INFO")
        log(f"Measures ({len(measure_map)}):", "PLAN")
        for old in sorted(measure_map):
            log(f"  '{old}'  →  '{measure_map[old]}'", "RENAME")

    if column_map:
        log("", "INFO")
        log(f"Calculated / source columns ({len(column_map)}):", "PLAN")
        for key in sorted(column_map):
            tbl, col = key.split("|", 1)
            log(f"  '{tbl}'.'{col}'  →  '{column_map[key]}'", "RENAME")

    log("", "INFO")
    log("Files to change:", "PLAN")
    for ch in plan:
        rel = os.path.relpath(ch.path, project_root)
        log(f"  [{ch.kind:>4}] {rel}", "INFO")
        for note in ch.items:
            log(f"         - {note}", "INFO")
    log("", "INFO")


# ── CLI ──────────────────────────────────────────────────────────────────

def parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=f"Power BI PBIR Safe Rename Refactor v{VERSION}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("project", help="Path to project folder (contains .Report and .SemanticModel)")
    p.add_argument("--convention",
                   choices=sorted(CONVERTERS.keys()),
                   help="Case convention to apply (ignored if --map is given)")
    p.add_argument("--scope",
                   choices=("measures", "columns", "both"),
                   default="measures",
                   help="What to rename (default: measures)")
    p.add_argument("--calc-columns-only",
                   action="store_true",
                   help="When scope includes columns, only rename calculated columns (skip source columns)")
    p.add_argument("--map",
                   dest="map_file",
                   help="Path to a JSON rename map (overrides --convention)")
    p.add_argument("--export-map",
                   dest="export_map",
                   help="Write a template map (identity rename) to this path and exit")
    p.add_argument("--only",
                   nargs="+",
                   help="Only rename items whose name is in this list")
    p.add_argument("--exclude",
                   nargs="+",
                   default=[],
                   help="Skip items whose name is in this list")
    p.add_argument("--apply",
                   action="store_true",
                   help="Commit changes. Default is dry-run.")
    p.add_argument("--no-backup",
                   action="store_true",
                   help="Skip the timestamped backup (NOT recommended)")
    p.add_argument("--log-file",
                   help="Write the full log to this path after the run")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])

    log(f"PBI Rename Refactor v{VERSION}", "SECTION")
    project = os.path.abspath(args.project)
    if not os.path.isdir(project):
        log(f"Project folder not found: {project}", "ERROR")
        return 1

    try:
        report_path, model_path = find_project(project)
    except ValueError as e:
        log(str(e), "ERROR")
        return 2
    if not report_path or not model_path:
        log("Could not find .Report and .SemanticModel folders.", "ERROR")
        return 2

    measures, columns = inventory_model(model_path)
    log(f"Inventory: {len(measures)} measures, {len(columns)} columns", "OK")

    # Export-map short-circuit.
    if args.export_map:
        export_map_template(measures, columns, args.export_map)
        log(f"Wrote rename template to: {args.export_map}", "OK")
        return 0

    # Build rename map.
    if args.map_file:
        try:
            measure_map, column_map = load_map_file(args.map_file)
        except (OSError, ValueError, json.JSONDecodeError) as e:
            log(f"Failed to read map file: {e}", "ERROR")
            return 1
        # Filter to only names that actually exist (soft — collision
        # validator will flag any completely missing ones).
        log(f"Loaded rename map: {len(measure_map)} measures, {len(column_map)} columns",
            "INFO")
    else:
        if not args.convention:
            log("Must supply either --convention or --map.", "ERROR")
            return 1
        only = set(args.only) if args.only else None
        exclude = set(args.exclude)
        measure_map, column_map = build_auto_rename_map(
            measures, columns,
            convention=args.convention,
            scope=args.scope,
            only=only,
            exclude=exclude,
            calc_columns_only=args.calc_columns_only,
        )
        log(f"Generated rename map from --convention {args.convention} "
            f"--scope {args.scope}: {len(measure_map)} measures, "
            f"{len(column_map)} columns",
            "INFO")

    if not measure_map and not column_map:
        log("Nothing to rename. (Empty rename map after filters.)", "WARN")
        return 0

    # Validate.
    errors = validate_rename_map(measure_map, column_map, measures, columns)
    if errors:
        log("=" * 72, "ERROR")
        log(f"ABORT: rename map has {len(errors)} error(s):", "ERROR")
        log("=" * 72, "ERROR")
        for err in errors:
            log(f"  {err}", "ERROR")
        log("", "ERROR")
        log("No files were written. Fix the map and retry.", "ERROR")
        _flush_log(args.log_file)
        return 3

    # Build plan.
    rw = Rewriter(measure_map, column_map, columns)
    plan = build_plan(model_path, report_path, rw)

    if not plan:
        log("Rename map is valid but produced no file changes "
            "(nothing references these names).", "WARN")
        _flush_log(args.log_file)
        return 0

    print_plan(plan, measure_map, column_map, project)

    if not args.apply:
        log("Dry run — no files written. Re-run with --apply to commit.", "OK", summary=True)
        _flush_log(args.log_file)
        return 0

    # Backup then apply.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not args.no_backup:
        try:
            mb = backup_folder(model_path, stamp)
            rb = backup_folder(report_path, stamp)
            if mb:
                log(f"Backed up SemanticModel → {os.path.basename(mb)}", "OK")
            if rb:
                log(f"Backed up Report → {os.path.basename(rb)}", "OK")
        except Exception as e:
            log(f"Backup failed, aborting: {e}", "ERROR")
            _flush_log(args.log_file)
            return 4
    else:
        log("Skipping backup (--no-backup)", "WARN")

    written, failed = apply_plan(plan)
    log("=" * 72, "SECTION")
    log(f"Applied: {written} file(s) written, {failed} failed", "OK",
        summary=True)
    log(f"Renamed {len(measure_map)} measure(s), {len(column_map)} column(s)",
        "OK", summary=True)
    log("=" * 72, "SECTION")

    _flush_log(args.log_file)
    return 0 if failed == 0 else 4


def _flush_log(path: Optional[str]) -> None:
    if not path:
        return
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(LOG_LINES))
            f.write("\n")
    except OSError as e:
        print(f"[WARN] could not write log file: {e}", file=sys.stderr)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[WARN] Interrupted by user.", file=sys.stderr)
        sys.exit(4)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"[ERR] {exc}", file=sys.stderr)
        sys.exit(4)
