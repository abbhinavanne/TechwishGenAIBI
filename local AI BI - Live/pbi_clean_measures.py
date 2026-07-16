r"""
Power BI PBIR — Unused Measure & Calculated-Column Cleaner  v2.0

Scans a PBIR project and finds every measure and calculated column nothing
uses. Dry-run by default; with --delete, backs up each .tmdl and strips the
unused items.

An item is kept if it is referenced in any of:
  - a visual / bookmark / filter / sort expression in the Report folder
  - another measure or calc column's DAX (transitively)
  - a calc table, partition, or detailRowsDefinition
  - a relationship fromColumn / toColumn              (columns only)
  - a hierarchy level or sortByColumn property        (columns only)

Source columns are never candidates for deletion.

Usage:
    python pbi_clean_measures.py <project>                  # dry run
    python pbi_clean_measures.py <project> --delete         # apply
    python pbi_clean_measures.py <project> --keep "Name1" "Name2"
    python pbi_clean_measures.py <project> --delete --measures-only
    python pbi_clean_measures.py <project> --delete --columns-only
    python pbi_clean_measures.py <project> --report <path>
"""

import os
import sys
import re
import json
import argparse
import shutil
from datetime import datetime
from collections import defaultdict

if sys.version_info < (3, 8):
    print("[ERR] Python 3.8 or higher is required.")
    sys.exit(1)


VERSION = "2.0"

# File extensions we never try to read as text when scanning the Report folder.
_BINARY_EXTS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".tiff",
    ".pdf", ".zip", ".7z", ".gz", ".tar",
    ".ttf", ".otf", ".woff", ".woff2", ".eot",
    ".mp3", ".mp4", ".wav", ".avi", ".mov",
    ".exe", ".dll", ".so", ".bin",
})


# --- Regex ---------------------------------------------------------------

RE_MEASURE_START_QUOTED = re.compile(r"^\t+measure '((?:[^']|'')+)'")
RE_MEASURE_START_BARE   = re.compile(r"^\t+measure\s+([A-Za-z_][A-Za-z0-9_]*)\b")

RE_COLUMN_START_QUOTED  = re.compile(r"^\t+column '((?:[^']|'')+)'")
RE_COLUMN_START_BARE    = re.compile(r"^\t+column\s+([A-Za-z_][A-Za-z0-9_]*)\b")

RE_TABLE_LEVEL = re.compile(
    r"^\t(column |partition |annotation |measure |hierarchy |calculationGroup)"
)

RE_DAX_REF = re.compile(r"(?:'[^']*')?\[([^\]]+)\]")

RE_MEASURE_PROP = re.compile(
    r"^(formatString|displayFolder|annotation\s|lineageTag|description|isHidden|"
    r"dataType|dataCategory|kpi|detailRowsDefinition|formatStringDefinition|"
    r"changedProperty|sortByColumn|summarizeBy)\b"
)

RE_SORT_BY_COL = re.compile(r"^\s*sortByColumn:\s*'?([^'\n]+?)'?\s*$")
RE_REL_FROM    = re.compile(r"^\s*fromColumn:\s*(.+?)\s*$")
RE_REL_TO      = re.compile(r"^\s*toColumn:\s*(.+?)\s*$")
RE_HIER_COLUMN = re.compile(r"^\s*column:\s*'?([^'\n]+?)'?\s*$")

_DAX_BLOB_KEYS = frozenset({
    "expression", "filter", "query", "whereCondition",
    "defaultValue", "formula", "condition",
})


# --- Logging -------------------------------------------------------------

LOG_LINES: list = []
SUMMARY_LINES: list = []

_TAG = {
    "INFO":    "   ",
    "OK":      " OK",
    "SKIP":    " --",
    "WARN":    " !!",
    "ERROR":   "ERR",
    "SECTION": ">>>",
    "DELETE":  "DEL",
    "KEEP":    "~~~",
}


def log(msg: str, level: str = "INFO", summary: bool = False) -> str:
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{_TAG.get(level, '   ')}] {ts}  {msg}"
    print(line)
    LOG_LINES.append(line)
    if summary:
        SUMMARY_LINES.append(line)
    return line


# --- File IO helpers -----------------------------------------------------

def read_tmdl(path: str) -> str:
    """Read a .tmdl file. utf-8-sig strips BOM if present."""
    with open(path, encoding="utf-8-sig") as f:
        return f.read()


def safe_write(path: str, content: str) -> None:
    """Write to .tmp then atomically replace. Prevents corrupt files on crash."""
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


# --- Quote-aware '=' finder ----------------------------------------------

def _find_expression_eq(first_line: str) -> int:
    """
    Position of the '=' separating a declaration from its expression.
    Handles quoted names containing '=' and escaped '' sequences.
    Returns -1 if there's no '=' on the line (source column).
    """
    eq_idx = first_line.find("=")
    if eq_idx == -1:
        return -1

    # Count quotes before '='. Even => outside a quoted region.
    if first_line[:eq_idx].count("'") % 2 == 0:
        return eq_idx

    # Inside a quoted name. Walk past closing quote, handling '' escapes.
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


# --- TMDL parsing --------------------------------------------------------

def _match_measure_start(line: str):
    m = RE_MEASURE_START_QUOTED.match(line)
    if m:
        return m.group(1).replace("''", "'")
    m = RE_MEASURE_START_BARE.match(line)
    if m:
        return m.group(1)
    return None


def _match_column_start(line: str):
    m = RE_COLUMN_START_QUOTED.match(line)
    if m:
        return m.group(1).replace("''", "'")
    m = RE_COLUMN_START_BARE.match(line)
    if m:
        return m.group(1)
    return None


def _is_calculated_column_block(block_lines: list) -> bool:
    """A column block is calculated if its declaration line has an '='."""
    if not block_lines:
        return False
    if _find_expression_eq(block_lines[0]) != -1:
        return True
    # Handle rare `column Name\n\t\t=\n\t\t...` form: check subsequent
    # non-property lines before any metadata for a leading '='.
    for raw in block_lines[1:]:
        s = raw.strip()
        if not s:
            continue
        if RE_MEASURE_PROP.match(s):
            return False
        if s.startswith("="):
            return True
        return False
    return False


def _table_name_from(content: str):
    """Extract table name from a table .tmdl file, or None."""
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


def split_tmdl(content: str):
    """
    Returns (header, measures_dict, columns_dict, non_block_lines).
      measures_dict = { name: full_block_text }
      columns_dict  = { name: {"block": str, "is_calculated": bool} }
    """
    lines = content.split("\n")

    first_struct_idx = None
    for i, line in enumerate(lines):
        if RE_TABLE_LEVEL.match(line):
            first_struct_idx = i
            break

    if first_struct_idx is None:
        return content, {}, {}, []

    header = "\n".join(lines[:first_struct_idx])
    body = lines[first_struct_idx:]

    measures: dict = {}
    columns: dict = {}
    non_block_lines: list = []

    i = 0
    while i < len(body):
        line = body[i]
        m_name = _match_measure_start(line)
        c_name = _match_column_start(line) if m_name is None else None

        if m_name is not None:
            block = [line]
            i += 1
            while i < len(body):
                nxt = body[i]
                if RE_TABLE_LEVEL.match(nxt):
                    break
                block.append(nxt)
                i += 1
            while block and not block[-1].strip():
                block.pop()
            if m_name not in measures:
                measures[m_name] = "\n".join(block)

        elif c_name is not None:
            block = [line]
            i += 1
            while i < len(body):
                nxt = body[i]
                if RE_TABLE_LEVEL.match(nxt):
                    break
                block.append(nxt)
                i += 1
            while block and not block[-1].strip():
                block.pop()
            if c_name not in columns:
                columns[c_name] = {
                    "block":         "\n".join(block),
                    "is_calculated": _is_calculated_column_block(block),
                }

        else:
            non_block_lines.append(line)
            i += 1

    return header, measures, columns, non_block_lines


def extract_refs_from_text(text: str) -> set:
    if not text:
        return set()
    return {m.group(1).strip() for m in RE_DAX_REF.finditer(text)}


def extract_dax_from_block(block: str) -> str:
    """Single-line DAX preview for the report. Empty string if not parseable."""
    if not block:
        return ""
    lines = block.split("\n")
    first = lines[0]
    eq_idx = _find_expression_eq(first)
    after_eq = first[eq_idx + 1:].strip() if eq_idx != -1 else ""

    tail_parts = []
    if after_eq:
        tail_parts.append(after_eq)
    tail_parts.extend(lines[1:])
    tail = "\n".join(tail_parts)

    first_bt = tail.find("```")
    if first_bt != -1:
        last_bt = tail.rfind("```")
        if last_bt > first_bt:
            inner = tail[first_bt + 3:last_bt]
            return " ".join(inner.split()).strip()

    collected = []
    for raw in tail.split("\n"):
        s = raw.strip()
        if not s:
            continue
        if RE_MEASURE_PROP.match(s):
            break
        collected.append(s)
    return " ".join(collected).strip()


def extract_dax_multiline(block: str) -> str:
    """Full DAX preserving indentation, for the summary file."""
    if not block:
        return ""
    lines = block.split("\n")
    first = lines[0]
    eq_idx = _find_expression_eq(first)
    if eq_idx == -1:
        return ""

    out_lines = []
    after_eq = first[eq_idx + 1:]
    if after_eq.strip():
        out_lines.append(after_eq.lstrip())

    for raw in lines[1:]:
        s = raw.strip()
        if not s:
            out_lines.append("")
            continue
        if RE_MEASURE_PROP.match(s):
            break
        if s == "```":
            continue
        out_lines.append(raw)

    while out_lines and not out_lines[-1].strip():
        out_lines.pop()

    return "\n".join(out_lines)


def extract_from_tmdl(content: str, source_file: str):
    """
    Returns (table_name, measures_dict, columns_dict).
      measures_dict[name] = {dax, full_block, tmdl_file}
      columns_dict[name]  = {dax, full_block, tmdl_file, is_calculated, table}
    """
    table_name = _table_name_from(content)
    _, raw_measures, raw_columns, _ = split_tmdl(content)

    measures = {
        name: {
            "dax":        extract_dax_from_block(block),
            "full_block": block,
            "tmdl_file":  source_file,
        }
        for name, block in raw_measures.items()
    }

    columns = {}
    for name, info in raw_columns.items():
        columns[name] = {
            "dax":           extract_dax_from_block(info["block"])
                              if info["is_calculated"] else "",
            "full_block":    info["block"],
            "tmdl_file":     source_file,
            "is_calculated": info["is_calculated"],
            "table":         table_name,
        }

    return table_name, measures, columns


# --- Report folder scan (visuals / bookmarks / filters) ------------------

def _build_name_pattern(names_iter):
    names = [n for n in names_iter if n]
    if not names:
        return None
    # Longest-first so multi-word names win over substrings.
    sorted_names = sorted(set(names), key=len, reverse=True)
    return re.compile(
        r"(?<![A-Za-z0-9_])("
        + "|".join(re.escape(n) for n in sorted_names)
        + r")(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )


def _walk_json_for_dax(node, refs: set) -> None:
    """Collect [X] tokens from DAX-blob values in a parsed JSON tree."""
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(v, str) and k in _DAX_BLOB_KEYS:
                for m in RE_DAX_REF.finditer(v):
                    refs.add(m.group(1).strip())
            else:
                _walk_json_for_dax(v, refs)
    elif isinstance(node, list):
        for item in node:
            _walk_json_for_dax(item, refs)


def find_measures_used_in_report(report_path: str, measure_names: set) -> set:
    """Return the set of measure names referenced anywhere in the Report folder."""
    used: set = set()
    if not os.path.exists(report_path) or not measure_names:
        return used

    name_lookup = {n.lower(): n for n in measure_names if n}
    big_pattern = _build_name_pattern(name_lookup.keys())
    if big_pattern is None:
        return used

    files_scanned = 0
    files_failed = 0
    json_extra = 0

    for root, _, files in os.walk(report_path):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext in _BINARY_EXTS:
                continue

            fpath = os.path.join(root, fname)
            try:
                with open(fpath, encoding="utf-8-sig") as f:
                    raw = f.read()
            except (OSError, UnicodeDecodeError):
                files_failed += 1
                continue

            files_scanned += 1

            for m in big_pattern.finditer(raw):
                canon = name_lookup.get(m.group(1).lower())
                if canon:
                    used.add(canon)

            if fname.endswith(".json"):
                try:
                    data = json.loads(raw)
                except (json.JSONDecodeError, ValueError):
                    continue
                refs: set = set()
                _walk_json_for_dax(data, refs)
                for ref in refs:
                    canon = name_lookup.get(ref.lower())
                    if canon and canon not in used:
                        used.add(canon)
                        json_extra += 1

    extras = f", +{json_extra} extra via JSON DAX scan" if json_extra else ""
    skipped = f", {files_failed} unreadable" if files_failed else ""
    log(f"Scanned {files_scanned} report files (whole-word match{skipped}{extras})",
        "INFO")
    return used


def find_calc_columns_used_in_report(report_path: str,
                                     column_names_by_table: dict,
                                     bare_names: set) -> set:
    """
    Columns are trickier than measures: the same column name can exist in
    multiple tables and we mustn't conflate them. We scan the Report folder
    for whole-word hits of every calc-column name, but the result is a set of
    LOWERCASE NAMES — the caller expands ambiguous names to all matching keys
    (safer to over-keep than to wrong-delete).

    Returns a set of qualified keys "table_lower|col_lower".
    """
    hit_names_lower: set = set()
    if not os.path.exists(report_path) or not bare_names:
        return set()

    name_lookup = {n.lower(): n for n in bare_names if n}
    big_pattern = _build_name_pattern(name_lookup.keys())
    if big_pattern is None:
        return set()

    for root, _, files in os.walk(report_path):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext in _BINARY_EXTS:
                continue
            fpath = os.path.join(root, fname)
            try:
                with open(fpath, encoding="utf-8-sig") as f:
                    raw = f.read()
            except (OSError, UnicodeDecodeError):
                continue

            for m in big_pattern.finditer(raw):
                hit_names_lower.add(m.group(1).lower())

            if fname.endswith(".json"):
                try:
                    data = json.loads(raw)
                except (json.JSONDecodeError, ValueError):
                    continue
                refs: set = set()
                _walk_json_for_dax(data, refs)
                for ref in refs:
                    rl = ref.lower()
                    if rl in name_lookup:
                        hit_names_lower.add(rl)

    # Expand to all qualified keys with matching column name.
    result: set = set()
    for key in column_names_by_table:
        _, col_lower = key.split("|", 1)
        if col_lower in hit_names_lower:
            result.add(key)
    return result


# --- Model-code scan (calc tables, partitions, detailRows) ---------------

def find_measures_used_in_model_code(definition_path: str,
                                     measure_names: set) -> set:
    """Scan all .tmdl files outside measure/column bodies in table files."""
    used: set = set()
    if not measure_names or not definition_path or not os.path.exists(definition_path):
        return used

    name_lower = {n.lower(): n for n in measure_names}
    tables_norm = os.path.normpath(os.path.join(definition_path, "tables"))

    for root, _, files in os.walk(definition_path):
        for fname in files:
            if not fname.endswith(".tmdl"):
                continue
            fpath = os.path.join(root, fname)
            try:
                content = read_tmdl(fpath)
            except OSError:
                continue

            if os.path.normpath(root) == tables_norm:
                _, _, _, non_block_lines = split_tmdl(content)
                scan_text = "\n".join(non_block_lines)
            else:
                scan_text = content

            for ref in extract_refs_from_text(scan_text):
                canon = name_lower.get(ref.lower())
                if canon:
                    used.add(canon)
    return used


def find_calc_columns_used_in_model_code(definition_path: str,
                                         column_names_by_table: dict) -> set:
    """
    Find calc columns referenced in model code OUTSIDE their own block.
    Returns a set of qualified keys. Matches by bare [name] since model DAX
    rarely qualifies columns with a table. Ambiguous names expand to all
    matching qualified keys (safe over-keep).
    """
    result: set = set()
    if not column_names_by_table or not definition_path or not os.path.exists(definition_path):
        return result

    col_names_lower = {key.split("|", 1)[1] for key in column_names_by_table}
    tables_norm = os.path.normpath(os.path.join(definition_path, "tables"))

    hit_names: set = set()
    for root, _, files in os.walk(definition_path):
        for fname in files:
            if not fname.endswith(".tmdl"):
                continue
            fpath = os.path.join(root, fname)
            try:
                content = read_tmdl(fpath)
            except OSError:
                continue

            if os.path.normpath(root) == tables_norm:
                _, _, _, non_block_lines = split_tmdl(content)
                scan_text = "\n".join(non_block_lines)
            else:
                scan_text = content

            for ref in extract_refs_from_text(scan_text):
                rl = ref.lower()
                if rl in col_names_lower:
                    hit_names.add(rl)

    for key in column_names_by_table:
        if key.split("|", 1)[1] in hit_names:
            result.add(key)
    return result


# --- Column-specific scans -----------------------------------------------

def find_columns_in_relationships(definition_path: str,
                                  columns_by_qualified: dict) -> set:
    """
    Walk .tmdl files and collect fromColumn / toColumn. Returns the set of
    qualified keys referenced in any relationship.
    """
    used: set = set()
    if not definition_path or not os.path.exists(definition_path):
        return used

    def resolve_qualified(raw: str):
        raw = raw.strip().rstrip(",")
        if not raw:
            return None
        if raw.startswith("'"):
            end = raw.find("'", 1)
            if end == -1:
                return None
            table = raw[1:end].replace("''", "'")
            rest = raw[end + 1:]
            if not rest.startswith("."):
                return None
            col = rest[1:].strip().strip("'")
        else:
            if "." not in raw:
                return None
            table, col = raw.split(".", 1)
            table = table.strip()
            col = col.strip().strip("'")
        key = f"{table.lower()}|{col.lower()}"
        return key if key in columns_by_qualified else None

    for root, _, files in os.walk(definition_path):
        for fname in files:
            if not fname.endswith(".tmdl"):
                continue
            fpath = os.path.join(root, fname)
            try:
                with open(fpath, encoding="utf-8-sig") as f:
                    for line in f:
                        m = RE_REL_FROM.match(line) or RE_REL_TO.match(line)
                        if m:
                            key = resolve_qualified(m.group(1))
                            if key:
                                used.add(key)
            except OSError:
                continue
    return used


def find_columns_in_hierarchies_and_sortby(model_path: str,
                                           columns_by_qualified: dict) -> set:
    """
    Scan tables/ for hierarchy level `column: Name` and `sortByColumn: Name`.
    These reference columns within the same table file, so we resolve using
    the current file's table name.

    Returns set of qualified keys.
    """
    used: set = set()
    tables_path = os.path.join(model_path, "definition", "tables")
    if not os.path.exists(tables_path):
        return used

    for fname in os.listdir(tables_path):
        if not fname.endswith(".tmdl"):
            continue
        fpath = os.path.join(tables_path, fname)
        try:
            content = read_tmdl(fpath)
        except OSError:
            continue

        table_name = _table_name_from(content)
        if not table_name:
            continue
        tbl_lower = table_name.lower()

        in_hierarchy = False
        for raw in content.split("\n"):
            stripped = raw.strip()

            if stripped.startswith("hierarchy "):
                in_hierarchy = True
            elif RE_TABLE_LEVEL.match(raw):
                in_hierarchy = False

            if in_hierarchy:
                m = RE_HIER_COLUMN.match(raw)
                if m:
                    key = f"{tbl_lower}|{m.group(1).strip().lower()}"
                    if key in columns_by_qualified:
                        used.add(key)

            m = RE_SORT_BY_COL.match(raw)
            if m:
                key = f"{tbl_lower}|{m.group(1).strip().lower()}"
                if key in columns_by_qualified:
                    used.add(key)

    return used


# --- Dependency graph ----------------------------------------------------

def build_dependency_graph(measures: dict, calc_cols_by_key: dict) -> dict:
    """
    Build a graph over measure-names and qualified-column-keys. Edges point
    from owner -> dependency.

    Measures are keyed by name (measures are globally unique).
    Calc columns are keyed by "table_lower|col_lower".

    A [X] token in a measure's or calc column's DAX is resolved:
      1. First to a measure named X (measures take precedence — that's
         how DAX itself resolves bare [X] in a measure context).
      2. Otherwise to a calc column with bare name X. If multiple tables
         have that column name, we add edges to ALL of them (safe over-keep).
    """
    deps: dict = defaultdict(set)

    m_name_lower = {n.lower(): n for n in measures}
    col_by_bare_lower: dict = defaultdict(list)
    for key in calc_cols_by_key:
        bare = key.split("|", 1)[1]
        col_by_bare_lower[bare].append(key)

    def resolve(ref_lower: str):
        hits = []
        if ref_lower in m_name_lower:
            hits.append(m_name_lower[ref_lower])
        if ref_lower in col_by_bare_lower:
            hits.extend(col_by_bare_lower[ref_lower])
        return hits

    for m_name, info in measures.items():
        for ref in extract_refs_from_text(info["full_block"]):
            for target in resolve(ref.lower()):
                if target != m_name:
                    deps[m_name].add(target)

    for c_key, info in calc_cols_by_key.items():
        for ref in extract_refs_from_text(info["full_block"]):
            for target in resolve(ref.lower()):
                if target != c_key:
                    deps[c_key].add(target)

    return dict(deps)


def resolve_all_dependencies(seed: set, deps: dict) -> tuple:
    """BFS from seed. Returns (reachable_set, cycle_nodes_set)."""
    resolved = set(seed)
    queue = list(seed)
    visiting: set = set()
    cycles: set = set()

    # Simple cycle detection via DFS over the full graph keyed on reachable.
    def dfs(node, stack):
        if node in stack:
            # Cycle back to an ancestor — mark everything from the ancestor to here.
            try:
                idx = stack.index(node)
                cycles.update(stack[idx:])
            except ValueError:
                cycles.add(node)
            return
        stack.append(node)
        for d in deps.get(node, ()):
            if d not in resolved:
                resolved.add(d)
                queue.append(d)
            dfs(d, stack)
        stack.pop()

    # Iterative BFS for reachability (no recursion depth limit).
    while queue:
        item = queue.pop()
        for dep in deps.get(item, ()):
            if dep not in resolved:
                resolved.add(dep)
                queue.append(dep)

    # Separate shallow cycle scan (recursion bounded by reachable set size).
    sys.setrecursionlimit(max(1000, len(resolved) * 4 + 1000))
    seen: set = set()
    for node in list(resolved):
        if node in seen:
            continue
        try:
            dfs(node, [])
        except RecursionError:
            # Give up on cycle report if graph is pathological; reachability is fine.
            break
        seen.add(node)

    return resolved, cycles


# --- Removal -------------------------------------------------------------

def remove_blocks_from_tmdl(content: str,
                            measures_to_remove: set,
                            calc_cols_to_remove: set) -> tuple:
    """
    Rebuild a .tmdl file with named measures and calc columns stripped.
    measures_to_remove: set of raw measure names (case-insensitive match).
    calc_cols_to_remove: set of raw column names (case-insensitive match).
    Returns (new_content, measures_removed, columns_removed).
    """
    m_remove = {n.lower() for n in measures_to_remove}
    c_remove = {n.lower() for n in calc_cols_to_remove}

    lines = content.split("\n")
    first_struct_idx = None
    for i, line in enumerate(lines):
        if RE_TABLE_LEVEL.match(line):
            first_struct_idx = i
            break
    if first_struct_idx is None:
        return content, 0, 0

    header = lines[:first_struct_idx]
    body = lines[first_struct_idx:]

    rebuilt = list(header)
    measures_removed = 0
    columns_removed = 0
    i = 0

    while i < len(body):
        line = body[i]
        m_name = _match_measure_start(line)
        c_name = _match_column_start(line) if m_name is None else None

        if m_name is not None:
            block = [line]
            i += 1
            while i < len(body):
                nxt = body[i]
                if RE_TABLE_LEVEL.match(nxt):
                    break
                block.append(nxt)
                i += 1
            while block and not block[-1].strip():
                block.pop()

            if m_name.lower() in m_remove:
                measures_removed += 1
            else:
                rebuilt.extend(block)
                rebuilt.append("")

        elif c_name is not None:
            block = [line]
            i += 1
            while i < len(body):
                nxt = body[i]
                if RE_TABLE_LEVEL.match(nxt):
                    break
                block.append(nxt)
                i += 1
            while block and not block[-1].strip():
                block.pop()

            # Safety net: only remove if calculated AND in the remove set.
            if c_name.lower() in c_remove and _is_calculated_column_block(block):
                columns_removed += 1
            else:
                rebuilt.extend(block)
                rebuilt.append("")

        else:
            rebuilt.append(line)
            i += 1

    while rebuilt and not rebuilt[-1].strip():
        rebuilt.pop()

    return "\n".join(rebuilt), measures_removed, columns_removed


# --- Project locator -----------------------------------------------------

def find_project(folder: str):
    """Locate .Report and .SemanticModel folders at this level or one deeper."""
    def _extract(path):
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

    if len(found) == 0:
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


# --- Report writers ------------------------------------------------------

def _col_display(key: str, calc_cols_by_key: dict) -> str:
    info = calc_cols_by_key.get(key, {})
    tbl = info.get("table") or "?"
    name = info.get("name") or key.split("|", 1)[1]
    return f"{tbl}[{name}]"


def write_report(report_path: str,
                 all_measures: dict,
                 calc_cols_by_key: dict,
                 m_used_visuals: set, m_used_model: set,
                 c_used_visuals: set, c_used_model: set,
                 c_used_rels: set, c_used_hier: set,
                 m_all_used: set, c_all_used: set,
                 combined_deps: dict,
                 m_unused: set, c_unused: set,
                 cycle_nodes: set) -> None:
    lines = []
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    m_used_directly = m_used_visuals | m_used_model
    c_used_directly = c_used_visuals | c_used_model | c_used_rels | c_used_hier

    lines.append("=" * 65)
    lines.append(f"  Power BI Cleaner — Analysis Report  v{VERSION}")
    lines.append(f"  Generated: {ts}")
    lines.append("=" * 65)
    lines.append("")

    lines.append("--- MEASURES ---")
    lines.append(f"  Total measures found:         {len(all_measures)}")
    lines.append(f"  Used in visuals:              {len(m_used_visuals)}")
    lines.append(f"  Used in calc columns/tables:  {len(m_used_model)}")
    lines.append(f"  Used as dependencies only:    "
                 f"{len(m_all_used - m_used_directly)}")
    lines.append(f"  Total measures to KEEP:       {len(m_all_used)}")
    lines.append(f"  UNUSED (safe to delete):      {len(m_unused)}")
    lines.append("")

    lines.append("--- CALCULATED COLUMNS ---")
    lines.append(f"  Total calc columns found:     {len(calc_cols_by_key)}")
    lines.append(f"  Used in visuals:              {len(c_used_visuals)}")
    lines.append(f"  Used in DAX (measures/calc):  {len(c_used_model)}")
    lines.append(f"  Used in relationships:        {len(c_used_rels)}")
    lines.append(f"  Used in hierarchy / sortBy:   {len(c_used_hier)}")
    lines.append(f"  Used as dependencies only:    "
                 f"{len(c_all_used - c_used_directly)}")
    lines.append(f"  Total calc columns to KEEP:   {len(c_all_used)}")
    lines.append(f"  UNUSED (safe to delete):      {len(c_unused)}")
    lines.append("")

    if cycle_nodes:
        lines.append("--- CIRCULAR DEPENDENCIES DETECTED ---")
        for n in sorted(cycle_nodes):
            if n in all_measures:
                lines.append(f"  [CYCLE] measure: {n}")
            elif n in calc_cols_by_key:
                lines.append(f"  [CYCLE] calc col: {_col_display(n, calc_cols_by_key)}")
            else:
                lines.append(f"  [CYCLE] {n}")
        lines.append("")

    lines.append("-" * 65)
    lines.append("  UNUSED MEASURES  (will be deleted with --delete)")
    lines.append("-" * 65)
    if m_unused:
        for name in sorted(m_unused):
            info = all_measures[name]
            lines.append(f"  [DEL] {name}")
            if info["dax"]:
                lines.append(f"        DAX: {info['dax'][:120]}")
        lines.append("")
    else:
        lines.append("  None -- all measures are in use.")
        lines.append("")

    lines.append("-" * 65)
    lines.append("  UNUSED CALCULATED COLUMNS  (will be deleted with --delete)")
    lines.append("-" * 65)
    if c_unused:
        for key in sorted(c_unused):
            info = calc_cols_by_key[key]
            lines.append(f"  [DEL] {_col_display(key, calc_cols_by_key)}")
            if info["dax"]:
                lines.append(f"        DAX: {info['dax'][:120]}")
        lines.append("")
    else:
        lines.append("  None -- all calculated columns are in use.")
        lines.append("")

    if m_used_visuals:
        lines.append("-" * 65)
        lines.append("  MEASURES -- USED IN VISUALS")
        lines.append("-" * 65)
        for name in sorted(m_used_visuals):
            lines.append(f"  [USE] {name}")
        lines.append("")

    if m_used_model:
        lines.append("-" * 65)
        lines.append("  MEASURES -- USED IN CALC COLUMNS / CALC TABLES / MODEL DAX")
        lines.append("-" * 65)
        for name in sorted(m_used_model):
            lines.append(f"  [MDL] {name}")
        lines.append("")

    m_indirect = m_all_used - m_used_directly
    if m_indirect:
        lines.append("-" * 65)
        lines.append("  MEASURES -- KEPT AS DEPENDENCY OF ANOTHER ITEM")
        lines.append("-" * 65)
        kept_union = m_all_used | c_all_used
        for name in sorted(m_indirect):
            used_by = [k for k, v in combined_deps.items()
                       if name in v and k in kept_union]
            lines.append(f"  [DEP] {name}")
            if used_by:
                display = []
                for k in sorted(used_by):
                    if k in all_measures:
                        display.append(k)
                    else:
                        display.append(_col_display(k, calc_cols_by_key))
                lines.append(f"        Used by: {', '.join(display)}")
        lines.append("")

    if c_used_visuals:
        lines.append("-" * 65)
        lines.append("  CALC COLUMNS -- USED IN VISUALS")
        lines.append("-" * 65)
        for key in sorted(c_used_visuals):
            lines.append(f"  [USE] {_col_display(key, calc_cols_by_key)}")
        lines.append("")

    if c_used_model:
        lines.append("-" * 65)
        lines.append("  CALC COLUMNS -- REFERENCED IN OTHER MODEL DAX")
        lines.append("-" * 65)
        for key in sorted(c_used_model):
            lines.append(f"  [MDL] {_col_display(key, calc_cols_by_key)}")
        lines.append("")

    if c_used_rels:
        lines.append("-" * 65)
        lines.append("  CALC COLUMNS -- KEPT BECAUSE IN A RELATIONSHIP")
        lines.append("-" * 65)
        for key in sorted(c_used_rels):
            lines.append(f"  [REL] {_col_display(key, calc_cols_by_key)}")
        lines.append("")

    if c_used_hier:
        lines.append("-" * 65)
        lines.append("  CALC COLUMNS -- KEPT BECAUSE IN A HIERARCHY OR sortByColumn")
        lines.append("-" * 65)
        for key in sorted(c_used_hier):
            lines.append(f"  [HIE] {_col_display(key, calc_cols_by_key)}")
        lines.append("")

    c_indirect = c_all_used - c_used_directly
    if c_indirect:
        lines.append("-" * 65)
        lines.append("  CALC COLUMNS -- KEPT AS DEPENDENCY OF ANOTHER ITEM")
        lines.append("-" * 65)
        kept_union = m_all_used | c_all_used
        for key in sorted(c_indirect):
            used_by = [k for k, v in combined_deps.items()
                       if key in v and k in kept_union]
            lines.append(f"  [DEP] {_col_display(key, calc_cols_by_key)}")
            if used_by:
                display = []
                for k in sorted(used_by):
                    if k in all_measures:
                        display.append(k)
                    else:
                        display.append(_col_display(k, calc_cols_by_key))
                lines.append(f"        Used by: {', '.join(display)}")
        lines.append("")

    lines.append("=" * 65)

    try:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except OSError as e:
        log(f"Could not write report: {e}", "WARN")


def _format_dax_block(dax_text: str, indent: str = "    ") -> str:
    if not dax_text:
        return f"{indent}(no DAX captured)"
    return "\n".join((indent + line) if line.strip() else ""
                     for line in dax_text.split("\n"))


def write_summary(output_folder: str,
                  all_measures: dict,
                  calc_cols_by_key: dict,
                  deleted_measures: set,
                  deleted_columns: set,
                  dry_run: bool) -> None:
    os.makedirs(output_folder, exist_ok=True)
    path = os.path.join(output_folder, "CLEAN_SUMMARY.txt")
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"Power BI Cleaner -- Run Summary  v{VERSION}\n")
            f.write(f"Generated: {ts}\n")
            f.write(f"Mode:      {'DRY RUN' if dry_run else 'DELETE'}\n")
            f.write("=" * 65 + "\n\n")

            for line in SUMMARY_LINES:
                f.write(line + "\n")

            if deleted_measures or deleted_columns:
                f.write("\n\n" + "=" * 65 + "\n")
                f.write("WOULD-BE DELETED -- FULL DAX (dry run)\n"
                        if dry_run else "DELETED ITEMS -- FULL DAX\n")
                f.write("=" * 65 + "\n\n")

                if deleted_measures:
                    f.write(f"--- Measures ({len(deleted_measures)}) ---\n\n")
                    for name in sorted(deleted_measures):
                        info = all_measures.get(name, {})
                        f.write(f"Measure: {name}\n")
                        f.write(f"File:    "
                                f"{os.path.basename(info.get('tmdl_file', '?'))}\n")
                        dax = extract_dax_multiline(info.get("full_block", ""))
                        f.write("DAX:\n")
                        f.write(_format_dax_block(dax))
                        f.write("\n\n" + "-" * 65 + "\n\n")

                if deleted_columns:
                    f.write(f"--- Calculated Columns "
                            f"({len(deleted_columns)}) ---\n\n")
                    for key in sorted(deleted_columns):
                        info = calc_cols_by_key.get(key, {})
                        tbl = info.get("table") or "?"
                        name = info.get("name") or key.split("|", 1)[1]
                        f.write(f"Column:  {tbl}[{name}]\n")
                        f.write(f"File:    "
                                f"{os.path.basename(info.get('tmdl_file', '?'))}\n")
                        dax = extract_dax_multiline(info.get("full_block", ""))
                        f.write("DAX:\n")
                        f.write(_format_dax_block(dax))
                        f.write("\n\n" + "-" * 65 + "\n\n")
            else:
                f.write("\n\n" + "=" * 65 + "\n")
                f.write("No items deleted.\n")
                f.write("=" * 65 + "\n")

        log(f"Summary -> {path}", "OK")
    except OSError as e:
        log(f"Could not write summary: {e}", "WARN")


# --- Main ----------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Power BI PBIR -- Unused Measure & Calc Column Cleaner v{VERSION}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pbi_clean_measures.py "C:\\BI Files\\MyProject"
  python pbi_clean_measures.py "C:\\BI Files\\MyProject" --delete
  python pbi_clean_measures.py "C:\\BI Files\\MyProject" --delete --measures-only
  python pbi_clean_measures.py "C:\\BI Files\\MyProject" --keep "Latest Year" "Margin %"
        """
    )
    parser.add_argument("folder", help="Path to your PBIR project folder")
    parser.add_argument("--delete", action="store_true",
                        help="Actually delete unused items (default: dry run)")
    parser.add_argument("--report", default=None,
                        help="Path to save the analysis report")
    parser.add_argument("--keep", nargs="*", default=[],
                        help="Extra item names to always keep (case-insensitive)")
    parser.add_argument("--measures-only", action="store_true",
                        help="Only delete measures (skip calc columns)")
    parser.add_argument("--columns-only", action="store_true",
                        help="Only delete calc columns (skip measures)")
    args = parser.parse_args()

    if args.measures_only and args.columns_only:
        print("[ERR] Cannot pass both --measures-only and --columns-only.")
        sys.exit(1)

    folder = args.folder.strip('"').strip("'")
    if not os.path.exists(folder):
        log(f"Folder not found: {folder}", "ERROR")
        sys.exit(1)

    start = datetime.now()
    print()
    print("=" * 65)
    print(f"  Power BI PBIR -- Unused Measure & Calc Column Cleaner  v{VERSION}")
    print("  Mode: " + (
        "DELETING UNUSED ITEMS" if args.delete else "DRY RUN (no changes)"
    ))
    if args.measures_only:
        print("  Scope: measures only")
    elif args.columns_only:
        print("  Scope: calc columns only")
    else:
        print("  Scope: measures + calc columns")
    print("=" * 65)
    print()

    log("Locating project folders...", "SECTION")
    try:
        report_path, model_path = find_project(folder)
    except ValueError as e:
        log(str(e), "ERROR")
        sys.exit(1)

    if not report_path or not model_path:
        log("Could not find .Report and .SemanticModel folders!", "ERROR")
        sys.exit(1)

    log(f"Report:        {report_path}", "OK")
    log(f"SemanticModel: {model_path}", "OK")
    print()

    output_folder = folder
    tables_path = os.path.join(model_path, "definition", "tables")
    definition_path = os.path.join(model_path, "definition")

    if not os.path.exists(tables_path):
        log(f"No tables folder found at: {tables_path}", "ERROR")
        sys.exit(1)

    # --- Step 1: Extract measures + columns ---
    log("Step 1 -- Extracting measures and columns from .tmdl files...",
        "SECTION", summary=True)

    all_measures: dict = {}
    calc_cols_by_key: dict = {}  # "table_lower|col_lower" -> {block, dax, table, name, tmdl_file}
    source_cols_by_key: set = set()  # keys of source columns, for rel resolution

    for fname in sorted(os.listdir(tables_path)):
        if not fname.endswith(".tmdl"):
            continue
        fpath = os.path.join(tables_path, fname)
        try:
            content = read_tmdl(fpath)
        except OSError as e:
            log(f"Could not read '{fname}': {e}", "ERROR")
            continue

        table_name, measures, columns = extract_from_tmdl(content, fpath)

        for name, info in measures.items():
            if name in all_measures:
                log(f"  Duplicate measure '{name}' in {fname} "
                    f"(already in {os.path.basename(all_measures[name]['tmdl_file'])}) "
                    f"-- keeping first", "WARN", summary=True)
                continue
            all_measures[name] = info

        n_calc = 0
        n_src = 0
        for name, info in columns.items():
            if not table_name:
                continue
            key = f"{table_name.lower()}|{name.lower()}"
            if info["is_calculated"]:
                if key in calc_cols_by_key:
                    continue
                calc_cols_by_key[key] = {
                    **info,
                    "name": name,
                }
                n_calc += 1
            else:
                source_cols_by_key.add(key)
                n_src += 1

        if measures or columns:
            log(f"  {fname}: {len(measures)} measure(s), "
                f"{n_calc} calc column(s), {n_src} source column(s)", "OK")
        else:
            log(f"  {fname}: nothing", "SKIP")

    # Cross-namespace collision warning: measure name == calc column bare name.
    bare_cc_names = {k.split("|", 1)[1] for k in calc_cols_by_key}
    measure_names_lower = {n.lower() for n in all_measures}
    collisions = bare_cc_names & measure_names_lower
    if collisions:
        log(f"  Name collisions between measures and calc columns: "
            f"{sorted(collisions)} -- references to these will keep both "
            f"(safe over-keep)", "WARN", summary=True)

    print()
    log(f"Total measures: {len(all_measures)}", "INFO", summary=True)
    log(f"Total calculated columns: {len(calc_cols_by_key)} "
        f"(plus {len(source_cols_by_key)} source columns, protected)",
        "INFO", summary=True)
    print()

    if not all_measures and not calc_cols_by_key:
        log("Nothing to analyse -- no measures or calc columns found.", "WARN")
        sys.exit(0)

    m_names = set(all_measures.keys())
    c_keys = set(calc_cols_by_key.keys())

    # Combined qualified-key lookup including source cols so relationships resolve.
    columns_by_qualified_all: dict = {}
    for key in c_keys:
        columns_by_qualified_all[key] = True
    for key in source_cols_by_key:
        columns_by_qualified_all[key] = True

    # --- Step 2a: Report folder scan ---
    log("Step 2a -- Scanning visuals / bookmarks for usage...",
        "SECTION", summary=True)
    m_used_visuals = find_measures_used_in_report(report_path, m_names)
    c_used_visuals = find_calc_columns_used_in_report(
        report_path, {k: True for k in c_keys},
        {k.split("|", 1)[1]: True for k in c_keys}
    )
    log(f"Measures in visuals: {len(m_used_visuals)} | "
        f"Calc columns in visuals: {len(c_used_visuals)}",
        "INFO", summary=True)
    print()

    # --- Step 2b: Model-code scan ---
    log("Step 2b -- Scanning model DAX (calc tables / partitions / detailRows)...",
        "SECTION", summary=True)
    m_used_model = find_measures_used_in_model_code(definition_path, m_names)
    c_used_model = find_calc_columns_used_in_model_code(
        definition_path, {k: True for k in c_keys}
    )
    log(f"Measures in model code: {len(m_used_model)} | "
        f"Calc columns in model code: {len(c_used_model)}",
        "INFO", summary=True)
    print()

    # --- Step 2c: Column-only scans ---
    log("Step 2c -- Scanning relationships / hierarchies / sortByColumn...",
        "SECTION", summary=True)
    rels_used_all = find_columns_in_relationships(definition_path,
                                                  columns_by_qualified_all)
    c_used_rels = rels_used_all & c_keys  # only calc cols

    hier_used_all = find_columns_in_hierarchies_and_sortby(model_path,
                                                           columns_by_qualified_all)
    c_used_hier = hier_used_all & c_keys

    log(f"Calc columns in relationships:    {len(c_used_rels)}",
        "INFO", summary=True)
    log(f"Calc columns in hierarchy/sortBy: {len(c_used_hier)}",
        "INFO", summary=True)
    print()

    # --- Step 3: Dependency graph + transitive resolution ---
    log("Step 3 -- Building combined DAX dependency graph...",
        "SECTION", summary=True)
    combined_deps = build_dependency_graph(all_measures, calc_cols_by_key)
    total_edges = sum(len(v) for v in combined_deps.values())
    log(f"Combined dependency edges: {total_edges} "
        f"across {len(combined_deps)} items", "INFO", summary=True)
    print()

    log("Step 4 -- Resolving full dependency tree...", "SECTION")
    m_used_directly = m_used_visuals | m_used_model
    c_used_directly = c_used_visuals | c_used_model | c_used_rels | c_used_hier
    seed = m_used_directly | c_used_directly
    all_kept, cycles = resolve_all_dependencies(seed, combined_deps)

    if cycles:
        log(f"  Circular dependencies detected ({len(cycles)} item(s) "
            f"involved) -- see report for details", "WARN", summary=True)

    m_all_used = all_kept & m_names
    c_all_used = all_kept & c_keys

    # --keep overrides
    if args.keep:
        m_lower = {n.lower(): n for n in all_measures}
        c_bare_lower: dict = defaultdict(list)
        for k in c_keys:
            c_bare_lower[k.split("|", 1)[1]].append(k)

        extra_seed: set = set()
        for k in args.keep:
            kl = k.lower()
            matched = False
            if kl in m_lower:
                canon = m_lower[kl]
                extra_seed.add(canon)
                log(f"  Force-kept measure: {canon}", "KEEP", summary=True)
                matched = True
            if kl in c_bare_lower:
                for key in c_bare_lower[kl]:
                    extra_seed.add(key)
                    log(f"  Force-kept calc col: "
                        f"{_col_display(key, calc_cols_by_key)}",
                        "KEEP", summary=True)
                matched = True
            if not matched:
                log(f"  --keep '{k}' not found (ignored)", "WARN")
        if extra_seed:
            kept_extra, _ = resolve_all_dependencies(extra_seed, combined_deps)
            m_all_used |= (kept_extra & m_names)
            c_all_used |= (kept_extra & c_keys)
    print()

    # --- Step 5: Identify unused ---
    log("Step 5 -- Identifying unused items...", "SECTION")
    m_unused = m_names - m_all_used
    c_unused = c_keys - c_all_used

    if m_unused:
        log(f"Unused measures: {len(m_unused)}", "WARN", summary=True)
        for name in sorted(m_unused):
            preview = all_measures[name]["dax"][:80]
            log(f"  [DEL] measure: {name}", "WARN")
            if preview:
                log(f"        DAX: {preview}", "INFO")
    else:
        log("No unused measures.", "OK", summary=True)

    if c_unused:
        log(f"Unused calc columns: {len(c_unused)}", "WARN", summary=True)
        for key in sorted(c_unused):
            info = calc_cols_by_key[key]
            preview = info["dax"][:80]
            log(f"  [DEL] calc col: {_col_display(key, calc_cols_by_key)}", "WARN")
            if preview:
                log(f"        DAX: {preview}", "INFO")
    else:
        log("No unused calc columns.", "OK", summary=True)
    print()

    # --- Write analysis report ---
    report_out = args.report or os.path.join(output_folder, "UNUSED_REPORT.txt")
    log("Writing analysis report...", "SECTION")
    write_report(report_out, all_measures, calc_cols_by_key,
                 m_used_visuals, m_used_model,
                 c_used_visuals, c_used_model, c_used_rels, c_used_hier,
                 m_all_used, c_all_used, combined_deps,
                 m_unused, c_unused, cycles)
    log(f"Report saved -> {report_out}", "OK", summary=True)
    print()

    # --- Scope filters ---
    delete_measures = m_unused if not args.columns_only else set()
    delete_columns = c_unused if not args.measures_only else set()

    if not delete_measures and not delete_columns:
        write_summary(output_folder, all_measures, calc_cols_by_key,
                      set(), set(), dry_run=not args.delete)
        log("Nothing to delete -- done.", "OK")
        sys.exit(0)

    if not args.delete:
        print("=" * 65)
        log(f"DRY RUN COMPLETE -- would delete "
            f"{len(delete_measures)} measure(s) and "
            f"{len(delete_columns)} calc column(s).",
            "WARN", summary=True)
        log("Run with --delete to actually remove them.", "WARN")
        log(f"Full report: {report_out}", "OK")
        write_summary(output_folder, all_measures, calc_cols_by_key,
                      delete_measures, delete_columns, dry_run=True)
        print("=" * 65)
        print()
        sys.exit(0)

    # --- Step 6: Delete ---
    log("Step 6 -- Deleting unused items...", "SECTION", summary=True)

    by_file_m: dict = defaultdict(set)
    by_file_c: dict = defaultdict(set)  # file -> set of bare names to remove
    for name in delete_measures:
        by_file_m[all_measures[name]["tmdl_file"]].add(name)
    for key in delete_columns:
        info = calc_cols_by_key[key]
        by_file_c[info["tmdl_file"]].add(info["name"])

    files_touched = set(by_file_m) | set(by_file_c)

    bak_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    total_m_deleted = 0
    total_c_deleted = 0
    total_errors = 0

    for tmdl_path in sorted(files_touched):
        m_set = by_file_m.get(tmdl_path, set())
        c_set = by_file_c.get(tmdl_path, set())

        backup_path = f"{tmdl_path}.{bak_stamp}.bak"
        try:
            shutil.copy2(tmdl_path, backup_path)
            log(f"Backed up: {os.path.basename(tmdl_path)} "
                f"-> .{bak_stamp}.bak", "OK")
        except OSError as e:
            log(f"Could not back up '{tmdl_path}': {e} -- skipping", "ERROR")
            total_errors += 1
            continue

        try:
            with open(tmdl_path, encoding="utf-8-sig") as f:
                original = f.read()
        except OSError as e:
            log(f"Could not read '{tmdl_path}': {e}", "ERROR")
            total_errors += 1
            continue

        new_content, m_removed, c_removed = remove_blocks_from_tmdl(
            original, m_set, c_set
        )

        try:
            safe_write(tmdl_path, new_content)
        except OSError as e:
            log(f"Could not write '{tmdl_path}': {e}", "ERROR")
            total_errors += 1
            continue

        total_m_deleted += m_removed
        total_c_deleted += c_removed

        for name in sorted(m_set):
            log(f"  Deleted measure '{name}' from {os.path.basename(tmdl_path)}",
                "DELETE", summary=True)
        for name in sorted(c_set):
            log(f"  Deleted calc column '{name}' from {os.path.basename(tmdl_path)}",
                "DELETE", summary=True)

    elapsed = (datetime.now() - start).total_seconds()
    print()
    print("=" * 65)

    if total_errors:
        log(f"DONE WITH {total_errors} ERROR(S) -- "
            f"{total_m_deleted} measure(s) and "
            f"{total_c_deleted} calc column(s) deleted.  ({elapsed:.1f}s)",
            "WARN", summary=True)
    else:
        log(f"DONE -- {total_m_deleted} measure(s) and "
            f"{total_c_deleted} calc column(s) deleted.  ({elapsed:.1f}s)",
            "OK", summary=True)

    log(f"Backups: *.{bak_stamp}.bak next to each modified .tmdl",
        "OK", summary=True)
    log(f"Full report: {report_out}", "OK")
    log("Open your .pbip in Power BI Desktop to verify.", "OK")
    write_summary(output_folder, all_measures, calc_cols_by_key,
                  delete_measures, delete_columns, dry_run=False)
    print("=" * 65)
    print()
    sys.exit(0 if total_errors == 0 else 1)


if __name__ == "__main__":
    main()
