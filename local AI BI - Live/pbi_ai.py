r"""
Power BI PBIR — AI DAX Generator   v1.1
==========================================

Ask an LLM to write DAX for your actual model. The tool reads your PBIP
project's schema (tables, columns, measures, relationships) and injects
it into the prompt so the generated DAX uses the CORRECT names and types
from your model — not generic placeholder code.

Two modes:
  SCHEMA ONLY (default): sends table/column/measure names and types.
    Private, cheap, works for most DAX questions.

  WITH SAMPLE (--with-sample): additionally sends 5 sample rows per table
    from your PBIX. Use when the LLM needs to see the actual data format
    (e.g., "is VisitDate stored as '2026-04-21' or as a serial number?").
    REQUIRES the .pbix file alongside the PBIP project (via --pbix) AND
    pbi-tools installed on Windows.

The config file `.env.llm` controls which LLM provider and model to use.
See `.env.llm.example` for the format.

NOTE: This is a standalone CLI companion tool. The web UI (index.html +
server.py) has its own built-in AI assistant that does NOT require this
script — it calls the Anthropic API directly via server.py. Use this
script when you want to query your model from a terminal or integrate
DAX generation into a build pipeline.

Usage:
    # Ask a question, schema-only (default)
    python pbi_ai.py ./MyProject "write a YoY revenue measure for 2025"

    # Include sample data so the LLM sees date formats, null patterns, etc.
    python pbi_ai.py ./MyProject "YoY revenue 2025" \
        --pbix ./MyProject/Hospital.pbix --with-sample

    # Save the generated DAX to a file
    python pbi_ai.py ./MyProject "write a YoY revenue measure" -o yoy.dax

    # Use a specific config file (for multi-environment setups)
    python pbi_ai.py ./MyProject "question" --config ~/.pbi_prod.env.llm

    # Print only the DAX code (no schema summary or chatter)
    python pbi_ai.py ./MyProject "question" --dax-only

    # Debug: print the full assembled prompt and exit
    python pbi_ai.py ./MyProject "question" --show-prompt

Output:
  By default, prints the LLM's full response to stdout. The response is
  formatted with fenced DAX code blocks. Use --dax-only to get just the
  code.

Exit codes:
    0   success
    1   usage / argument error
    2   config invalid or API call failed
    3   project structure not found
    4   PBIX data sampling requested but unavailable
    5   unexpected runtime error

Changes in v1.1:
  - REMOVED dependency on pbi_export.py (that file does not exist in
    this project). Schema is now built directly from the PBIR project's
    .tmdl files using the same parser logic as pbi_clean_measures.py and
    pbi_merge.py — fully self-contained, no extra files needed.
  - Schema builder now handles both TMDL-format projects (plain .pbir)
    and JSON-format projects (definition/*.json files inside
    .SemanticModel), mirroring server.py's extract_schema_from_zip().
  - Model name in example config corrected to claude-sonnet-4-6.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


VERSION = "1.1"


# ── Logging ──────────────────────────────────────────────────────────────

LOG_LINES: List[str] = []

_TAG = {
    "INFO":    "   ",
    "OK":      " OK",
    "WARN":    " !!",
    "ERROR":   "ERR",
    "SECTION": ">>>",
}


def log(msg: str, level: str = "INFO") -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{_TAG.get(level, '   ')}] {ts}  {msg}"
    print(line, file=sys.stderr)
    LOG_LINES.append(line)


# ── Project discovery ────────────────────────────────────────────────────

def find_semantic_model(folder: str) -> Optional[str]:
    """Return path to the .SemanticModel folder, or None."""
    for root, dirs, _ in os.walk(folder):
        for d in dirs:
            if d.endswith(".SemanticModel"):
                return os.path.join(root, d)
        break  # only one level deep at root

    # Two levels deep (project is inside a parent folder)
    for entry in sorted(os.listdir(folder)):
        sub = os.path.join(folder, entry)
        if not os.path.isdir(sub):
            continue
        for d in os.listdir(sub):
            if d.endswith(".SemanticModel"):
                return os.path.join(sub, d)

    return None


# ── TMDL helpers (mirrors pbi_clean_measures.py / pbi_merge.py) ──────────

_RE_MEASURE_QUOTED = re.compile(r"^\t+measure '((?:[^']|'')+)'")
_RE_MEASURE_BARE   = re.compile(r"^\t+measure\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_RE_COLUMN_QUOTED  = re.compile(r"^\t+column '((?:[^']|'')+)'")
_RE_COLUMN_BARE    = re.compile(r"^\t+column\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_RE_TABLE_LEVEL    = re.compile(
    r"^\t(column |partition |annotation |measure |hierarchy |calculationGroup)"
)
_RE_DATATYPE       = re.compile(r"^\s*dataType:\s*(\S+)")
_RE_EXPRESSION     = re.compile(r"^\s*(?:expression|=)\s*```([\s\S]*?)```", re.MULTILINE)
_RE_MEASURE_PROP   = re.compile(
    r"^(formatString|displayFolder|annotation\s|lineageTag|description|isHidden|"
    r"dataType|dataCategory|kpi|detailRowsDefinition|formatStringDefinition|"
    r"changedProperty|sortByColumn|summarizeBy)\b"
)


def _match_name(line: str, re_quoted, re_bare) -> Optional[str]:
    m = re_quoted.match(line)
    if m:
        return m.group(1).replace("''", "'")
    m = re_bare.match(line)
    if m:
        return m.group(1)
    return None


def _extract_block_dax(block_lines: List[str]) -> str:
    """Pull DAX expression text out of a measure or calc-column block."""
    text = "\n".join(block_lines)
    # Triple-backtick DAX fence (TMDL format)
    m = _RE_EXPRESSION.search(text)
    if m:
        return m.group(1).strip()
    # Inline: `measure 'X' = <dax>` on the first line
    first = block_lines[0] if block_lines else ""
    eq = first.find("=")
    if eq != -1:
        after = first[eq + 1:].strip()
        if after:
            return after
    # Multi-line without fence: collect lines until a property keyword
    dax_lines = []
    for raw in block_lines[1:]:
        s = raw.strip()
        if not s:
            continue
        if _RE_MEASURE_PROP.match(s):
            break
        if s == "```":
            continue
        dax_lines.append(s)
    return " ".join(dax_lines).strip()


def _extract_datatype(block_lines: List[str]) -> str:
    for line in block_lines:
        m = _RE_DATATYPE.match(line)
        if m:
            return m.group(1).lower()
    return "unknown"


def _collect_blocks(content: str):
    """
    Yield (kind, name, block_lines) for every measure and column block
    in a TMDL file, where kind is 'measure' or 'column'.
    """
    lines = content.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        name = _match_name(line, _RE_MEASURE_QUOTED, _RE_MEASURE_BARE)
        kind = "measure" if name else None
        if name is None:
            name = _match_name(line, _RE_COLUMN_QUOTED, _RE_COLUMN_BARE)
            if name:
                kind = "column"
        if kind:
            block = [line]
            i += 1
            while i < len(lines):
                if _RE_TABLE_LEVEL.match(lines[i]):
                    break
                block.append(lines[i])
                i += 1
            # Trim trailing blank lines
            while block and not block[-1].strip():
                block.pop()
            yield kind, name, block
        else:
            i += 1


def _table_name_from_tmdl(content: str) -> Optional[str]:
    for line in content.split("\n"):
        s = line.strip()
        if s.startswith("table "):
            rest = s[len("table "):].strip()
            if rest.startswith("'"):
                end = rest.find("'", 1)
                return rest[1:end].replace("''", "'") if end != -1 else None
            return rest.split()[0] if rest else None
    return None


def _is_calculated_column(block_lines: List[str]) -> bool:
    """A column block is 'calculated' if it has an expression."""
    if not block_lines:
        return False
    first = block_lines[0]
    if first.find("=") != -1:
        return True
    for raw in block_lines[1:]:
        s = raw.strip()
        if not s:
            continue
        if _RE_MEASURE_PROP.match(s):
            return False
        if s.startswith("=") or s.startswith("```"):
            return True
        return False
    return False


# ── Schema inventory builder (self-contained, no pbi_export dependency) ──

def build_schema_inventory(project_path: str) -> Dict:
    """
    Build a schema dict from a PBIR project on disk.

    Tries two layouts in order:
      1. TMDL layout  — definition/tables/<TableName>.tmdl
         This is the native PBIR format used by pbi_merge.py and
         pbi_clean_measures.py.
      2. JSON layout  — definition/tables/<TableName>/table.json
         Some older PBIR exports use one JSON file per table.

    Returns a dict with the same shape as server.py's extract_schema_from_zip:
      {
        "model_name": str,
        "tables": [
          { "name", "is_calculated", "columns": [...], "measures": [...] }
        ],
        "relationships": [
          { "from_table", "from_column", "to_table", "to_column",
            "from_cardinality", "to_cardinality", "is_active" }
        ]
      }
    """
    model_path = find_semantic_model(project_path)
    if not model_path:
        raise RuntimeError(
            f"No .SemanticModel folder found under: {project_path}\n"
            "Make sure you're pointing at a PBIR project folder."
        )

    model_name = os.path.basename(model_path).replace(".SemanticModel", "")
    schema: Dict = {"model_name": model_name, "tables": [], "relationships": []}

    definition_path = os.path.join(model_path, "definition")
    if not os.path.isdir(definition_path):
        raise RuntimeError(
            f"No 'definition' folder found inside: {model_path}"
        )

    tables_path = os.path.join(definition_path, "tables")

    # ── Layout 1: TMDL ───────────────────────────────────────────────────
    if os.path.isdir(tables_path):
        tmdl_files = [f for f in sorted(os.listdir(tables_path))
                      if f.endswith(".tmdl")]
        if tmdl_files:
            for fname in tmdl_files:
                fpath = os.path.join(tables_path, fname)
                try:
                    with open(fpath, encoding="utf-8-sig") as f:
                        content = f.read()
                except OSError:
                    continue

                table_name = _table_name_from_tmdl(content) or fname[:-5]
                entry: Dict = {
                    "name": table_name,
                    "is_calculated": False,
                    "columns": [],
                    "measures": [],
                }

                for kind, name, block in _collect_blocks(content):
                    if kind == "measure":
                        dax = _extract_block_dax(block)
                        entry["measures"].append({
                            "name": name,
                            "expression": dax,
                            "display_folder": "",
                            "description": "",
                        })
                    elif kind == "column":
                        is_calc = _is_calculated_column(block)
                        dax = _extract_block_dax(block) if is_calc else ""
                        dtype = _extract_datatype(block)
                        entry["columns"].append({
                            "name": name,
                            "data_type": dtype,
                            "is_calculated": is_calc,
                            "is_hidden": False,
                            "expression": dax,
                        })

                schema["tables"].append(entry)

    # ── Layout 2: JSON (fallback) ─────────────────────────────────────────
    if not schema["tables"] and os.path.isdir(tables_path):
        for tname in sorted(os.listdir(tables_path)):
            tdir = os.path.join(tables_path, tname)
            if not os.path.isdir(tdir):
                continue
            tj = os.path.join(tdir, "table.json")
            if not os.path.exists(tj):
                continue
            try:
                with open(tj, encoding="utf-8-sig") as f:
                    d = json.load(f)
            except (json.JSONDecodeError, OSError):
                continue

            real_name = d.get("name") or tname
            is_calc = bool(d.get("partitions") and any(
                p.get("source", {}).get("type") == "calculated"
                for p in d.get("partitions", [])
            ))
            entry = {
                "name": real_name,
                "is_calculated": is_calc,
                "columns": [],
                "measures": [],
            }
            for col in d.get("columns", []):
                entry["columns"].append({
                    "name": col.get("name", "?"),
                    "data_type": col.get("dataType", "unknown"),
                    "is_calculated": col.get("type") == "calculated",
                    "is_hidden": col.get("isHidden", False),
                    "expression": col.get("expression", ""),
                })
            for m_obj in d.get("measures", []):
                entry["measures"].append({
                    "name": m_obj.get("name", "?"),
                    "expression": m_obj.get("expression", ""),
                    "display_folder": m_obj.get("displayFolder", ""),
                    "description": m_obj.get("description", ""),
                })
            schema["tables"].append(entry)

    # ── Relationships ─────────────────────────────────────────────────────
    rel_candidates = []
    for root, _, files in os.walk(definition_path):
        for fname in files:
            if fname in ("relationships.json",) or "relationship" in fname.lower():
                rel_candidates.append(os.path.join(root, fname))

    for rc in rel_candidates:
        try:
            with open(rc, encoding="utf-8-sig") as f:
                d = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        for r in d.get("relationships", []):
            schema["relationships"].append({
                "from_table":       r.get("fromTable", "?"),
                "from_column":      r.get("fromColumn", "?"),
                "to_table":         r.get("toTable", "?"),
                "to_column":        r.get("toColumn", "?"),
                "from_cardinality": r.get("fromCardinality", "many"),
                "to_cardinality":   r.get("toCardinality", "one"),
                "is_active":        r.get("isActive", True),
            })

    # Deduplicate relationships
    seen: set = set()
    unique: list = []
    for r in schema["relationships"]:
        key = (r["from_table"], r["from_column"], r["to_table"], r["to_column"])
        if key not in seen:
            seen.add(key)
            unique.append(r)
    schema["relationships"] = unique

    return schema


# ── Schema → prompt text ─────────────────────────────────────────────────

def format_schema_for_prompt(schema: Dict, max_measures_full_dax: int = 30) -> str:
    """Render the schema dict into a compact, LLM-friendly markdown section."""
    lines: List[str] = []
    lines.append("## MODEL SCHEMA")
    lines.append(f"**Model:** {schema.get('model_name', 'Unknown')}")
    lines.append("")

    all_measures = []
    for tbl in schema.get("tables", []):
        all_measures.extend(tbl.get("measures", []))
    include_full_dax = len(all_measures) <= max_measures_full_dax

    for tbl in schema.get("tables", []):
        tname = tbl["name"]
        marker = " *(calculated table)*" if tbl.get("is_calculated") else ""
        lines.append(f"### Table: `{tname}`{marker}")

        cols = tbl.get("columns", [])
        if cols:
            lines.append("**Columns:**")
            for c in cols:
                flags = []
                if c.get("is_calculated"): flags.append("calc")
                if c.get("is_hidden"):     flags.append("hidden")
                flag_str = f" [{', '.join(flags)}]" if flags else ""
                expr = ""
                if c.get("is_calculated") and c.get("expression"):
                    short = c["expression"].replace("\n", " ")[:120]
                    if len(short) == 120:
                        short += "…"
                    expr = f" = `{short}`"
                lines.append(
                    f"- `{c['name']}` ({c.get('data_type', '?')}){flag_str}{expr}"
                )

        meas = tbl.get("measures", [])
        if meas:
            lines.append("**Measures:**")
            for m in meas:
                folder = f" *(folder: {m['display_folder']})*" if m.get("display_folder") else ""
                desc   = f" — {m['description']}" if m.get("description") else ""
                lines.append(f"- `[{m['name']}]`{folder}{desc}")
                if include_full_dax and m.get("expression"):
                    short = m["expression"].replace("\n", " ")[:200]
                    if len(short) == 200:
                        short += "…"
                    lines.append(f"  `{short}`")
        lines.append("")

    if not include_full_dax and all_measures:
        lines.append(
            f"*(DAX bodies omitted — model has {len(all_measures)} measures. "
            "Ask if you need a specific measure's full definition.)*"
        )
        lines.append("")

    rels = schema.get("relationships", [])
    if rels:
        lines.append("### Relationships")
        for r in rels:
            active = "" if r.get("is_active", True) else " *(INACTIVE)*"
            lines.append(
                f"- `{r['from_table']}[{r['from_column']}]` → "
                f"`{r['to_table']}[{r['to_column']}]`{active}"
            )
        lines.append("")

    return "\n".join(lines)


# ── Optional: PBIX data sampling ────────────────────────────────────────

def _find_pbi_tools() -> Optional[str]:
    for candidate in ("pbi-tools", "pbi-tools.exe"):
        if shutil.which(candidate):
            return candidate
    return None


def sample_rows_from_pbix(pbix_path: str,
                           rows_per_table: int = 5) -> Dict[str, List[List[str]]]:
    """Extract N sample rows per table from the PBIX Vertipaq cache.

    Returns { table_name: [[header], [row1], [row2], ...] }.
    Requires Windows + pbi-tools (full build, NOT pbi-tools.core).
    """
    binary = _find_pbi_tools()
    if not binary:
        raise RuntimeError(
            "pbi-tools is required for --with-sample. "
            "Install the Windows build from "
            "https://github.com/pbi-tools/pbi-tools/releases "
            "(pbi-tools.core does NOT support data export)."
        )

    samples: Dict[str, List[List[str]]] = {}
    with tempfile.TemporaryDirectory(prefix="pbi_ai_sample_") as staging:
        cmd = [binary, "export-data", "-pbixPath", pbix_path, "-outPath", staging]
        log(f"Sampling data: {' '.join(cmd)}")
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=600
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("pbi-tools export-data timed out.")
        if result.returncode != 0:
            tail = ((result.stderr or "") + (result.stdout or ""))[-500:]
            raise RuntimeError(f"pbi-tools export-data failed: {tail}")

        for fname in sorted(os.listdir(staging)):
            if not fname.lower().endswith(".csv"):
                continue
            table_name = os.path.splitext(fname)[0]
            fpath = os.path.join(staging, fname)
            rows: List[List[str]] = []
            try:
                with open(fpath, encoding="utf-8-sig", newline="") as f:
                    reader = csv.reader(f)
                    for i, row in enumerate(reader):
                        rows.append(row)
                        if i >= rows_per_table:
                            break
            except OSError:
                continue
            samples[table_name] = rows

    return samples


def format_samples_for_prompt(samples: Dict[str, List[List[str]]],
                               max_cell_len: int = 40) -> str:
    """Render sample rows as compact markdown tables."""
    if not samples:
        return ""
    lines: List[str] = ["## SAMPLE DATA (first few rows per table)", ""]
    for table, rows in sorted(samples.items()):
        if not rows:
            continue
        lines.append(f"### {table}")
        header = rows[0]
        data = rows[1:]
        if not data:
            lines.append("*(no rows available — likely DirectQuery)*")
            lines.append("")
            continue

        def trim(v: str) -> str:
            s = "" if v is None else str(v)
            if len(s) > max_cell_len:
                return s[:max_cell_len - 3] + "…"
            return s.replace("|", "\\|")

        lines.append("| " + " | ".join(trim(c) for c in header) + " |")
        lines.append("| " + " | ".join("---" for _ in header) + " |")
        for row in data:
            padded = list(row) + [""] * max(0, len(header) - len(row))
            lines.append("| " + " | ".join(trim(c) for c in padded[:len(header)]) + " |")
        lines.append("")

    return "\n".join(lines)


# ── System prompt ────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a DAX expert helping a Power BI developer write measures \
and calculated columns for a specific semantic model.

Follow these rules strictly:

1. Use ONLY the tables, columns, and measures that appear in the schema
   provided by the user. Do NOT invent column names or tables. If the
   schema doesn't contain what's needed, say so explicitly.

2. Reference columns as `'Table'[Column]` (fully qualified) and measures
   as `[Measure Name]` (bare brackets). Use the EXACT names from the
   schema — including spaces, capitalization, and any unusual characters.

3. For time-intelligence, use the date table shown in the schema if one
   exists. Look for a table marked as a Date/time dimension (usually
   named "Date", "Dim Date", or similar). Never assume a standard name.

4. Prefer DIVIDE over /, CALCULATE over nested filters, and variables
   (VAR/RETURN) for any expression referenced twice. Use KEEPFILTERS
   only when explicitly needed.

5. When asked for a measure, output EXACTLY ONE measure in this format:

   ```dax
   MeasureName =
       <your expression here>
   ```

   Keep the block fenced with ```dax so downstream tools can parse it.

6. After the code block, add a brief (2-4 sentence) explanation of what
   the measure computes and any assumptions you made about the schema.

7. If the question is ambiguous (e.g. "YoY" could compare calendar years
   or fiscal years), pick the most common interpretation, note your
   assumption in the explanation, and offer a one-line alternative if
   the user's intent might differ.

8. Never fabricate. If you lack information (e.g. no clear date table),
   say 'The schema doesn't contain X — I need Y to answer this' and stop.
"""


def build_user_prompt(question: str, schema_section: str,
                      samples_section: str) -> str:
    parts = [schema_section]
    if samples_section:
        parts.append(samples_section)
    parts.append("## QUESTION")
    parts.append("")
    parts.append(question.strip())
    return "\n\n".join(parts)


# ── Output parsing ──────────────────────────────────────────────────────

_DAX_FENCE = re.compile(r"```(?:dax|DAX)?\s*\n(.*?)\n```", re.DOTALL)


def extract_dax_blocks(text: str) -> List[str]:
    """Return every fenced DAX block in the LLM response."""
    return [m.strip() for m in _DAX_FENCE.findall(text)]


# ── CLI ─────────────────────────────────────────────────────────────────

def parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=f"Power BI AI DAX Generator v{VERSION}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("project",
                   help="Path to the PBIR project folder "
                        "(contains a .SemanticModel subfolder)")
    p.add_argument("question",
                   help="Natural-language question or request. "
                        "E.g. 'write a YoY revenue measure for 2025'")
    p.add_argument("--config",
                   help="Path to .env.llm (default: auto-discover)")
    p.add_argument("--with-sample",
                   action="store_true",
                   help="Include sample rows per table in the prompt. "
                        "Requires --pbix and Windows pbi-tools.")
    p.add_argument("--pbix",
                   help="Path to the .pbix file (required for --with-sample)")
    p.add_argument("--sample-rows",
                   type=int, default=5,
                   help="Rows per table to sample (default: 5, max: 20)")
    p.add_argument("--dax-only",
                   action="store_true",
                   help="Print only the extracted DAX code, no explanation")
    p.add_argument("--output", "-o",
                   help="Write the LLM response to this file instead of stdout")
    p.add_argument("--show-prompt",
                   action="store_true",
                   help="Print the assembled prompt and exit (debug)")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])

    log(f"PBI AI DAX Generator v{VERSION}", "SECTION")

    project = os.path.abspath(args.project)
    if not os.path.isdir(project):
        log(f"Project folder not found: {project}", "ERROR")
        return 1

    # ── Build schema ──────────────────────────────────────────────────────
    try:
        schema = build_schema_inventory(project)
    except RuntimeError as e:
        log(str(e), "ERROR")
        return 3

    t_count = len(schema.get("tables", []))
    c_count = sum(len(t.get("columns", [])) for t in schema.get("tables", []))
    m_count = sum(len(t.get("measures", [])) for t in schema.get("tables", []))
    r_count = len(schema.get("relationships", []))
    log(f"Schema loaded: {t_count} tables, {c_count} columns, "
        f"{m_count} measures, {r_count} relationships", "OK")

    schema_section = format_schema_for_prompt(schema)

    # ── Optional data sampling ────────────────────────────────────────────
    samples_section = ""
    if args.with_sample:
        if not args.pbix:
            log("--with-sample requires --pbix PATH_TO_PBIX", "ERROR")
            return 1
        if not os.path.isfile(args.pbix):
            log(f"PBIX file not found: {args.pbix}", "ERROR")
            return 1
        rows_n = max(1, min(20, args.sample_rows))
        try:
            samples = sample_rows_from_pbix(args.pbix, rows_per_table=rows_n)
            total_rows = sum(max(0, len(v) - 1) for v in samples.values())
            log(f"Sampled {total_rows} row(s) across {len(samples)} table(s)", "OK")
            samples_section = format_samples_for_prompt(samples)
        except RuntimeError as e:
            log(str(e), "ERROR")
            return 4

    # ── Build prompt ──────────────────────────────────────────────────────
    user_prompt = build_user_prompt(
        question=args.question,
        schema_section=schema_section,
        samples_section=samples_section,
    )

    if args.show_prompt:
        print("=" * 72)
        print("SYSTEM PROMPT:")
        print("=" * 72)
        print(SYSTEM_PROMPT)
        print()
        print("=" * 72)
        print("USER PROMPT:")
        print("=" * 72)
        print(user_prompt)
        return 0

    # ── Load LLM config and call ──────────────────────────────────────────
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    try:
        import pbi_ai_config
    except ImportError as e:
        log(f"pbi_ai_config.py must be in the same folder as pbi_ai.py ({e})",
            "ERROR")
        return 5

    try:
        cfg = pbi_ai_config.load_config(args.config)
    except Exception as e:
        log(f"Config error: {e}", "ERROR")
        return 2

    log(f"Using {cfg.provider}/{cfg.model} "
        f"(max_tokens={cfg.max_tokens}, temperature={cfg.temperature})")
    log(f"Prompt size: ~{len(user_prompt):,} chars")

    try:
        response = pbi_ai_config.get_completion(
            cfg,
            system=SYSTEM_PROMPT,
            user=user_prompt,
        )
    except ImportError as e:
        log(str(e), "ERROR")
        return 2
    except RuntimeError as e:
        log(str(e), "ERROR")
        return 2

    # ── Emit response ─────────────────────────────────────────────────────
    if args.dax_only:
        blocks = extract_dax_blocks(response)
        if not blocks:
            log("LLM response contained no ```dax``` code block — "
                "showing full response", "WARN")
            output_text = response
        else:
            output_text = "\n\n".join(blocks)
    else:
        output_text = response

    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(output_text)
                if not output_text.endswith("\n"):
                    f.write("\n")
            log(f"Response written to: {args.output}", "OK")
        except OSError as e:
            log(f"Could not write output file: {e}", "ERROR")
            return 5
    else:
        print(output_text)

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[WARN] Interrupted by user.", file=sys.stderr)
        sys.exit(5)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"[ERR] {exc}", file=sys.stderr)
        sys.exit(5)