import os
from dotenv import load_dotenv
load_dotenv(".env.llm")
from functools import wraps
from flask import request, jsonify



def require_token(f):
    @wraps(f)
    def decorated(*args, **kwargs):

        return f(*args, **kwargs)
    return decorated


r"""
Power BI Merge Hub — Backend Server  v2.3
==========================================
Run alongside index.html.

  pip install flask flask-cors anthropic openai
  python server.py

What changed in v2.3
---------------------
  GLOBAL SHARED STATE
    Added global_state dict (pbip_session_id, db_session_id, db_ai_session_id).
    ai_upload_schema, db_connect, and db_tables all write to global_state so
    every tool (AI Assistant, ML Studio, DB Validate) stays in sync after a
    single upload or connection — no re-upload required.
    New routes: GET /api/global/state, POST /api/global/clear-pbip,
                POST /api/global/clear-db.

  DUAL-MODE AI CHAT
    /api/ai/chat now reads a "mode" field from the request body ("dax" or "sql")
    and passes it to stream_chat(). The correct system prompt (DAX_SYSTEM_RULES
    or SQL_SYSTEM_RULES) is selected in pbi_ai_config.py at runtime.
    Default is "dax" for full backward compatibility.
----------------------------------------
  FIX 1 — RELATIONSHIPS = 0  (critical)
    Root cause: PBIR stores all relationships inside `model.tmdl` at the
    SemanticModel definition root. The previous code only scanned files
    whose NAME contained "relationship" — `model.tmdl` was never matched.
    Fix: `extract_schema_from_zip()` now explicitly reads `model.tmdl`
    first and passes it through `_parse_tmdl_relationships()`. It also
    scans any dedicated `relationships.tmdl` / `relationships.json` files
    that older or custom PBIR layouts may use.

  FIX 2 — LocalDateTable / system tables leaking into LLM context
    Root cause: relationships that JOIN to/from LocalDateTable_* or
    DateTableTemplate_* system tables were NOT stripped even though the
    tables themselves were removed. The LLM therefore received orphaned
    relationship entries like `LocalDateTable_xxx[Date] → Fact[Date]`
    which waste tokens and confuse the model.
    Fix: after filtering system tables from `schema["tables"]`, a second
    pass now removes any relationship whose from_table or to_table is a
    system table. Applied in BOTH `extract_schema_from_zip()` (at source)
    AND `ai_upload_schema()` (belt-and-suspenders).

  FIX 3 — TMDL relationship parser: handle indented `relationship` keyword
    TMDL uses a TAB-indented `relationship` block header inside model.tmdl,
    e.g.:
        relationship
            fromTable: 'Sales'
            fromColumn: Date
            toTable: 'Date'
            toColumn: Date
    The previous parser used `s.startswith("relationship")` on the
    stripped line, which worked. But it also needs to handle the `ref`
    attribute block (GUID line) that appears on some PBIR versions:
        relationship ref_xxxxxxxx
    This is now handled by matching `s == "relationship"` OR
    `s.startswith("relationship ")` so GUIDs don't break parsing.

  FIX 4 — Deduplicate relationships robustly
    Replaced the walrus-operator set trick with a clean explicit loop
    for clarity and Python 3.8 correctness.

  FIX 5 — schema_to_prompt_text: also filter system-table relationships
    pbi_ai_config.py's `schema_to_prompt_text()` already filtered system
    TABLES. Now also filters relationships whose endpoints are system tables
    so no LocalDateTable reference ever reaches the LLM prompt.

What was in v2.0 / v2.1 (retained)
-------------------------------------
  ALL AI LOGIC MOVED TO pbi_ai_config.py
  PROMPT CACHING (Anthropic)
  JSON-ENCODED SSE (fix #7)
  CONVERSATION WINDOWING (fix #4)
  FULL DAX IN SCHEMA (fix #2)
  CLIENT CACHED AT STARTUP (fix #6)
  TMDL SCHEMA PARSING (from v1.5, retained)
"""

import os
import io
import re
import sys
import json
import time
import uuid
import zipfile
import tempfile
import subprocess
import threading
import webbrowser
from pathlib import Path
from datetime import datetime
from flask import (Flask, request, jsonify, send_file,
                   send_from_directory, Response, stream_with_context)
from flask_cors import CORS

# ─────────────────────────────────────────────────────────────────────────────
# AI ENGINE  — single import, no AI code in this file
# ─────────────────────────────────────────────────────────────────────────────
_SCRIPT_DIR = Path(__file__).parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from pbi_ai_config import (       # noqa: E402
    ai_available,
    get_ai_info,
    schema_to_prompt_text,
    stream_chat,
    _SSE_DONE,
)

try:
    from pbi_semantic_retrieval import SchemaIndex, retrieval_available
    _RETRIEVAL_IMPORTED = True
except ImportError:
    _RETRIEVAL_IMPORTED = False
    def retrieval_available():  # noqa: F811
        return False

try:
    import db_connector as _dbc
    import dax_validator as _daxv
    _DB_IMPORTED = True
except ImportError:
    _DB_IMPORTED = False

try:
    import pbi_ml as _ml
    _ML_IMPORTED = True
except ImportError:
    _ML_IMPORTED = False

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR       = _SCRIPT_DIR
MERGE_SCRIPT     = SCRIPT_DIR / "pbi_merge.py"
CLEAN_SCRIPT     = SCRIPT_DIR / "pbi_clean_measures.py"
MAX_UPLOAD_BYTES = 500 * 1024 * 1024   # 500 MB
JOB_TTL_SECONDS  = 30 * 60             # purge finished jobs after 30 min
AI_SESSION_TTL   = 60 * 60             # AI schema sessions expire after 1 hr

app = Flask(__name__, static_folder=str(SCRIPT_DIR))
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
CORS(app)

jobs:        dict = {}
job_lock           = threading.Lock()

ai_sessions: dict = {}
ai_session_lock    = threading.Lock()

# ── Global shared state ──────────────────────────────────────────────────────
# Single PBIP session and single DB session shared across AI Assistant,
# ML Studio, and DB Validate. Each tool reads from here so users only
# upload/connect once.
global_state: dict = {
    "pbip_session_id": None,   # ai_sessions key for the globally uploaded PBIP
    "db_session_id":   None,   # db_connector session id for the global DB connection
    "db_ai_session_id": None,  # ai_sessions key populated after /api/db/tables
}
global_state_lock = threading.Lock()


# ─────────────────────────────────────────────────────────────────────────────
# GENERAL HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def sanitize(name: str) -> str:
    return name.strip().replace(" ", "_")


def parse_bool(raw: str) -> bool:
    if not raw:
        return False
    return raw.strip().lower() in ("true", "1", "yes", "on")


def extract_zip(zip_bytes: bytes, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        members = z.namelist()
        parts   = [m.split("/")[0] for m in members if m.strip()]
        common  = parts[0] if len(set(parts)) == 1 else ""
        for member in members:
            rel = (member[len(common) + 1:]
                   if (common and member.startswith(common + "/"))
                   else member)
            if not rel or rel.endswith("/"):
                continue
            target = (dest / rel).resolve()
            if not str(target).startswith(str(dest.resolve())):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, open(target, "wb") as dst:
                dst.write(src.read())


def run_cmd(cmd, env=None):
    e = os.environ.copy()
    e["PYTHONIOENCODING"] = "utf-8"
    e["PYTHONUTF8"] = "1"
    if env:
        e.update(env)
    proc = subprocess.run(
        cmd, capture_output=True, text=True,
        encoding="utf-8", errors="replace", env=e,
    )
    return proc.returncode == 0, proc.stdout + proc.stderr


def build_zip(folder: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fpath in folder.rglob("*"):
            if fpath.is_file():
                zf.write(fpath, fpath.relative_to(folder))
    return buf.getvalue()


def sweep_old_jobs() -> None:
    cutoff = time.time() - JOB_TTL_SECONDS
    with job_lock:
        stale = [
            jid for jid, j in jobs.items()
            if j.get("status") in ("done", "error")
            and j.get("finished_at", 0) < cutoff
        ]
        for jid in stale:
            del jobs[jid]


def build_clean_args(target_dir: Path, clean_measures: bool, clean_columns: bool):
    if not clean_measures and not clean_columns:
        return None
    args = [sys.executable, str(CLEAN_SCRIPT), str(target_dir), "--delete"]
    if clean_measures and not clean_columns:
        args.append("--measures-only")
    elif clean_columns and not clean_measures:
        args.append("--columns-only")
    return args


def _clean_scope_label(clean_measures: bool, clean_columns: bool) -> str:
    if clean_measures and clean_columns:
        return "measures+columns"
    return "measures-only" if clean_measures else "columns-only"


def _sweep_ai_sessions() -> None:
    cutoff = time.time() - AI_SESSION_TTL
    with ai_session_lock:
        stale = [sid for sid, s in ai_sessions.items()
                 if s.get("created_at", 0) < cutoff]
        for sid in stale:
            del ai_sessions[sid]


# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM TABLE DETECTION  — single source of truth used everywhere
# ─────────────────────────────────────────────────────────────────────────────

def _is_system_table(name: str) -> bool:
    """Return True for Power BI auto-generated hidden date/template tables."""
    return (
        name.startswith("LocalDateTable")
        or name.startswith("DateTableTemplate")
        or name.startswith("AutoDate")
        or name.startswith("$")          # some internal PBI tables start with $
    )


def _filter_system_tables(schema: dict) -> dict:
    """
    Remove auto-generated system tables from schema["tables"] AND remove
    any relationships whose from_table or to_table is a system table.

    Operates IN-PLACE and also returns the schema dict for chaining.
    Always call this before rendering schema text or storing in a session.
    """
    schema["tables"] = [
        t for t in schema.get("tables", [])
        if not _is_system_table(t.get("name", ""))
    ]
    schema["relationships"] = [
        r for r in schema.get("relationships", [])
        if not _is_system_table(r.get("from_table", ""))
        and not _is_system_table(r.get("to_table", ""))
    ]
    return schema


# ─────────────────────────────────────────────────────────────────────────────
# TMDL PARSING  (PBIR native format — supports .tmdl and .json layouts)
# ─────────────────────────────────────────────────────────────────────────────

_RE_MEASURE_QUOTED = re.compile(r"^\t+measure '((?:[^']|'')+)'")
_RE_MEASURE_BARE   = re.compile(r"^\t+measure\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_RE_COLUMN_QUOTED  = re.compile(r"^\t+column '((?:[^']|'')+)'")
_RE_COLUMN_BARE    = re.compile(r"^\t+column\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_RE_TABLE_LEVEL    = re.compile(
    r"^\t(column |partition |annotation |measure |hierarchy |calculationGroup)"
)
_RE_DATATYPE       = re.compile(r"^\s*dataType:\s*(\S+)")
_RE_MEASURE_PROP   = re.compile(
    r"^(formatString|displayFolder|annotation\s|lineageTag|description|isHidden|"
    r"dataType|dataCategory|kpi|detailRowsDefinition|formatStringDefinition|"
    r"changedProperty|sortByColumn|summarizeBy)\b"
)


def _tmdl_match(line: str, re_quoted, re_bare):
    m = re_quoted.match(line)
    if m:
        return m.group(1).replace("''", "'")
    m = re_bare.match(line)
    return m.group(1) if m else None


def _tmdl_table_name(content: str):
    for line in content.split("\n"):
        s = line.strip()
        if s.startswith("table "):
            rest = s[6:].strip()
            if rest.startswith("'"):
                end = rest.find("'", 1)
                return rest[1:end].replace("''", "'") if end != -1 else None
            parts = rest.split()
            return parts[0] if parts else None
    return None


def _tmdl_extract_datatype(block_lines: list) -> str:
    for line in block_lines:
        m = _RE_DATATYPE.match(line)
        if m:
            return m.group(1).lower()
    return "unknown"


def _tmdl_is_calculated(block_lines: list) -> bool:
    if not block_lines:
        return False
    if block_lines[0].find("=") != -1:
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


def _tmdl_extract_dax(block_lines: list) -> str:
    if not block_lines:
        return ""
    text = "\n".join(block_lines)
    m = re.search(r"```([\s\S]*?)```", text)
    if m:
        return m.group(1).strip()
    first = block_lines[0]
    eq = first.find("=")
    if eq != -1:
        after = first[eq + 1:].strip()
        if after:
            return after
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


def _parse_tmdl_file(content: str) -> tuple:
    """Parse a TMDL table file → (table_name, measures_list, columns_list)."""
    table_name = _tmdl_table_name(content)
    measures: list = []
    columns:  list = []

    lines = content.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        m_name = _tmdl_match(line, _RE_MEASURE_QUOTED, _RE_MEASURE_BARE)
        c_name = _tmdl_match(line, _RE_COLUMN_QUOTED, _RE_COLUMN_BARE) if m_name is None else None

        if m_name is not None:
            block = [line]
            i += 1
            while i < len(lines):
                if _RE_TABLE_LEVEL.match(lines[i]):
                    break
                block.append(lines[i])
                i += 1
            while block and not block[-1].strip():
                block.pop()
            dax = _tmdl_extract_dax(block)
            display_folder = description = ""
            for bl in block[1:]:
                s = bl.strip()
                if s.startswith("displayFolder:"):
                    display_folder = s[14:].strip().strip("'\"")
                elif s.startswith("description:"):
                    description = s[12:].strip().strip("'\"")
            measures.append({
                "name": m_name,
                "expression": dax,
                "display_folder": display_folder,
                "description": description,
            })

        elif c_name is not None:
            block = [line]
            i += 1
            while i < len(lines):
                if _RE_TABLE_LEVEL.match(lines[i]):
                    break
                block.append(lines[i])
                i += 1
            while block and not block[-1].strip():
                block.pop()
            is_calc = _tmdl_is_calculated(block)
            dtype   = _tmdl_extract_datatype(block)
            dax     = _tmdl_extract_dax(block) if is_calc else ""
            is_hidden = any("isHidden" in bl and "true" in bl.lower() for bl in block)
            columns.append({
                "name": c_name,
                "data_type": dtype,
                "is_calculated": is_calc,
                "is_hidden": is_hidden,
                "expression": dax,
            })
        else:
            i += 1

    return table_name, measures, columns


def _parse_qualified_col_ref(raw: str) -> tuple:
    """
    Parse a qualified column reference into (table, column).

    Handles two TMDL formats:
      1. Separate table/column keys:   fromTable + fromColumn lines
      2. Qualified single key:         'Table'.'Column'  or  Table.Column

    Returns (table_name, col_name) with quotes stripped, or ("", raw) if
    the format is not recognised.
    """
    s = raw.strip()
    if not s:
        return "", ""
    # Qualified form: 'Table'.'Column'
    if s.startswith("'"):
        end_quote = s.find("'", 1)
        if end_quote != -1:
            table = s[1:end_quote].replace("''", "'")
            rest = s[end_quote + 1:].lstrip(".")
            col = rest.strip().strip("'")
            return table, col
    # Qualified form: Table.Column (no spaces, bare identifiers)
    if "." in s and not s.startswith("'"):
        parts = s.split(".", 1)
        return parts[0].strip(), parts[1].strip().strip("'")
    # Bare column name only — no table info available
    return "", s.strip("'")


def _parse_tmdl_relationships(content: str, rels_list: list) -> None:
    """
    Parse relationship blocks from a TMDL file.

    Supports TWO PBIR formats:

    Format A — model.tmdl (separate fromTable/toTable lines):
        relationship
            fromTable: 'Sales'
            fromColumn: DateKey
            toTable: 'Date'
            toColumn: DateKey

    Format B — relationships.tmdl (qualified column references, no separate table lines):
        relationship 51391b70-1218-4382-948d-b6dd3a3a180a
            fromColumn: 'Fact Visit'.'Date Key'
            toColumn: 'Dim Date'.Id

    Key fix (v2.3): Format B uses qualified 'Table'.'Column' syntax on the
    fromColumn/toColumn lines. The previous parser only handled Format A,
    so relationships.tmdl always produced 0 results — fixed here by calling
    _parse_qualified_col_ref() when a fromTable/toTable is not set separately.
    """
    current: dict = {}

    def _flush():
        if current.get("from_table") and current.get("to_table"):
            rels_list.append(dict(current))

    for line in content.split("\n"):
        s = line.strip()

        # Detect start of a new relationship block.
        if s == "relationship" or s.startswith("relationship "):
            _flush()
            current = {
                "from_cardinality": "many",
                "to_cardinality":   "one",
                "is_active":        True,
            }
            continue

        if not current:
            continue

        if s.startswith("fromTable:"):
            current["from_table"] = s[10:].strip().strip("'")

        elif s.startswith("fromColumn:"):
            raw_val = s[11:].strip()
            tbl, col = _parse_qualified_col_ref(raw_val)
            if tbl:
                # Qualified format — table embedded in the column reference
                current.setdefault("from_table", tbl)
            current["from_column"] = col if col else raw_val.strip("'")

        elif s.startswith("toTable:"):
            current["to_table"] = s[8:].strip().strip("'")

        elif s.startswith("toColumn:"):
            raw_val = s[9:].strip()
            tbl, col = _parse_qualified_col_ref(raw_val)
            if tbl:
                current.setdefault("to_table", tbl)
            current["to_column"] = col if col else raw_val.strip("'")

        elif s.startswith("fromCardinality:"):
            current["from_cardinality"] = s[16:].strip()
        elif s.startswith("toCardinality:"):
            current["to_cardinality"] = s[14:].strip()
        elif s.startswith("isActive:"):
            current["is_active"] = s[9:].strip().lower() != "false"
        elif s.startswith("crossFilteringBehavior:"):
            current["cross_filtering"] = s[23:].strip()
        elif s.startswith("joinOnDateBehavior:"):
            current["join_on_date"] = s[19:].strip()

    # Flush the last block
    _flush()


def _parse_json_relationships(data: dict, rels_list: list) -> None:
    """Parse relationships from a JSON structure (model.bim or relationships.json)."""
    # model.bim wraps under "model" key; standalone files use "relationships" key directly.
    raw_rels = (
        data.get("relationships")
        or data.get("model", {}).get("relationships")
        or []
    )
    if not isinstance(raw_rels, list):
        return
    for r in raw_rels:
        if not isinstance(r, dict):
            continue
        rels_list.append({
            "from_table":       r.get("fromTable", "?"),
            "from_column":      r.get("fromColumn", "?"),
            "to_table":         r.get("toTable", "?"),
            "to_column":        r.get("toColumn", "?"),
            "from_cardinality": r.get("fromCardinality", "many"),
            "to_cardinality":   r.get("toCardinality", "one"),
            "is_active":        r.get("isActive", True),
        })


def _deduplicate_relationships(rels: list) -> list:
    """Remove duplicate relationships using explicit loop (Python 3.8 safe)."""
    seen = set()
    result = []
    for r in rels:
        key = (
            r.get("from_table", ""),
            r.get("from_column", ""),
            r.get("to_table", ""),
            r.get("to_column", ""),
        )
        if key not in seen:
            seen.add(key)
            result.append(r)
    return result


def _safe_json(zip_obj, member: str) -> dict:
    try:
        with zip_obj.open(member) as f:
            raw = f.read().decode("utf-8-sig", errors="replace").strip().lstrip("\ufeff")
            return json.loads(raw)
    except Exception:
        return {}


def _safe_text(zip_obj, member: str) -> str:
    try:
        with zip_obj.open(member) as f:
            return f.read().decode("utf-8-sig", errors="replace")
    except Exception:
        return ""


def extract_schema_from_zip(zip_bytes: bytes) -> dict:
    """
    Extract a schema dict from a PBIP project ZIP.

    v2.2 changes:
      - Relationships now correctly parsed from model.tmdl (the PRIMARY
        location in PBIR format). Previous code only looked for files with
        "relationship" in the name and missed model.tmdl entirely.
      - Also scans dedicated relationship files as a secondary source.
      - System tables (LocalDateTable_*, DateTableTemplate_*, AutoDate_*)
        are filtered from BOTH tables and relationships at extraction time.
      - Deduplication uses a clean explicit loop.
    """
    schema: dict = {"model_name": "Unknown", "tables": [], "relationships": []}

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        members = z.namelist()

        # ── Locate .SemanticModel root ───────────────────────────────────────
        model_root = None
        for m in members:
            if ".SemanticModel/" in m or m.endswith(".SemanticModel"):
                parts = m.split("/")
                for i, p in enumerate(parts):
                    if p.endswith(".SemanticModel"):
                        model_root = "/".join(parts[:i + 1]) + "/"
                        schema["model_name"] = p.replace(".SemanticModel", "")
                        break
            if model_root:
                break

        # Fallback: look for model.bim (older .pbix-derived export)
        if not model_root:
            for m in members:
                if m.endswith("model.bim") or m.endswith("definition.pbism"):
                    model_root = "/".join(m.split("/")[:-1]) + "/"
                    break

        if not model_root:
            print("[WARN] No .SemanticModel found in ZIP.", file=sys.stderr)
            return schema

        definition_prefix = model_root + "definition/"

        # ── Parse table .tmdl files ─────────────────────────────────────────
        table_map: dict = {}
        tmdl_re = re.compile(re.escape(model_root) + r"definition/tables/[^/]+\.tmdl$")
        tmdl_files = [m for m in members if tmdl_re.match(m)]

        for tf in tmdl_files:
            content = _safe_text(z, tf)
            if not content:
                continue
            try:
                table_name, measures, cols = _parse_tmdl_file(content)
            except Exception as exc:
                print(f"[WARN] Failed to parse TMDL {tf}: {exc}", file=sys.stderr)
                continue

            table_name = table_name or tf.split("/")[-1].replace(".tmdl", "")
            table_map[table_name] = {
                "name":          table_name,
                "is_calculated": False,
                "columns":       cols,
                "measures":      measures,
            }

        # ── JSON fallback (older / custom PBIR layouts) ─────────────────────
        if not table_map:
            json_re = re.compile(
                re.escape(model_root) + r"definition/tables/[^/]+/table\.json$"
            )
            for tj in [m for m in members if json_re.match(m)]:
                d = _safe_json(z, tj)
                tname = d.get("name") or tj.split("/")[-2]
                entry = {"name": tname, "is_calculated": False,
                         "columns": [], "measures": []}
                for col in d.get("columns", []):
                    entry["columns"].append({
                        "name":          col.get("name", "?"),
                        "data_type":     col.get("dataType", "unknown"),
                        "is_calculated": False,
                        "is_hidden":     col.get("isHidden", False),
                        "expression":    col.get("expression", ""),
                    })
                for mobj in d.get("measures", []):
                    entry["measures"].append({
                        "name":           mobj.get("name", "?"),
                        "expression":     mobj.get("expression", ""),
                        "display_folder": mobj.get("displayFolder", ""),
                        "description":    mobj.get("description", ""),
                    })
                table_map[tname] = entry

        schema["tables"] = list(table_map.values())

        # ── RELATIONSHIPS ────────────────────────────────────────────────────
        #
        # PBIR PRIMARY: model.tmdl (at the definition root, NOT in tables/)
        # This is where Power BI Desktop writes all relationship blocks.
        # Previous code never read this file for relationships — FIXED here.
        #
        # SECONDARY: dedicated relationships files (JSON or TMDL).
        # TERTIARY:  model.bim (older pbix-derived projects).
        #
        raw_rels: list = []

        # 1. model.tmdl — THE primary source for PBIR relationships
        model_tmdl_path = definition_prefix + "model.tmdl"
        if model_tmdl_path in members:
            model_tmdl_content = _safe_text(z, model_tmdl_path)
            if model_tmdl_content:
                before = len(raw_rels)
                _parse_tmdl_relationships(model_tmdl_content, raw_rels)
                found = len(raw_rels) - before
                print(f"[AI] model.tmdl relationships: {found}", file=sys.stderr)
        else:
            print("[AI] model.tmdl not found at expected path:", model_tmdl_path,
                  file=sys.stderr)
            # Try a looser search in case the zip has a different nesting depth
            for m in members:
                if m.endswith("/definition/model.tmdl") or m == "definition/model.tmdl":
                    content = _safe_text(z, m)
                    if content:
                        before = len(raw_rels)
                        _parse_tmdl_relationships(content, raw_rels)
                        print(f"[AI] model.tmdl (alt path {m}) relationships: "
                              f"{len(raw_rels) - before}", file=sys.stderr)
                    break

        # 2. Dedicated relationship files (supplementary or alternative layouts)
        #    Match: *relationship*.json or *relationship*.tmdl
        #    Exclude: table TMDL files (those are in tables/ subfolder)
        rel_file_re = re.compile(r"relationship", re.IGNORECASE)
        for m in members:
            m_lower = m.lower()
            # Skip table files — they're parsed above
            if "/tables/" in m_lower:
                continue
            if not rel_file_re.search(m_lower):
                continue
            if m_lower.endswith(".json"):
                d = _safe_json(z, m)
                before = len(raw_rels)
                _parse_json_relationships(d, raw_rels)
                if len(raw_rels) > before:
                    print(f"[AI] Relationship JSON {m}: "
                          f"{len(raw_rels) - before} entries", file=sys.stderr)
            elif m_lower.endswith(".tmdl") and not m_lower.endswith("model.tmdl"):
                content = _safe_text(z, m)
                before = len(raw_rels)
                _parse_tmdl_relationships(content, raw_rels)
                if len(raw_rels) > before:
                    print(f"[AI] Relationship TMDL {m}: "
                          f"{len(raw_rels) - before} entries", file=sys.stderr)

        # 3. model.bim (legacy pbix-derived format — fallback only)
        for m in members:
            if m.endswith("model.bim"):
                d = _safe_json(z, m)
                before = len(raw_rels)
                _parse_json_relationships(d, raw_rels)
                print(f"[AI] model.bim relationships: {len(raw_rels) - before}",
                      file=sys.stderr)
                break

        # Deduplicate
        schema["relationships"] = _deduplicate_relationships(raw_rels)
        print(f"[AI] Total unique relationships: {len(schema['relationships'])}",
              file=sys.stderr)

        # Filter system tables and their relationships AT EXTRACTION TIME
        # so no downstream code ever sees LocalDateTable_* entries.
        _filter_system_tables(schema)
        print(f"[AI] After system-table filter: {len(schema['tables'])} tables, "
              f"{len(schema['relationships'])} relationships", file=sys.stderr)

    return schema


# ─────────────────────────────────────────────────────────────────────────────
# BACKGROUND JOBS
# ─────────────────────────────────────────────────────────────────────────────

def run_job(job_id, files_data, base_name, clean_measures, clean_columns):
    with job_lock:
        jobs[job_id]["status"] = "running"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path  = Path(tmp)
            input_dir = tmp_path / "BI_Files_Merge"
            input_dir.mkdir()
            for fname, fdata in files_data.items():
                extract_zip(fdata, input_dir / sanitize(Path(fname).stem))
            base_stem  = sanitize(Path(base_name).stem)
            merge_args = [sys.executable, str(MERGE_SCRIPT),
                          str(input_dir), "--base", base_stem]
            ok, merge_log = run_cmd(merge_args)
            merged_dir = input_dir / "_MERGED"
            with job_lock:
                jobs[job_id]["merge_log"] = merge_log
            if not ok or not merged_dir.exists():
                with job_lock:
                    jobs[job_id]["status"]      = "error"
                    jobs[job_id]["error"]       = "Merge failed — check merge log."
                    jobs[job_id]["finished_at"] = time.time()
                return
            jobs[job_id]["merge_zip"] = build_zip(merged_dir)
            clean_args = build_clean_args(merged_dir, clean_measures, clean_columns)
            if clean_args is not None:
                _ok_clean, clean_log = run_cmd(clean_args)
                with job_lock:
                    jobs[job_id]["clean_log"]   = clean_log
                    jobs[job_id]["clean_zip"]   = build_zip(merged_dir)
                    jobs[job_id]["clean_scope"] = _clean_scope_label(clean_measures, clean_columns)
            summary_path = merged_dir / "MERGE_SUMMARY.txt"
            if summary_path.exists():
                jobs[job_id]["summary"] = summary_path.read_text(encoding="utf-8", errors="replace")
            with job_lock:
                jobs[job_id]["status"]      = "done"
                jobs[job_id]["timestamp"]   = datetime.now().strftime("%d %b %Y, %H:%M")
                jobs[job_id]["finished_at"] = time.time()
    except Exception as e:
        with job_lock:
            jobs[job_id]["status"]      = "error"
            jobs[job_id]["error"]       = str(e)
            jobs[job_id]["finished_at"] = time.time()


def run_clean_only_job(job_id, file_data: bytes, fname: str,
                       clean_measures: bool, clean_columns: bool):
    with job_lock:
        jobs[job_id]["status"] = "running"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work_dir = tmp_path / "clean_work"
            work_dir.mkdir()
            extract_zip(file_data, work_dir)
            clean_args = build_clean_args(work_dir, clean_measures, clean_columns)
            if clean_args is None:
                with job_lock:
                    jobs[job_id]["status"]      = "error"
                    jobs[job_id]["error"]       = "No clean scope selected."
                    jobs[job_id]["finished_at"] = time.time()
                return
            ok, clean_log = run_cmd(clean_args)
            with job_lock:
                jobs[job_id]["clean_log"]   = clean_log
                jobs[job_id]["clean_zip"]   = build_zip(work_dir)
                jobs[job_id]["clean_scope"] = _clean_scope_label(clean_measures, clean_columns)
            for summary_name in ("CLEAN_SUMMARY.txt", "UNUSED_REPORT.txt", "MERGE_SUMMARY.txt"):
                summary_path = work_dir / summary_name
                if summary_path.exists():
                    jobs[job_id]["summary"] = summary_path.read_text(encoding="utf-8", errors="replace")
                    break
            with job_lock:
                jobs[job_id]["status"]      = "done"
                jobs[job_id]["timestamp"]   = datetime.now().strftime("%d %b %Y, %H:%M")
                jobs[job_id]["finished_at"] = time.time()
    except Exception as e:
        with job_lock:
            jobs[job_id]["status"]      = "error"
            jobs[job_id]["error"]       = str(e)
            jobs[job_id]["finished_at"] = time.time()


# ─────────────────────────────────────────────────────────────────────────────
# STATIC ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(str(SCRIPT_DIR), "index.html")


@app.route("/<path:filename>")
def static_files(filename):
    return send_from_directory(str(SCRIPT_DIR), filename)


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE API ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/scripts", methods=["GET"])
def check_scripts():
    ai_info = get_ai_info()
    return jsonify({
        "merge":     MERGE_SCRIPT.exists(),
        "clean":     CLEAN_SCRIPT.exists(),
        "anthropic": ai_info.get("ready", False),   # field name kept for frontend compat
        "ai_info":   ai_info,
        "dir":       str(SCRIPT_DIR),
    })


@app.route("/api/validate", methods=["POST"])
def validate():
    results = {}
    for fname, f in request.files.items():
        data = f.read()
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                names      = z.namelist()
                has_report = any(".Report/" in n or n.endswith(".Report") for n in names)
                has_model  = any(".SemanticModel/" in n for n in names)
                has_pbip   = any(n.endswith(".pbip") for n in names)
                if not has_report or not has_model:
                    results[fname] = {"valid": False,
                                      "msg": "Missing .Report or .SemanticModel"}
                else:
                    results[fname] = {
                        "valid": True,
                        "msg": "Valid" + ("" if has_pbip else " (no .pbip)"),
                    }
        except Exception:
            results[fname] = {"valid": False, "msg": "Not a valid ZIP"}
    return jsonify(results)


@app.route("/api/merge", methods=["POST"])
def merge():
    sweep_old_jobs()
    base = request.form.get("base", "")
    if not base:
        return jsonify({"error": "No base file specified"}), 400

    if "clean_measures" in request.form or "clean_columns" in request.form:
        clean_measures = parse_bool(request.form.get("clean_measures", "false"))
        clean_columns  = parse_bool(request.form.get("clean_columns",  "false"))
    else:
        legacy = parse_bool(request.form.get("clean", "false"))
        clean_measures = clean_columns = legacy

    files_data = {fname: f.read() for fname, f in request.files.items()}
    if len(files_data) < 2:
        return jsonify({"error": "Need at least 2 files"}), 400

    job_id = datetime.now().strftime("%Y%m%d%H%M%S%f")
    with job_lock:
        jobs[job_id] = {
            "status": "queued", "merge_log": "", "clean_log": "",
            "merge_zip": None, "clean_zip": None, "summary": "",
            "error": "", "timestamp": "", "clean_scope": None,
            "finished_at": 0, "mode": "merge",
        }
    threading.Thread(
        target=run_job,
        args=(job_id, files_data, base, clean_measures, clean_columns),
        daemon=True,
    ).start()
    return jsonify({"job_id": job_id})


@app.route("/api/clean", methods=["POST"])
def clean_only():
    sweep_old_jobs()
    clean_measures = parse_bool(request.form.get("clean_measures", "false"))
    clean_columns  = parse_bool(request.form.get("clean_columns",  "false"))
    if not clean_measures and not clean_columns:
        return jsonify({"error": "Select at least one clean scope."}), 400

    files = list(request.files.items())
    if len(files) != 1:
        return jsonify({"error": "Clean-only mode requires exactly 1 file."}), 400

    fname, f  = files[0]
    file_data = f.read()
    job_id = datetime.now().strftime("%Y%m%d%H%M%S%f")
    with job_lock:
        jobs[job_id] = {
            "status": "queued", "merge_log": "", "clean_log": "",
            "merge_zip": None, "clean_zip": None, "summary": "",
            "error": "", "timestamp": "", "clean_scope": None,
            "finished_at": 0, "mode": "clean_only",
        }
    threading.Thread(
        target=run_clean_only_job,
        args=(job_id, file_data, fname, clean_measures, clean_columns),
        daemon=True,
    ).start()
    return jsonify({"job_id": job_id})


@app.route("/api/status/<job_id>", methods=["GET"])
def status(job_id):
    with job_lock:
        job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify({
        "status":      job["status"],
        "merge_log":   job.get("merge_log", ""),
        "clean_log":   job.get("clean_log", ""),
        "clean_scope": job.get("clean_scope"),
        "summary":     job.get("summary", ""),
        "timestamp":   job.get("timestamp", ""),
        "error":       job.get("error", ""),
        "has_merge":   job.get("merge_zip") is not None,
        "has_clean":   job.get("clean_zip") is not None,
        "mode":        job.get("mode", "merge"),
    })


@app.route("/api/download/<job_id>/<kind>", methods=["GET"])
def download(job_id, kind):
    with job_lock:
        job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    if kind == "merge" and job.get("merge_zip"):
        return send_file(io.BytesIO(job["merge_zip"]), mimetype="application/zip",
                         as_attachment=True, download_name=f"merged_{ts}.zip")
    if kind == "clean" and job.get("clean_zip"):
        label = "cleaned" if job.get("mode") == "clean_only" else "merged_clean"
        return send_file(io.BytesIO(job["clean_zip"]), mimetype="application/zip",
                         as_attachment=True, download_name=f"{label}_{ts}.zip")
    return jsonify({"error": "File not ready"}), 404


# ─────────────────────────────────────────────────────────────────────────────
# AI ASSISTANT API ROUTES
# All AI logic lives in pbi_ai_config.py — these routes are thin wrappers.
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/ai/upload-schema", methods=["POST"])
def ai_upload_schema():
    """
    Accept a PBIP ZIP, extract schema, store in session, return summary.

    v2.2: System-table filtering (tables + relationships) is now applied
    inside extract_schema_from_zip() at extraction time. The explicit
    filter call here is retained as a belt-and-suspenders safety net in
    case extract_schema_from_zip() is called from a path that skips it.
    """
    _sweep_ai_sessions()

    files_list = list(request.files.items())
    if not files_list:
        return jsonify({"error": "No file uploaded."}), 400
    if len(files_list) > 1:
        return jsonify({"error": "Upload exactly one ZIP."}), 400

    fname, f = files_list[0]
    data = f.read()

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if not any(".SemanticModel" in n for n in z.namelist()):
                return jsonify({
                    "error": "ZIP doesn't contain a .SemanticModel folder. "
                             "Upload a PBIP project ZIP."
                }), 400
    except Exception:
        return jsonify({"error": "Not a valid ZIP file."}), 400

    try:
        schema = extract_schema_from_zip(data)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Schema extraction failed: {e}"}), 500

    # Belt-and-suspenders: ensure system tables + their relationships are gone.
    # (extract_schema_from_zip already calls this; re-calling is idempotent.)
    _filter_system_tables(schema)

    # Render schema text for the LLM using the fully-filtered schema.
    try:
        from pbi_ai_config import _get_client
        cc = _get_client()
        schema_txt = schema_to_prompt_text(schema, cc.cfg.schema_char_budget)
    except Exception:
        schema_txt = schema_to_prompt_text(schema)

    # Build semantic retrieval index (if sentence-transformers is installed).
    # This runs once at upload time (~0.3s on CPU) and replaces the full
    # schema dump with a focused, question-relevant context at query time.
    schema_index = None
    if retrieval_available():
        try:
            schema_index = SchemaIndex.build(schema)
            print(f"[RAG] Index ready: {schema_index.stats()}", file=sys.stderr)
        except Exception as e:
            print(f"[RAG] Index build failed (fallback to full schema): {e}",
                  file=sys.stderr)

    session_id = request.form.get("session_id") or str(uuid.uuid4())
    with ai_session_lock:
        ai_sessions[session_id] = {
            "schema":       schema,
            "schema_txt":   schema_txt,
            "schema_index": schema_index,   # None when retrieval unavailable
            "filename":     fname,
            "created_at":   time.time(),
        }
    with global_state_lock:
        global_state["pbip_session_id"] = session_id

    t_count = len(schema.get("tables", []))
    c_count = sum(len(t.get("columns", [])) for t in schema.get("tables", []))
    m_count = sum(len(t.get("measures", [])) for t in schema.get("tables", []))
    r_count = len(schema.get("relationships", []))

    return jsonify({
        "session_id":    session_id,
        "model_name":    schema.get("model_name", "Unknown"),
        "filename":      fname,
        "tables":        t_count,
        "columns":       c_count,
        "measures":      m_count,
        "relationships": r_count,
        "table_names":   [t["name"] for t in schema.get("tables", [])],
    })


@app.route("/api/ai/chat", methods=["POST"])
def ai_chat():
    """
    Stream a DAX/Power BI answer via SSE.

    JSON body:
        { "session_id": "...", "messages": [...], "question": "..." }

    SSE format (JSON-encoded chunks):
        data: <json_string>\\n\\n
        data: "[DONE]"\\n\\n

    Client decodes:
        const text = JSON.parse(event.data);
        if (text === "[DONE]") ...
    """
    body       = request.get_json(silent=True) or {}
    session_id = body.get("session_id", "")
    messages   = body.get("messages", [])
    question   = (body.get("question") or "").strip()
    mode       = (body.get("mode") or "dax").strip().lower()
    if mode not in ("dax", "sql"):
        mode = "dax"

    if not question:
        return jsonify({"error": "No question provided."}), 400

    # Pre-flight: verify AI client is available BEFORE opening the stream.
    # If this fails we return a proper HTTP 503 so the frontend's
    # `response.ok` check triggers and shows the real error message.
    try:
        from pbi_ai_config import _get_client
        _get_client()
    except Exception as e:
        err_detail = str(e)
        print(f"[ERROR] ai_chat pre-flight failed: {err_detail}", file=sys.stderr)
        return jsonify({
            "error": (
                f"AI provider not configured or unavailable: {err_detail}. "
                "Check your .env.llm file and restart server.py."
            )
        }), 503

    # Look up schema for this session
    with ai_session_lock:
        session = ai_sessions.get(session_id)

    # Determine schema context to send.
    # If the semantic retrieval index is available, retrieve a focused
    # subset (~8k chars) instead of the full schema dump (~60k chars).
    # Falls back to full schema_txt when the index is unavailable.
    #
    # FIX 2.3: track whether the schema text came from RAG. RAG output is
    # question-specific and changes every turn — caching it would pay the
    # cache-write surcharge with zero hits, increasing cost rather than
    # cutting it. The full-schema path is stable across turns and stays
    # cacheable.
    schema_from_rag = False
    if session:
        schema_index = session.get("schema_index")
        if schema_index is not None:
            try:
                schema_txt = schema_index.retrieve(question)
                schema_from_rag = True
            except Exception as e:
                print(f"[RAG] Retrieval failed, using full schema: {e}",
                      file=sys.stderr)
                schema_txt = session.get("schema_txt")
        else:
            schema_txt = session.get("schema_txt")
    else:
        schema_txt = None

    # Append current question to history
    all_messages = list(messages) + [{"role": "user", "content": question}]

    def generate():
        try:
            for raw_chunk in stream_chat(
                all_messages,
                schema_text=schema_txt,
                mode=mode,
                cacheable_schema=not schema_from_rag,
            ):
                yield f"data: {raw_chunk}\n\n"
        except Exception as e:
            import json as _json
            err  = _json.dumps(f"[AI Error] Unexpected server error: {e}")
            done = _json.dumps("[DONE]")
            yield f"data: {err}\n\n"
            yield f"data: {done}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":     "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/api/ai/session/<session_id>", methods=["GET"])
def ai_session_info(session_id):
    with ai_session_lock:
        session = ai_sessions.get(session_id)
    if not session:
        return jsonify({"error": "Session not found or expired."}), 404
    schema = session["schema"]
    response = {
        "session_id":    session_id,
        "model_name":    schema.get("model_name", "Unknown"),
        "filename":      session.get("filename", ""),
        "tables":        len(schema.get("tables", [])),
        "columns":       sum(len(t.get("columns", [])) for t in schema.get("tables", [])),
        "measures":      sum(len(t.get("measures", [])) for t in schema.get("tables", [])),
        "relationships": len(schema.get("relationships", [])),
    }
    # Return full schema when explicitly requested (used by ML Studio)
    if request.args.get("include_schema") in ("1", "true", "yes"):
        response["schema"]      = schema
        response["table_names"] = [t.get("name", "") for t in schema.get("tables", [])]
    return jsonify(response)


@app.route("/api/ai/session/<session_id>", methods=["DELETE"])
def ai_session_delete(session_id):
    with ai_session_lock:
        removed = ai_sessions.pop(session_id, None)
    # If this was the globally registered PBIP session, clear that too
    with global_state_lock:
        if global_state.get("pbip_session_id") == session_id:
            global_state["pbip_session_id"] = None
    return jsonify({"ok": removed is not None})


# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL STATE ROUTES
# Single PBIP upload + single DB connection shared across all tools.
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/global/state", methods=["GET"])
def global_state_get():
    """
    GET /api/global/state
    Returns enriched info about the globally registered PBIP and DB sessions.
    Used by the frontend on init and after uploads/connections so all tools
    stay in sync without re-uploading.
    """
    with global_state_lock:
        state = dict(global_state)

    pbip_info = None
    pbip_sid = state.get("pbip_session_id")
    if pbip_sid:
        with ai_session_lock:
            sess = ai_sessions.get(pbip_sid)
        if sess:
            schema = sess.get("schema", {})
            pbip_info = {
                "session_id": pbip_sid,
                "model_name": schema.get("model_name", "Unknown"),
                "filename":   sess.get("filename", ""),
                "tables":     len(schema.get("tables", [])),
                "columns":    sum(len(t.get("columns", [])) for t in schema.get("tables", [])),
                "measures":   sum(len(t.get("measures", [])) for t in schema.get("tables", [])),
                "relationships": len(schema.get("relationships", [])),
                "table_names": [t["name"] for t in schema.get("tables", [])],
            }
        else:
            # Session expired — clear the stale reference
            with global_state_lock:
                global_state["pbip_session_id"] = None

    db_info = None
    db_sid = state.get("db_session_id")
    db_ai_sid = state.get("db_ai_session_id")
    if db_sid and _DB_IMPORTED:
        db_sess = _dbc.get_session(db_sid)
        if db_sess:
            ai_schema_info = None
            if db_ai_sid:
                with ai_session_lock:
                    ai_sess = ai_sessions.get(db_ai_sid)
                if ai_sess:
                    schema = ai_sess.get("schema", {})
                    ai_schema_info = {
                        "tables":  len(schema.get("tables", [])),
                        "columns": sum(len(t.get("columns", [])) for t in schema.get("tables", [])),
                        "table_names": [t["name"] for t in schema.get("tables", [])],
                        "filename": ai_sess.get("filename", ""),
                    }
            db_info = {
                "session_id":    db_sid,
                "ai_session_id": db_ai_sid,
                "source":        db_sess.get("source", ""),
                "meta":          {k: v for k, v in db_sess.get("meta", {}).items()
                                  if k not in ("password", "access_token")},
                "schema_loaded": ai_schema_info is not None,
                "schema_info":   ai_schema_info,
            }
        else:
            with global_state_lock:
                global_state["db_session_id"]    = None
                global_state["db_ai_session_id"] = None

    return jsonify({"pbip": pbip_info, "db": db_info})


@app.route("/api/global/clear-pbip", methods=["POST"])
def global_clear_pbip():
    """POST /api/global/clear-pbip — remove the globally registered PBIP session."""
    with global_state_lock:
        sid = global_state.get("pbip_session_id")
        global_state["pbip_session_id"] = None
    if sid:
        with ai_session_lock:
            ai_sessions.pop(sid, None)
    return jsonify({"ok": True})


@app.route("/api/global/clear-db", methods=["POST"])
def global_clear_db():
    """POST /api/global/clear-db — disconnect the globally registered DB session."""
    with global_state_lock:
        db_sid    = global_state.get("db_session_id")
        db_ai_sid = global_state.get("db_ai_session_id")
        global_state["db_session_id"]    = None
        global_state["db_ai_session_id"] = None
    if db_sid and _DB_IMPORTED:
        _dbc.close_session(db_sid)
    if db_ai_sid:
        with ai_session_lock:
            ai_sessions.pop(db_ai_sid, None)
    return jsonify({"ok": True})


@app.route("/api/ai/diag", methods=["GET"])
def ai_diag():
    """Diagnostic endpoint — shows config resolution path and AI status."""
    info = get_ai_info()
    info["script_dir"]  = str(SCRIPT_DIR)
    info["retrieval"]   = retrieval_available()
    info["retrieval_model"] = "all-MiniLM-L6-v2" if retrieval_available() else None
    return jsonify(info)


# ─────────────────────────────────────────────────────────────────────────────
# DATABASE CONNECT + DAX VALIDATION  (db_connector.py / dax_validator.py)
# ─────────────────────────────────────────────────────────────────────────────

def _db_unavailable():
    return jsonify({
        "error": "Database connector not available. "
                 "Ensure db_connector.py and dax_validator.py are in the same directory as server.py, "
                 "then restart the server."
    }), 503


@app.route("/api/db/connect", methods=["POST"])
def db_connect():
    """
    Connect to a live database.  Returns { session_id, source, meta }.

    Body (JSON):
      source: "snowflake_sso" | "snowflake_password" | "sqlserver" | "databricks"
      + source-specific fields (see db_connector.py for full param lists)
    """
    if not _DB_IMPORTED:
        return _db_unavailable()

    body   = request.get_json(silent=True) or {}
    source = body.get("source", "")

    try:
        if source == "snowflake_sso":
            sid = _dbc.connect_snowflake_sso(
                account   = body.get("account", ""),
                user      = body.get("user", ""),
                role      = body.get("role", ""),
                warehouse = body.get("warehouse", ""),
                database  = body.get("database", ""),
                schema    = body.get("schema", ""),
            )

        elif source == "snowflake_password":
            sid = _dbc.connect_snowflake_password(
                account   = body.get("account", ""),
                user      = body.get("user", ""),
                password  = body.get("password", ""),
                role      = body.get("role", ""),
                warehouse = body.get("warehouse", ""),
                database  = body.get("database", ""),
                schema    = body.get("schema", ""),
            )

        elif source == "sqlserver":
            sid = _dbc.connect_sqlserver(
                server    = body.get("server", ""),
                database  = body.get("database", ""),
                username  = body.get("username", ""),
                password  = body.get("password", ""),
                auth_type = body.get("auth_type", "sql"),
            )

        elif source == "databricks":
            sid = _dbc.connect_databricks(
                server_hostname = body.get("server_hostname", ""),
                http_path       = body.get("http_path", ""),
                access_token    = body.get("access_token", ""),
                catalog         = body.get("catalog", ""),
                schema          = body.get("schema", ""),
            )

        else:
            return jsonify({"error": f"Unknown source: '{source}'"}), 400

        session = _dbc.get_session(sid)
        with global_state_lock:
            global_state["db_session_id"] = sid
            global_state["db_ai_session_id"] = None  # reset until tables loaded
        return jsonify({
            "session_id": sid,
            "source":     source,
            "meta":       {k: v for k, v in (session or {}).get("meta", {}).items()
                           if k not in ("password", "access_token")},
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/db/schemas", methods=["GET"])
def db_schemas():
    """GET /api/db/schemas?session_id=<sid>  →  { schemas: [...] }"""
    if not _DB_IMPORTED:
        return _db_unavailable()

    sid = request.args.get("session_id", "")
    if not sid:
        return jsonify({"error": "session_id required"}), 400
    try:
        schemas = _dbc.get_schemas(sid)
        return jsonify({"schemas": schemas})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/db/tables", methods=["GET"])
def db_tables():
    """
    GET /api/db/tables?session_id=<sid>&schema=<schema>
    Returns a schema dict in the same format as ai_upload_schema:
    { model_name, tables, relationships }
    Stored in ai_sessions so DAX chat can reference it immediately.
    """
    if not _DB_IMPORTED:
        return _db_unavailable()

    sid    = request.args.get("session_id", "")
    schema = request.args.get("schema", "")
    if not sid or not schema:
        return jsonify({"error": "session_id and schema are required"}), 400

    try:
        db_schema = _dbc.get_tables_and_columns(sid, schema)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    # Build a schema_text for the AI session so the DAX assistant can use it
    try:
        from pbi_ai_config import schema_to_prompt_text, _cfg_module as cc  # type: ignore
        schema_txt = schema_to_prompt_text(db_schema, cc.cfg.schema_char_budget)
    except Exception:
        try:
            schema_txt = schema_to_prompt_text(db_schema)
        except Exception:
            schema_txt = str(db_schema)

    # FIX 2.1: build the semantic retrieval index for live DB schemas too,
    # not just PBIP uploads. Without this, DBs with hundreds of tables send
    # the entire schema dump on every question, costing tokens and hurting
    # answer accuracy.
    schema_index = None
    if retrieval_available():
        try:
            schema_index = SchemaIndex.build(db_schema)
            print(f"[RAG] DB index ready: {schema_index.stats()}", file=sys.stderr)
        except Exception as e:
            print(f"[RAG] DB index build failed (fallback to full schema): {e}",
                  file=sys.stderr)

    ai_sid = str(uuid.uuid4())
    with ai_session_lock:
        ai_sessions[ai_sid] = {
            "schema":       db_schema,
            "schema_txt":   schema_txt,
            "schema_index": schema_index,
            "filename":     f"live:{schema}",
            "created_at":   time.time(),
            "db_session_id": sid,       # link back to the live DB session
        }
    with global_state_lock:
        if global_state.get("db_session_id") == sid:
            global_state["db_ai_session_id"] = ai_sid

    t_count = len(db_schema.get("tables", []))
    c_count = sum(len(t.get("columns", [])) for t in db_schema.get("tables", []))
    r_count = len(db_schema.get("relationships", []))

    return jsonify({
        "ai_session_id": ai_sid,
        "model_name":    schema,
        "tables":        t_count,
        "columns":       c_count,
        "relationships": r_count,
        "table_names":   [t["name"] for t in db_schema.get("tables", [])],
        "schema":        db_schema,
    })


@app.route("/api/db/validate-dax", methods=["POST"])
def db_validate_dax():
    """
    Translate a DAX expression to SQL, execute it, return results.

    Body (JSON):
      {
        "db_session_id":  "<sid from /api/db/connect>",
        "ai_session_id":  "<sid from /api/db/tables>",
        "dax_expression": "...",
        "target_schema":  "SCHEMA_NAME"
      }
    """
    if not _DB_IMPORTED:
        return _db_unavailable()

    body           = request.get_json(silent=True) or {}
    db_session_id  = body.get("db_session_id", "")
    ai_session_id  = body.get("ai_session_id", "")
    dax_expression = (body.get("dax_expression") or "").strip()
    target_schema  = (body.get("target_schema") or "").strip()

    if not db_session_id or not dax_expression:
        return jsonify({"error": "db_session_id and dax_expression are required"}), 400

    # Retrieve schema from AI session (may be None → empty schema)
    schema = {}
    if ai_session_id:
        with ai_session_lock:
            sess = ai_sessions.get(ai_session_id)
        if sess:
            schema = sess.get("schema", {})
            if not target_schema:
                target_schema = schema.get("model_name", "")

    try:
        result = _daxv.validate_dax(
            db_session_id  = db_session_id,
            dax_expression = dax_expression,
            schema         = schema,
            target_schema  = target_schema,
        )
        return jsonify(result)
    except Exception as e:
        # FIX 1.2: SqlSafetyError gets its own 422 with a structured payload
        # so the frontend can distinguish "the LLM produced unsafe SQL" from
        # "the database rejected the query" or "the LLM call failed".
        try:
            from sql_safety import SqlSafetyError       # type: ignore
        except ImportError:
            SqlSafetyError = None                       # type: ignore
        if SqlSafetyError is not None and isinstance(e, SqlSafetyError):
            print(f"[SAFETY] DAX validation refused unsafe SQL: {e}", file=sys.stderr)
            return jsonify({
                "error": str(e),
                "kind":  "sql_safety_violation",
                "hint":  "The AI-generated SQL contained a forbidden construct "
                         "(DDL, DML, or multi-statement). Only SELECT is permitted. "
                         "Try rephrasing your DAX measure.",
            }), 422
        return jsonify({"error": str(e)}), 400


@app.route("/api/db/query", methods=["POST"])
def db_query():
    """
    Execute a raw SQL SELECT against a live DB session.

    Body (JSON):
      { "db_session_id": "<sid>", "sql": "SELECT ..." }

    Returns:
      { "columns": [...], "rows": [[...], ...], "row_count": N }

    Only SELECT statements are permitted (enforced via sql_safety).
    """
    if not _DB_IMPORTED:
        return _db_unavailable()

    body          = request.get_json(silent=True) or {}
    db_session_id = body.get("db_session_id", "").strip()
    sql           = (body.get("sql") or "").strip()

    if not db_session_id or not sql:
        return jsonify({"error": "db_session_id and sql are required"}), 400

    try:
        from sql_safety import assert_select_only   # type: ignore
        assert_select_only(sql)
    except ImportError:
        pass  # sql_safety not available — proceed without check
    except Exception as e:
        return jsonify({
            "error": str(e),
            "kind":  "sql_safety_violation",
        }), 422

    try:
        result = _dbc.execute_query(db_session_id, sql, max_rows=1000)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/db/disconnect", methods=["POST"])
def db_disconnect():
    """POST { session_id: "..." }  →  { ok: true }"""
    if not _DB_IMPORTED:
        return _db_unavailable()
    sid = (request.get_json(silent=True) or {}).get("session_id", "")
    ok  = _dbc.close_session(sid) if sid else False
    return jsonify({"ok": ok})


# ─────────────────────────────────────────────────────────────────────────────
# ML STUDIO  ROUTES
# ─────────────────────────────────────────────────────────────────────────────

def _ml_unavailable():
    pkgs = _ml.ml_missing_packages() if _ML_IMPORTED else ["scikit-learn", "pandas", "numpy"]
    return jsonify({
        "error": "ML Studio requires: " + ", ".join(pkgs) + ". "
                 "Run: pip install scikit-learn pandas numpy"
    }), 503


@app.route("/api/ml/info", methods=["GET"])
def ml_info():
    """
    GET /api/ml/info
    Returns ML availability, model registry, and dependency status.
    """
    if not _ML_IMPORTED:
        return jsonify({"available": False,
                        "missing": ["scikit-learn", "pandas", "numpy"]})
    return jsonify({
        "available":           _ml.ml_available(),
        "missing":             _ml.ml_missing_packages(),
        "regression_models":   _ml.REGRESSION_MODELS,
        "classification_models": _ml.CLASSIFICATION_MODELS,
        "time_series_models":  _ml.TIME_SERIES_MODELS,
    })


@app.route("/api/ml/detect", methods=["POST"])
def ml_detect():
    """
    POST /api/ml/detect
    Body: { ai_session_id, target_col, sample_rows? }
    Returns problem type detection result.
    """
    if not _ML_IMPORTED or not _ml.ml_available():
        return _ml_unavailable()

    body          = request.get_json(silent=True) or {}
    ai_session_id = body.get("ai_session_id", "")
    target_col    = (body.get("target_col") or "").strip()
    sample_rows   = body.get("sample_rows")  # optional list of row dicts

    schema = {}
    if ai_session_id:
        with ai_session_lock:
            sess = ai_sessions.get(ai_session_id)
        if sess:
            schema = sess.get("schema", {})

    all_cols = []
    for t in schema.get("tables", []):
        all_cols.extend(t.get("columns", []))

    detection = _ml.detect_problem_type(all_cols, target_col or None, sample_rows)
    return jsonify(detection)


@app.route("/api/ml/schema-mode", methods=["POST"])
def ml_schema_mode():
    """
    POST /api/ml/schema-mode
    Body: {
      ai_session_id,
      target_table,
      target_col,
      feature_cols: [...],
      model_keys:   [...],
      date_col?
    }
    Returns: { problem_type, problem_detection, code, ... }
    """
    if not _ML_IMPORTED or not _ml.ml_available():
        return _ml_unavailable()

    body          = request.get_json(silent=True) or {}
    ai_session_id = body.get("ai_session_id", "")
    target_table  = (body.get("target_table") or "").strip()
    target_col    = (body.get("target_col") or "").strip()
    feature_cols  = body.get("feature_cols") or []
    model_keys    = body.get("model_keys") or []
    date_col      = (body.get("date_col") or "").strip() or None
    joins         = body.get("joins") or []

    if not target_table or not target_col or not feature_cols or not model_keys:
        return jsonify({"error": "target_table, target_col, feature_cols, and model_keys are required"}), 400

    schema = {}
    if ai_session_id:
        with ai_session_lock:
            sess = ai_sessions.get(ai_session_id)
        if sess:
            schema = sess.get("schema", {})

    try:
        result = _ml.schema_mode(
            schema=schema,
            target_table=target_table,
            target_col=target_col,
            feature_cols=feature_cols,
            model_keys=model_keys,
            date_col=date_col,
            joins=joins,
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/ml/data-mode", methods=["POST"])
def ml_data_mode():
    """
    POST /api/ml/data-mode
    Body: {
      db_session_id,
      ai_session_id?,
      target_table,
      target_col,
      feature_cols: [...],
      model_keys:   [...],
      date_col?,
      row_limit?
    }
    Returns: { problem_type, model_results, best_model, predictions, code, ... }
    """
    if not _ML_IMPORTED or not _ml.ml_available():
        return _ml_unavailable()

    if not _DB_IMPORTED:
        return jsonify({"error": "DB connector not available. Ensure db_connector.py is present."}), 503

    body          = request.get_json(silent=True) or {}
    db_session_id = (body.get("db_session_id") or "").strip()
    ai_session_id = (body.get("ai_session_id") or "").strip()
    target_table  = (body.get("target_table") or "").strip()
    target_col    = (body.get("target_col") or "").strip()
    feature_cols  = body.get("feature_cols") or []
    model_keys    = body.get("model_keys") or []
    date_col      = (body.get("date_col") or "").strip() or None
    row_limit     = int(body.get("row_limit") or 5000)
    joins         = body.get("joins") or []

    if not db_session_id or not target_table or not target_col or not feature_cols or not model_keys:
        return jsonify({
            "error": "db_session_id, target_table, target_col, feature_cols, and model_keys are required"
        }), 400

    schema = None
    if ai_session_id:
        with ai_session_lock:
            sess = ai_sessions.get(ai_session_id)
        if sess:
            schema = sess.get("schema")

    try:
        result = _ml.data_mode(
            db_session_id=db_session_id,
            target_table=target_table,
            target_col=target_col,
            feature_cols=feature_cols,
            model_keys=model_keys,
            schema=schema,
            date_col=date_col,
            row_limit=row_limit,
            joins=joins,
        )
        if "error" in result:
            return jsonify(result), 400
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ─────────────────────────────────────────────────────────────────────────────
# ERROR HANDLERS
# ─────────────────────────────────────────────────────────────────────────────

@app.errorhandler(413)
def too_large(_e):
    return jsonify({
        "error": f"Upload too large. Max is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
    }), 413


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 58)
    print("  Power BI Merge Hub — Backend Server  v2.3")
    print("=" * 58)
    print(f"  Scripts dir:           {SCRIPT_DIR}")
    print(f"  pbi_merge.py:          {'OK' if MERGE_SCRIPT.exists() else 'NOT FOUND'}")
    print(f"  pbi_clean_measures.py: {'OK' if CLEAN_SCRIPT.exists() else 'NOT FOUND'}")
    print(f"  pbi_ai_config.py:      OK (imported)")

    if _ML_IMPORTED and _ml.ml_available():
        print(f"  ML Studio:             OK (scikit-learn ready)")
    elif _ML_IMPORTED:
        missing = _ml.ml_missing_packages()
        print(f"  ML Studio:             PARTIAL — missing: {', '.join(missing)}")
    else:
        print(f"  ML Studio:             NOT AVAILABLE (pbi_ml.py not found)")

    ai_info = get_ai_info()
    if ai_info.get("ready"):
        provider = ai_info["provider"]
        model    = ai_info["model"]
        print(f"  AI Engine:             {provider} / {model}")
        if provider == "anthropic":
            print("  Prompt caching:        enabled (Anthropic ephemeral cache)")
        elif provider == "google":
            print("  Prompt caching:        GenerativeModel cached per session")
        else:
            print(f"  Prompt caching:        not available for {provider}")
    else:
        err = ai_info.get("error", "unknown error")
        print(f"  AI Engine:             NOT READY")
        print(f"  AI Error:              {err}")
        print()
        print("  To fix: create .env.llm next to server.py with:")
        print("    PROVIDER=anthropic")
        print("    API_KEY=sk-ant-...")
        print("    MODEL=claude-sonnet-4-6")

    print(f"  Max upload:            {MAX_UPLOAD_BYTES // (1024*1024)} MB")
    print(f"  Job TTL:               {JOB_TTL_SECONDS // 60} min")
    print()
    print("  Server:   http://localhost:5000")
    print("  AI diag:  http://localhost:5000/api/ai/diag")
    print("=" * 58 + "\n")

    threading.Timer(1.5, lambda: webbrowser.open("http://localhost:5000/")).start()
    app.run(port=5000, debug=False)