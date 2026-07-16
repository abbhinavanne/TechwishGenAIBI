"""
Power BI PBIR Auto-Merger — v4.1  (Production Ready)
======================================================
v4.1 fix vs v4.0:

  O1. CRITICAL CALCULATED-COLUMN FIX — calculated columns created by
      different developers were being silently DROPPED during merge.

      Root cause:
        split_tmdl() returned (header, measures, footer) where "footer"
        was everything that wasn't a measure — INCLUDING column blocks.
        merge_tmdl_files() only merged the measures dict and kept the
        DESTINATION's footer, so any columns in a source branch's .tmdl
        file (but not the base's) were thrown away. The base's columns
        survived, the source's new columns vanished.

      Fix:
        a) split_tmdl() now returns (header, measures, columns, footer)
           — columns are extracted into their own dict by the same
           block-collection logic as measures.
        b) reconstruct_tmdl() emits header → measures → columns → footer
           so reconstructed files keep the standard TMDL layout.
        c) merge_tmdl_files() now merges columns alongside measures with
           the same "base wins on conflict, source fills the gaps" rules.
        d) A parallel global_columns index tracks columns model-wide,
           keyed by "<table>|<column_name_lower>" so columns with the
           same name on different tables don't collide.
        e) preclean_base_global_dupes(), build_global_measure_index(),
           and dedup_tmdl() all extended to handle columns.
        f) merge_measures() is kept by name but now passes both indexes;
           the function merges measures AND columns in one pass.

v4.0 fixes vs v3.9:

  N1. CRITICAL IMAGE FIX — rebuild_registered_resources_package() now uses
      a DISK-SCAN + EXTENSION-TYPED strategy instead of "copy template".

      Root cause of v3.9 failure:
        The "copy-then-augment" template approach only registered the files
        that ONE source project already knew about (typically 2-3 items).
        Files merged in from OTHER source projects were silently omitted,
        so Power BI Desktop could not display them even though the files
        existed on disk.

      New strategy (DISK-SCAN):
        a) Scan every file in the merged StaticResources/RegisteredResources/
           folder after all source projects have been merged.
        b) Assign each file a "type" string based on its extension:
             .png / .jpg / .jpeg / .gif / .svg  →  "Image"
             .json                               →  "CustomTheme"
             .topo                               →  "ShapeMap"
             anything else                       →  "Image"  (safe default)
        c) Build the complete items[] list from disk — guaranteed to include
           every file regardless of which source project it came from.
        d) Preserve all other packages (SharedResources, etc.) unchanged.
        e) Always sanitise any legacy integer "type" values.

  N2. _find_registered_resources_template() is retained only to extract
      the package-level metadata (name, type, disabled flag) as a structural
      shell. The items[] list is ALWAYS rebuilt from disk, never from the
      template. This decouples schema correctness from item completeness.

  N3. disk_files scan now includes ALL file types (removed the previous
      `not f.endswith(".json")` exclusion that was silently dropping
      CustomTheme .json files from registration).

  N4. Added _ext_to_pbi_type() helper — single source of truth for the
      extension→type mapping, used by both rebuild_registered_resources_package()
      and the standalone pbi_fix_images.py companion script.

  N5. merge_resources() already copies ALL StaticResources sub-folders
      (including SharedResources). No change needed there.

  N6. Python 3.9 union-type hint `dict | None` replaced with
      `Optional[dict]` for Python 3.8 compatibility (v3.9 would crash
      on Python 3.8 with that annotation).

v3.9 fixes (carried forward):
  M1. resourcePackages "type" must be STRING not integer.
  M2-M4. Normalise / sanitise legacy wrapped + integer-type entries.

v3.8 fixes (carried forward):
  L5-L6. Flat schema, legacy unwrap in _merge_resource_packages().

v3.7 fixes (carried forward):
  L1-L4. RegisteredResources folder scan.

v3.6 fixes (carried forward):
  K1-K6. PAGE-OWNER scoring strategy.

v3.5-v3.1 fixes (carried forward):
  Various TMDL, bookmark, semantic model, and report.json merger fixes.

Usage:
    python pbi_merge.py "C:\\path\\to\\BI Files"
    python pbi_merge.py "C:\\path\\to\\BI Files" --base "Person_A BI"
    python pbi_merge.py "C:\\path\\to\\BI Files" --only "Person_B BI"
    python pbi_merge.py "C:\\path\\to\\BI Files" --timestamps
    python pbi_merge.py "C:\\path\\to\\BI Files" --show-diff
"""

import os
import sys
import re
import shutil
import json
import argparse
import threading
from datetime import datetime
from typing import Optional

if sys.version_info < (3, 8):
    print("[ERR] Python 3.8 or higher is required.")
    sys.exit(1)

OUTPUT_FOLDER = "_MERGED"

RE_MEASURE_START      = re.compile(r"^\t+measure '((?:[^']|'')+)'")
RE_MEASURE_START_BARE = re.compile(r"^\t+measure\s+([A-Za-z_][A-Za-z0-9_]*)\s*=")

# v4.1: column-start regexes mirror measure-start. TMDL column syntax is
#   column 'Name Here'                               (quoted form)
#   column BareIdent                                 (bare identifier form)
# Both appear in real TMDL files and we must handle both or we'd silently
# miss columns during the split/merge pass.
RE_COLUMN_START       = re.compile(r"^\t+column '((?:[^']|'')+)'")
RE_COLUMN_START_BARE  = re.compile(r"^\t+column\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s|$)")

RE_TABLE_LEVEL        = re.compile(
    r"^\t(column |partition |annotation |measure |hierarchy |calculationGroup)"
)


def _match_measure_start(line):
    m = RE_MEASURE_START.match(line)
    if m:
        return m.group(1).replace("''", "'")
    m = RE_MEASURE_START_BARE.match(line)
    if m:
        return m.group(1)
    return None


def _match_column_start(line):
    """v4.1: mirror of _match_measure_start for 'column …' blocks."""
    m = RE_COLUMN_START.match(line)
    if m:
        return m.group(1).replace("''", "'")
    m = RE_COLUMN_START_BARE.match(line)
    if m:
        return m.group(1)
    return None


_TIMESTAMPS: bool = False
_SHOW_DIFF:  bool = False
_WORKERS:    int  = 1

ERRORS_OCCURRED: list = []
SUMMARY_LINES:   list = []
_summary_lock         = threading.Lock()

_TAG = {
    "INFO":    "   ",
    "OK":      " OK",
    "SKIP":    " --",
    "WARN":    " !!",
    "ERROR":   "ERR",
    "SECTION": ">>>",
}


def log(msg: str, level: str = "INFO", summary: bool = False) -> None:
    if _TIMESTAMPS:
        line = f"[{_TAG.get(level,'   ')}] {datetime.now().strftime('%H:%M:%S')}  {msg}"
    else:
        line = f"[{_TAG.get(level,'   ')}] {msg}"
    print(line)
    if level == "ERROR":
        ERRORS_OCCURRED.append(msg)
    if summary:
        if _WORKERS > 1:
            with _summary_lock:
                SUMMARY_LINES.append(line)
        else:
            SUMMARY_LINES.append(line)


def write_summary(merged_folder: str) -> None:
    path = os.path.join(merged_folder, "MERGE_SUMMARY.txt")
    ts   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write("Power BI PBIR Merge Summary\n")
            f.write(f"Generated: {ts}\n")
            f.write("=" * 55 + "\n\n")
            for line in SUMMARY_LINES:
                f.write(line + "\n")
        log(f"Summary → {path}", "OK")
    except OSError as e:
        log(f"Could not write summary: {e}", "WARN")


def safe_write(path: str, content: str) -> None:
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp, path)
    except OSError:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise


def safe_copy2(src: str, dst: str) -> None:
    try:
        shutil.copy2(src, dst)
    except PermissionError as e:
        raise OSError(
            f"Permission denied: '{os.path.basename(src)}'. "
            f"Is it open in Power BI Desktop? ({e})"
        )
    except OSError as e:
        raise OSError(f"Failed to copy '{os.path.basename(src)}': {e}")


def safe_copytree(src: str, dst: str) -> None:
    try:
        shutil.copytree(src, dst)
    except PermissionError as e:
        raise OSError(
            f"Permission denied: '{os.path.basename(src)}' folder. "
            f"Is Power BI Desktop open? ({e})"
        )
    except OSError as e:
        raise OSError(f"Failed to copy folder '{os.path.basename(src)}': {e}")


def safe_rmtree(path: str) -> None:
    try:
        shutil.rmtree(path)
    except PermissionError as e:
        raise OSError(
            f"Permission denied deleting '{os.path.basename(path)}'. "
            f"Close Power BI Desktop. ({e})"
        )
    except OSError as e:
        raise OSError(f"Failed to delete '{os.path.basename(path)}': {e}")


def get_page_name(p) -> str:
    return p if isinstance(p, str) else p.get("name", "")


# ─────────────────────────────────────────────
# EXTENSION → POWER BI ITEM TYPE  (v4.0)
# ─────────────────────────────────────────────
_EXT_TYPE_MAP = {
    ".png":  "Image",
    ".jpg":  "Image",
    ".jpeg": "Image",
    ".gif":  "Image",
    ".svg":  "Image",
    ".json": "CustomTheme",
    ".topo": "ShapeMap",
}

def _ext_to_pbi_type(fname: str) -> str:
    """Return the Power BI resourcePackages item 'type' string for a filename."""
    _, ext = os.path.splitext(fname.lower())
    return _EXT_TYPE_MAP.get(ext, "Image")


# ─────────────────────────────────────────────
# TMDL SMART PARSER
# ─────────────────────────────────────────────
def split_tmdl(content: str):
    """
    v4.1: Returns (header, measures, columns, footer).

    Previously this returned (header, measures, footer), lumping columns
    in with 'footer'. That caused source-branch calc columns to be
    silently dropped during merge because merge_tmdl_files kept the
    destination footer and ignored the source's. Now columns are a
    first-class dict just like measures, so merge_tmdl_files can union
    them across branches.

    Any line that is not a measure-block, a column-block, or a
    table-level line falls into `header` (before any structural line)
    or `footer` (anything structural we don't parse — partition,
    annotation, hierarchy, calculationGroup).
    """
    lines = content.split("\n")
    first_struct_idx = None
    for i, line in enumerate(lines):
        if RE_TABLE_LEVEL.match(line):
            first_struct_idx = i
            break
    if first_struct_idx is None:
        return content, {}, {}, ""
    header = "\n".join(lines[:first_struct_idx])
    body   = lines[first_struct_idx:]

    measures:           dict = {}
    columns:            dict = {}
    non_parsed_lines:   list = []

    i = 0
    while i < len(body):
        line = body[i]

        # Try measure first
        mname = _match_measure_start(line)
        if mname is not None:
            block = [line]
            i += 1
            while i < len(body):
                if RE_TABLE_LEVEL.match(body[i]):
                    break
                block.append(body[i])
                i += 1
            while block and not block[-1].strip():
                block.pop()
            if mname not in measures:
                measures[mname] = "\n".join(block)
            continue

        # Then column
        cname = _match_column_start(line)
        if cname is not None:
            block = [line]
            i += 1
            while i < len(body):
                if RE_TABLE_LEVEL.match(body[i]):
                    break
                block.append(body[i])
                i += 1
            while block and not block[-1].strip():
                block.pop()
            if cname not in columns:
                columns[cname] = "\n".join(block)
            continue

        # Anything else (partition, annotation, hierarchy, calculationGroup,
        # or stray lines) → footer, preserved verbatim.
        non_parsed_lines.append(line)
        i += 1

    footer = "\n".join(non_parsed_lines)
    return header, measures, columns, footer


def _extract_dax_line(block: str) -> str:
    return block.split("\n", 1)[0]


def _norm_block(block: str) -> str:
    """
    Normalise a TMDL block for robust equality checking.
    Strips trailing whitespace on each line and drops blank trailing lines.
    Used for column conflict detection where the expression is on a
    later line, not the first one, and different formatting would
    otherwise create false-positive conflicts.
    """
    lines = [ln.rstrip() for ln in block.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def reconstruct_tmdl(header: str, measures: dict,
                     columns: dict, footer: str) -> str:
    """
    v4.1: Emits header → measures → columns → footer.

    Column order is preserved from the dict (Python 3.7+ dicts are
    insertion-ordered), so base columns appear first and source columns
    appended in the order merge_tmdl_files added them — same policy as
    measures, giving a predictable, diff-friendly output.
    """
    parts = [header] if header else []
    parts += list(measures.values())
    parts += list(columns.values())
    if footer:
        parts.append(footer)
    return "\n".join(parts)


def merge_tmdl_files(dst_header, dst_measures, dst_columns, dst_footer,
                     src_measures, src_columns,
                     global_measures, global_columns, fname):
    """
    v4.1: Now merges both measures AND columns with symmetric rules.

    Policy:
      * Measure with same name in base and src         → keep base, log skip/conflict
      * Measure only in src, not anywhere else globally → add
      * Measure only in src, but already used globally → cross-file skip
      * Same rules for columns, keyed by 'tablename|columnname' in global_columns
        so that Date[Year] and Sales[Year] don't collide across files.

    The table name is derived from `fname` (strip .tmdl). That matches
    how PBIR names its table files and how the rest of the merger
    already infers identity from filename.
    """
    # ── MEASURES ──────────────────────────────────────────────
    dst_m_lower        = {k.lower(): k for k in dst_measures}
    added_measures:    list = []
    skipped_measures:  list = []
    conflicts:         list = []
    cross_m_skips:     list = []
    merged_measures         = dict(dst_measures)

    for name, block in src_measures.items():
        key      = name.lower()
        existing = dst_m_lower.get(key)
        if existing is not None:
            skipped_measures.append(name)
            if _extract_dax_line(block) != _extract_dax_line(dst_measures[existing]):
                conflicts.append((name, dst_measures[existing], block))
        elif key in global_measures:
            cross_m_skips.append((name, global_measures[key]))
        else:
            merged_measures[name] = block
            added_measures.append(name)
            global_measures[key] = fname

    # ── COLUMNS (v4.1 new) ────────────────────────────────────
    # Global column key is namespaced by table so Date[Year] and Sales[Year]
    # don't collide. `fname` is typed like 'Sales.tmdl' so we strip the ext.
    table_name = fname[:-len(".tmdl")] if fname.lower().endswith(".tmdl") else fname

    def _col_key(cname: str) -> str:
        return f"{table_name.lower()}|{cname.lower()}"

    dst_c_lower:      dict = {k.lower(): k for k in dst_columns}
    added_columns:    list = []
    skipped_columns:  list = []
    col_conflicts:    list = []
    cross_c_skips:    list = []
    merged_columns          = dict(dst_columns)

    for name, block in src_columns.items():
        lkey  = name.lower()
        gkey  = _col_key(name)
        existing = dst_c_lower.get(lkey)
        if existing is not None:
            # Both branches have a column by this name in this table → keep base
            skipped_columns.append(name)
            # For columns the expression isn't on the first line (unlike
            # measures where `measure 'X' = <DAX>` is one line), so compare
            # the full normalised block to detect a real conflict.
            if _norm_block(block) != _norm_block(dst_columns[existing]):
                col_conflicts.append((name, dst_columns[existing], block))
        elif gkey in global_columns:
            # Column with this name on this table already registered by another
            # tmdl file (shouldn't normally happen since PBIR uses one file per
            # table, but guard anyway). Skip it with a cross-file warning.
            cross_c_skips.append((name, global_columns[gkey]))
        else:
            merged_columns[name] = block
            added_columns.append(name)
            global_columns[gkey] = fname

    # ── Reconstruct + dedup ───────────────────────────────────
    result = reconstruct_tmdl(dst_header, merged_measures,
                               merged_columns, dst_footer)
    result, m_dupes, c_dupes = dedup_tmdl(result)
    for dname in m_dupes:
        log(f"DEDUP: removed extra copy of measure '{dname}' in '{fname}' — kept first",
            "WARN")
        if dname not in skipped_measures:
            skipped_measures.append(dname)
    for dname in c_dupes:
        log(f"DEDUP: removed extra copy of column '{dname}' in '{fname}' — kept first",
            "WARN")
        if dname not in skipped_columns:
            skipped_columns.append(dname)

    return (result,
            added_measures, skipped_measures, conflicts, cross_m_skips,
            added_columns,  skipped_columns,  col_conflicts, cross_c_skips)


def dedup_tmdl(content: str) -> tuple:
    """
    v4.1: Now deduplicates columns in addition to measures + annotations.

    Returns (deduped_content, measure_dupes, column_dupes).
    """
    lines            = content.split("\n")
    seen_measures    = set()
    seen_columns     = set()
    seen_annotations = set()
    removed_measures = []
    removed_columns  = []
    RE_TABLE_ANNOT   = re.compile(r"^\tannotation (\S+)")
    out = []
    i   = 0
    while i < len(lines):
        line = lines[i]

        # Measure block?
        mname_raw = _match_measure_start(line)
        if mname_raw is not None:
            key = mname_raw.lower()
            if key in seen_measures:
                removed_measures.append(mname_raw)
                i += 1
                while i < len(lines):
                    if RE_TABLE_LEVEL.match(lines[i]):
                        break
                    i += 1
                continue
            else:
                seen_measures.add(key)
                out.append(line)
                i += 1
            continue

        # Column block? (v4.1 new)
        cname_raw = _match_column_start(line)
        if cname_raw is not None:
            key = cname_raw.lower()
            if key in seen_columns:
                removed_columns.append(cname_raw)
                i += 1
                while i < len(lines):
                    if RE_TABLE_LEVEL.match(lines[i]):
                        break
                    i += 1
                continue
            else:
                seen_columns.add(key)
                out.append(line)
                i += 1
            continue

        # Annotation
        a = RE_TABLE_ANNOT.match(line)
        if a:
            aname = a.group(1).lower()
            if aname in seen_annotations:
                # annotation dupes don't need reporting by name, caller ignores them
                i += 1
                continue
            else:
                seen_annotations.add(aname)
                out.append(line)
                i += 1
            continue
        out.append(line)
        i += 1
    return "\n".join(out), removed_measures, removed_columns


# ─────────────────────────────────────────────
# GLOBAL INDEXES (v4.1 — builds both measure + column indexes)
# ─────────────────────────────────────────────
def build_global_measure_index(dst_model: str) -> tuple:
    """
    v4.1: Returns (measures_index, columns_index).

      measures_index  : {measure_name_lower:                fname}
      columns_index   : {"tablename_lower|col_name_lower":  fname}

    The column key is namespaced by table because PBIR stores one
    `.tmdl` file per table (named <TableName>.tmdl) and a calc column
    on Date is a different object from one with the same name on
    Sales. The namespace prevents spurious cross-file-skip warnings.
    """
    m_index: dict = {}
    c_index: dict = {}
    tables_dir = os.path.join(dst_model, "definition", "tables")
    if not os.path.exists(tables_dir):
        return m_index, c_index
    for fname in sorted(os.listdir(tables_dir)):
        if not fname.endswith(".tmdl"):
            continue
        path = os.path.join(tables_dir, fname)
        try:
            with open(path, encoding="utf-8") as f:
                content = f.read()
        except OSError:
            continue
        _, measures, columns, _ = split_tmdl(content)
        for name in measures:
            m_index.setdefault(name.lower(), fname)
        table_name = fname[:-len(".tmdl")]
        for name in columns:
            key = f"{table_name.lower()}|{name.lower()}"
            c_index.setdefault(key, fname)
    return m_index, c_index


def preclean_base_global_dupes(dst_model: str) -> None:
    """
    v4.1: Also pre-cleans column duplicates. Measure and column
    duplicates are detected within a single base file (via dedup_tmdl)
    and across base files (via the `claimed` dicts — only measures can
    legitimately dup across base files though; columns are namespaced
    per file so cross-file column dedup is effectively a no-op unless
    a rogue file somehow redefines another table's column).
    """
    tables_dir = os.path.join(dst_model, "definition", "tables")
    if not os.path.exists(tables_dir):
        return
    m_claimed: dict = {}
    c_claimed: dict = {}   # key="tablename_lower|col_name_lower" → fname
    cleaned         = 0
    for fname in sorted(os.listdir(tables_dir)):
        if not fname.endswith(".tmdl"):
            continue
        path = os.path.join(tables_dir, fname)
        try:
            with open(path, encoding="utf-8") as f:
                content = f.read()
        except OSError as e:
            log(f"Pre-clean: could not read '{fname}': {e}", "WARN")
            continue
        header, measures, columns, footer = split_tmdl(content)

        # Nothing to clean if this file has no measures AND no columns
        if not measures and not columns:
            rebuilt = reconstruct_tmdl(header, measures, columns, footer)
            if rebuilt != content:
                try:
                    safe_write(path, rebuilt)
                    cleaned += 1
                except OSError as e:
                    log(f"Pre-clean: could not write '{fname}': {e}", "ERROR")
            continue

        table_name = fname[:-len(".tmdl")]

        # Measures — global (model-wide) uniqueness
        kept_measures: dict = {}
        for name, block in measures.items():
            key = name.lower()
            if key in m_claimed:
                log(f"Pre-clean: dropped measure '{name}' from '{fname}' "
                    f"(already in '{m_claimed[key]}')", "WARN", summary=True)
            else:
                kept_measures[name] = block
                m_claimed[key] = fname

        # Columns — per-table uniqueness (namespaced)
        kept_columns: dict = {}
        for name, block in columns.items():
            key = f"{table_name.lower()}|{name.lower()}"
            if key in c_claimed:
                log(f"Pre-clean: dropped column '{name}' from '{fname}' "
                    f"(already in '{c_claimed[key]}')", "WARN", summary=True)
            else:
                kept_columns[name] = block
                c_claimed[key] = fname

        rebuilt = reconstruct_tmdl(header, kept_measures, kept_columns, footer)
        rebuilt, m_dupes, c_dupes = dedup_tmdl(rebuilt)
        for d in m_dupes:
            log(f"Pre-clean: in-file dedup of measure '{d}' in '{fname}'",
                "WARN", summary=True)
        for d in c_dupes:
            log(f"Pre-clean: in-file dedup of column '{d}' in '{fname}'",
                "WARN", summary=True)
        if rebuilt != content:
            try:
                safe_write(path, rebuilt)
                cleaned += 1
            except OSError as e:
                log(f"Pre-clean: could not write '{fname}': {e}", "ERROR")
    if cleaned:
        log(f"Pre-clean: normalized {cleaned} base table file(s)", "OK", summary=True)


# ─────────────────────────────────────────────
# PROJECT FINDER
# ─────────────────────────────────────────────
def find_projects(parent: str, base_name: str = None, only_name: str = None):
    projects = []
    for name in sorted(os.listdir(parent)):
        path = os.path.join(parent, name)
        if not os.path.isdir(path) or name == OUTPUT_FOLDER:
            continue
        report = model = pbip = None
        for sub in sorted(os.listdir(path)):
            sp = os.path.join(path, sub)
            if os.path.isdir(sp) and sub.endswith(".Report"):
                report = sp
            if os.path.isdir(sp) and sub.endswith(".SemanticModel"):
                model = sp
            if sub.endswith(".pbip"):
                pbip = os.path.join(path, sub)
        if report and model:
            if pbip is None:
                log(f"WARNING: '{name}' has no .pbip — included but .pbip will be missing",
                    "WARN")
            projects.append({"name": name, "report": report,
                              "model": model, "pbip": pbip})
            log(f"Found: {name}", "OK")

    if base_name:
        matches = [p for p in projects if p["name"] == base_name]
        if not matches:
            raise ValueError(f"--base '{base_name}' not found in projects!")
        projects = matches + [p for p in projects if p["name"] != base_name]
        log(f"Base forced to: '{base_name}'", "INFO")

    if only_name:
        matches = [p for p in projects if p["name"] == only_name]
        if not matches:
            raise ValueError(f"--only '{only_name}' not found in projects!")
        base = projects[0]
        if base["name"] == only_name:
            raise ValueError("--only target is the same as base — nothing to merge.")
        projects = [base] + matches
        log(f"Incremental mode: merging only '{only_name}' into '{base['name']}'",
            "INFO")

    return projects


# ─────────────────────────────────────────────
# PAGE SCORING
# ─────────────────────────────────────────────
def _score_page(page_path: str) -> dict:
    visual_count = 0
    total_bytes  = 0
    image_refs   = 0
    visuals_dir = os.path.join(page_path, "visuals")
    if os.path.isdir(visuals_dir):
        for vis_id in sorted(os.listdir(visuals_dir)):
            vis_path = os.path.join(visuals_dir, vis_id)
            if not os.path.isdir(vis_path):
                continue
            visual_count += 1
            vj = os.path.join(vis_path, "visual.json")
            if os.path.exists(vj):
                try:
                    sz = os.path.getsize(vj)
                    total_bytes += sz
                    with open(vj, encoding="utf-8") as f:
                        raw = f.read()
                    image_refs += raw.count("StaticResources")
                    image_refs += raw.count("registeredResources")
                except OSError:
                    pass
    return {
        "visual_count": visual_count,
        "total_bytes":  total_bytes,
        "image_refs":   image_refs,
        "score":        image_refs * 10_000 + total_bytes + visual_count * 500,
    }


def _get_page_display(page_path: str, fallback: str) -> str:
    pjson = os.path.join(page_path, "page.json")
    if os.path.exists(pjson):
        try:
            with open(pjson, encoding="utf-8") as f:
                return json.load(f).get("displayName", fallback)
        except (json.JSONDecodeError, OSError):
            pass
    return fallback


def _merge_all_pages_json(all_projects: list, dst_pages: str) -> None:
    dst_pj       = os.path.join(dst_pages, "pages.json")
    merged_order = []
    seen_names   = set()
    for proj in all_projects:
        src_pj = os.path.join(proj["report"], "definition", "pages", "pages.json")
        if not os.path.exists(src_pj):
            continue
        try:
            with open(src_pj, encoding="utf-8") as f:
                data = json.load(f)
            for page in data.get("pageOrder", []):
                name = get_page_name(page)
                if name and name not in seen_names:
                    merged_order.append(page)
                    seen_names.add(name)
        except (json.JSONDecodeError, OSError):
            pass
    if not merged_order:
        return
    dst_data: dict = {}
    base_pj = os.path.join(all_projects[0]["report"], "definition", "pages", "pages.json")
    if os.path.exists(base_pj):
        try:
            with open(base_pj, encoding="utf-8") as f:
                dst_data = json.load(f)
        except (json.JSONDecodeError, OSError):
            pass
    dst_data["pageOrder"] = merged_order
    try:
        safe_write(dst_pj, json.dumps(dst_data, indent=2, ensure_ascii=False))
    except OSError as e:
        log(f"Could not write pages.json: {e}", "WARN")


# ─────────────────────────────────────────────
# PAGES MERGER
# ─────────────────────────────────────────────
def merge_all_pages(base: dict, remaining: list, dst_report: str) -> None:
    dst_pages    = os.path.join(dst_report, "definition", "pages")
    os.makedirs(dst_pages, exist_ok=True)
    all_projects = [base] + list(remaining)
    page_candidates: dict = {}
    for proj in all_projects:
        src_pages = os.path.join(proj["report"], "definition", "pages")
        if not os.path.exists(src_pages):
            continue
        for folder in sorted(os.listdir(src_pages)):
            src_path = os.path.join(src_pages, folder)
            if not os.path.isdir(src_path):
                continue
            page_candidates.setdefault(folder, []).append((proj["name"], src_path))

    pages_added    = 0
    pages_kept     = 0
    pages_replaced = 0

    for guid, candidates in sorted(page_candidates.items()):
        dst_path = os.path.join(dst_pages, guid)
        if len(candidates) == 1:
            proj_name, src_path = candidates[0]
            if os.path.exists(dst_path):
                display = _get_page_display(dst_path, guid)
                log(f"Page '{display}' — sole owner: {proj_name} (base)", "SKIP")
                pages_kept += 1
            else:
                try:
                    safe_copytree(src_path, dst_path)
                    display = _get_page_display(dst_path, guid)
                    log(f"Page '{display}' from {proj_name} (sole owner)",
                        "OK", summary=True)
                    pages_added += 1
                except OSError as e:
                    log(f"Could not copy page '{guid}' from {proj_name}: {e}", "ERROR")
            continue

        log(f"  Shared page '{guid}' — scoring {len(candidates)} candidates:", "INFO")
        scored = []
        for proj_name, src_path in candidates:
            s = _score_page(src_path)
            scored.append((proj_name, src_path, s))
            log(
                f"    {proj_name:20s}  visuals={s['visual_count']:3d}  "
                f"bytes={s['total_bytes']:8d}  img_refs={s['image_refs']:3d}  "
                f"score={s['score']:10d}",
                "INFO"
            )

        winner_name, winner_path, winner_score = max(scored, key=lambda x: x[2]["score"])
        losers  = [n for n, _, _ in scored if n != winner_name]
        display = _get_page_display(winner_path, guid)

        if os.path.exists(dst_path):
            current_owner = candidates[0][0]
            if current_owner == winner_name:
                log(
                    f"Page '{display}': base={current_owner} already wins "
                    f"(score={winner_score['score']:,}). "
                    f"Discarding: {', '.join(losers)}",
                    "OK", summary=True
                )
                pages_kept += 1
            else:
                try:
                    safe_rmtree(dst_path)
                    safe_copytree(winner_path, dst_path)
                    log(
                        f"Page '{display}': WINNER={winner_name} "
                        f"(score={winner_score['score']:,}) "
                        f"replaced base={current_owner}. "
                        f"Discarding: {', '.join(losers)}",
                        "WARN", summary=True
                    )
                    pages_replaced += 1
                except OSError as e:
                    log(f"Could not replace page '{guid}' "
                        f"with winner {winner_name}: {e}", "ERROR")
        else:
            try:
                safe_copytree(winner_path, dst_path)
                log(
                    f"Page '{display}': WINNER={winner_name} "
                    f"(score={winner_score['score']:,}). "
                    f"Discarding: {', '.join(losers)}",
                    "OK", summary=True
                )
                pages_added += 1
            except OSError as e:
                log(f"Could not copy page '{guid}' "
                    f"from winner {winner_name}: {e}", "ERROR")

    _merge_all_pages_json(all_projects, dst_pages)
    log(
        f"Pages: {pages_added} added, {pages_kept} kept (already best), "
        f"{pages_replaced} replaced by richer owner",
        "INFO", summary=True
    )


# ─────────────────────────────────────────────
# MEASURES + COLUMNS MERGER  (v4.1)
# ─────────────────────────────────────────────
def merge_measures(src_model: str, dst_model: str, person: str,
                   global_measures: dict, global_columns: dict) -> None:
    """
    v4.1: Despite the name, this now merges BOTH measures and
    calculated columns from each source branch into the destination
    table files. The name is kept for signature stability at the
    callsite in merge_one_project(); renaming cascades too far.

    Flow per source .tmdl:
      1. File is new to the output → copy it over, adding all
         measures + columns that don't already exist globally. Any
         globally-known ones get cross-file-skipped with a warning.
      2. File already exists in output → split both, merge both,
         write back if anything changed.
    """
    src_tables = os.path.join(src_model, "definition", "tables")
    dst_tables = os.path.join(dst_model, "definition", "tables")
    if not os.path.exists(src_tables):
        log(f"No tables in {person}", "SKIP")
        return
    os.makedirs(dst_tables, exist_ok=True)
    existing_files = set(os.listdir(dst_tables))

    for fname in sorted(os.listdir(src_tables)):
        if not fname.endswith(".tmdl"):
            continue
        src_file = os.path.join(src_tables, fname)
        dst_file = os.path.join(dst_tables, fname)
        try:
            with open(src_file, encoding="utf-8") as f:
                src_content = f.read()
        except OSError as e:
            log(f"Could not read '{fname}' from {person}: {e}", "ERROR")
            continue

        table_name = fname[:-len(".tmdl")]

        # ── CASE A: this table file does NOT exist in the output yet ──
        if fname not in existing_files:
            src_header, src_measures, src_columns, src_footer = split_tmdl(src_content)

            # Measures — drop ones that already exist globally
            kept_m:    dict = {}
            dropped_m: list = []
            for name, block in src_measures.items():
                key = name.lower()
                if key in global_measures:
                    dropped_m.append((name, global_measures[key]))
                else:
                    kept_m[name] = block
                    global_measures[key] = fname
            for dname, owner in dropped_m:
                log(f"CROSS-FILE SKIP (measure): '{dname}' from {person}/{fname} "
                    f"(already in '{owner}')", "WARN", summary=True)

            # Columns — namespaced by table name
            kept_c:    dict = {}
            dropped_c: list = []
            for name, block in src_columns.items():
                gkey = f"{table_name.lower()}|{name.lower()}"
                if gkey in global_columns:
                    dropped_c.append((name, global_columns[gkey]))
                else:
                    kept_c[name] = block
                    global_columns[gkey] = fname
            for dname, owner in dropped_c:
                log(f"CROSS-FILE SKIP (column): '{dname}' from {person}/{fname} "
                    f"(already in '{owner}')", "WARN", summary=True)

            new_content = reconstruct_tmdl(src_header, kept_m, kept_c, src_footer)
            try:
                safe_write(dst_file, new_content)
                log(f"Copied new table '{fname}' from {person} "
                    f"({len(kept_m)} measures, {len(kept_c)} columns, "
                    f"{len(dropped_m)} measure cross-skips, "
                    f"{len(dropped_c)} column cross-skips)",
                    "OK", summary=True)
                existing_files.add(fname)
            except OSError as e:
                log(f"Could not write '{fname}' from {person}: {e}", "ERROR")
            continue

        # ── CASE B: table file ALREADY exists in the output ───────────
        src_header, src_measures, src_columns, src_footer = split_tmdl(src_content)
        if not src_measures and not src_columns:
            log(f"'{fname}' has no measures or columns to merge — skipped", "SKIP")
            continue

        try:
            with open(dst_file, encoding="utf-8") as f:
                dst_content = f.read()
        except OSError as e:
            log(f"Could not read '{fname}' from output: {e}", "ERROR")
            continue

        dst_header, dst_measures, dst_columns, dst_footer = split_tmdl(dst_content)
        (merged_content,
         added_m, skipped_m, conflicts_m, cross_m_skips,
         added_c, skipped_c, conflicts_c, cross_c_skips) = merge_tmdl_files(
            dst_header, dst_measures, dst_columns, dst_footer,
            src_measures, src_columns,
            global_measures, global_columns, fname,
        )

        # Report measure conflicts
        for cname, dst_block, src_block in conflicts_m:
            log(f"CONFLICT (measure): '{cname}' in {fname} — keeping base version",
                "WARN", summary=True)
            if _SHOW_DIFF:
                import difflib
                diff = difflib.unified_diff(
                    dst_block.splitlines(), src_block.splitlines(),
                    fromfile=f"base/{fname}", tofile=f"{person}/{fname}",
                    lineterm=""
                )
                for i, dline in enumerate(diff):
                    if i >= 10:
                        break
                    log(f"  {dline}", "INFO")

        # Report column conflicts (v4.1 new)
        for cname, dst_block, src_block in conflicts_c:
            log(f"CONFLICT (column): '{cname}' in {fname} — keeping base version",
                "WARN", summary=True)
            if _SHOW_DIFF:
                import difflib
                diff = difflib.unified_diff(
                    dst_block.splitlines(), src_block.splitlines(),
                    fromfile=f"base/{fname}", tofile=f"{person}/{fname}",
                    lineterm=""
                )
                for i, dline in enumerate(diff):
                    if i >= 10:
                        break
                    log(f"  {dline}", "INFO")

        for cname, owner in cross_m_skips:
            log(f"CROSS-FILE SKIP (measure): '{cname}' from {person}/{fname} "
                f"(already in '{owner}')", "WARN", summary=True)
        for cname, owner in cross_c_skips:
            log(f"CROSS-FILE SKIP (column): '{cname}' from {person}/{fname} "
                f"(already in '{owner}')", "WARN", summary=True)

        if added_m or added_c or dst_content != merged_content:
            try:
                safe_write(dst_file, merged_content)
                for name in added_m:
                    log(f"Added measure '{name}' from {person}", "OK")
                for name in added_c:
                    log(f"Added column '{name}' from {person}", "OK")
            except OSError as e:
                log(f"Could not write '{fname}': {e}", "ERROR")
                continue

        log(
            f"'{fname}': measures={len(added_m)}+/{len(skipped_m)}= "
            f"columns={len(added_c)}+/{len(skipped_c)}="
            + (f", {len(conflicts_m)} measure conflicts" if conflicts_m else "")
            + (f", {len(conflicts_c)} column conflicts"  if conflicts_c else "")
            + (f", {len(cross_m_skips)} measure cross-skips" if cross_m_skips else "")
            + (f", {len(cross_c_skips)} column cross-skips"  if cross_c_skips else ""),
            "INFO", summary=True
        )


# ─────────────────────────────────────────────
# STATIC RESOURCES
# ─────────────────────────────────────────────
def merge_resources(src_report: str, dst_report: str, person: str) -> None:
    src_res = os.path.join(src_report, "StaticResources")
    dst_res = os.path.join(dst_report, "StaticResources")
    if not os.path.exists(src_res):
        log(f"No StaticResources in {person}", "SKIP", summary=True)
        return
    os.makedirs(dst_res, exist_ok=True)
    added = 0
    for root, _, files in os.walk(src_res):
        rel             = os.path.relpath(root, src_res)
        dst_dir         = os.path.join(dst_res, rel)
        os.makedirs(dst_dir, exist_ok=True)
        existing_in_dir = set(os.listdir(dst_dir))
        for fname in files:
            if fname not in existing_in_dir:
                try:
                    safe_copy2(os.path.join(root, fname),
                               os.path.join(dst_dir, fname))
                    log(f"Copied resource '{fname}'", "OK")
                    added += 1
                    existing_in_dir.add(fname)
                except OSError as e:
                    log(f"Could not copy resource '{fname}': {e}", "ERROR")
            else:
                log(f"Resource '{fname}' exists — skipped", "SKIP")
    log(f"Resources: {added} new from {person}", "INFO", summary=True)

def merge_custom_visuals(src_report: str, dst_report: str,
                         person: str) -> None:
    """
    Merge the `CustomVisuals/` folder at the Report root.
 
    Layout (private custom visuals only — AppSource / Organizational
    visuals live in publicCustomVisuals inside report.json and are
    handled by union_public_custom_visuals instead):
 
        <BranchName>.Report/
        └── CustomVisuals/
            └── <visualGuid>/
                ├── package.json
                ├── resources/
                └── ...
 
    Policy: first-wins. If the base already has a folder for a given
    visual GUID we keep it (matches the "base wins on conflict" rule
    used everywhere else in this merger). Net-new folders from source
    projects are copied in whole.
    """
    src_cv = os.path.join(src_report, "CustomVisuals")
    dst_cv = os.path.join(dst_report, "CustomVisuals")
 
    if not os.path.isdir(src_cv):
        log(f"No CustomVisuals/ in {person}", "SKIP")
        return
 
    os.makedirs(dst_cv, exist_ok=True)
    added = 0
    kept  = 0
 
    for visual_id in sorted(os.listdir(src_cv)):
        src_path = os.path.join(src_cv, visual_id)
        dst_path = os.path.join(dst_cv, visual_id)
        if not os.path.isdir(src_path):
            continue
        if os.path.exists(dst_path):
            log(f"Custom visual '{visual_id}' exists — kept base", "SKIP")
            kept += 1
            continue
        try:
            safe_copytree(src_path, dst_path)
            log(f"Copied custom visual '{visual_id}' from {person}", "OK")
            added += 1
        except OSError as e:
            log(f"Could not copy custom visual '{visual_id}' from "
                f"{person}: {e}", "ERROR")
 
    if added or kept:
        log(f"CustomVisuals: {added} new, {kept} kept (already in base) "
            f"from {person}",
            "INFO", summary=True)
 
 
def union_public_custom_visuals(dst_report: str, all_projects: list) -> None:
    """
    AppSource and Organizational visuals are registered in a flat
    array at report.json → `publicCustomVisuals`. Each entry is the
    visual's GUID string, e.g. "PBI_CV_7A8B9C12_3D4E_5F6A_B1C2_D3E4F5A6B7C8".
 
    Power BI Desktop does NOT download these automatically unless the
    GUID appears in the array. So if Person A installs visual X and
    Person B installs visual Y, and only one report.json survives the
    merge, one set of visuals will fail to load.
 
    Strategy:
      1. Load the merged report.json.
      2. Union its publicCustomVisuals with every source project's.
      3. Preserve order (base first, new entries appended).
      4. Write back.
 
    report.json may live at <Report>/report.json (PBIR-Legacy) or
    <Report>/definition/report.json (PBIR). We handle both — updating
    whichever is present. If both are present (rare, mid-upgrade
    projects) we update both to stay in sync.
    """
    candidate_paths = [
        os.path.join(dst_report, "definition", "report.json"),
        os.path.join(dst_report, "report.json"),
    ]
    dst_rj_paths = [p for p in candidate_paths if os.path.exists(p)]
 
    if not dst_rj_paths:
        log("No report.json found — skipping publicCustomVisuals union",
            "SKIP")
        return
 
    # ── Gather the union across all source projects ───────────────────
    merged_ids: list = []
    seen: set       = set()
 
    # First seed from the destination itself (base already copied in)
    for dst_rj in dst_rj_paths:
        try:
            with open(dst_rj, encoding="utf-8") as f:
                dst_data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            log(f"Could not read {os.path.basename(dst_rj)} for "
                f"publicCustomVisuals union: {e}", "WARN")
            continue
        for vid in (dst_data.get("publicCustomVisuals") or []):
            if isinstance(vid, str) and vid and vid not in seen:
                merged_ids.append(vid)
                seen.add(vid)
 
    # Now pull from every source project's report.json
    added_total = 0
    for proj in all_projects:
        src_candidates = [
            os.path.join(proj["report"], "definition", "report.json"),
            os.path.join(proj["report"], "report.json"),
        ]
        for src_rj in src_candidates:
            if not os.path.exists(src_rj):
                continue
            try:
                with open(src_rj, encoding="utf-8") as f:
                    src_data = json.load(f)
            except (json.JSONDecodeError, OSError):
                continue
            for vid in (src_data.get("publicCustomVisuals") or []):
                if isinstance(vid, str) and vid and vid not in seen:
                    merged_ids.append(vid)
                    seen.add(vid)
                    added_total += 1
                    log(f"publicCustomVisuals: +'{vid}' from "
                        f"{proj['name']}", "OK")
            break  # one report.json per project is enough
 
    if not merged_ids:
        log("No publicCustomVisuals found in any project", "SKIP")
        return
 
    # ── Write back to whichever report.json file(s) exist ─────────────
    for dst_rj in dst_rj_paths:
        try:
            with open(dst_rj, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            log(f"Could not read {os.path.basename(dst_rj)} "
                f"for writeback: {e}", "WARN")
            continue
        data["publicCustomVisuals"] = merged_ids
        try:
            safe_write(dst_rj,
                       json.dumps(data, indent=2, ensure_ascii=False))
        except OSError as e:
            log(f"Could not write {os.path.basename(dst_rj)}: {e}",
                "ERROR")
 
    log(f"publicCustomVisuals: {len(merged_ids)} total "
        f"({added_total} new from source projects)",
        "OK", summary=True)
# ─────────────────────────────────────────────
# RESOURCE PACKAGE HELPERS
# ─────────────────────────────────────────────
def _normalize_pkg_entry(entry) -> tuple:
    """
    Return (name, flat_dict) from a resourcePackages array element.

    Handles:
      - Flat format:   { "name": "...", "type": "...", "items": [...] }
      - Legacy format: { "resourcePackage": { "name": "...", ... } }  (v3.7 bug)

    Also sanitises integer "type" values → string (v3.7/v3.8 bug residue).
    Power BI schema requires "type" to be a string everywhere.
    """
    if not isinstance(entry, dict):
        return None, None

    # Unwrap legacy wrapper written by v3.7
    if "resourcePackage" in entry and isinstance(entry.get("resourcePackage"), dict):
        flat = dict(entry["resourcePackage"])
    elif "name" in entry:
        flat = dict(entry)   # shallow copy so we never mutate the original
    else:
        return None, None

    # Sanitise integer type → string
    if isinstance(flat.get("type"), int):
        flat["type"] = str(flat["type"])

    # Sanitise integer type on items too
    if isinstance(flat.get("items"), list):
        sanitised = []
        for it in flat["items"]:
            if isinstance(it, dict) and isinstance(it.get("type"), int):
                it = dict(it)
                it["type"] = str(it["type"])
            sanitised.append(it)
        flat["items"] = sanitised

    return flat.get("name"), flat


def _find_registered_resources_shell(all_projects: list) -> Optional[dict]:
    """
    Scan all source project report.json files for an existing RegisteredResources
    package entry written by Power BI Desktop.  Returns a SHELL copy (name, type,
    disabled flag, etc.) with items[] emptied — the caller will rebuild items from
    disk.  Returns None if no entry is found in any source project.

    NOTE (v4.0): We only use this for the package-level metadata, NOT for items[].
    items[] is always rebuilt from disk by rebuild_registered_resources_package().
    """
    best: Optional[dict] = None

    for proj in all_projects:
        rj = os.path.join(proj["report"], "definition", "report.json")
        if not os.path.exists(rj):
            rj = os.path.join(proj["report"], "report.json")
        if not os.path.exists(rj):
            continue
        try:
            with open(rj, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue

        pkgs = data.get("resourcePackages")
        if not isinstance(pkgs, list):
            continue

        for entry in pkgs:
            name, flat = _normalize_pkg_entry(entry)
            if name != "RegisteredResources":
                continue
            if best is None:
                best = flat
            # prefer entry that has the most items (more confidence in its shape)
            elif len(flat.get("items") or []) > len(best.get("items") or []):
                best = flat

    if best is None:
        return None

    # Return a shell: keep all package-level keys, clear items
    shell = {k: v for k, v in best.items() if k != "items"}
    shell["items"] = []
    return shell


# ─────────────────────────────────────────────
# REGISTERED RESOURCES REBUILD  (v4.0)
# ─────────────────────────────────────────────
def rebuild_registered_resources_package(dst_report: str,
                                         all_projects: list) -> None:
    """
    v4.0: Rebuild the RegisteredResources entry in report.json so that EVERY
    file in StaticResources/RegisteredResources/ is registered — regardless of
    which source project it came from.

    Strategy (DISK-SCAN, replaces v3.9 COPY-THEN-AUGMENT):
      1. Scan every file in the merged RegisteredResources/ folder on disk.
      2. Assign each file a Power BI "type" string from its extension:
           .png/.jpg/.jpeg/.gif/.svg  →  "Image"
           .json                      →  "CustomTheme"
           .topo                      →  "ShapeMap"
           (anything else)            →  "Image"  (safe default)
      3. Find a package-level metadata shell from source projects (for the
         correct "type", "disabled" etc. fields at package level).
         If none found, synthesise a safe default shell.
      4. Build items[] entirely from disk — guaranteed complete.
      5. Preserve all other packages (SharedResources etc.) unchanged.
      6. Write updated report.json.
    """
    reg_dir = os.path.join(dst_report, "StaticResources", "RegisteredResources")
    rj_path = os.path.join(dst_report, "definition", "report.json")

    # Also support legacy (non-PBIR) layout
    if not os.path.exists(rj_path):
        rj_path = os.path.join(dst_report, "report.json")

    if not os.path.isdir(reg_dir):
        log("RegisteredResources/ not found — skipping package rebuild", "SKIP")
        return

    # ── Step 1: collect ALL files from disk (all extensions) ──────────────
    disk_files = sorted(
        f for f in os.listdir(reg_dir)
        if os.path.isfile(os.path.join(reg_dir, f))
    )

    if not disk_files:
        log("RegisteredResources/ is empty — nothing to register", "SKIP")
        return

    log(f"RegisteredResources/ contains {len(disk_files)} file(s) on disk", "INFO")

    # ── Step 2: build items[] from disk using extension-based typing ───────
    new_items = [
        {"name": f, "path": f, "type": _ext_to_pbi_type(f)}
        for f in disk_files
    ]

    # Log what we're registering
    by_type: dict = {}
    for item in new_items:
        by_type.setdefault(item["type"], []).append(item["name"])
    for pbi_type, names in sorted(by_type.items()):
        log(f"  Registering {len(names)} × {pbi_type}: "
            f"{', '.join(names[:3])}{'…' if len(names) > 3 else ''}", "INFO")

    # ── Step 3: get package-level shell from source projects ───────────────
    shell = _find_registered_resources_shell(all_projects)

    if shell is None:
        # Synthesise a safe default — these values match what PBI Desktop writes
        log("No RegisteredResources package shell found in source projects — "
            "using safe default package metadata.", "WARN")
        shell = {
            "name":     "RegisteredResources",
            "type":     "RegisteredResources",
            "disabled": False,
        }
    else:
        log(f"Using package shell from source project "
            f"(package type='{shell.get('type', '?')}')", "INFO")

    # ── Step 4: assemble the complete new package entry ────────────────────
    new_package        = dict(shell)
    new_package["items"] = new_items

    # ── Step 5: load report.json and replace/insert the RR entry ──────────
    report_data: dict = {}
    if os.path.exists(rj_path):
        try:
            with open(rj_path, encoding="utf-8") as f:
                report_data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            log(f"Could not read report.json for package rebuild: {e}", "WARN")
            report_data = {}

    existing_pkgs = report_data.get("resourcePackages")

    if isinstance(existing_pkgs, list):
        # Normalise all existing entries; keep non-RR packages untouched
        normalised = []
        for entry in existing_pkgs:
            _, flat = _normalize_pkg_entry(entry)
            if flat is not None and flat.get("name") != "RegisteredResources":
                normalised.append(flat)
        normalised.append(new_package)
        report_data["resourcePackages"] = normalised
    else:
        report_data["resourcePackages"] = [new_package]

    # ── Step 6: write ──────────────────────────────────────────────────────
    try:
        safe_write(rj_path, json.dumps(report_data, indent=2, ensure_ascii=False))
        log(
            f"resourcePackages rebuilt: {len(new_items)} file(s) registered in "
            f"report.json ({', '.join(sorted(by_type.keys()))})",
            "OK", summary=True
        )
    except OSError as e:
        log(f"Could not write report.json during package rebuild: {e}", "ERROR")


# ─────────────────────────────────────────────
# BOOKMARKS
# ─────────────────────────────────────────────
def _union_bookmark_items(base_items: list, src_items: list) -> tuple:
    if not isinstance(base_items, list):
        base_items = []
    if not isinstance(src_items, list):
        src_items = []
    by_name: dict = {}
    order:   list = []
    added         = 0

    def _key(it):
        if isinstance(it, dict):
            return (it.get("name") or it.get("displayName")
                    or json.dumps(it, sort_keys=True))
        return str(it)

    for it in base_items:
        k = _key(it)
        if k not in by_name:
            by_name[k] = it
            order.append(k)

    for it in src_items:
        k = _key(it)
        if k not in by_name:
            by_name[k] = it
            order.append(k)
            added += 1
        else:
            existing = by_name[k]
            if (isinstance(existing, dict) and isinstance(it, dict)
                    and "children" in existing and "children" in it):
                merged_children, child_added = _union_bookmark_items(
                    existing["children"], it["children"]
                )
                existing["children"] = merged_children
                added += child_added

    return [by_name[k] for k in order], added


def merge_bookmarks_json(src_bm: str, dst_bm: str, person: str) -> int:
    src_idx = os.path.join(src_bm, "bookmarks.json")
    dst_idx = os.path.join(dst_bm, "bookmarks.json")
    if not os.path.exists(src_idx):
        return 0
    if not os.path.exists(dst_idx):
        try:
            safe_copy2(src_idx, dst_idx)
            log(f"Copied bookmarks.json from {person}", "OK", summary=True)
        except OSError as e:
            log(f"Could not copy bookmarks.json from {person}: {e}", "ERROR")
        return 0
    try:
        with open(src_idx, encoding="utf-8") as f:
            src_data = json.load(f)
        with open(dst_idx, encoding="utf-8") as f:
            dst_data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        log(f"bookmarks.json read failed for {person}: {e}", "ERROR")
        return 0
    total_added = 0
    for key in ("items", "bookmarks"):
        if key in src_data or key in dst_data:
            merged, added = _union_bookmark_items(
                dst_data.get(key, []), src_data.get(key, [])
            )
            dst_data[key] = merged
            total_added  += added
    for k, v in src_data.items():
        if k not in dst_data:
            dst_data[k] = v
    if total_added > 0:
        try:
            safe_write(dst_idx, json.dumps(dst_data, indent=2, ensure_ascii=False))
            log(f"bookmarks.json: registered {total_added} new entries from {person}",
                "OK", summary=True)
        except OSError as e:
            log(f"Could not write bookmarks.json: {e}", "ERROR")
    return total_added


def _count_bookmark_visual_refs(data) -> int:
    if not isinstance(data, dict):
        return 0
    try:
        sections = (data.get("explorationState") or {}).get("sections") or {}
        if not isinstance(sections, dict):
            return 0
        total = 0
        for sec_data in sections.values():
            if not isinstance(sec_data, dict):
                continue
            vc = sec_data.get("visualContainers") or {}
            if isinstance(vc, dict):
                total += len(vc)
        return total
    except (AttributeError, TypeError):
        return 0


def _safe_load_json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def merge_bookmarks(src_report: str, dst_report: str, person: str) -> None:
    src_bm = os.path.join(src_report, "definition", "bookmarks")
    dst_bm = os.path.join(dst_report, "definition", "bookmarks")
    if not os.path.exists(src_bm):
        log(f"No bookmarks in {person}", "SKIP", summary=True)
        return
    os.makedirs(dst_bm, exist_ok=True)
    added   = 0
    rescued = 0

    for root, _, files in os.walk(src_bm):
        rel     = os.path.relpath(root, src_bm)
        dst_dir = os.path.join(dst_bm, rel) if rel != "." else dst_bm
        os.makedirs(dst_dir, exist_ok=True)
        for fname in sorted(files):
            if rel == "." and fname == "bookmarks.json":
                continue
            src_f = os.path.join(root, fname)
            dst_f = os.path.join(dst_dir, fname)
            short = os.path.relpath(dst_f, dst_bm)
            if not os.path.exists(dst_f):
                try:
                    safe_copy2(src_f, dst_f)
                    log(f"Copied bookmark '{short}'", "OK")
                    added += 1
                except OSError as e:
                    log(f"Could not copy bookmark '{fname}' from {person}: {e}", "ERROR")
                continue
            src_data = _safe_load_json(src_f)
            dst_data = _safe_load_json(dst_f)
            if src_data is None or dst_data is None:
                log(f"Bookmark '{short}' exists — skipped (parse failed)", "SKIP")
                continue
            src_refs = _count_bookmark_visual_refs(src_data)
            dst_refs = _count_bookmark_visual_refs(dst_data)
            if src_refs > dst_refs:
                try:
                    safe_copy2(src_f, dst_f)
                    disp = (src_data.get("displayName")
                            or src_data.get("name") or fname)
                    log(
                        f"RESCUED bookmark '{disp}' ({short}): "
                        f"replaced stub ({dst_refs} refs) "
                        f"with {person}'s version ({src_refs} refs)",
                        "WARN", summary=True
                    )
                    rescued += 1
                except OSError as e:
                    log(f"Could not rescue bookmark '{short}': {e}", "ERROR")
            else:
                log(
                    f"Bookmark '{short}' exists — kept base "
                    f"(base={dst_refs} refs, {person}={src_refs} refs)",
                    "SKIP"
                )

    registered = merge_bookmarks_json(src_bm, dst_bm, person)
    log(
        f"Bookmarks: {added} new, {rescued} rescued, "
        f"{registered} registered in index from {person}",
        "INFO", summary=True
    )


# ─────────────────────────────────────────────
# SEMANTIC MODEL EXTRAS
# ─────────────────────────────────────────────
def merge_semantic_model(src_model: str, dst_model: str, person: str) -> None:
    src_def = os.path.join(src_model, "definition")
    dst_def = os.path.join(dst_model, "definition")
    if not os.path.exists(src_def):
        return
    BASE_OWNS = {"model.tmdl", "database.tmdl"}
    for fname in sorted(os.listdir(src_def)):
        src_item = os.path.join(src_def, fname)
        if os.path.isdir(src_item) or not fname.endswith(".tmdl"):
            continue
        if fname in BASE_OWNS:
            continue
        dst_item = os.path.join(dst_def, fname)
        if not os.path.exists(dst_item):
            try:
                safe_copy2(src_item, dst_item)
                log(f"Copied semantic file '{fname}' from {person}", "OK", summary=True)
            except OSError as e:
                log(f"Could not copy '{fname}' from {person}: {e}", "ERROR")
        else:
            try:
                with open(src_item, encoding="utf-8") as f:
                    src_txt = f.read()
                with open(dst_item, encoding="utf-8") as f:
                    dst_txt = f.read()
                if src_txt.strip() == dst_txt.strip():
                    log(f"'{fname}' identical — skipped", "SKIP")
                else:
                    log(f"'{fname}' differs between base and {person} — "
                        f"keeping base. Review manually if needed.",
                        "WARN", summary=True)
            except OSError as e:
                log(f"Could not compare '{fname}' for {person}: {e}", "ERROR")

    src_cultures = os.path.join(src_def, "cultures")
    if not os.path.exists(src_cultures):
        return
    dst_cultures = os.path.join(dst_def, "cultures")
    os.makedirs(dst_cultures, exist_ok=True)
    existing_cultures = set(os.listdir(dst_cultures))
    for item in sorted(os.listdir(src_cultures)):
        if item not in existing_cultures:
            src_i = os.path.join(src_cultures, item)
            dst_i = os.path.join(dst_cultures, item)
            try:
                if os.path.isdir(src_i):
                    safe_copytree(src_i, dst_i)
                else:
                    safe_copy2(src_i, dst_i)
                log(f"Copied culture '{item}' from {person}", "OK", summary=True)
                existing_cultures.add(item)
            except OSError as e:
                log(f"Could not copy culture '{item}' from {person}: {e}", "ERROR")
        else:
            log(f"Culture '{item}' exists — skipped", "SKIP")


# ─────────────────────────────────────────────
# REPORT.JSON MERGER
# ─────────────────────────────────────────────
def _merge_resource_packages(dst_pkgs: list, src_pkgs: list) -> int:
    """
    Deep-merge resourcePackages arrays.
    Handles flat entries, legacy wrapped entries, and integer type values.
    NOTE: RegisteredResources items are merged here during the per-project
    pass; they get fully rebuilt from disk at the end by
    rebuild_registered_resources_package().
    """
    if not isinstance(dst_pkgs, list) or not isinstance(src_pkgs, list):
        return 0

    # Normalise all current dst entries in-place
    for i, entry in enumerate(dst_pkgs):
        _, flat = _normalize_pkg_entry(entry)
        if flat is not None:
            dst_pkgs[i] = flat

    dst_by_name: dict = {
        e.get("name"): e for e in dst_pkgs
        if isinstance(e, dict) and e.get("name")
    }

    added = 0

    for entry in src_pkgs:
        src_name, src_flat = _normalize_pkg_entry(entry)
        if not src_name or src_flat is None:
            continue

        dst_flat = dst_by_name.get(src_name)
        if dst_flat is None:
            new_entry = dict(src_flat)
            dst_pkgs.append(new_entry)
            dst_by_name[src_name] = new_entry
            added += len((src_flat.get("items") or []))
            continue

        dst_items = dst_flat.get("items")
        if not isinstance(dst_items, list):
            dst_items = []
            dst_flat["items"] = dst_items

        existing_names = {
            it.get("name") for it in dst_items
            if isinstance(it, dict) and "name" in it
        }

        for item in (src_flat.get("items") or []):
            if isinstance(item, dict) and item.get("name") not in existing_names:
                if isinstance(item.get("type"), int):
                    item = dict(item)
                    item["type"] = str(item["type"])
                dst_items.append(item)
                existing_names.add(item.get("name"))
                added += 1

    return added


def merge_report_json(src_report: str, dst_report: str, person: str) -> None:
    src_rj = os.path.join(src_report, "definition", "report.json")
    dst_rj = os.path.join(dst_report, "definition", "report.json")
    if not os.path.exists(src_rj):
        return
    if not os.path.exists(dst_rj):
        try:
            safe_copy2(src_rj, dst_rj)
            log(f"Copied report.json from {person}", "OK", summary=True)
        except OSError as e:
            log(f"Could not copy report.json from {person}: {e}", "ERROR")
        return
    try:
        with open(src_rj, encoding="utf-8") as f:
            src_data = json.load(f)
        with open(dst_rj, encoding="utf-8") as f:
            dst_data = json.load(f)

        changed    = False
        keys_added = 0

        for key, src_val in src_data.items():
            dst_val = dst_data.get(key)
            if dst_val is None:
                dst_data[key] = src_val
                log(f"report.json: added '{key}' from {person}", "OK")
                keys_added += 1
                changed = True
            elif key == "resourcePackages":
                res_added = _merge_resource_packages(dst_val, src_val)
                if res_added:
                    log(f"report.json: merged {res_added} resource registration(s) "
                        f"from {person}", "OK", summary=True)
                    changed = True
            elif dst_val != src_val:
                log(f"report.json conflict on '{key}' — keeping base",
                    "WARN", summary=True)

        if changed:
            safe_write(dst_rj, json.dumps(dst_data, indent=2, ensure_ascii=False))

    except (json.JSONDecodeError, OSError) as e:
        log(f"report.json warning for {person}: {e}", "WARN")


# ─────────────────────────────────────────────
# REPORT DEFINITION EXTRAS
# ─────────────────────────────────────────────
_HANDLED_DEF_ITEMS = {"pages", "bookmarks", "report.json"}


def merge_report_definition_extras(src_report: str, dst_report: str,
                                   person: str) -> None:
    src_def = os.path.join(src_report, "definition")
    dst_def = os.path.join(dst_report, "definition")
    if not os.path.exists(src_def):
        return
    added = 0
    for item in sorted(os.listdir(src_def)):
        if item in _HANDLED_DEF_ITEMS:
            continue
        src_item = os.path.join(src_def, item)
        dst_item = os.path.join(dst_def, item)
        if os.path.isfile(src_item):
            if not os.path.exists(dst_item):
                try:
                    safe_copy2(src_item, dst_item)
                    log(f"Copied definition file '{item}' from {person}", "OK")
                    added += 1
                except OSError as e:
                    log(f"Could not copy '{item}' from {person}: {e}", "ERROR")
            continue
        if os.path.isdir(src_item):
            os.makedirs(dst_item, exist_ok=True)
            for root, _, files in os.walk(src_item):
                rel     = os.path.relpath(root, src_item)
                dst_dir = os.path.join(dst_item, rel) if rel != "." else dst_item
                os.makedirs(dst_dir, exist_ok=True)
                for fname in sorted(files):
                    dst_f = os.path.join(dst_dir, fname)
                    if not os.path.exists(dst_f):
                        try:
                            safe_copy2(os.path.join(root, fname), dst_f)
                            added += 1
                        except OSError as e:
                            log(f"Could not copy '{item}/{fname}' "
                                f"from {person}: {e}", "ERROR")
    if added:
        log(f"Report definition extras: {added} new file(s) from {person} "
            f"(registeredResources, etc.)", "OK", summary=True)


# ─────────────────────────────────────────────
# MERGE ONE PROJECT
# ─────────────────────────────────────────────
def merge_one_project(proj: dict, dst_report: str, dst_model: str,
                      global_measures: dict, global_columns: dict) -> None:
    person = proj["name"]
    log(f"{'─' * 45}", "SECTION")
    log(f"Merging: {person}", "SECTION", summary=True)
    log(f"{'─' * 45}", "SECTION")
    merge_resources               (proj["report"], dst_report, person)
    merge_custom_visuals          (proj["report"], dst_report, person)
    merge_bookmarks               (proj["report"], dst_report, person)
    merge_report_json             (proj["report"], dst_report, person)
    merge_report_definition_extras(proj["report"], dst_report, person)
    merge_measures                (proj["model"],  dst_model,  person,
                                   global_measures, global_columns)
    merge_semantic_model          (proj["model"],  dst_model,  person)

# ─────────────────────────────────────────────
# POST-MERGE VALIDATION
# ─────────────────────────────────────────────
def _collect_dst_sections_and_visuals(dst_report: str) -> tuple:
    sections = set()
    visuals  = set()
    pages_dir = os.path.join(dst_report, "definition", "pages")
    if not os.path.exists(pages_dir):
        return sections, visuals
    for page_folder in os.listdir(pages_dir):
        page_path = os.path.join(pages_dir, page_folder)
        if not os.path.isdir(page_path):
            continue
        section_name = page_folder
        page_json    = os.path.join(page_path, "page.json")
        if os.path.exists(page_json):
            try:
                with open(page_json, encoding="utf-8") as f:
                    pj = json.load(f)
                    if isinstance(pj, dict):
                        section_name = pj.get("name", page_folder)
            except (json.JSONDecodeError, OSError):
                pass
        sections.add(section_name)
        sections.add(page_folder)
        visuals_dir = os.path.join(page_path, "visuals")
        if os.path.isdir(visuals_dir):
            for v in os.listdir(visuals_dir):
                vpath = os.path.join(visuals_dir, v)
                if os.path.isdir(vpath):
                    visuals.add((section_name, v))
                    visuals.add((page_folder, v))
    return sections, visuals


def _walk_collect_strings(node, key_filter, out: set) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            if k in key_filter and isinstance(v, str):
                out.add(v)
            else:
                _walk_collect_strings(v, key_filter, out)
    elif isinstance(node, list):
        for it in node:
            _walk_collect_strings(it, key_filter, out)


def validate_bookmarks_against_pages(dst_report: str) -> None:
    bm_dir = os.path.join(dst_report, "definition", "bookmarks")
    if not os.path.exists(bm_dir):
        return
    sections, _visuals = _collect_dst_sections_and_visuals(dst_report)
    if not sections:
        return
    orphans      = 0
    stubs        = 0
    checked      = 0
    section_keys = {"activeSection", "sectionName", "section"}
    for root, _, files in os.walk(bm_dir):
        for fname in files:
            if not fname.endswith(".json") or fname == "bookmarks.json":
                continue
            fpath = os.path.join(root, fname)
            try:
                with open(fpath, encoding="utf-8") as f:
                    data = json.load(f)
            except (json.JSONDecodeError, OSError):
                continue
            checked += 1
            referenced = set()
            _walk_collect_strings(data, section_keys, referenced)
            try:
                sec_obj = (data.get("explorationState") or {}).get("sections") or {}
                if isinstance(sec_obj, dict):
                    referenced.update(sec_obj.keys())
            except AttributeError:
                pass
            missing = [r for r in referenced if r and r not in sections]
            if missing:
                orphans += 1
                short = os.path.basename(fpath)
                log(f"ORPHAN BOOKMARK: '{short}' references missing "
                    f"section(s): {', '.join(sorted(missing))}",
                    "WARN", summary=True)
            ref_count = _count_bookmark_visual_refs(data)
            if ref_count == 0:
                stubs += 1
                disp = (data.get("displayName") if isinstance(data, dict) else None) \
                       or os.path.basename(fpath)
                log(f"STUB BOOKMARK: '{disp}' has 0 visualContainer refs — "
                    f"buttons targeting it will appear to do nothing",
                    "WARN", summary=True)
    if checked:
        log(f"Validated {checked} bookmark file(s): "
            f"{orphans} orphan(s), {stubs} stub(s)",
            "INFO", summary=True)

def validate_sync_slicer_groups(dst_report: str) -> None:
    """
    Sync slicers are paired across pages by a shared group-name string
    stored inside each slicer visual.json. Power BI's own docs describe
    this mechanism: give two slicer visuals the same group name and
    selections propagate between them.
 
    When merged pages come from different sources, it's possible for
    one half of a sync pair to be lost — the winning copy of page A
    keeps its slicer, but the winning copy of page B was replaced with
    a version that doesn't have a matching slicer anymore. From Power
    BI's perspective nothing is "broken": the slicer is still there,
    just no longer synced. The user only notices when they click it
    and nothing else moves.
 
    Rather than attempt a rescue (which would require laying out a new
    slicer on the losing page, something only the designer can decide),
    this validator just WARNS when a group name has exactly one member
    so the developer can fix it manually.
 
    Strategy:
      1. Walk every visual.json under pages/.../visuals/.
      2. Heuristically extract any "groupName" / "syncGroupName" /
         "$syncGroup" string property anywhere in its JSON tree.
      3. Tally members per group → flag singletons.
 
    The heuristic is schema-tolerant on purpose: PBIR's visual.json
    structure has evolved through schema versions 1.0 → 1.4 and the
    exact path to the sync group has shifted. A single key-name match
    anywhere in the tree gives us stable detection across versions.
    """
    pages_dir = os.path.join(dst_report, "definition", "pages")
    if not os.path.isdir(pages_dir):
        return
 
    # Key names that MIGHT hold a sync group identifier. Each of these
    # has appeared in a real schema version at least once. Any string
    # value under one of these keys is treated as a group identifier.
    SYNC_KEYS = {
        "groupName",       # most common
        "syncGroupName",
        "$syncGroup",
        "syncGroup",
    }
 
    # groupName → list of (page_display, visual_id)
    members: dict = {}
 
    def _walk(node, hits: list) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if (k in SYNC_KEYS
                        and isinstance(v, str) and v.strip()):
                    hits.append(v.strip())
                else:
                    _walk(v, hits)
        elif isinstance(node, list):
            for item in node:
                _walk(item, hits)
 
    scanned = 0
 
    for folder in sorted(os.listdir(pages_dir)):
        page_path = os.path.join(pages_dir, folder)
        if not os.path.isdir(page_path):
            continue
 
        # Friendly page name for the log
        page_display = folder
        pj = os.path.join(page_path, "page.json")
        if os.path.exists(pj):
            try:
                with open(pj, encoding="utf-8") as f:
                    page_display = (json.load(f) or {}).get(
                        "displayName", folder)
            except (json.JSONDecodeError, OSError):
                pass
 
        visuals_dir = os.path.join(page_path, "visuals")
        if not os.path.isdir(visuals_dir):
            continue
 
        for vis_id in sorted(os.listdir(visuals_dir)):
            vis_path = os.path.join(visuals_dir, vis_id)
            vj_path  = os.path.join(vis_path, "visual.json")
            if not os.path.exists(vj_path):
                continue
 
            try:
                with open(vj_path, encoding="utf-8") as f:
                    vdata = json.load(f)
            except (json.JSONDecodeError, OSError):
                continue
 
            scanned += 1
            hits: list = []
            _walk(vdata, hits)
 
            # Dedupe inside one visual — a single slicer with the same
            # group listed twice shouldn't be counted as two members.
            for group in set(hits):
                members.setdefault(group, []).append(
                    (page_display, vis_id))
 
    if not members:
        return
 
    singletons = {g: m for g, m in members.items() if len(m) == 1}
    healthy    = len(members) - len(singletons)
 
    for group, mlist in sorted(singletons.items()):
        page_display, vis_id = mlist[0]
        log(f"ORPHAN SYNC GROUP: '{group}' has only ONE slicer left "
            f"(visual '{vis_id}' on page '{page_display}') — the paired "
            f"slicer on another page was likely lost during page-owner "
            f"resolution; add it back manually or re-sync after merge",
            "WARN", summary=True)
 
    if scanned:
        log(f"Sync-slicer validation: scanned {scanned} visual(s), "
            f"found {len(members)} sync group(s) "
            f"({healthy} healthy, {len(singletons)} orphaned)",
            "INFO", summary=True)
        
def detect_duplicate_displayname_pages(dst_report: str) -> None:
    pages_dir = os.path.join(dst_report, "definition", "pages")
    if not os.path.exists(pages_dir):
        return
    by_name: dict = {}
    for page_folder in sorted(os.listdir(pages_dir)):
        page_path = os.path.join(pages_dir, page_folder)
        if not os.path.isdir(page_path):
            continue
        pj      = os.path.join(page_path, "page.json")
        display = page_folder
        if os.path.exists(pj):
            try:
                with open(pj, encoding="utf-8") as f:
                    display = (json.load(f) or {}).get("displayName", page_folder)
            except (json.JSONDecodeError, OSError):
                pass
        by_name.setdefault(display, []).append(page_folder)
    for display, folders in by_name.items():
        if len(folders) > 1:
            log(f"DUPLICATE PAGE NAME: '{display}' appears in {len(folders)} "
                f"folders: {', '.join(folders)} — Power BI will show duplicate tabs",
                "WARN", summary=True)


def validate_image_registrations(dst_report: str) -> None:
    """
    Post-merge sanity check: warn if any files in RegisteredResources/ are
    still missing from report.json (should never happen after v4.0, but
    good to confirm and log).
    """
    reg_dir = os.path.join(dst_report, "StaticResources", "RegisteredResources")
    rj_path = os.path.join(dst_report, "definition", "report.json")
    if not os.path.isdir(reg_dir) or not os.path.exists(rj_path):
        return

    disk_files = {
        f for f in os.listdir(reg_dir)
        if os.path.isfile(os.path.join(reg_dir, f))
    }
    if not disk_files:
        return

    try:
        with open(rj_path, encoding="utf-8") as f:
            report_data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return

    registered = set()
    for pkg in (report_data.get("resourcePackages") or []):
        if isinstance(pkg, dict) and pkg.get("name") == "RegisteredResources":
            for item in (pkg.get("items") or []):
                if isinstance(item, dict) and item.get("name"):
                    registered.add(item["name"])

    unregistered = disk_files - registered
    if unregistered:
        for fname in sorted(unregistered):
            log(f"IMAGE VALIDATION: '{fname}' is on disk but NOT in report.json "
                f"— this should not happen in v4.0, please report this bug",
                "WARN", summary=True)
    else:
        log(f"Image validation: all {len(disk_files)} file(s) correctly registered ✓",
            "OK", summary=True)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main() -> None:
    global _TIMESTAMPS, _SHOW_DIFF, _WORKERS

    parser = argparse.ArgumentParser(
        description="Power BI PBIR Auto-Merger v4.1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pbi_merge.py "C:\\BI Files"
  python pbi_merge.py "C:\\BI Files" --base "Person_A BI"
  python pbi_merge.py "C:\\BI Files" --only "Person_B BI"
  python pbi_merge.py "C:\\BI Files" --timestamps --show-diff
        """
    )
    parser.add_argument("folder")
    parser.add_argument("--base",       default=None)
    parser.add_argument("--only",       default=None)
    parser.add_argument("--workers",    type=int, default=1)
    parser.add_argument("--timestamps", action="store_true")
    parser.add_argument("--show-diff",  action="store_true")
    args = parser.parse_args()

    _TIMESTAMPS = args.timestamps
    _SHOW_DIFF  = args.show_diff
    if args.workers > 1:
        log("workers > 1 forced to 1: model-wide measure dedup needs "
            "sequential merging", "WARN")
    _WORKERS = 1

    parent = args.folder.strip('"').strip("'")
    if not os.path.exists(parent):
        log(f"Folder not found: {parent}", "ERROR")
        sys.exit(1)

    start = datetime.now()

    print()
    print("=" * 55)
    print("  Power BI PBIR Auto-Merger — v4.1")
    print("=" * 55)
    print()

    log("Scanning for PBIR projects...", "SECTION", summary=True)
    try:
        projects = find_projects(parent, args.base, args.only)
    except ValueError as e:
        log(str(e), "ERROR")
        sys.exit(1)
    print()

    if len(projects) < 2:
        log("Need at least 2 PBIR projects to merge!", "ERROR")
        sys.exit(1)

    log(f"Found {len(projects)} projects to merge", "INFO", summary=True)
    print()

    merged_folder = os.path.join(parent, OUTPUT_FOLDER)
    if os.path.abspath(merged_folder) == os.path.abspath(parent):
        log("SAFETY CHECK: output folder == input folder — aborting!", "ERROR")
        sys.exit(1)

    if os.path.exists(merged_folder):
        log("Removing old _MERGED folder...", "WARN")
        try:
            safe_rmtree(merged_folder)
        except OSError as e:
            log(f"Could not remove _MERGED: {e}", "ERROR")
            sys.exit(1)

    os.makedirs(merged_folder)

    base      = projects[0]
    remaining = projects[1:]

    dst_report = os.path.join(merged_folder, os.path.basename(base["report"]))
    dst_model  = os.path.join(merged_folder, os.path.basename(base["model"]))

    log(f"Base project: '{base['name']}'", "SECTION", summary=True)
    try:
        safe_copytree(base["report"], dst_report)
        safe_copytree(base["model"],  dst_model)
    except OSError as e:
        log(f"Could not copy base project: {e}", "ERROR")
        sys.exit(1)

    if base["pbip"]:
        try:
            safe_copy2(
                base["pbip"],
                os.path.join(merged_folder, os.path.basename(base["pbip"]))
            )
        except OSError as e:
            log(f"Could not copy .pbip: {e}", "WARN")

    log(f"'{base['name']}' copied as base", "OK", summary=True)

    # ── Pre-clean base model ───────────────────────────────────
    log("Pre-cleaning base for cross-file measure + column duplicates...", "SECTION")
    preclean_base_global_dupes(dst_model)
    global_measures, global_columns = build_global_measure_index(dst_model)
    log(f"Global measure index: {len(global_measures)} unique measures in base",
        "OK", summary=True)
    log(f"Global column index:  {len(global_columns)} unique calculated columns in base",
        "OK", summary=True)
    print()

    # ── Page ownership resolved once across ALL projects ──────
    log("Resolving page ownership across all projects...", "SECTION", summary=True)
    merge_all_pages(base, remaining, dst_report)
    print()

    # ── Per-project merge ──────────────────────────────────────
    for proj in remaining:
        merge_one_project(proj, dst_report, dst_model,
                          global_measures, global_columns)

    # ── v4.0: Rebuild resourcePackages from disk scan ─────────
    print()
    log("Rebuilding image registrations from disk scan (v4.0)...",
        "SECTION", summary=True)
    rebuild_registered_resources_package(dst_report, projects)

    # ── Union publicCustomVisuals across all source projects ──
    print()
    log("Unioning publicCustomVisuals across source projects...",
        "SECTION", summary=True)
    union_public_custom_visuals(dst_report, projects)

    # ── Post-merge validation ──────────────────────────────────
    print()
    log("Post-merge validation...", "SECTION")
    detect_duplicate_displayname_pages(dst_report)
    validate_bookmarks_against_pages(dst_report)
    validate_image_registrations(dst_report)   # v4.0: confirm all images registered
    validate_sync_slicer_groups(dst_report)    # v4.2: flag orphaned sync slicers

    elapsed = (datetime.now() - start).total_seconds()
    print()
    print("=" * 55)

    write_summary(merged_folder)

    if ERRORS_OCCURRED:
        log(f"FINISHED WITH {len(ERRORS_OCCURRED)} ERROR(S)  ({elapsed:.1f}s)",
            "ERROR")
        for err in ERRORS_OCCURRED:
            log(f"  - {err}", "ERROR")
        print("=" * 55)
        sys.exit(1)
    else:
        log(f"MERGE COMPLETE — ALL OK!  ({elapsed:.1f}s)", "OK", summary=True)
        log(f"Output: {merged_folder}", "OK", summary=True)
        log(f"Final measure count (model-wide):           {len(global_measures)}",
            "OK", summary=True)
        log(f"Final calc-column count (model-wide, v4.1): {len(global_columns)}",
            "OK", summary=True)
        log("Open the .pbip file inside _MERGED in Power BI Desktop",
            "OK", summary=True)
        print("=" * 55)
        print()
        sys.exit(0)


if __name__ == "__main__":
    main()