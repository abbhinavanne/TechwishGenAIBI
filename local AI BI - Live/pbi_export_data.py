r"""
Power BI PBIX — Table Data Exporter   v1.0
=============================================

Extracts the DATA ROWS of every table from a .pbix file to CSV or XLSX.

This works because a .pbix file contains a compressed Vertipaq cache of
all imported-mode table data — the snapshot that was live the last time
the file was saved in Power BI Desktop. This tool reads that cache
offline; it does NOT need SQL Server credentials or a live connection.

Use cases:
  - "Here's last month's saved .pbix, give me the rows as an Excel file"
  - Data handover to someone without Power BI access
  - Audit trail / regulatory snapshot of the model's state at save-time
  - Input to a downstream data pipeline

Platform limitation:
  This tool requires `pbi-tools` (NOT `pbi-tools.core`). Data extraction
  uses Microsoft Analysis Services which is Windows-only. Linux and Mac
  cannot extract PBIX data regardless of tooling. Run this on the Windows
  self-hosted runner that also handles PBIP→PBIX packaging.

Format support:
  --format csv     one .csv per table, written to the output folder
  --format xlsx    single .xlsx workbook, one sheet per table
                   (tables exceeding Excel's 1,048,576-row limit are
                    split across sequentially-numbered sheets)
  --format both    writes CSVs AND a workbook (same output folder)

Filters:
  --tables "Sales" "Date"  (case-insensitive; match original table name)
  --exclude "DateTable"    (skip specific tables — useful for calculated
                            tables you don't want in the export)

What gets exported:
  - Imported-mode tables: full row data (from Vertipaq cache)
  - Calculated tables:    computed row data as of last save
  - DirectQuery tables:   typically EMPTY — DQ tables pass through to
                          the source at query time and don't cache rows.
                          If you need DQ data, you need a live connection
                          (not this tool).
  - Composite models:     mixed; imported portions export, DQ portions
                          are empty.

What does NOT get exported:
  - Measures:        not exported — they're computed, not stored.
                     Use pbi_export.py for measure DAX/metadata.
  - Visuals / report layout: not exported — use pbi_export.py for that.
  - Row-level security rules: not exported.

Usage:
  # Basic: every table to CSVs
  python pbi_export_data.py Hospital.pbix --format csv -o ./data/

  # Single Excel workbook
  python pbi_export_data.py Hospital.pbix --format xlsx -o Hospital_data.xlsx

  # Both formats, filtered
  python pbi_export_data.py Hospital.pbix --format both -o ./data/ \
      --tables "Dim Branch" "Fact Visit"

  # Custom date format for date/time columns
  python pbi_export_data.py Hospital.pbix --format csv -o ./data/ \
      --date-format "yyyy-MM-dd"

Exit codes:
  0   success
  1   usage / argument error
  2   pbi-tools not found (Windows-only, NOT pbi-tools.core)
  3   PBIX file invalid or has no exportable data
  4   unexpected runtime error
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple

if sys.version_info < (3, 8):
    print("[ERR] Python 3.8 or higher is required.")
    sys.exit(1)


VERSION = "1.0"

# IMPORTANT: data export requires the full Windows-only pbi-tools build.
# pbi-tools.core does NOT support export-data because it has no AS backend.
# If the user happens to have both installed, prefer pbi-tools.
_PBI_TOOLS_CANDIDATES = ("pbi-tools", "pbi-tools.exe")

# Excel's hard limits.
_XLSX_MAX_ROWS = 1_048_576        # including the header row
_XLSX_MAX_SHEET_NAME_LEN = 31
_XLSX_SHEET_NAME_INVALID = re.compile(r"[\[\]\*\?/\\:]")


# ── Logging ──────────────────────────────────────────────────────────────

LOG_LINES: List[str] = []

_TAG = {
    "INFO":    "   ",
    "OK":      " OK",
    "SKIP":    " --",
    "WARN":    " !!",
    "ERROR":   "ERR",
    "SECTION": ">>>",
}


def log(msg: str, level: str = "INFO") -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{_TAG.get(level, '   ')}] {ts}  {msg}"
    print(line)
    LOG_LINES.append(line)


# ── pbi-tools discovery ─────────────────────────────────────────────────

def find_pbi_tools() -> Optional[str]:
    """Locate the full pbi-tools binary. Returns invocation name or None."""
    for candidate in _PBI_TOOLS_CANDIDATES:
        found = shutil.which(candidate)
        if found:
            return candidate
    return None


# ── Export via pbi-tools ─────────────────────────────────────────────────

def run_export(binary: str, pbix_path: str, out_dir: str,
               date_format: Optional[str]) -> Tuple[bool, Optional[str]]:
    """Invoke pbi-tools export-data. Writes one .csv per table into out_dir.

    Returns (success, error_message).
    """
    os.makedirs(out_dir, exist_ok=True)

    cmd = [
        binary, "export-data",
        "-pbixPath", pbix_path,
        "-outPath", out_dir,
    ]
    if date_format:
        cmd.extend(["-dateTimeFormat", date_format])

    log(f"Running: {' '.join(cmd)}", "INFO")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3600,  # 1 hour — big models can take a while
        )
    except subprocess.TimeoutExpired:
        return False, "pbi-tools export-data timed out after 1 hour"
    except (subprocess.SubprocessError, OSError) as e:
        return False, f"could not invoke pbi-tools: {e}"

    if result.returncode != 0:
        tail = (result.stdout or "").strip().splitlines()[-15:]
        err_tail = (result.stderr or "").strip().splitlines()[-15:]
        combined = "\n        ".join(tail + err_tail)
        return False, f"pbi-tools exited with code {result.returncode}:\n        {combined}"

    # Verify at least one CSV was produced.
    csvs = [f for f in os.listdir(out_dir) if f.lower().endswith(".csv")]
    if not csvs:
        return False, "pbi-tools produced no CSV files. The PBIX may have no imported-mode tables, or the model is Direct Lake / DirectQuery-only."

    log(f"Export produced {len(csvs)} CSV file(s)", "OK")
    return True, None


# ── Table filtering ──────────────────────────────────────────────────────

def list_exported_tables(csv_dir: str) -> List[Tuple[str, str]]:
    """Return [(table_name, csv_path), ...] sorted by table name."""
    out: List[Tuple[str, str]] = []
    for fname in sorted(os.listdir(csv_dir)):
        if not fname.lower().endswith(".csv"):
            continue
        # pbi-tools writes one file per table, using the table name as
        # the filename. Strip the extension to recover the table name.
        name = os.path.splitext(fname)[0]
        out.append((name, os.path.join(csv_dir, fname)))
    return out


def apply_filters(tables: List[Tuple[str, str]],
                  include: Optional[List[str]],
                  exclude: List[str]) -> List[Tuple[str, str]]:
    if include is not None:
        incl_lower = {t.lower() for t in include}
        tables = [(n, p) for n, p in tables if n.lower() in incl_lower]
    if exclude:
        excl_lower = {t.lower() for t in exclude}
        tables = [(n, p) for n, p in tables if n.lower() not in excl_lower]
    return tables


# ── Sheet naming ─────────────────────────────────────────────────────────

def sanitize_sheet_name(name: str, used: Dict[str, int]) -> str:
    """Return an Excel-safe unique sheet name.

    Excel rules:
      - 31 char max
      - cannot contain []*?/\\:
      - cannot start or end with apostrophe
      - must be unique per workbook
    """
    cleaned = _XLSX_SHEET_NAME_INVALID.sub("_", name).strip().strip("'")
    if not cleaned:
        cleaned = "Sheet"
    if len(cleaned) > _XLSX_MAX_SHEET_NAME_LEN:
        cleaned = cleaned[:_XLSX_MAX_SHEET_NAME_LEN]

    base = cleaned
    i = used.get(base.lower(), 0)
    while True:
        if i == 0:
            candidate = base
        else:
            # Keep the suffix visible: trim base then append "_N"
            suffix = f"_{i}"
            candidate = base[:_XLSX_MAX_SHEET_NAME_LEN - len(suffix)] + suffix
        if candidate.lower() not in used:
            used[candidate.lower()] = 1
            used[base.lower()] = i + 1
            return candidate
        i += 1


# ── CSV → XLSX conversion ───────────────────────────────────────────────

def _coerce_cell(v: str):
    """Coerce a CSV string cell to a numeric type when it cleanly represents
    one. Falls back to the original string. This matters for XLSX so Excel
    treats numbers as sortable/chartable numbers instead of text.

    We're deliberately conservative: only pure int/float forms, no dates,
    no scientific notation that could accidentally eat an ID like '1E5'.
    """
    if v is None or v == "":
        return v
    # Pure integer
    if v.lstrip("-").isdigit():
        try:
            return int(v)
        except ValueError:
            return v
    # Simple decimal (one dot, digits on both sides)
    if v.count(".") == 1:
        left, right = v.split(".")
        left_core = left.lstrip("-")
        if left_core.isdigit() and right.isdigit():
            try:
                return float(v)
            except ValueError:
                return v
    return v


def csv_to_xlsx(tables: List[Tuple[str, str]], out_path: str) -> int:
    """Convert a set of table CSVs into a single .xlsx workbook.

    Returns total row count written (sum across all sheets, excluding
    header rows).
    """
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment
        from openpyxl.utils import get_column_letter
    except ImportError:
        log("openpyxl is required for --format xlsx. Install with: "
            "pip install openpyxl", "ERROR")
        raise

    wb = Workbook(write_only=True)  # streaming: required for large data
    used_sheet_names: Dict[str, int] = {}
    total_rows = 0

    # Styling for header rows (write_only mode limits styling options;
    # we apply font/fill to the header cells explicitly).
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill("solid", start_color="1F4E78")

    for table_name, csv_path in tables:
        base_sheet = sanitize_sheet_name(table_name, used_sheet_names)
        log(f"  {table_name:40s} → sheet '{base_sheet}'", "INFO")

        part_idx = 1
        rows_in_current_part = 1          # reserve 1 for header
        ws = wb.create_sheet(title=base_sheet)
        header_written = False
        header: Optional[List[str]] = None

        def write_header(sheet):
            from openpyxl.cell.cell import WriteOnlyCell
            cells = []
            for col in header:
                c = WriteOnlyCell(sheet, value=col)
                c.font = header_font
                c.fill = header_fill
                cells.append(c)
            sheet.append(cells)

        try:
            with open(csv_path, encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f)
                for row in reader:
                    if not header_written:
                        header = row
                        write_header(ws)
                        header_written = True
                        continue
                    if rows_in_current_part >= _XLSX_MAX_ROWS:
                        # Start a new part sheet. Excel hard cap reached.
                        part_idx += 1
                        part_name = sanitize_sheet_name(
                            f"{table_name}_part{part_idx}", used_sheet_names
                        )
                        log(f"    {table_name}: exceeds Excel 1,048,576 "
                            f"row limit — splitting to sheet '{part_name}'",
                            "WARN")
                        ws = wb.create_sheet(title=part_name)
                        write_header(ws)
                        rows_in_current_part = 1
                    ws.append([_coerce_cell(x) for x in row])
                    rows_in_current_part += 1
                    total_rows += 1
        except OSError as e:
            log(f"Could not read {csv_path}: {e}", "ERROR")
            continue

    # Atomic save via tmp path.
    tmp = out_path + ".tmp"
    try:
        wb.save(tmp)
        os.replace(tmp, out_path)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise

    return total_rows


# ── Copy CSVs to final location ──────────────────────────────────────────

def copy_csvs(tables: List[Tuple[str, str]], dest_dir: str) -> int:
    """Copy filtered CSVs to dest_dir. Returns number of files copied."""
    os.makedirs(dest_dir, exist_ok=True)
    n = 0
    for table_name, src in tables:
        dst = os.path.join(dest_dir, os.path.basename(src))
        shutil.copy2(src, dst)
        n += 1
    return n


# ── CLI ──────────────────────────────────────────────────────────────────

def parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=f"Power BI PBIX Table Data Exporter v{VERSION}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Extracts data ROWS from a .pbix. Requires pbi-tools on Windows.",
    )
    p.add_argument("pbix_path",
                   help="Path to the .pbix file to export from")
    p.add_argument("--output", "-o", required=True,
                   help="Output path: folder for csv/both, file for xlsx")
    p.add_argument("--format",
                   choices=("csv", "xlsx", "both"),
                   default="xlsx",
                   help="Output format (default: xlsx)")
    p.add_argument("--tables",
                   nargs="+",
                   help="Only export these tables (case-insensitive)")
    p.add_argument("--exclude",
                   nargs="+",
                   default=[],
                   help="Skip these tables")
    p.add_argument("--date-format",
                   help="Date format for date/time columns "
                        "(default is pbi-tools default; try 'yyyy-MM-dd' "
                        "or 'yyyy-MM-dd HH:mm:ss')")
    p.add_argument("--log-file",
                   help="Write the full log to this path after the run")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])

    log(f"PBIX Table Data Exporter v{VERSION}", "SECTION")

    # Validate inputs.
    pbix_path = os.path.abspath(args.pbix_path)
    if not os.path.isfile(pbix_path):
        log(f"PBIX file not found: {pbix_path}", "ERROR")
        return 1
    if not pbix_path.lower().endswith(".pbix"):
        log(f"Input must be a .pbix file: {pbix_path}", "ERROR")
        return 1

    binary = find_pbi_tools()
    if not binary:
        log("pbi-tools not found on PATH.", "ERROR")
        log("Data extraction needs the full Windows pbi-tools build "
            "(NOT pbi-tools.core, which can't read PBIX data on Linux).",
            "ERROR")
        log("Install from: https://github.com/pbi-tools/pbi-tools/releases",
            "ERROR")
        _flush_log(args.log_file)
        return 2
    log(f"Using: {binary}", "OK")

    # Extract CSVs into a staging folder. pbi-tools writes all tables
    # so we can't filter at the tool level — we filter afterwards when
    # copying / converting.
    with tempfile.TemporaryDirectory(prefix="pbix_export_") as staging:
        ok, err = run_export(binary, pbix_path, staging, args.date_format)
        if not ok:
            log(f"Export failed: {err}", "ERROR")
            _flush_log(args.log_file)
            return 3

        all_tables = list_exported_tables(staging)
        log(f"Tables found in PBIX: {len(all_tables)}", "OK")
        for name, path in all_tables:
            size = os.path.getsize(path)
            log(f"  {name:40s} {size:>12,} bytes", "INFO")

        filtered = apply_filters(all_tables,
                                 include=args.tables,
                                 exclude=args.exclude)
        if not filtered:
            log("No tables to export after applying filters.", "WARN")
            _flush_log(args.log_file)
            return 3

        if len(filtered) != len(all_tables):
            log(f"After filters: {len(filtered)} of {len(all_tables)} "
                f"table(s) will be exported", "INFO")

        # Dispatch by format.
        fmt = args.format
        out = os.path.abspath(args.output)

        try:
            if fmt in ("csv", "both"):
                if fmt == "both" and out.lower().endswith(".xlsx"):
                    # User passed a .xlsx path but asked for both — derive
                    # a sibling folder for CSVs.
                    csv_dir = os.path.splitext(out)[0] + "_csvs"
                else:
                    csv_dir = out
                n = copy_csvs(filtered, csv_dir)
                log(f"Wrote {n} CSV file(s) to: {csv_dir}", "OK")

            if fmt in ("xlsx", "both"):
                if fmt == "xlsx":
                    xlsx_path = out
                    if not xlsx_path.lower().endswith(".xlsx"):
                        # Treat as folder: write <folder>/export.xlsx
                        os.makedirs(xlsx_path, exist_ok=True)
                        xlsx_path = os.path.join(xlsx_path, "export.xlsx")
                else:
                    # both: if user passed a folder, write export.xlsx inside
                    if out.lower().endswith(".xlsx"):
                        xlsx_path = out
                    else:
                        os.makedirs(out, exist_ok=True)
                        xlsx_path = os.path.join(out, "export.xlsx")
                os.makedirs(os.path.dirname(xlsx_path) or ".", exist_ok=True)
                total = csv_to_xlsx(filtered, xlsx_path)
                log(f"Wrote {total:,} data row(s) to: {xlsx_path}", "OK")

        except ImportError:
            _flush_log(args.log_file)
            return 4
        except Exception as e:
            log(f"Output write failed: {e}", "ERROR")
            _flush_log(args.log_file)
            return 4

    log("Done.", "SECTION")
    _flush_log(args.log_file)
    return 0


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
