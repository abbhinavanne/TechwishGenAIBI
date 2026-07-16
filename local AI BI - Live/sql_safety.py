"""
sql_safety.py — SQL validation guard for LLM-generated queries  v1.0
======================================================================
Used by dax_validator.validate_dax to ensure that SQL produced by the
LLM is a SINGLE READ-ONLY SELECT statement before it is executed
against a live database.

Why this exists
---------------
The LLM is prompted to return SELECT-only SQL, but:
  - LLMs are non-deterministic and occasionally produce DDL/DML.
  - Prompt injection through user-controlled text (table names,
    measure descriptions in PBIP files) can deliberately steer the
    LLM into generating destructive SQL.
  - The "polite ask in the system prompt" pattern is not a
    security boundary.

This module is the structural guard that sits between the LLM
output and execute_query(). It refuses anything that is not a
single SELECT (or WITH ... SELECT) statement.

Usage
-----
    from sql_safety import assert_select_only, SqlSafetyError
    try:
        assert_select_only(llm_sql)
    except SqlSafetyError as e:
        # Refuse — do NOT execute
        raise

Defence in depth
----------------
This guard is one layer. Production deployments should ALSO:
  - Connect with a read-only database role (no INSERT/UPDATE/DELETE
    privileges granted to the user the connection runs as).
  - Set a query timeout on the database session.
  - Cap returned rows (already done via execute_query max_rows).
"""
from __future__ import annotations

import re
from typing import List


class SqlSafetyError(ValueError):
    """Raised when SQL fails the safety check."""


# Keywords that, if they appear OUTSIDE a string literal or comment,
# indicate the statement is not a pure read-only SELECT.
# UPPER-CASE; matched case-insensitively as whole words.
_FORBIDDEN_KEYWORDS = frozenset({
    "INSERT", "UPDATE", "DELETE", "MERGE", "UPSERT", "REPLACE",
    "DROP", "TRUNCATE", "ALTER", "CREATE", "RENAME",
    "GRANT", "REVOKE",
    "CALL", "EXEC", "EXECUTE",
    "COPY", "LOAD", "UNLOAD", "PUT", "GET",          # bulk loaders
    "ATTACH", "DETACH",
    "VACUUM", "ANALYZE", "REINDEX", "CLUSTER",
    "BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT",
    "SET",                                            # SET TIMEZONE etc.
    "USE",                                            # USE DATABASE
    "SHUTDOWN",
    # SQL Server / Sybase
    "BACKUP", "RESTORE", "BULK", "OPENROWSET", "OPENQUERY", "OPENDATASOURCE",
    "XP_CMDSHELL", "SP_EXECUTESQL",
    # PostgreSQL / generic
    "DO",                                             # DO $$ ... $$ blocks
    "LISTEN", "NOTIFY", "UNLISTEN",
    "DISCARD", "LOCK",
})

_RE_IDENT_OR_NUMBER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")


def _strip_strings_and_comments(sql: str) -> str:
    """
    Remove string literals and comments so keyword matching doesn't trip
    on legitimate appearances inside quoted text. Returns a string with
    the same length-ish structure, with strings/comments replaced by
    spaces (preserves identifier word-boundaries).

    Handles:
      - Single-quoted strings with '' escape
      - Double-quoted identifiers (kept — they're identifiers, not strings)
      - Bracket-quoted SQL Server identifiers [Like This] (kept)
      - Backtick-quoted MySQL/Databricks identifiers (kept)
      - Line comments (-- ... \\n)
      - Block comments (/* ... */) including nested
      - Dollar-quoted strings ($$ ... $$ and $tag$ ... $tag$) — Postgres
    """
    out: List[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        # Line comment
        if ch == "-" and nxt == "-":
            while i < n and sql[i] != "\n":
                out.append(" ")
                i += 1
            continue

        # Block comment (with nesting support — Postgres / SQL Server)
        if ch == "/" and nxt == "*":
            depth = 1
            out.append("  ")
            i += 2
            while i < n and depth > 0:
                if sql[i] == "/" and i + 1 < n and sql[i + 1] == "*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif sql[i] == "*" and i + 1 < n and sql[i + 1] == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    out.append(" " if sql[i] != "\n" else "\n")
                    i += 1
            continue

        # Single-quoted string literal (with '' escape)
        if ch == "'":
            out.append(" ")
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        # Escaped quote — skip both
                        out.append("  ")
                        i += 2
                        continue
                    out.append(" ")
                    i += 1
                    break
                out.append(" " if sql[i] != "\n" else "\n")
                i += 1
            continue

        # Dollar-quoted string ($tag$ ... $tag$ or $$ ... $$) — Postgres
        if ch == "$":
            # Find tag end
            tag_end = i + 1
            while tag_end < n and (sql[tag_end].isalnum() or sql[tag_end] == "_"):
                tag_end += 1
            if tag_end < n and sql[tag_end] == "$":
                tag = sql[i:tag_end + 1]
                close_idx = sql.find(tag, tag_end + 1)
                if close_idx == -1:
                    # Unterminated — treat rest as string (defensive)
                    out.append(" " * (n - i))
                    i = n
                else:
                    out.append(" " * (close_idx + len(tag) - i))
                    i = close_idx + len(tag)
                continue

        # Identifier delimiters — keep them so identifiers stay matchable.
        # We DON'T treat the contents as forbidden-keyword candidates because
        # _scan_keywords below works on bare identifiers only.
        if ch in ('"', "[", "`"):
            close = {'"': '"', "[": "]", "`": "`"}[ch]
            out.append(ch)
            i += 1
            while i < n and sql[i] != close:
                out.append(sql[i])
                i += 1
            if i < n:
                out.append(sql[i])
                i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _strip_quoted_identifiers(sql: str) -> str:
    """
    Replace quoted identifiers ("foo", [foo], `foo`) with spaces so
    forbidden-keyword scanning operates ONLY on bare tokens.

    This means a column literally named `[INSERT INTO]` won't trip the guard.
    It also means we don't need to guess SQL dialect — every dialect's
    identifier quotes are handled.
    """
    out: List[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch in ('"', "[", "`"):
            close = {'"': '"', "[": "]", "`": "`"}[ch]
            out.append(" ")
            i += 1
            while i < n and sql[i] != close:
                out.append(" " if sql[i] != "\n" else "\n")
                i += 1
            if i < n:
                out.append(" ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _split_top_level_statements(sql: str) -> List[str]:
    """
    Split on top-level semicolons (semicolons outside strings/comments).
    Operates on the already-stripped SQL.

    Returns list of non-empty statements, with trailing whitespace trimmed.
    """
    parts = []
    buf: List[str] = []
    for ch in sql:
        if ch == ";":
            stmt = "".join(buf).strip()
            if stmt:
                parts.append(stmt)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _first_keyword(stmt: str) -> str:
    """Return the first SQL keyword in the statement, uppercased. Skips
    leading whitespace and comments-already-stripped."""
    m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)", stmt)
    return m.group(1).upper() if m else ""


def _scan_keywords(stmt: str) -> set:
    """Return the set of bare-identifier-position keywords in stmt, uppercased."""
    return {tok.upper() for tok in _RE_IDENT_OR_NUMBER.findall(stmt)
            if not tok[0].isdigit()}


def assert_select_only(sql: str) -> None:
    """
    Verify that `sql` consists of a single SELECT (or WITH ... SELECT)
    statement with no DDL/DML/transactional/system keywords.

    Raises SqlSafetyError with a descriptive message on any violation.
    """
    if not isinstance(sql, str):
        raise SqlSafetyError(f"SQL must be a string, got {type(sql).__name__}")
    if not sql.strip():
        raise SqlSafetyError("Empty SQL")

    # Strip strings, comments, then quoted identifiers, in that order.
    stripped = _strip_strings_and_comments(sql)
    bare     = _strip_quoted_identifiers(stripped)

    # Split on top-level semicolons; reject multi-statement.
    statements = _split_top_level_statements(bare)
    if len(statements) == 0:
        raise SqlSafetyError("No statement found after stripping comments")
    if len(statements) > 1:
        raise SqlSafetyError(
            f"Multiple statements not allowed (found {len(statements)}). "
            "Only a single SELECT is permitted."
        )

    stmt = statements[0]

    # First keyword must be SELECT or WITH.
    first = _first_keyword(stmt)
    if first not in ("SELECT", "WITH"):
        raise SqlSafetyError(
            f"Only SELECT statements are allowed; got {first or '(unknown)'}. "
            "DDL, DML, and procedural statements are forbidden."
        )

    # If WITH, ensure the body terminates in SELECT, not INSERT/UPDATE/DELETE/MERGE.
    # Postgres et al. allow "WITH ... INSERT", which we must reject.
    if first == "WITH":
        # Find the LAST top-level keyword that is one of SELECT/INSERT/UPDATE/DELETE/MERGE
        keywords_in_order = re.findall(
            r"\b(SELECT|INSERT|UPDATE|DELETE|MERGE|UPSERT|REPLACE)\b",
            stmt, re.IGNORECASE,
        )
        if not keywords_in_order:
            raise SqlSafetyError("WITH clause has no terminating statement")
        # The terminating statement is the LAST such keyword.
        terminator = keywords_in_order[-1].upper()
        if terminator != "SELECT":
            raise SqlSafetyError(
                f"WITH ... {terminator} is not allowed. WITH must terminate in SELECT."
            )

    # Forbidden keyword scan over bare tokens.
    keywords = _scan_keywords(stmt)
    hits = keywords & _FORBIDDEN_KEYWORDS
    # SELECT itself is not forbidden, and WITH is allowed as the leader.
    # We already special-cased the WITH terminator above.
    hits.discard("SELECT")
    if first == "WITH":
        # WITH is allowed at the top; "SELECT" inside CTEs is allowed.
        pass

    if hits:
        raise SqlSafetyError(
            f"Forbidden keyword(s) found: {sorted(hits)}. "
            "Only read-only SELECT is permitted."
        )

    # Belt-and-suspenders: SELECT ... INTO is not allowed.
    # Three forms to catch:
    #   - SELECT ... INTO new_table FROM ...        (SQL Server: creates table)
    #   - SELECT ... INTO OUTFILE '/path'           (MySQL: writes file)
    #   - SELECT ... INTO DUMPFILE '/path'          (MySQL: writes file)
    # Each is a SELECT with a side effect, which the keyword scan above
    # does not catch on its own.
    if re.search(r"\bINTO\s+\w", stmt, re.IGNORECASE):
        raise SqlSafetyError(
            "SELECT ... INTO is not allowed. "
            "INTO new_table creates a table; INTO OUTFILE/DUMPFILE writes to disk."
        )
