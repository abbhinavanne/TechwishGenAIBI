"""
db_connector.py  —  Live Database Connector  v2.0
===================================================
Handles connections to SQL Server, Snowflake (SSO + Password), and Databricks.
Exposes a uniform interface: connect → get_schemas → get_tables_and_columns → execute_query.

All credential handling is in-memory only; nothing is written to disk.
Passwords are never logged.

CHANGELOG v2.0 (vs v1.0)
------------------------
  FIX 1.1 — SQL INJECTION FIXED
    All queries that previously interpolated user input via f-strings
    (`{schema}`, `{table}`) now either:
      a) Use parameter binding via the driver's paramstyle (the safe path
         for literal values in WHERE clauses), OR
      b) Validate the identifier against a strict allowlist regex BEFORE
         interpolation, when the driver doesn't accept parameters in
         identifier positions (SHOW TABLES IN x, DESCRIBE TABLE x.y).

    Concretely:
      - get_schemas: pure literals, no interpolation needed
      - _get_tables: parameterised for snowflake/sqlserver; allowlist for databricks
      - _get_columns: parameterised for snowflake/sqlserver; allowlist for databricks
      - _get_relationships: parameterised for sqlserver

    Identifiers that fail validation raise InvalidIdentifierError BEFORE
    any SQL is sent to the database.

  Hardened paramstyle handling
    Each driver's expected placeholder is selected from a per-driver map
    rather than assumed.

Dependencies (install as needed):
  pip install pyodbc snowflake-connector-python databricks-sql-connector
"""

from __future__ import annotations
import re
import threading
import time
import uuid
from typing import Any

# ─────────────────────────────────────────────────────────────────────────────
# IDENTIFIER VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
#
# SQL drivers accept parameter binding for *literal values* but NOT for
# *identifiers* (table names, schema names). For SQL like
# "SHOW TABLES IN {schema}" or "DESCRIBE TABLE {schema}.{table}" we must
# interpolate. To make that safe, the identifier is validated against a
# strict allowlist BEFORE it ever touches a SQL string.
#
# The allowlist is intentionally conservative — letters, digits,
# underscores. SQL identifiers can contain other characters when
# quoted, but those are not common in real-world Snowflake/SQL Server/
# Databricks deployments and supporting them would weaken the guard.
# Reject anything weird and the operator can rename their schema.

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")


class InvalidIdentifierError(ValueError):
    """Raised when a schema/table/column name fails the allowlist check."""


def _check_ident(value: str, kind: str = "identifier") -> str:
    """
    Validate `value` is a safe SQL identifier. Returns it unchanged on
    success; raises InvalidIdentifierError on failure.

    `kind` is a human-readable label used in the error message
    ('schema name', 'table name', etc.).
    """
    if not isinstance(value, str):
        raise InvalidIdentifierError(
            f"{kind} must be a string, got {type(value).__name__}"
        )
    if not _IDENT_RE.match(value):
        raise InvalidIdentifierError(
            f"Invalid {kind} {value!r}: must start with a letter or underscore "
            f"and contain only letters, digits, and underscores (max 128 chars)."
        )
    return value


# ─────────────────────────────────────────────────────────────────────────────
# SESSION STORE  (in-memory, TTL-based)
# ─────────────────────────────────────────────────────────────────────────────

_sessions: dict = {}
_lock = threading.Lock()
SESSION_TTL = 3600  # 1 hour


def _sweep():
    cutoff = time.time() - SESSION_TTL
    with _lock:
        stale = [sid for sid, s in _sessions.items() if s["created_at"] < cutoff]
        for sid in stale:
            try:
                _sessions[sid]["conn"].close()
            except Exception:
                pass
            del _sessions[sid]


def _store_session(conn, source: str, meta: dict) -> str:
    _sweep()
    sid = str(uuid.uuid4())
    with _lock:
        _sessions[sid] = {
            "conn":       conn,
            "source":     source,
            "meta":       meta,
            "created_at": time.time(),
        }
    return sid


def get_session(session_id: str):
    _sweep()
    with _lock:
        return _sessions.get(session_id)


def close_session(session_id: str) -> bool:
    with _lock:
        s = _sessions.pop(session_id, None)
    if s:
        try:
            s["conn"].close()
        except Exception:
            pass
        return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# SNOWFLAKE
# ─────────────────────────────────────────────────────────────────────────────

def connect_snowflake_sso(account: str, user: str, role: str,
                           warehouse: str, database: str, schema: str) -> str:
    try:
        import snowflake.connector
    except ImportError:
        raise RuntimeError("snowflake-connector-python is not installed. "
                           "Run: pip install snowflake-connector-python")

    conn = snowflake.connector.connect(
        account=account,
        user=user,
        authenticator="externalbrowser",
        role=role or None,
        warehouse=warehouse or None,
        database=database or None,
        schema=schema or None,
    )
    meta = dict(account=account, user=user, role=role,
                warehouse=warehouse, database=database, schema=schema)
    return _store_session(conn, "snowflake", meta)


def connect_snowflake_password(account: str, user: str, password: str,
                                role: str, warehouse: str,
                                database: str, schema: str) -> str:
    try:
        import snowflake.connector
    except ImportError:
        raise RuntimeError("snowflake-connector-python is not installed. "
                           "Run: pip install snowflake-connector-python")

    conn = snowflake.connector.connect(
        account=account,
        user=user,
        password=password,
        role=role or None,
        warehouse=warehouse or None,
        database=database or None,
        schema=schema or None,
    )
    meta = dict(account=account, user=user, role=role,
                warehouse=warehouse, database=database, schema=schema)
    return _store_session(conn, "snowflake", meta)


# ─────────────────────────────────────────────────────────────────────────────
# SQL SERVER
# ─────────────────────────────────────────────────────────────────────────────

def connect_sqlserver(server: str, database: str, username: str,
                       password: str, auth_type: str) -> str:
    try:
        import pyodbc
    except ImportError:
        raise RuntimeError("pyodbc is not installed. Run: pip install pyodbc")

    if auth_type == "windows":
        conn_str = (
            f"DRIVER={{ODBC Driver 17 for SQL Server}};"
            f"SERVER={server};DATABASE={database};Trusted_Connection=yes;"
        )
    else:
        conn_str = (
            f"DRIVER={{ODBC Driver 17 for SQL Server}};"
            f"SERVER={server};DATABASE={database};"
            f"UID={username};PWD={password};"
        )

    conn = pyodbc.connect(conn_str, timeout=15)
    meta = dict(server=server, database=database,
                username=username, auth_type=auth_type)
    return _store_session(conn, "sqlserver", meta)


# ─────────────────────────────────────────────────────────────────────────────
# DATABRICKS
# ─────────────────────────────────────────────────────────────────────────────

def connect_databricks(server_hostname: str, http_path: str,
                        access_token: str, catalog: str, schema: str) -> str:
    try:
        from databricks import sql as dbsql
    except ImportError:
        raise RuntimeError("databricks-sql-connector is not installed. "
                           "Run: pip install databricks-sql-connector")

    conn = dbsql.connect(
        server_hostname=server_hostname,
        http_path=http_path,
        access_token=access_token,
        catalog=catalog or None,
        schema=schema or None,
    )
    meta = dict(server_hostname=server_hostname, http_path=http_path,
                catalog=catalog, schema=schema)
    return _store_session(conn, "databricks", meta)


# ─────────────────────────────────────────────────────────────────────────────
# QUERY HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _cursor_fetchall(conn, sql: str, params=None) -> list:
    """
    Execute SQL with optional parameter binding and return all rows.

    `params` is passed through to cursor.execute() — drivers handle
    paramstyle differences (pyodbc/databricks: ?, snowflake: %s).
    Pass None for queries with no parameters.
    """
    cur = conn.cursor()
    try:
        if params is None:
            cur.execute(sql)
        else:
            cur.execute(sql, params)
        return cur.fetchall()
    finally:
        cur.close()


# Each driver's parameter placeholder for prepared-statement values.
# Used to build the right query string per source.
_PLACEHOLDER = {
    "snowflake":  "%s",
    "sqlserver":  "?",
    "databricks": "?",
}


def _ph(source: str) -> str:
    """Return the parameter placeholder string for this driver."""
    return _PLACEHOLDER.get(source, "?")


# ─────────────────────────────────────────────────────────────────────────────
# SCHEMA / TABLE DISCOVERY
# ─────────────────────────────────────────────────────────────────────────────

def get_schemas(session_id: str) -> list:
    s = get_session(session_id)
    if not s:
        raise ValueError("Session not found or expired.")
    conn   = s["conn"]
    source = s["source"]

    # No user input in any of these — pure literals.
    if source == "snowflake":
        rows = _cursor_fetchall(conn, "SHOW SCHEMAS")
        # Snowflake SHOW SCHEMAS: column 1 is name
        return [r[1] for r in rows]

    if source == "sqlserver":
        rows = _cursor_fetchall(conn, "SELECT name FROM sys.schemas ORDER BY name")
        return [r[0] for r in rows]

    if source == "databricks":
        rows = _cursor_fetchall(conn, "SHOW SCHEMAS")
        return [r[0] for r in rows]

    raise ValueError(f"Unknown source: {source}")


def get_tables_and_columns(session_id: str, schema: str) -> dict:
    """
    Returns a schema dict in the same format used by pbi_ai_config.py:
    {
      "model_name": "<schema>",
      "tables": [
        {
          "name": "TableName",
          "columns": [{"name": "col", "data_type": "VARCHAR", ...}],
          "measures": []
        }
      ],
      "relationships": []
    }

    `schema` is validated as an identifier before being used in any query.
    """
    s = get_session(session_id)
    if not s:
        raise ValueError("Session not found or expired.")
    conn   = s["conn"]
    source = s["source"]

    # Validate ONCE up-front; every downstream call relies on this.
    _check_ident(schema, "schema name")

    tables_raw = _get_tables(conn, source, schema)
    tables_out = []

    for tname in tables_raw:
        # Database returns identifier names — validate before re-using
        # them in SHOW/DESCRIBE statements (databricks path).
        try:
            _check_ident(tname, "table name")
        except InvalidIdentifierError:
            # Skip tables with names that can't be safely interpolated.
            # User will see the table's columns are missing; better than
            # risking injection via a malformed identifier.
            continue
        cols = _get_columns(conn, source, schema, tname)
        tables_out.append({
            "name":     tname,
            "columns":  cols,
            "measures": [],
        })

    rels = _get_relationships(conn, source, schema)

    return {
        "model_name":    schema,
        "tables":        tables_out,
        "relationships": rels,
    }


def _get_tables(conn, source: str, schema: str) -> list:
    """
    List BASE TABLE names in `schema`.

    SECURITY: schema is validated by caller; for snowflake/sqlserver we
    use parameter binding (no interpolation at all). For databricks,
    SHOW TABLES IN doesn't accept parameters, so we interpolate the
    already-validated identifier.
    """
    ph = _ph(source)
    if source == "snowflake":
        sql = (
            f"SELECT TABLE_NAME FROM INFORMATION_SCHEMA.TABLES "
            f"WHERE TABLE_SCHEMA = {ph} AND TABLE_TYPE = 'BASE TABLE' "
            f"ORDER BY TABLE_NAME"
        )
        rows = _cursor_fetchall(conn, sql, (schema.upper(),))
        return [r[0] for r in rows]

    if source == "sqlserver":
        sql = (
            f"SELECT TABLE_NAME FROM INFORMATION_SCHEMA.TABLES "
            f"WHERE TABLE_SCHEMA = {ph} AND TABLE_TYPE = 'BASE TABLE' "
            f"ORDER BY TABLE_NAME"
        )
        rows = _cursor_fetchall(conn, sql, (schema,))
        return [r[0] for r in rows]

    if source == "databricks":
        # SHOW TABLES IN doesn't take parameters; identifier is validated.
        rows = _cursor_fetchall(conn, f"SHOW TABLES IN `{schema}`")
        # Databricks: (database, tableName, isTemporary)
        return [r[1] for r in rows]

    return []


def _get_columns(conn, source: str, schema: str, table: str) -> list:
    """
    List columns of `schema.table`.

    SECURITY: both `schema` and `table` are validated as identifiers by
    the caller. snowflake/sqlserver use parameter binding for the literal
    string values in the WHERE clause; databricks interpolates the
    already-validated identifiers (DESCRIBE TABLE doesn't accept params).
    """
    ph = _ph(source)
    if source in ("snowflake", "sqlserver"):
        schema_value = schema.upper() if source == "snowflake" else schema
        sql = (
            f"SELECT COLUMN_NAME, DATA_TYPE, IS_NULLABLE "
            f"FROM INFORMATION_SCHEMA.COLUMNS "
            f"WHERE TABLE_SCHEMA = {ph} AND TABLE_NAME = {ph} "
            f"ORDER BY ORDINAL_POSITION"
        )
        rows = _cursor_fetchall(conn, sql, (schema_value, table))
        return [
            {"name": r[0], "data_type": r[1], "nullable": r[2] == "YES"}
            for r in rows
        ]

    if source == "databricks":
        # DESCRIBE TABLE doesn't accept parameters; both identifiers
        # are validated upstream.
        rows = _cursor_fetchall(conn, f"DESCRIBE TABLE `{schema}`.`{table}`")
        cols = []
        for r in rows:
            if r[0] and not r[0].startswith("#"):
                cols.append({
                    "name": r[0],
                    "data_type": r[1] or "STRING",
                    "nullable": True,
                })
        return cols

    return []


def _get_relationships(conn, source: str, schema: str) -> list:
    """
    Best-effort FK extraction.

    SECURITY: schema is validated by caller; we use parameter binding for
    the literal string in the WHERE clause.

    Returns [] on any failure (best-effort by design).
    """
    try:
        if source == "sqlserver":
            ph = _ph(source)
            sql = (
                "SELECT "
                "    fk.name AS fk_name, "
                "    tp.name AS from_table, "
                "    cp.name AS from_column, "
                "    tr.name AS to_table, "
                "    cr.name AS to_column "
                "FROM sys.foreign_keys fk "
                "JOIN sys.foreign_key_columns fkc "
                "  ON fk.object_id = fkc.constraint_object_id "
                "JOIN sys.tables  tp ON fkc.parent_object_id = tp.object_id "
                "JOIN sys.columns cp "
                "  ON fkc.parent_object_id = cp.object_id "
                "  AND fkc.parent_column_id = cp.column_id "
                "JOIN sys.tables  tr ON fkc.referenced_object_id = tr.object_id "
                "JOIN sys.columns cr "
                "  ON fkc.referenced_object_id = cr.object_id "
                "  AND fkc.referenced_column_id = cr.column_id "
                "JOIN sys.schemas  s ON tp.schema_id = s.schema_id "
                f"WHERE s.name = {ph}"
            )
            rows = _cursor_fetchall(conn, sql, (schema,))
            return [
                {"from_table": r[1], "from_column": r[2],
                 "to_table":   r[3], "to_column":   r[4]}
                for r in rows
            ]
    except Exception:
        pass
    return []


# ─────────────────────────────────────────────────────────────────────────────
# QUERY EXECUTION
# ─────────────────────────────────────────────────────────────────────────────

def execute_query(session_id: str, sql: str,
                  max_rows: int = 500) -> dict:
    """
    Execute a SQL statement and return:
    { "columns": [...], "rows": [[...], ...], "row_count": N }

    NOTE: This function does NOT validate `sql`. Callers that pass
    LLM-generated SQL must run sql_safety.assert_select_only(sql)
    BEFORE calling this. See dax_validator.validate_dax for the
    canonical pattern.
    """
    s = get_session(session_id)
    if not s:
        raise ValueError("Session not found or expired.")

    conn = s["conn"]
    cur  = conn.cursor()
    try:
        cur.execute(sql)
        if cur.description is None:
            return {"columns": [], "rows": [], "row_count": 0}
        columns = [d[0] for d in cur.description]
        rows    = []
        for row in cur.fetchmany(max_rows):
            rows.append([_safe_val(v) for v in row])
        return {"columns": columns, "rows": rows, "row_count": len(rows)}
    finally:
        cur.close()


def _safe_val(v):
    """Convert non-JSON-serialisable types to strings."""
    if v is None:
        return None
    if isinstance(v, (int, float, bool, str)):
        return v
    return str(v)