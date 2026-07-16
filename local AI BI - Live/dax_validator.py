"""
dax_validator.py  —  DAX → SQL Validation Engine  v2.0
========================================================
Converts a DAX measure expression to equivalent SQL using the AI engine,
executes it against the connected live database, and returns the result.

Changes vs v1.0
---------------
  2.1  — Provider coverage: azure/grok/groq now handled in _call_ai_once
         (previously raised RuntimeError for anything except openai/anthropic/google).
  2.2  — Temperature=0.1 set on all validator AI calls (was using provider
         default ~0.7, which is wrong for deterministic SQL generation).
  2.3  — JSON retry: automatic single retry with an explicit nudge on parse failure.
  2.4  — Schema index integration: translate_dax_to_sql accepts an optional
         schema_index; uses 20k-char focused retrieval instead of full schema text.
  2.5  — SQL table-name existence check: warns via assumptions[] when the LLM
         references table names not found in the provided schema.
  2.6  — EXPLAIN pre-check: lightweight syntax validation before execution;
         retries translation once with the error message as feedback.
  2.7  — System prompt hardened: few-shot examples, time-intelligence date
         anchoring, LEFT JOIN NULL handling.

Depends on:
  db_connector.py  — live query execution
  pbi_ai_config.py — LLM stream / completion API
"""

from __future__ import annotations
import re
import json
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM = """You are a senior SQL architect who specialises in translating
Power BI DAX measures into equivalent SQL queries.

Rules:
- Output ONLY a JSON object — no markdown, no explanation, no preamble.
- JSON schema:
  {
    "sql": "<complete SELECT statement>",
    "explanation": "<one sentence explaining the translation>",
    "assumptions": ["<assumption 1>", ...]
  }
- Use only the tables and columns present in the schema provided.
- The SQL must be valid for the target dialect (snowflake / sqlserver / databricks).
- Qualify all table references with the schema name supplied.
- IDENTIFIER QUOTING — always quote every table and column name, no exceptions:
    SQL Server : [Schema].[Table Name], [Column Name]
    Snowflake  : "Schema"."Table Name", "Column Name"
    Databricks : `Table Name`, `Column Name`
- ORDER BY: never reference a SELECT alias — repeat the full expression instead.
- For ratio/percentage measures use NULLIF in the denominator to avoid divide-by-zero.
- TIME-INTELLIGENCE: use CURRENT_DATE / GETDATE() as the anchor — never hardcode year
  literals. Examples:
    YTD (Snowflake/Databricks): WHERE date_col >= DATE_TRUNC('year', CURRENT_DATE)
    YTD (SQL Server):           WHERE date_col >= DATEADD(year, DATEDIFF(year,0,GETDATE()), 0)
    SAMEPERIODLASTYEAR:         subtract exactly 1 year from the same date range.
    MTD (Snowflake/Databricks): WHERE date_col >= DATE_TRUNC('month', CURRENT_DATE)
    MTD (SQL Server):           WHERE date_col >= DATEADD(month, DATEDIFF(month,0,GETDATE()), 0)
  Always parameterise the period — never write WHERE year_col = 2024.
- LEFT JOINs: wrap nullable dimension columns in COALESCE(col, 'Unknown') [Snowflake/
  Databricks] or ISNULL(col, 'Unknown') [SQL Server] in the SELECT and GROUP BY so
  unmatched fact rows surface as 'Unknown' rather than NULL.
- Do NOT use CTEs if a simple subquery suffices.
- Limit result rows to 500. Use SELECT TOP 500 for SQL Server.
  Use LIMIT 500 for Snowflake and Databricks. NEVER use LIMIT on SQL Server.
- The query must return at minimum two columns: a grouping dimension and a metric value.
  If no obvious dimension exists in the DAX, GROUP BY the first available date/category column.

EXAMPLE 1 — Simple aggregation with GROUP BY (Snowflake):
DAX: Total Revenue = SUM(Sales[Revenue])
Output:
{
  "sql": "SELECT COALESCE(\\"Date\\".\\"Month\\", 'Unknown') AS \\"Month\\", SUM(\\"Sales\\".\\"Revenue\\") AS \\"Total Revenue\\" FROM \\"PROD\\".\\"Sales\\" LEFT JOIN \\"PROD\\".\\"Date\\" ON \\"Sales\\".\\"DateKey\\" = \\"Date\\".\\"DateKey\\" GROUP BY COALESCE(\\"Date\\".\\"Month\\", 'Unknown') ORDER BY SUM(\\"Sales\\".\\"Revenue\\") DESC LIMIT 500",
  "explanation": "Sums Revenue from the Sales table, grouped by Month from the joined Date table.",
  "assumptions": ["Used Date[Month] as the grouping dimension since no dimension was specified in the DAX."]
}

EXAMPLE 2 — DIVIDE with NULLIF (SQL Server):
DAX: Margin % = DIVIDE([Gross Profit], [Revenue], 0)
Output:
{
  "sql": "SELECT TOP 500 ISNULL([Category].[Name], 'Unknown') AS [Category], SUM([Sales].[GrossProfit]) / NULLIF(SUM([Sales].[Revenue]), 0) AS [Margin %] FROM [PROD].[Sales] LEFT JOIN [PROD].[Category] ON [Sales].[CategoryKey] = [Category].[CategoryKey] GROUP BY ISNULL([Category].[Name], 'Unknown') ORDER BY SUM([Sales].[GrossProfit]) / NULLIF(SUM([Sales].[Revenue]), 0) DESC",
  "explanation": "Divides gross profit by revenue per category, using NULLIF to prevent division by zero.",
  "assumptions": ["Used Category[Name] as the grouping dimension."]
}
"""

# Max temperature cap for validator path — determinism matters here
_VALIDATOR_TEMPERATURE = 0.1
_VALIDATOR_TEMPERATURE_CAP = 0.15


# ─────────────────────────────────────────────────────────────────────────────
# AI — single-shot (non-streaming) completion
# ─────────────────────────────────────────────────────────────────────────────

def _call_ai_once(system: str, user: str) -> str:
    """
    Returns full assistant text from a single-turn AI call.
    Uses whatever provider is configured in pbi_ai_config.py.

    v2.0: supports all six providers (anthropic / openai / azure / grok / groq / google).
    Temperature is capped at _VALIDATOR_TEMPERATURE_CAP for all providers to
    maximise SQL generation determinism.
    """
    from pbi_ai_config import _get_client  # type: ignore

    cc       = _get_client()
    client   = cc.client
    cfg      = cc.cfg
    provider = cfg.provider

    temperature = min(
        getattr(cfg, "temperature", _VALIDATOR_TEMPERATURE),
        _VALIDATOR_TEMPERATURE_CAP,
    )

    if provider == "anthropic":
        resp = client.messages.create(
            model=cfg.model,
            max_tokens=2048,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text

    if provider in ("openai", "azure", "grok", "groq"):
        resp = client.chat.completions.create(
            model=cfg.model,
            max_tokens=2048,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
        )
        return resp.choices[0].message.content

    if provider == "google":
        model = client.get_model(cfg.model, system)
        resp = model.generate_content(
            user,
            generation_config={"max_output_tokens": 2048, "temperature": max(0.01, temperature)},
        )
        return resp.text

    raise RuntimeError(f"Unsupported provider: {provider}")


def _strip_fences(raw: str) -> str:
    """Strip accidental markdown code fences from LLM output."""
    raw = re.sub(r"^```[a-z]*\n?", "", raw.strip(), flags=re.IGNORECASE)
    raw = re.sub(r"\n?```$", "", raw.strip())
    return raw.strip()


def _call_ai_json(system: str, user: str, max_retries: int = 2) -> dict:
    """
    Call the AI and parse its response as JSON.
    On parse failure, retries once with an explicit nudge before raising.
    """
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        nudge = (
            "" if attempt == 0
            else "\n\nIMPORTANT: Your previous response was not valid JSON. "
                 "Return ONLY the JSON object with keys sql, explanation, assumptions. "
                 "No markdown fences, no preamble, nothing else."
        )
        raw = _call_ai_once(system, user + nudge)
        raw = _strip_fences(raw)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            last_err = e
            logger.warning("JSON parse failed on attempt %d: %s", attempt + 1, e)

    raise ValueError(
        f"AI returned non-JSON after {max_retries} attempts: {last_err}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# POST-TRANSLATION VALIDATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _validate_sql_table_refs(sql: str, schema: dict, dialect: str) -> list[str]:
    """
    Return a list of identifiers in `sql` that do NOT appear in the schema.
    Used to surface LLM hallucinations as warnings in assumptions[] before
    the query reaches the database.
    """
    known = {t["name"].lower() for t in schema.get("tables", [])}
    # Also include column names so we don't false-positive on column identifiers
    known_cols = {
        c["name"].lower()
        for t in schema.get("tables", [])
        for c in t.get("columns", [])
    }

    if dialect == "sqlserver":
        candidates = re.findall(r"\[([^\]]+)\]", sql)
    elif dialect == "snowflake":
        candidates = re.findall(r'"([^"]+)"', sql)
    else:
        candidates = re.findall(r"`([^`]+)`", sql)

    missing = []
    for c in candidates:
        cl = c.lower()
        if (len(cl) > 3
                and cl not in known
                and cl not in known_cols
                and cl not in {"select", "from", "where", "group", "order",
                               "having", "join", "on", "and", "or", "as",
                               "limit", "top", "by", "desc", "asc", "null",
                               "unknown", "prod", "dbo", "public"}):
            missing.append(c)

    return list(set(missing))


def _explain_sql(db_session_id: str, sql: str, dialect: str) -> Optional[str]:
    """
    Run a cheap dialect-specific syntax pre-check.
    Returns an error message string on failure, or None if the SQL parses OK.
    Does NOT return data rows — this is parse-only.
    """
    from db_connector import execute_query  # type: ignore

    explain_map = {
        "snowflake":  f"EXPLAIN {sql}",
        "databricks": f"EXPLAIN {sql}",
        "sqlserver":  f"SET PARSEONLY ON; {sql}; SET PARSEONLY OFF",
    }
    explain_sql = explain_map.get(dialect)
    if not explain_sql:
        return None

    try:
        execute_query(db_session_id, explain_sql, max_rows=1)
        return None
    except Exception as e:
        return str(e)


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def translate_dax_to_sql(
    dax_expression: str,
    schema: dict,
    dialect: str,
    target_schema: str,
    schema_index=None,
    previous_sql: Optional[str] = None,
    previous_error: Optional[str] = None,
) -> dict[str, Any]:
    """
    Ask the AI to convert `dax_expression` to SQL.

    Parameters
    ----------
    dax_expression : str
        The raw DAX measure body to translate.
    schema : dict
        Full schema dict (used when schema_index is None).
    dialect : str
        One of 'snowflake' | 'sqlserver' | 'databricks'.
    target_schema : str
        Database schema/dataset name to qualify table refs with.
    schema_index : SchemaIndex | None
        When provided, uses focused RAG retrieval (20k budget) instead of
        the full schema text. Pass from server.py's AI session.
    previous_sql : str | None
        If retrying after a syntax error, the prior failed SQL.
    previous_error : str | None
        If retrying, the error message from the database/explain step.

    Returns
    -------
    { "sql": str, "explanation": str, "assumptions": list[str] }
    """
    if schema_index is not None:
        query = f"SQL translation of DAX: {dax_expression[:300]}"
        schema_text = schema_index.retrieve(query, char_budget=20_000)
    else:
        from pbi_ai_config import schema_to_prompt_text  # type: ignore
        schema_text = schema_to_prompt_text(schema)

    error_context = ""
    if previous_sql and previous_error:
        error_context = f"""
PREVIOUS ATTEMPT (failed — fix the SQL below):
SQL:   {previous_sql}
ERROR: {previous_error}
Please correct the SQL to fix the error above.
"""

    user = f"""DIALECT: {dialect}
TARGET SCHEMA: {target_schema}
ROW LIMIT SYNTAX: {"SELECT TOP 500 ..." if dialect == "sqlserver" else "... LIMIT 500"}

SCHEMA:
{schema_text}

DAX MEASURE:
{dax_expression}
{error_context}
Translate the DAX measure to equivalent SQL. Return only the JSON object."""

    result = _call_ai_json(_SYSTEM, user)

    if "sql" not in result:
        raise ValueError(f"AI response missing 'sql' key: {result}")

    # Warn about hallucinated table names via assumptions[]
    missing_refs = _validate_sql_table_refs(result["sql"], schema, dialect)
    if missing_refs:
        warning = (
            f"[WARNING] SQL references identifiers not found in schema: "
            f"{', '.join(missing_refs)}. Query may fail at execution."
        )
        logger.warning(warning)
        result.setdefault("assumptions", []).append(warning)

    return result


def validate_dax(
    db_session_id: str,
    dax_expression: str,
    schema: dict,
    target_schema: str,
    schema_index=None,
) -> dict[str, Any]:
    """
    Full pipeline:
      1. Determine dialect from the DB session source.
      2. Translate DAX → SQL via AI (with focused RAG if schema_index provided).
      3. STRUCTURAL SAFETY GUARD — refuse anything that isn't a single SELECT.
      4. EXPLAIN pre-check — cheap syntax validation before execution.
         On failure, retry translation once with the error as feedback.
      5. Execute SQL against the live database.
      6. Return combined result.

    Returns
    -------
    {
      "sql":          str,
      "explanation":  str,
      "assumptions":  list[str],
      "columns":      list[str],
      "rows":         list[list],
      "row_count":    int,
    }

    Raises
    ------
    SqlSafetyError
        If the LLM-generated SQL contains any forbidden construct (DDL, DML,
        multi-statement, transaction control, etc.). Never swallowed.
    ValueError
        If the database session is not found, or translation produces no SQL.
    """
    from db_connector import get_session, execute_query  # type: ignore
    from sql_safety import assert_select_only             # type: ignore

    session = get_session(db_session_id)
    if not session:
        raise ValueError("Database session not found or expired.")

    source  = session["source"]
    dialect = {
        "snowflake":  "snowflake",
        "sqlserver":  "sqlserver",
        "databricks": "databricks",
    }.get(source, source)

    translation = translate_dax_to_sql(
        dax_expression, schema, dialect, target_schema, schema_index=schema_index
    )
    sql = translation["sql"]

    # Structural guard — must run before any execution path
    assert_select_only(sql)

    # EXPLAIN pre-check: validate syntax cheaply before executing for real
    syntax_err = _explain_sql(db_session_id, sql, dialect)
    if syntax_err:
        logger.warning("EXPLAIN pre-check failed, retrying translation: %s", syntax_err)
        translation = translate_dax_to_sql(
            dax_expression, schema, dialect, target_schema,
            schema_index=schema_index,
            previous_sql=sql,
            previous_error=syntax_err,
        )
        sql = translation["sql"]
        # Safety check again on the retried SQL
        assert_select_only(sql)

    query_result = execute_query(db_session_id, sql, max_rows=500)

    return {
        "sql":         sql,
        "explanation": translation.get("explanation", ""),
        "assumptions": translation.get("assumptions", []),
        "columns":     query_result["columns"],
        "rows":        query_result["rows"],
        "row_count":   query_result["row_count"],
    }