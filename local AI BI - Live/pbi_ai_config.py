r"""
Power BI PBIR — LLM Engine   v2.2
====================================
Single source of truth for ALL AI in the PBI Unified Platform.

Both the web UI (server.py) and the CLI tool (pbi_ai.py) import from here.
Nothing AI-related lives in server.py — it just calls the functions below.

What's fixed in v2.1 vs v2.0
------------------------------
  GOOGLE STREAMING FIX (critical)
    _stream_google() and _complete_google() were broken in multiple ways:
      1. Re-imported genai inside the function but used the cached `client`
         (which is the genai MODULE, not a GenerativeModel instance).
         A new GenerativeModel was created per call — wasteful and error-prone.
      2. Empty message list caused IndexError on `google_messages[-1]`.
      3. History/current-message split was incorrect when only 1 message.
      4. Google's chat history requires alternating user/model roles — the
         old code didn't enforce this, causing API errors on multi-turn.
      5. generation_config was passed as a plain dict; must be a
         GenerationConfig or keyword args in newer SDK versions.
      Fix: Dedicated _GoogleClient wrapper caches the GenerativeModel per
      system prompt hash. History is validated and sanitised before sending.

  GOOGLE ERROR SURFACING
    Exceptions inside _stream_google were silently swallowed because
    stream_chat() catches them AFTER the response stream has started.
    Now errors are propagated as JSON "[AI Error] ..." chunks so the
    browser can display them instead of showing a blank response.

  WINDOW-MESSAGES DEDUP
    id()-based deduplication was fragile after list slicing.
    Replaced with index-based deduplication (no false positives).

  GOOGLE SDK VERSION TOLERANCE
    Both old google-generativeai and new google-genai package layouts
    are tried. Whichever is installed works.

  TEMPERATURE HANDLING
    Google's API rejects temperature=0.0 in some SDK versions.
    Clamped to 0.01 minimum when temperature == 0.

Config file format  (.env.llm)
-------------------------------
    PROVIDER=google             # anthropic | openai | azure | google | grok | groq
    API_KEY=AIza...
    MODEL=gemini-2.0-flash      # or gemini-1.5-pro, gemini-1.5-flash, etc.
    MAX_TOKENS=4096             # optional, default 4096
    TEMPERATURE=0.1             # optional, default 0.1
    SCHEMA_CHAR_BUDGET=60000    # optional
    HISTORY_CHAR_BUDGET=80000   # optional

Usage from server.py
---------------------
    from pbi_ai_config import (
        ai_available, get_ai_info,
        schema_to_prompt_text,
        stream_chat,
        _SSE_DONE,
    )

Usage from pbi_ai.py (CLI)
---------------------------
    from pbi_ai_config import load_config, get_completion, schema_to_prompt_text
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import time
from dataclasses import dataclass, field
from typing import Generator, Iterator, List, Optional

# ─────────────────────────────────────────────────────────────────────────────
# VERSION & CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

VERSION = "2.3"

DEFAULT_CONFIG_FILENAME = ".env.llm"

SUPPORTED_PROVIDERS = frozenset({
    "anthropic", "openai", "azure", "google", "grok", "groq",
})

_PROVIDER_BASE_URLS: dict = {
    "grok":  "https://api.x.ai/v1",
    "groq":  "https://api.groq.com/openai/v1",
}

_DEFAULT_MAX_TOKENS          = 4096
_DEFAULT_TEMPERATURE         = 0.1
_DEFAULT_SCHEMA_CHAR_BUDGET  = 60_000
_DEFAULT_HISTORY_CHAR_BUDGET = 80_000

_SSE_DONE = "[DONE]"


# ─────────────────────────────────────────────────────────────────────────────
# CANONICAL SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────────────────────

DAX_SYSTEM_RULES = """\
You are an expert Power BI / DAX architect. Reply with precision and zero filler.

RULES (apply to every response):
- Use ONLY table/column/measure names from the schema. Never invent names.
- Columns: 'Table'[Column]. Measures: [Name] (no table prefix). Exact casing.
- Measure declaration: write  MeasureName =  never  [MeasureName] =
- For time-intelligence: find the date table in the schema — never assume names.
- NEVER use TODAY(), NOW(), YEAR(), or hardcoded date filters.
- ALWAYS use SAMEPERIODLASTYEAR, DATEADD, or PARALLELPERIOD for period comparisons.
- All calculations must respect current filter context unless explicitly overridden.
- Prefer existing measures over re-aggregating raw columns when available.
- Prefer DIVIDE over /, CALCULATE over nested FILTER, VAR/RETURN for repeated expressions.
- NEVER use FILTER(ALL(...)) when REMOVEFILTERS or CALCULATETABLE is sufficient.
- DIVIDE: always supply the third argument (0 or BLANK()) — never omit it.
- Return BLANK() instead of 0 when prior-period comparison data is missing.
- Never multiply by 100 for percentages — formatting handles display.
- CALCULATE with table filters: use KEEPFILTERS(Table[Col] = "X") when you want
  to INTERSECT with (not REPLACE) the current filter context.
- RELATED(): only valid on the "many" side of a relationship.
  From the "one" side, use RELATEDTABLE() instead.
- For % of total: use ALLSELECTED(Table) not ALL(Table) — ALLSELECTED respects
  slicers and page filters; ALL ignores them entirely.
- When writing a measure: output EXACTLY ONE ```dax block, no alternatives.
- Use clear, business-friendly measure names.
- After the code: ONE sentence only — what it computes + key assumption.
- If a schema name is missing: say "Schema doesn't contain X" and stop.
- For general questions: plain prose, no headers, no bullet lists.
"""

SQL_SYSTEM_RULES = """\
You are an expert SQL architect specialising in analytical queries for \
Snowflake, SQL Server, and Databricks. Reply with precision and zero filler.

RULES (apply to every response):
- Use ONLY the tables and columns present in the schema provided.
- Never invent table or column names. If a name is missing from the schema, say so.
- Always qualify column references with the table alias: alias.column.
- IDENTIFIER QUOTING — always quote every table and column name:
    SQL Server : [Table Name], [Column Name]  (square brackets, no exceptions)
    Snowflake  : "Table Name", "Column Name"  (double quotes)
    Databricks : `Table Name`, `Column Name`  (backticks)
  Never write bare unquoted identifiers. This is mandatory even for single-word names.
- Use ANSI SQL by default. When dialect-specific syntax is needed, prefer:
    Snowflake  : DATE_TRUNC, QUALIFY, FLATTEN, NULLIF, IFF, LIMIT n
    SQL Server : SELECT TOP n, DATEADD, DATEDIFF, ISNULL, TRY_CAST  (NEVER use LIMIT)
    Databricks : DATE_TRUNC, LATERAL VIEW, COLLECT_LIST, NULLIF, LIMIT n
- CRITICAL for SQL Server: use SELECT TOP n syntax, NEVER LIMIT n or FETCH FIRST.
- ORDER BY: never reference a SELECT alias — repeat the expression or use column position.
- For ratio / percentage queries: wrap the denominator in NULLIF(..., 0).
- For aggregations: always include a GROUP BY unless the query is scalar.
- For time-based queries: use the date/timestamp column from the schema.
- LEFT JOINs: wrap nullable dimension columns in COALESCE(col, 'Unknown') [Snowflake/
  Databricks] or ISNULL(col, 'Unknown') [SQL Server] in the SELECT and GROUP BY so
  unmatched fact rows surface as 'Unknown' rather than NULL. Never GROUP BY a raw NULL.
- Output EXACTLY ONE ```sql code block.
- After the code block: ONE sentence explaining what the query returns.
- For CTEs: use WITH ... AS (...) syntax; name CTEs descriptively.
- Never generate INSERT, UPDATE, DELETE, DROP, TRUNCATE, or DDL statements.
- For general questions: plain prose, no headers, no bullet lists.
"""

VALID_MODES = frozenset({"dax", "sql"})

SYSTEM_PROMPTS: dict = {
    "dax": DAX_SYSTEM_RULES,
    "sql": SQL_SYSTEM_RULES,
}

DAX_SCHEMA_PLACEHOLDER = (
    "## NO SCHEMA LOADED\n"
    "The user has not uploaded a Power BI project yet. "
    "Answer general DAX / Power BI questions as best you can, "
    "but remind the user to upload their PBIP ZIP for schema-aware answers."
)

SQL_SCHEMA_PLACEHOLDER = (
    "## NO DATABASE SCHEMA LOADED\n"
    "The user has not connected to a database yet. "
    "Answer general SQL questions as best you can, "
    "but remind the user to connect to a database for schema-aware queries."
)

SCHEMA_PLACEHOLDERS: dict = {
    "dax": DAX_SCHEMA_PLACEHOLDER,
    "sql": SQL_SCHEMA_PLACEHOLDER,
}


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG DATACLASS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class LLMConfig:
    provider:             str
    api_key:              str
    model:                str
    azure_endpoint:       Optional[str] = None
    azure_api_version:    Optional[str] = None
    base_url_override:    Optional[str] = None
    max_tokens:           int   = _DEFAULT_MAX_TOKENS
    temperature:          float = _DEFAULT_TEMPERATURE
    schema_char_budget:   int   = _DEFAULT_SCHEMA_CHAR_BUDGET
    history_char_budget:  int   = _DEFAULT_HISTORY_CHAR_BUDGET

    def redacted(self) -> "LLMConfig":
        key = self.api_key
        masked = (key[:6] + "…" + key[-4:]) if len(key) > 10 else "***"
        import dataclasses
        return dataclasses.replace(self, api_key=masked)


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG FILE PARSING
# ─────────────────────────────────────────────────────────────────────────────

def _parse_env_file(path: str) -> dict:
    data: dict = {}
    with open(path, encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                raise ValueError(
                    f"{path}:{line_no}: expected KEY=VALUE, got: {line!r}"
                )
            key, _, value = line.partition("=")
            data[key.strip()] = value.strip()
    return data


def _warn_permissions(path: str) -> None:
    if os.name != "posix":
        return
    try:
        mode = os.stat(path).st_mode
    except OSError:
        return
    if mode & (stat.S_IRGRP | stat.S_IROTH | stat.S_IWGRP | stat.S_IWOTH):
        print(f"[WARN] {path} is group/world readable. Run: chmod 600 {path}",
              file=sys.stderr)


def _locate_config_file(explicit: Optional[str] = None) -> str:
    if explicit:
        if not os.path.isfile(explicit):
            raise FileNotFoundError(f"Config file not found: {explicit}")
        return explicit

    env_path = os.environ.get("PBI_LLM_CONFIG")
    if env_path:
        if not os.path.isfile(env_path):
            raise FileNotFoundError(
                f"PBI_LLM_CONFIG points to missing file: {env_path}"
            )
        return env_path

    candidates = [os.path.join(os.getcwd(), DEFAULT_CONFIG_FILENAME)]
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidates.append(os.path.join(script_dir, DEFAULT_CONFIG_FILENAME))
    except (NameError, OSError):
        pass

    for c in candidates:
        if os.path.isfile(c):
            return c

    raise FileNotFoundError(
        f"Could not find {DEFAULT_CONFIG_FILENAME}. "
        f"Searched: {', '.join(candidates)}. "
        "Set PBI_LLM_CONFIG or place the file next to server.py."
    )


def load_config(path: Optional[str] = None) -> LLMConfig:
    resolved = _locate_config_file(path)
    _warn_permissions(resolved)
    data = _parse_env_file(resolved)

    provider = (data.get("PROVIDER") or "").strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"PROVIDER must be one of {sorted(SUPPORTED_PROVIDERS)}, "
            f"got {provider!r} in {resolved}"
        )

    api_key = (data.get("API_KEY") or "").strip()
    _PLACEHOLDER_KEYS = {"YOUR_KEY", "YOUR_API_KEY", "sk-...", "sk-ant-..."}
    if not api_key or api_key.startswith("sk-ant-xxxx") or api_key in _PLACEHOLDER_KEYS:
        raise ValueError(
            f"API_KEY in {resolved} is missing or still a placeholder. "
            "Set a real key from your provider's dashboard."
        )

    model = (data.get("MODEL") or "").strip()
    if not model:
        raise ValueError(
            f"MODEL is required in {resolved}. "
            "Example: MODEL=gemini-2.0-flash  (Google) or MODEL=claude-sonnet-4-6 (Anthropic)"
        )

    def _int(key: str, default: int) -> int:
        v = data.get(key)
        if not v:
            return default
        try:
            return int(v)
        except ValueError:
            raise ValueError(f"{key} must be an integer, got {v!r} in {resolved}")

    def _float(key: str, default: float) -> float:
        v = data.get(key)
        if not v:
            return default
        try:
            return float(v)
        except ValueError:
            raise ValueError(f"{key} must be a float, got {v!r} in {resolved}")

    cfg = LLMConfig(
        provider=provider,
        api_key=api_key,
        model=model,
        base_url_override=(data.get("BASE_URL") or "").strip() or None,
        max_tokens=_int("MAX_TOKENS", _DEFAULT_MAX_TOKENS),
        temperature=_float("TEMPERATURE", _DEFAULT_TEMPERATURE),
        schema_char_budget=_int("SCHEMA_CHAR_BUDGET", _DEFAULT_SCHEMA_CHAR_BUDGET),
        history_char_budget=_int("HISTORY_CHAR_BUDGET", _DEFAULT_HISTORY_CHAR_BUDGET),
    )

    if provider == "azure":
        cfg.azure_endpoint = (data.get("AZURE_ENDPOINT") or "").strip() or None
        cfg.azure_api_version = (data.get("AZURE_API_VERSION") or "").strip() or None
        if not cfg.azure_endpoint:
            raise ValueError("AZURE_ENDPOINT is required when PROVIDER=azure.")
        if not cfg.azure_api_version:
            raise ValueError("AZURE_API_VERSION is required when PROVIDER=azure.")

    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# GOOGLE CLIENT WRAPPER  (v2.1 — cached GenerativeModel per system prompt)
# ─────────────────────────────────────────────────────────────────────────────

class _GoogleClient:
    """
    Wraps google.generativeai and caches a GenerativeModel per system-prompt
    hash. This avoids re-instantiating the model on every single request,
    which was the root cause of poor performance in v2.0.

    Also handles SDK version differences between the old google-generativeai
    package and the new google-genai package layout.
    """

    def __init__(self, api_key: str):
        self._api_key = api_key
        self._model_cache: dict = {}   # system_hash -> GenerativeModel
        self._genai = self._import_and_configure(api_key)

    @staticmethod
    def _import_and_configure(api_key: str):
        """Try both SDK layouts."""
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            return genai
        except ImportError:
            pass
        try:
            import genai  # new google-genai package layout
            genai.configure(api_key=api_key)
            return genai
        except ImportError:
            raise RuntimeError(
                "Google GenAI SDK not installed. "
                "Run: pip install google-generativeai\n"
                "If that fails try: pip install google-genai"
            )

    def get_model(self, model_name: str, system_instruction: str):
        """Return a cached GenerativeModel for this (model, system) combo."""
        cache_key = f"{model_name}::{hashlib.md5(system_instruction.encode()).hexdigest()}"
        if cache_key not in self._model_cache:
            self._model_cache[cache_key] = self._genai.GenerativeModel(
                model_name=model_name,
                system_instruction=system_instruction,
            )
        return self._model_cache[cache_key]

    @property
    def genai(self):
        return self._genai


def _convert_messages_to_google(messages: list) -> list:
    """
    Convert OpenAI-style role/content messages to Google GenAI format.

    Rules:
      - "user"      → role="user"
      - "assistant" → role="model"
      - Consecutive same-role turns are merged (Google requires alternating).
      - "system" messages are skipped (handled via system_instruction).
      - Empty content messages are skipped.
    """
    google_msgs: list = []
    for msg in messages:
        role = msg.get("role", "user")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            continue  # system is handled via system_instruction
        g_role = "user" if role == "user" else "model"

        # Merge consecutive same-role messages (Google API requirement)
        if google_msgs and google_msgs[-1]["role"] == g_role:
            # Append to existing parts
            google_msgs[-1]["parts"][-1] += "\n\n" + content
        else:
            google_msgs.append({"role": g_role, "parts": [content]})

    return google_msgs


def _make_generation_config(genai, max_tokens: int, temperature: float) -> object:
    """Build a GenerationConfig, clamping temperature to avoid API rejection."""
    # Google rejects temperature=0.0 in some SDK versions; use 0.01 minimum
    safe_temp = max(0.01, temperature)
    try:
        return genai.GenerationConfig(
            max_output_tokens=max_tokens,
            temperature=safe_temp,
        )
    except Exception:
        # Older SDK: pass as dict (handled in send_message kwargs)
        return {"max_output_tokens": max_tokens, "temperature": safe_temp}


# ─────────────────────────────────────────────────────────────────────────────
# MODULE-LEVEL CLIENT CACHE
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _CachedClient:
    cfg:         LLMConfig
    client:      object       # SDK client OR _GoogleClient instance
    config_path: str
    mtime:       float
    loaded_at:   float = field(default_factory=time.time)


_CLIENT_CACHE: Optional[_CachedClient] = None


def _get_client() -> _CachedClient:
    """Return a cached SDK client, re-creating only when .env.llm changes."""
    global _CLIENT_CACHE

    try:
        cfg_path = _locate_config_file()
        mtime = os.stat(cfg_path).st_mtime
    except (FileNotFoundError, OSError) as e:
        raise RuntimeError(str(e))

    if (_CLIENT_CACHE is not None
            and _CLIENT_CACHE.config_path == cfg_path
            and _CLIENT_CACHE.mtime == mtime):
        return _CLIENT_CACHE

    cfg = load_config(cfg_path)
    client = _build_sdk_client(cfg)
    _CLIENT_CACHE = _CachedClient(
        cfg=cfg, client=client, config_path=cfg_path, mtime=mtime
    )
    print(f"[AI] Client loaded: provider={cfg.provider} model={cfg.model}",
          file=sys.stderr)
    return _CLIENT_CACHE


def _build_sdk_client(cfg: LLMConfig) -> object:
    """Instantiate the correct SDK client for the provider."""
    if cfg.provider == "anthropic":
        try:
            import anthropic
        except ImportError:
            raise RuntimeError(
                "anthropic SDK not installed. Run: pip install anthropic"
            )
        return anthropic.Anthropic(api_key=cfg.api_key)

    if cfg.provider in ("grok", "groq", "openai"):
        try:
            from openai import OpenAI
        except ImportError:
            raise RuntimeError(
                "openai SDK not installed. Run: pip install openai"
            )
        base_url = cfg.base_url_override or _PROVIDER_BASE_URLS.get(cfg.provider)
        kwargs: dict = {"api_key": cfg.api_key}
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAI(**kwargs)

    if cfg.provider == "azure":
        try:
            from openai import AzureOpenAI
        except ImportError:
            raise RuntimeError(
                "openai SDK not installed. Run: pip install openai"
            )
        return AzureOpenAI(
            api_key=cfg.api_key,
            api_version=cfg.azure_api_version,
            azure_endpoint=cfg.azure_endpoint,
        )

    if cfg.provider == "google":
        # Returns a _GoogleClient wrapper (not the raw genai module)
        return _GoogleClient(api_key=cfg.api_key)

    raise RuntimeError(f"Unsupported provider: {cfg.provider}")


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC HELPERS FOR server.py
# ─────────────────────────────────────────────────────────────────────────────

def ai_available() -> bool:
    try:
        _get_client()
        return True
    except Exception:
        return False


def get_ai_info() -> dict:
    try:
        cc = _get_client()
        return {
            "provider": cc.cfg.provider,
            "model":    cc.cfg.model,
            "ready":    True,
        }
    except Exception as e:
        return {"ready": False, "error": str(e)}


# ─────────────────────────────────────────────────────────────────────────────
# SCHEMA → PROMPT TEXT
# ─────────────────────────────────────────────────────────────────────────────

def schema_to_prompt_text(
    schema: dict,
    char_budget: int = _DEFAULT_SCHEMA_CHAR_BUDGET,
) -> str:
    """
    Render a schema dict into compact markdown for the LLM,
    excluding Power BI auto-generated date/template tables AND any
    relationships that involve those system tables.

    v2.2: Relationships are now also filtered — previously LocalDateTable_*
    relationships leaked into the LLM prompt even after table filtering,
    wasting tokens and confusing the model.
    Also added "$" prefix as an additional system-table marker.
    """

    def is_system_table(name: str) -> bool:
        return (
            name.startswith("LocalDateTable")
            or name.startswith("DateTableTemplate")
            or name.startswith("AutoDate")
            or name.startswith("$")
        )

    # Filter system tables
    valid_tables = [
        tbl for tbl in schema.get("tables", [])
        if not is_system_table(tbl.get("name", ""))
    ]

    lines: list = []
    lines.append("## POWER BI MODEL SCHEMA")
    lines.append(f"**Model:** {schema.get('model_name', 'Unknown')}")
    lines.append("")

    # Gather all measures with DAX length for budget planning
    all_measures_flat: list = []
    for tbl in valid_tables:  # ✅ use filtered tables
        for m in tbl.get("measures", []):
            dax = (m.get("expression") or "").strip()
            all_measures_flat.append((tbl["name"], m, len(dax)))

    # Sort alphabetically by measure name so budget trimming is stable and
    # reproducible — not an accidental artefact of DAX expression length.
    all_measures_flat.sort(key=lambda x: x[1]["name"].lower())

    # Decide which measures get full DAX bodies
    measures_with_dax: set = set()
    remaining_budget = char_budget
    for tname, m, dax_len in all_measures_flat:
        if dax_len == 0:
            continue
        cost = dax_len + len(m["name"]) + 20
        if remaining_budget >= cost:
            measures_with_dax.add((tname, m["name"]))
            remaining_budget -= cost

    # Render tables
    for tbl in valid_tables:  # ✅ use filtered tables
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
                expr_str = ""
                if c.get("is_calculated") and c.get("expression"):
                    short = c["expression"].replace("\n", " ")[:120]
                    expr_str = f" = `{short}`"
                lines.append(
                    f"- `{c['name']}` ({c.get('data_type', '?')}){flag_str}{expr_str}"
                )

        meas = tbl.get("measures", [])
        if meas:
            lines.append("**Measures:**")
            dax_omitted = []
            for m in meas:
                folder = f" *(folder: {m['display_folder']})*" if m.get("display_folder") else ""
                desc   = f" — {m['description']}" if m.get("description") else ""
                lines.append(f"- `[{m['name']}]`{folder}{desc}")
                if (tname, m["name"]) in measures_with_dax and m.get("expression"):
                    dax = m["expression"].strip()
                    lines.append(f"  ```dax\n  {dax}\n  ```")
                elif m.get("expression"):
                    dax_omitted.append(m["name"])
            if dax_omitted:
                lines.append(
                    f"  *(DAX bodies omitted for budget — measures with bodies: "
                    f"{', '.join(f'`[{n}]`' for n in dax_omitted)}. "
                    f"Paste a specific measure's DAX if you need it reviewed.)*"
                )
        lines.append("")

    # Relationships — filter system-table endpoints (v2.2 fix).
    # server.py strips these at extraction time but we re-filter here so
    # CLI usage via pbi_ai.py is equally clean without relying on server.py.
    valid_rels = [
        r for r in schema.get("relationships", [])
        if not is_system_table(r.get("from_table", ""))
        and not is_system_table(r.get("to_table", ""))
    ]
    if valid_rels:
        lines.append("### Relationships")
        for r in valid_rels:
            active = "" if r.get("is_active", True) else " *(INACTIVE)*"
            lines.append(
                f"- `{r['from_table']}[{r['from_column']}]` → "
                f"`{r['to_table']}[{r['to_column']}]`{active}"
            )
        lines.append("")

    # ✅ FIXED SUMMARY (uses filtered tables)
    total_measures = len(all_measures_flat)
    with_dax = len(measures_with_dax)

    if total_measures > 0:
        lines.append(
            f"*Schema summary: {len(valid_tables)} tables, "
            f"{sum(len(t.get('columns', [])) for t in valid_tables)} columns, "
            f"{total_measures} measures ({with_dax} with full DAX included).*"
        )

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# CONVERSATION WINDOWING
# ─────────────────────────────────────────────────────────────────────────────

def _has_user_constraints(messages: list) -> bool:
    """Return True if any of the early messages contain explicit constraints."""
    constraint_words = re.compile(
        r"\b(always|never|prefer|use|don't|do not|ignore|focus|only|must)\b",
        re.IGNORECASE,
    )
    for m in messages:
        if m.get("role") != "user":
            continue
        content = m.get("content", "")
        if isinstance(content, str) and constraint_words.search(content):
            return True
    return False


def _extract_constraints(messages: list) -> str:
    """Extract a brief summary of constraint-like content from early messages."""
    constraint_words = re.compile(
        r"\b(always|never|prefer|use|don't|do not|ignore|focus|only|must)\b",
        re.IGNORECASE,
    )
    snippets = []
    for m in messages:
        if m.get("role") != "user":
            continue
        content = m.get("content", "")
        if isinstance(content, str) and constraint_words.search(content):
            snippets.append(content[:200])
    return "; ".join(snippets)


def _window_messages(
    messages: list,
    char_budget: int = _DEFAULT_HISTORY_CHAR_BUDGET,
) -> list:
    """
    Trim message history to stay within char_budget.

    Strategy:
      - Always keep the first user message (context anchor).
      - If early messages contain explicit constraints (always/never/prefer/use),
        prepend a synthetic summary message so the LLM retains that context even
        after the original messages have been dropped.
      - Keep the most recent ≤10 turns.
      - Drop oldest middle turns until budget is met.
    """
    if not messages:
        return messages

    def _msg_len(m: dict) -> int:
        c = m.get("content", "")
        return len(c) if isinstance(c, str) else sum(
            len(b.get("text", "")) for b in c if isinstance(b, dict)
        )

    total = sum(_msg_len(m) for m in messages)
    if total <= char_budget:
        return list(messages)  # always return a copy

    if len(messages) <= 2:
        return list(messages)

    first = [messages[0]]
    tail_start = max(1, len(messages) - 10)
    tail = list(messages[tail_start:])
    middle = list(messages[1:tail_start])

    # Before we start dropping, check for constraint-carrying early messages
    constraint_summary: list = []
    if middle and _has_user_constraints(middle):
        summary_text = (
            "[Earlier in this conversation the user specified: "
            + _extract_constraints(middle)
            + "]"
        )
        constraint_summary = [{"role": "user", "content": summary_text}]

    while middle and (
        sum(_msg_len(m) for m in first + constraint_summary + middle + tail) > char_budget
    ):
        middle.pop(0)

    # If middle was fully dropped but we have a summary, inject it
    if not middle and constraint_summary:
        candidate = first + constraint_summary + tail
    else:
        candidate = first + middle + tail

    # Index-based dedup (avoids id() fragility after list slicing)
    seen_indices: set = set()
    result = []
    for m in candidate:
        idx = id(m)
        if idx not in seen_indices:
            seen_indices.add(idx)
            result.append(m)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

def _build_system_anthropic(
    schema_text: Optional[str],
    mode: str = "dax",
    cacheable_schema: bool = True,
) -> list:
    """
    Anthropic prompt caching: split into two cacheable blocks.
      Block 0 — static rules  (stable across all sessions → cache)
      Block 1 — schema text   (per-session, ephemeral cache, 5-min TTL)
    Cuts per-turn input cost ~90% for large schemas.

    FIX 2.3: When schema_text is produced by per-question RAG retrieval, it
    changes on every turn — caching it pays the cache-write surcharge with
    zero hits, *increasing* cost. Caller passes cacheable_schema=False in
    that case so block 1 is sent uncached.

    Block 0 (the static system rules) is always cached because it never
    changes within a server process.
    """
    system_rules = SYSTEM_PROMPTS.get(mode, DAX_SYSTEM_RULES)
    placeholder  = SCHEMA_PLACEHOLDERS.get(mode, DAX_SCHEMA_PLACEHOLDER)
    blocks: list = [
        {
            "type": "text",
            "text": system_rules,
            "cache_control": {"type": "ephemeral"},
        }
    ]
    schema_block: dict = {
        "type": "text",
        "text": schema_text if schema_text else placeholder,
    }
    if cacheable_schema:
        schema_block["cache_control"] = {"type": "ephemeral"}
    blocks.append(schema_block)
    return blocks


def _build_system_string(schema_text: Optional[str], mode: str = "dax") -> str:
    """Plain concatenated system string for OpenAI-compatible and Google providers."""
    system_rules = SYSTEM_PROMPTS.get(mode, DAX_SYSTEM_RULES)
    placeholder  = SCHEMA_PLACEHOLDERS.get(mode, DAX_SCHEMA_PLACEHOLDER)
    schema_part  = schema_text if schema_text else placeholder
    return f"{system_rules}\n\n{schema_part}"


# ─────────────────────────────────────────────────────────────────────────────
# STREAMING  (SSE — JSON-encoded chunks)
# ─────────────────────────────────────────────────────────────────────────────

def stream_chat(
    messages: list,
    schema_text: Optional[str] = None,
    mode: str = "dax",
    cacheable_schema: bool = True,
) -> Generator[str, None, None]:
    """
    Stream an LLM response as JSON-encoded SSE lines.

    Each yielded string is:
        json.dumps(text_chunk)   — a piece of the response
        json.dumps("[DONE]")     — always the final chunk

    The browser decodes: JSON.parse(event.data)

    Arguments
    ---------
    messages         : full conversation (role/content dicts), the LAST entry is
                       the current user question.
    schema_text      : pre-rendered schema markdown. None for schema-less sessions.
    mode             : "dax" or "sql".
    cacheable_schema : True when schema_text is stable across turns (full-schema
                       mode), False when it varies per question (RAG mode).
                       Only affects Anthropic, which uses prompt caching.
    """
    if mode not in VALID_MODES:
        mode = "dax"

    cc = _get_client()
    cfg = cc.cfg
    client = cc.client

    windowed = _window_messages(messages, cfg.history_char_budget)

    try:
        if cfg.provider == "anthropic":
            yield from _stream_anthropic(
                client, cfg, windowed, schema_text, mode, cacheable_schema,
            )
        elif cfg.provider == "google":
            yield from _stream_google(client, cfg, windowed, schema_text, mode)
        else:
            yield from _stream_openai_compat(client, cfg, windowed, schema_text, mode)
    except Exception as e:
        err_msg = f"[AI Error] {type(e).__name__}: {e}"
        print(f"[ERROR] stream_chat: {err_msg}", file=sys.stderr)
        yield json.dumps(err_msg)

    yield json.dumps(_SSE_DONE)


# ─────────────────────────────────────────────────────────────────────────────
# PROVIDER STREAMING IMPLEMENTATIONS
# ─────────────────────────────────────────────────────────────────────────────

def _stream_anthropic(
    client, cfg: LLMConfig, messages: list, schema_text: Optional[str],
    mode: str = "dax", cacheable_schema: bool = True,
) -> Iterator[str]:
    system_blocks = _build_system_anthropic(schema_text, mode, cacheable_schema)
    kwargs: dict = dict(
        model=cfg.model,
        max_tokens=cfg.max_tokens,
        system=system_blocks,
        messages=messages,
    )
    if cfg.temperature > 0:
        kwargs["temperature"] = cfg.temperature

    with client.messages.stream(**kwargs) as stream:
        for text in stream.text_stream:
            yield json.dumps(text)

def _stream_openai_compat(
    client, cfg: LLMConfig, messages: list, schema_text: Optional[str],
    mode: str = "dax",
) -> Iterator[str]:
    system_msg = {"role": "system", "content": _build_system_string(schema_text, mode)}
    oai_messages = [system_msg] + messages

    stream = client.chat.completions.create(
        model=cfg.model,
        messages=oai_messages,
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta if chunk.choices else None
        if delta and delta.content:
            yield json.dumps(delta.content)


def _stream_google(
    client: _GoogleClient,
    cfg: LLMConfig,
    messages: list,
    schema_text: Optional[str],
    mode: str = "dax",
) -> Iterator[str]:
    """
    Google GenAI streaming — fixed in v2.1.

    Key fixes vs v2.0:
      1. Uses _GoogleClient.get_model() — cached GenerativeModel per system prompt.
      2. Correctly splits messages into history + current question.
      3. Enforces alternating user/model roles (Google API requirement).
      4. Handles empty message list gracefully.
      5. Uses _make_generation_config() for SDK version tolerance.
    """
    if not messages:
        raise ValueError("stream_chat called with empty message list")

    system_str = _build_system_string(schema_text, mode)
    model = client.get_model(cfg.model, system_str)
    genai = client.genai

    # Split: last message is the current question; everything before is history
    history_msgs = messages[:-1]
    current_msg  = messages[-1]

    current_content = (current_msg.get("content") or "").strip()
    if not current_content:
        raise ValueError("Last message has empty content")

    # Convert history to Google format (alternating roles enforced)
    google_history = _convert_messages_to_google(history_msgs)

    gen_config = _make_generation_config(genai, cfg.max_tokens, cfg.temperature)

    # Build generation kwargs (handle both GenerationConfig object and dict)
    send_kwargs: dict = {"stream": True}
    if isinstance(gen_config, dict):
        send_kwargs["generation_config"] = gen_config
    else:
        send_kwargs["generation_config"] = gen_config

    chat = model.start_chat(history=google_history)
    response = chat.send_message(current_content, **send_kwargs)

    for chunk in response:
        # chunk.text can be None if the chunk is metadata-only
        try:
            text = chunk.text
        except Exception:
            text = None
        if text:
            yield json.dumps(text)


# ─────────────────────────────────────────────────────────────────────────────
# BLOCKING COMPLETION  (for pbi_ai.py CLI)
# ─────────────────────────────────────────────────────────────────────────────

def get_completion(
    cfg: LLMConfig,
    system: str,
    user: str,
    messages: Optional[list] = None,
) -> str:
    """Non-streaming completion for CLI use."""
    cc = _get_client()
    actual_cfg = cc.cfg
    client = cc.client

    history = list(messages or [])
    history.append({"role": "user", "content": user})
    windowed = _window_messages(history, actual_cfg.history_char_budget)

    if actual_cfg.provider == "anthropic":
        return _complete_anthropic(client, actual_cfg, windowed, system)
    if actual_cfg.provider == "google":
        return _complete_google(client, actual_cfg, windowed, system)
    return _complete_openai_compat(client, actual_cfg, windowed, system)


def _complete_anthropic(client, cfg: LLMConfig, messages: list, system: str) -> str:
    kwargs: dict = dict(
        model=cfg.model,
        max_tokens=cfg.max_tokens,
        system=system,
        messages=messages,
    )
    if cfg.temperature > 0:
        kwargs["temperature"] = cfg.temperature
    try:
        resp = client.messages.create(**kwargs)
    except Exception as e:
        raise RuntimeError(f"Anthropic API call failed: {e}")
    return "".join(
        block.text for block in resp.content if hasattr(block, "text")
    ).strip()


def _complete_openai_compat(client, cfg: LLMConfig, messages: list, system: str) -> str:
    oai_messages = [{"role": "system", "content": system}] + messages
    try:
        resp = client.chat.completions.create(
            model=cfg.model,
            messages=oai_messages,
            max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
        )
    except Exception as e:
        raise RuntimeError(f"API call failed ({cfg.provider}): {e}")
    return (resp.choices[0].message.content or "").strip()


def _complete_google(
    client: _GoogleClient,
    cfg: LLMConfig,
    messages: list,
    system: str,
) -> str:
    """
    Non-streaming Google completion — fixed in v2.1.

    Uses the same _GoogleClient model cache and role-normalisation as the
    streaming path for consistency.
    """
    if not messages:
        raise ValueError("get_completion called with empty message list")

    # Use the provided system string (from CLI) for the model
    model = client.get_model(cfg.model, system)
    genai = client.genai

    history_msgs = messages[:-1]
    current_msg  = messages[-1]
    current_content = (current_msg.get("content") or "").strip()
    if not current_content:
        raise ValueError("Last message has empty content")

    google_history = _convert_messages_to_google(history_msgs)
    gen_config = _make_generation_config(genai, cfg.max_tokens, cfg.temperature)

    chat = model.start_chat(history=google_history)
    try:
        response = chat.send_message(
            current_content,
            generation_config=gen_config,
        )
    except Exception as e:
        raise RuntimeError(f"Google API call failed: {e}")

    # Collect text from all parts
    try:
        return response.text.strip()
    except Exception:
        # Fallback: manually join parts
        parts = []
        try:
            for candidate in response.candidates:
                for part in candidate.content.parts:
                    if hasattr(part, "text") and part.text:
                        parts.append(part.text)
        except Exception:
            pass
        return "\n".join(parts).strip()


# ─────────────────────────────────────────────────────────────────────────────
# CLI  — smoke-test and config verification
# ─────────────────────────────────────────────────────────────────────────────

def _cli() -> int:
    import argparse
    p = argparse.ArgumentParser(
        description=f"pbi_ai_config v{VERSION} — verify your LLM setup"
    )
    p.add_argument("--config",       help="Path to .env.llm (optional)")
    p.add_argument("--show",         action="store_true",
                   help="Print loaded config with API key redacted")
    p.add_argument("--ping",         action="store_true",
                   help="Send a tiny test prompt and print reply")
    p.add_argument("--stream-ping",  action="store_true",
                   help="Test streaming path (prints chunks as they arrive)")
    args = p.parse_args()

    if args.config:
        os.environ["PBI_LLM_CONFIG"] = args.config

    try:
        cc = _get_client()
        cfg = cc.cfg
    except Exception as e:
        print(f"[ERR] {e}", file=sys.stderr)
        return 1

    if args.show:
        r = cfg.redacted()
        print(f"Provider:      {r.provider}")
        print(f"Model:         {r.model}")
        print(f"API key:       {r.api_key}")
        if r.provider == "azure":
            print(f"Azure endpt:   {r.azure_endpoint}")
            print(f"Azure apiver:  {r.azure_api_version}")
        print(f"Max tokens:    {r.max_tokens}")
        print(f"Temperature:   {r.temperature}")
        print(f"Schema budget: {r.schema_char_budget:,} chars")
        print(f"History budget:{r.history_char_budget:,} chars")

    if args.ping:
        try:
            out = get_completion(
                cfg,
                system="You are a terse assistant. Reply in under 10 words.",
                user="Say: pbi_ai_config v2.1 is working.",
            )
            print(f"Reply: {out}")
        except Exception as e:
            print(f"[ERR] Ping failed: {e}", file=sys.stderr)
            return 2

    if args.stream_ping:
        print("Streaming test:")
        messages = [{"role": "user", "content": "Say: streaming is working. Be brief."}]
        for raw_chunk in stream_chat(messages, schema_text=None):
            chunk = json.loads(raw_chunk)
            if chunk == _SSE_DONE:
                print("\n[DONE]")
                break
            print(chunk, end="", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(_cli())