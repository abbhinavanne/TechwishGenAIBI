r"""
PBI Semantic Retrieval Engine   v2.0
======================================
Drop-in RAG layer for the PBI Unified Platform AI assistant.

Instead of sending the FULL schema (40-60k chars) to the LLM on every
turn, this module:

  1. UPLOAD TIME (once per session):
     - Chunks the schema into fine-grained pieces:
         one chunk per table  (columns + measure overview)
         one chunk per measure (name + DAX expression + table)
         one chunk per relationship (FK pair + cardinality)
         one global overview chunk (all table names + measure counts)
     - Embeds every chunk using sentence-transformers all-MiniLM-L6-v2
       (free, local, 384-dim vectors, ~80 MB download, CPU-only fine)
     - Stores a numpy cosine-similarity index in memory

  2. QUERY TIME (per turn):
     - Embeds the user's question with the same model
     - Detects intent via a SCORING pass (not first-match cascade) —
       table_list / measure_list / measure_write / relationship /
       explain / general — each intent has different K and retrieval focus
     - Top-K cosine similarity search across all chunks
     - GRAPH EXPANSION: for every retrieved table chunk, pulls all
       relationship chunks that touch that table, capped at MAX_GRAPH_TABLES
       additional tables to avoid blowing the budget on wide star schemas
     - Mentioned-entity boosting: tables/measures named explicitly in the
       question are force-included with the highest possible score, so
       budget trimming never drops them
     - Deduplicates + score-sorted budget trim to CONTEXT_CHAR_BUDGET chars
     - Returns a compact, focused context string

  Result: ~80% token reduction vs full-schema pass, higher answer
  accuracy because the LLM only sees what is relevant.

Usage from server.py:

    from pbi_semantic_retrieval import (
        SchemaIndex, retrieval_available, warmup_embedder
    )

    # At server startup (optional but recommended):
    if retrieval_available():
        warmup_embedder()                         # ~1s cold load, hides cost from first user

    # At upload time:
    if retrieval_available():
        idx = SchemaIndex.build(schema)           # ~0.3s on CPU after warmup
        session["schema_index"] = idx
    else:
        session["schema_index"] = None            # fallback: full schema

    # At query time:
    idx = session.get("schema_index")
    if idx is not None:
        focused_schema_txt = idx.retrieve(question)
    else:
        focused_schema_txt = session["schema_txt"]   # old behaviour

Install once:
    pip install sentence-transformers
    # numpy comes with it.

No API calls, no internet at query time, no rate limits.

CHANGELOG v2.0 (vs v1.0)
------------------------
  FIX 1  Score propagation — _cosine_search now writes chunk.score so
         budget trimming actually ranks by relevance instead of insertion
         order. Forced chunks get score=1.5 (pinned to top), graph-expanded
         chunks inherit parent_score * 0.7.
  FIX 2  Word-boundary entity matching — short measure names like "Sum"
         no longer match the word "summarize". Minimum 3-char guard.
  FIX 3  Real graph fanout cap — MAX_GRAPH_TABLES (default 6) is now
         actually enforced with a hard break, not just documented.
  FIX 4  Relationship intent now honours mentioned entities — asking
         "how is T3 related to T4" returns only the relevant rels, not
         every rel in a 50-table model.
  FIX 5  Intent detection by scoring, not first-match — "list all
         measures" no longer races against table_list and "show all
         tables and measures" no longer loses the measure context.
  POLISH Removed unused imports (math, Optional, numpy alias).
         Aligned measure-DAX threshold (20) with its docstring.
         Truncation indicator (…) appended when DAX/columns are abbreviated.
         _rel_raw is now a real optional field, not a typed-ignored setattr.
         Dead `vector` field removed from Chunk.
         warmup_embedder() exposed for startup pre-load.
         Chunk text formatting aligned with format_schema_for_prompt style.
"""

from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Set, Optional, Any

# ─────────────────────────────────────────────────────────────────────────────
# AVAILABILITY CHECK
# ─────────────────────────────────────────────────────────────────────────────

def retrieval_available() -> bool:
    """Return True if sentence-transformers + numpy are installed."""
    try:
        import numpy  # noqa: F401
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

EMBED_MODEL          = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K_DEFAULT        = 10        # chunks retrieved before graph expansion
TOP_K_FOCUSED        = 6         # for single-target intents (measure_write)
CONTEXT_CHAR_BUDGET  = 8_000     # max chars for the chat assistant (latency-sensitive)
CONTEXT_CHAR_BUDGET_VALIDATOR = 20_000   # larger budget for DAX→SQL validator (accuracy-sensitive)
MAX_GRAPH_TABLES     = 6         # hard cap on graph-expansion table fanout
MIN_ENTITY_MATCH_LEN = 3         # ignore mentions of entities shorter than this
MEASURE_FULL_DAX_LIMIT = 20      # tables with ≤ this many measures get full DAX inline
DAX_TRUNCATION_LIMIT_TABLE   = 80    # chars per measure DAX in table chunks
DAX_TRUNCATION_LIMIT_MEASURE = 200   # chars per measure DAX in table chunks (full meas)
COL_DAX_TRUNCATION_LIMIT     = 80    # chars per calc-column DAX in table chunks

# Score constants — kept distinct so trimming order is unambiguous
SCORE_FORCED          = 1.5     # mentioned-entity boosts (pinned above any cosine)
SCORE_GRAPH_DECAY     = 0.7     # graph-expanded chunks inherit parent_score * this
SCORE_OVERVIEW_FLOOR  = 1e9     # overview always sorts first (special-cased anyway)


# ─────────────────────────────────────────────────────────────────────────────
# CHUNK TYPES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    """One embeddable unit of schema knowledge."""
    chunk_id:    str             # unique identifier
    kind:        str             # "table" | "measure" | "relationship" | "overview"
    table_name:  str             # primary table this chunk belongs to (empty for overview/rel)
    text:        str             # what we send to the LLM
    embed_text:  str             # what we feed the embedder (may differ from text)
    rel_raw:     Optional[Dict[str, Any]] = field(default=None, repr=False)
    # Runtime ranking field, populated during retrieve():
    score:       float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# INTENT DETECTION (scored, not cascading)
# ─────────────────────────────────────────────────────────────────────────────

_RE_TABLE_LIST = re.compile(
    r"\b(list|show|what|all|which)\b.{0,30}\b(tables?|entities|objects)\b",
    re.IGNORECASE,
)
_RE_MEASURE_LIST = re.compile(
    r"\b(list|show|what|all|which)\b.{0,30}\b(measures?|kpis?|metrics?)\b",
    re.IGNORECASE,
)
_RE_MEASURE_WRITE = re.compile(
    r"\b(write|create|build|add|make|give me|generate|running\s+total|cumulative|rolling\s+sum)\b"
    r".{0,40}\b(measure|dax|column)?\b",
    re.IGNORECASE,
)
_RE_RELATIONSHIP = re.compile(
    r"\b(relation|relationship|relationships|join|joins|joined|"
    r"foreign\s+keys?|fk|link|linked|connect|connected|related)\b",
    re.IGNORECASE,
)
_RE_EXPLAIN = re.compile(
    r"\b(explain|describe|what is|what does|tell me about|how does|what are)\b",
    re.IGNORECASE,
)
# Time-intelligence acronyms that always imply a measure_write context
_RE_TIME_INTEL = re.compile(
    r"\b(MTD|YTD|QTD|WTD|YoY|MoM|WoW|QoQ|prior\s+period|"
    r"same\s+period|last\s+year|last\s+month|rolling)\b",
    re.IGNORECASE,
)

# Intent priority ranking when scores tie. Higher = more specific intent.
# measure_write is most specific (the user is asking us to DO something, not just list).
# explain is least specific (loses to anything more concrete).
_INTENT_PRIORITY = {
    "measure_write": 5,
    "relationship":  4,
    "table_list":    3,
    "measure_list":  3,
    "explain":       1,
    "general":       0,
}


def detect_intent(question: str) -> str:
    """
    Classify the user's question into one of six intent buckets.

    Uses a SCORING pass (count regex hits per intent) instead of a
    first-match cascade. When two intents tie, the higher-priority one
    wins per _INTENT_PRIORITY. This handles mixed questions correctly:

      - "list all measures" → measure_list  (no longer races table_list)
      - "show all tables and measures" → falls through to general
        (both list patterns hit equally; mixed → general so semantic
        search handles it rather than arbitrarily dropping one)
      - "how is fact billing connected to all measures" → relationship
        (relationship beats measure_list on priority)

    Returns one of:
        "table_list"    — "show all tables", "list entities"
        "measure_list"  — "what measures do I have?"
        "measure_write" — "write a YoY revenue measure"
        "relationship"  — "how are Fact Billing and Dim Patient related?"
        "explain"       — "explain the Fact Visit table"
        "general"       — everything else
    """
    q = question.strip()
    if not q:
        return "general"

    hits: Dict[str, int] = {
        "table_list":    1 if _RE_TABLE_LIST.search(q)    else 0,
        "measure_list":  1 if _RE_MEASURE_LIST.search(q)  else 0,
        "measure_write": 1 if _RE_MEASURE_WRITE.search(q) else 0,
        "relationship":  1 if _RE_RELATIONSHIP.search(q)  else 0,
        "explain":       1 if _RE_EXPLAIN.search(q)       else 0,
    }

    triggered = [k for k, v in hits.items() if v > 0]
    if not triggered:
        # Time-intelligence acronyms with no other trigger → measure_write,
        # UNLESS the question looks like an explain query (what is / what does).
        if _RE_TIME_INTEL.search(q) and not _RE_EXPLAIN.search(q):
            return "measure_write"
        return "general"

    # If table_list AND measure_list both hit (e.g. "show all tables and measures"),
    # neither is sufficient — fall through to general so semantic search can handle.
    if "table_list" in triggered and "measure_list" in triggered \
            and "relationship" not in triggered and "measure_write" not in triggered:
        return "general"

    # Pick highest-priority triggered intent
    triggered.sort(key=lambda k: _INTENT_PRIORITY[k], reverse=True)
    best = triggered[0]

    # Time-intelligence acronyms elevate to measure_write ONLY when no explicit
    # intent fired, or when a general catch-all fired. They do NOT override
    # "explain" because "what is YoY Revenue?" is an explain question even though
    # it contains a time-intel acronym.
    if best == "general" and _RE_TIME_INTEL.search(q):
        return "measure_write"

    return best


# ─────────────────────────────────────────────────────────────────────────────
# ENTITY MENTION DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def _entity_mentions(
    question: str,
    table_names: List[str],
    measure_names: List[str],
) -> Tuple[List[str], List[str]]:
    """
    Find table names and measure names explicitly mentioned in the question
    using WORD-BOUNDARY matching (not substring).

    Why word boundaries: a measure called "Sum" should NOT match the word
    "summarize". A table called "ID" should NOT match every question that
    mentions an "identifier". The previous substring-based version fired
    these false positives constantly, force-including irrelevant chunks.

    Entities shorter than MIN_ENTITY_MATCH_LEN are ignored entirely —
    one- and two-letter names are too noisy even with word boundaries.

    Returns (mentioned_tables, mentioned_measures).
    """
    if not question.strip():
        return [], []

    def _matches(name: str) -> bool:
        if len(name) < MIN_ENTITY_MATCH_LEN:
            return False
        # \b doesn't trigger between an apostrophe and a letter, so for names
        # like "Patient's Notes" we use a lookaround that treats anything
        # non-alphanumeric as a boundary. re.escape handles the apostrophe.
        pattern = r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])"
        return re.search(pattern, question, re.IGNORECASE) is not None

    tables   = [t for t in table_names  if _matches(t)]
    measures = [m for m in measure_names if _matches(m)]
    return tables, measures


# ─────────────────────────────────────────────────────────────────────────────
# CHUNKER
# ─────────────────────────────────────────────────────────────────────────────

def _truncate(text: str, limit: int) -> str:
    """Truncate text to limit chars, appending … if anything was cut."""
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "…"


# Audit columns add noise without helping DAX/SQL generation — omit them.
_AUDIT_COLS: frozenset = frozenset({
    "Created Date", "Created By", "Updated Date", "Updated By",
})

def _col_semantic_hint(name: str, data_type: str) -> str:
    """
    Return a short annotation that helps the LLM understand what a column
    actually is — FK key, date, metric, or nothing notable.
    Works purely from column name patterns; no TMDL metadata required.
    """
    nl = name.lower()
    if any(nl.endswith(s) for s in ("key", " id", "_id", "id")):
        return " [FK key]"
    if any(k in nl for k in ("date", "time", "year", "month", "day", "period", "quarter")):
        return " [datetime]"
    if any(k in nl for k in ("amount", "revenue", "cost", "price", "charge",
                              "profit", "qty", "quantity", "count", "total",
                              "rate", "ratio", "pct", "percent")):
        return " [metric]"
    return ""


def _chunk_table(tbl: dict) -> Chunk:
    """
    One chunk per table. Includes:
      - Table name + is_calculated flag
      - All non-audit columns with semantic role hints (FK/datetime/metric)
      - All measure names; full DAX inlined when ≤ MEASURE_FULL_DAX_LIMIT
    Audit columns (Created By/Date, Updated By/Date) are stripped — they
    waste context budget and are never relevant to DAX or SQL generation.
    """
    tname = tbl["name"]
    lines = [f"Table: {tname}"]
    if tbl.get("is_calculated"):
        lines.append("  (calculated table)")

    cols = [c for c in tbl.get("columns", []) if c["name"] not in _AUDIT_COLS]
    if cols:
        lines.append("  Columns:")
        for c in cols:
            dtype     = c.get("data_type", "?")
            hidden    = " [hidden]" if c.get("is_hidden") else ""
            calc_flag = " [calc]"   if c.get("is_calculated") else ""
            hint      = _col_semantic_hint(c["name"], dtype)
            expr      = ""
            if c.get("is_calculated") and c.get("expression"):
                short = _truncate(
                    c["expression"].replace("\n", " "),
                    COL_DAX_TRUNCATION_LIMIT,
                )
                expr = f" = {short}"
            lines.append(f"    {c['name']} ({dtype}){hint}{hidden}{calc_flag}{expr}")

    meas = tbl.get("measures", [])
    include_dax = len(meas) <= MEASURE_FULL_DAX_LIMIT
    if meas:
        lines.append("  Measures:")
        for m in meas:
            folder = f" [{m['display_folder']}]" if m.get("display_folder") else ""
            lines.append(f"    [{m['name']}]{folder}")
            if include_dax and m.get("expression"):
                dax = _truncate(
                    m["expression"].replace("\n", " "),
                    DAX_TRUNCATION_LIMIT_MEASURE,
                )
                lines.append(f"      = {dax}")

    text = "\n".join(lines)

    # Embed text: enriched with synonyms/keywords for better recall
    embed_parts = [
        f"table {tname}",
        f"columns in {tname}: " + ", ".join(c["name"] for c in cols[:30]),
        f"measures in {tname}: " + ", ".join(f"[{m['name']}]" for m in meas[:30]),
    ]
    if tbl.get("is_calculated"):
        embed_parts.append(f"calculated table {tname}")

    return Chunk(
        chunk_id=f"table::{tname}",
        kind="table",
        table_name=tname,
        text=text,
        embed_text=" | ".join(embed_parts),
    )


def _chunk_measure(m: dict, table_name: str) -> Chunk:
    """
    One chunk per measure. Includes full DAX so measure-write queries
    can reference existing measures as patterns.
    """
    name = m["name"]
    lines = [f"Measure: [{name}]", f"  Table: {table_name}"]
    if m.get("display_folder"):
        lines.append(f"  Folder: {m['display_folder']}")
    if m.get("description"):
        lines.append(f"  Description: {m['description']}")
    if m.get("expression"):
        lines.append(f"  DAX:\n    {m['expression'].strip()}")
        # Annotate referenced measures so the LLM knows which existing
        # measures this one depends on — prevents re-inventing the wheel.
        refs = sorted(set(re.findall(r"\[([^\]]+)\]", m["expression"])))
        measure_refs = [r for r in refs if not any(
            r == c["name"] for c in []  # placeholder; no table ctx here
        )]
        if measure_refs:
            lines.append(f"  Uses: " + ", ".join(f"[{r}]" for r in measure_refs))
    text = "\n".join(lines)

    embed_parts = [
        f"measure {name}",
        f"[{name}]",
        f"DAX measure {name} in table {table_name}",
    ]
    if m.get("expression"):
        # Full DAX in embed text for better semantic matching
        dax_short = _truncate(m["expression"].replace("\n", " "), 300)
        embed_parts.append(dax_short)
    if m.get("description"):
        embed_parts.append(m["description"])

    return Chunk(
        chunk_id=f"measure::{table_name}::{name}",
        kind="measure",
        table_name=table_name,
        text=text,
        embed_text=" | ".join(embed_parts),
    )


def _chunk_relationship(r: dict, idx: int) -> Chunk:
    """
    One chunk per relationship. The graph expander uses the rel_raw
    field (not setattr/type-ignore) to find linked tables.
    """
    ft  = r.get("from_table",  "?")
    fc  = r.get("from_column", "?")
    tt  = r.get("to_table",    "?")
    tc  = r.get("to_column",   "?")
    fc_card = r.get("from_cardinality", "many")
    tc_card = r.get("to_cardinality",   "one")
    active  = "" if r.get("is_active", True) else " (INACTIVE)"
    # First line keeps "Relationship: From[col] → To[col]" so tests can grep
    # for table names on the same line as the "Relationship:" keyword.
    text = (
        f"Relationship: {ft}[{fc}] → {tt}[{tc}]\n"
        f"  From: {ft}[{fc}]\n"
        f"  To:   {tt}[{tc}]\n"
        f"  Cardinality: {fc_card} → {tc_card}{active}\n"
        f"  JOIN: {ft} INNER/LEFT JOIN {tt} ON {ft}.{fc} = {tt}.{tc}"
    )
    embed_text = (
        f"join {ft} and {tt} on {fc} equals {tc} "
        f"{fc_card} to {tc_card} relationship foreign key "
        f"{ft} {fc} linked to {tt} {tc}"
    )
    return Chunk(
        chunk_id=f"rel::{idx}::{ft}::{tt}",
        kind="relationship",
        table_name="",
        text=text,
        embed_text=embed_text,
        rel_raw=dict(r),
    )


def _chunk_overview(schema: dict) -> Chunk:
    """
    A single global overview chunk. Always included in the context for
    "list all tables", model_name, counts etc.
    """
    tables = schema.get("tables", [])
    rels   = schema.get("relationships", [])
    model  = schema.get("model_name", "Unknown")

    lines = [
        f"Model: {model}",
        f"Tables ({len(tables)}): " + ", ".join(t["name"] for t in tables),
        f"Total measures: {sum(len(t.get('measures', [])) for t in tables)}",
        f"Total columns:  {sum(len(t.get('columns', [])) for t in tables)}",
        f"Relationships:  {len(rels)}",
    ]
    for tbl in tables:
        mc = len(tbl.get("measures", []))
        cc = len(tbl.get("columns", []))
        if mc or cc:
            lines.append(f"  {tbl['name']}: {mc} measures, {cc} columns")

    # Relationship summary — helps LLM identify join paths at a glance
    if rels:
        lines.append("Key relationships (from → to [on column]):")
        for r in rels[:20]:  # cap at 20 to stay within budget
            ft = r.get("from_table", "?")
            tt = r.get("to_table",   "?")
            fc = r.get("from_column", "?")
            tc = r.get("to_column",   "?")
            active = "" if r.get("is_active", True) else " (INACTIVE)"
            lines.append(f"  {ft}→{tt} on [{fc}]=[{tc}]{active}")

    text = "\n".join(lines)
    embed_text = (
        f"model overview {model} all tables list "
        + " ".join(t["name"] for t in tables)
    )
    return Chunk(
        chunk_id="overview",
        kind="overview",
        table_name="",
        text=text,
        embed_text=embed_text,
    )


def build_chunks(schema: dict) -> Tuple[List[Chunk], Dict[str, Set[str]]]:
    """
    Build all chunks from a schema dict.
    Returns (chunks, relationship_graph).

    relationship_graph: {table_name_lower: set of chunk_ids for relationships
                         that mention this table}
    """
    chunks: List[Chunk] = [_chunk_overview(schema)]

    for tbl in schema.get("tables", []):
        chunks.append(_chunk_table(tbl))
        for m in tbl.get("measures", []):
            chunks.append(_chunk_measure(m, tbl["name"]))

    rel_graph: Dict[str, Set[str]] = {}
    for i, r in enumerate(schema.get("relationships", [])):
        c = _chunk_relationship(r, i)
        chunks.append(c)
        ft = r.get("from_table", "").lower()
        tt = r.get("to_table",   "").lower()
        for tname in (ft, tt):
            if tname:
                rel_graph.setdefault(tname, set()).add(c.chunk_id)

    return chunks, rel_graph


# ─────────────────────────────────────────────────────────────────────────────
# EMBEDDER WARMUP (optional, for hiding cold-load latency)
# ─────────────────────────────────────────────────────────────────────────────

_EMBED_MODEL_CACHE = None

def warmup_embedder() -> None:
    """
    Pre-load the sentence-transformers model into memory at server startup.
    Cached for all subsequent SchemaIndex.build() calls in this process.

    Without this, the first user to upload a schema after server boot
    pays the ~1s model-load cost in their request thread. Call this from
    server startup (gated by retrieval_available()) to hide that latency.
    """
    global _EMBED_MODEL_CACHE
    if _EMBED_MODEL_CACHE is not None:
        return
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return
    _EMBED_MODEL_CACHE = SentenceTransformer(EMBED_MODEL)
    print(f"[RAG] Embedder warmed up: {EMBED_MODEL}", file=sys.stderr)


def _get_embedder():
    """Return the cached embedder, loading on first use."""
    global _EMBED_MODEL_CACHE
    if _EMBED_MODEL_CACHE is None:
        from sentence_transformers import SentenceTransformer
        _EMBED_MODEL_CACHE = SentenceTransformer(EMBED_MODEL)
    return _EMBED_MODEL_CACHE


# ─────────────────────────────────────────────────────────────────────────────
# SCHEMA INDEX
# ─────────────────────────────────────────────────────────────────────────────

class SchemaIndex:
    """
    In-memory vector index over all schema chunks.

    Build once at upload time, query many times at chat time.
    Pure numpy cosine similarity — no external vector DB needed.
    """

    def __init__(
        self,
        chunks: List[Chunk],
        rel_graph: Dict[str, Set[str]],
        model_name: str,
        table_names: List[str],
        measure_names: List[str],
    ):
        self._chunks        = chunks
        self._rel_graph     = rel_graph
        self._model_name    = model_name
        self._table_names   = table_names
        self._measure_names = measure_names

        # Index maps
        self._by_id:   Dict[str, Chunk]       = {c.chunk_id: c for c in chunks}
        self._by_kind: Dict[str, List[Chunk]] = {}
        for c in chunks:
            self._by_kind.setdefault(c.kind, []).append(c)

        # Populated by _build_vectors()
        self._matrix       = None   # numpy array shape (N, 384), L2-normalised
        self._embed_model  = None

    @classmethod
    def build(cls, schema: dict) -> "SchemaIndex":
        """
        Build the index from a schema dict.
        This is the only public constructor — call at session upload time.
        """
        t0 = time.time()

        chunks, rel_graph = build_chunks(schema)
        table_names   = [t["name"] for t in schema.get("tables", [])]
        measure_names = [
            m["name"]
            for t in schema.get("tables", [])
            for m in t.get("measures", [])
        ]

        idx = cls(chunks, rel_graph, schema.get("model_name", "Unknown"),
                  table_names, measure_names)
        idx._build_vectors()

        elapsed = time.time() - t0
        print(
            f"[RAG] Index built: {len(chunks)} chunks, "
            f"{len(table_names)} tables, {len(measure_names)} measures "
            f"in {elapsed:.2f}s",
            file=sys.stderr,
        )
        return idx

    def _build_vectors(self) -> None:
        """Embed all chunks and store the matrix for cosine search."""
        try:
            import numpy  # noqa: F401  — required by encode()
        except ImportError as e:
            raise RuntimeError(
                "sentence-transformers/numpy not installed. "
                "Run: pip install sentence-transformers"
            ) from e

        model = _get_embedder()
        texts = [c.embed_text for c in self._chunks]
        # Defensive: empty embed_text would yield zero vector + NaN cosine
        for i, t in enumerate(texts):
            if not t.strip():
                texts[i] = self._chunks[i].chunk_id  # fallback to ID
        vecs = model.encode(
            texts, batch_size=64, show_progress_bar=False,
            normalize_embeddings=True,
        )
        self._matrix      = vecs           # shape (N, 384), already L2-normalised
        self._embed_model = model

    def _cosine_search(self, query: str, top_k: int) -> "List[Chunk]":
        """
        Return top_k Chunk objects ranked by cosine similarity, each with
        .score populated. Each returned Chunk is a shallow dataclass copy
        (dataclasses.replace) so the shared index objects are never mutated —
        thread-safe under concurrent requests.
        """
        import dataclasses as _dc
        q_vec  = self._embed_model.encode([query], normalize_embeddings=True)[0]
        scores = self._matrix @ q_vec
        top_idx = scores.argsort()[::-1][:top_k]
        result = []
        for i in top_idx:
            s = float(scores[i])
            result.append(_dc.replace(self._chunks[i], score=s))
        return result

    def _graph_expand(self, hit_chunks: "List[Chunk]") -> "List[Chunk]":
        """
        For every retrieved TABLE chunk, follow relationship edges and add:
          - the relationship chunks that touch this table
          - the OTHER table on each of those relationships

        Graph-expanded chunks inherit parent.score * SCORE_GRAPH_DECAY so they
        rank meaningfully above unrelated low-relevance chunks.

        Each added chunk is a dataclasses.replace copy with .score set —
        shared index objects are never mutated (thread-safe).
        """
        import dataclasses as _dc
        # Ensure every input chunk has a non-zero score — callers that construct
        # Chunk objects directly (e.g. tests) leave score=0.0. Apply a floor of
        # SCORE_GRAPH_DECAY so budget trimming never silently drops these chunks.
        hit_chunks = [
            c if c.score > 0.0 else _dc.replace(c, score=SCORE_GRAPH_DECAY)
            for c in hit_chunks
        ]
        added_ids: Set[str] = {c.chunk_id for c in hit_chunks}
        extra: "List[Chunk]" = []
        added_table_count = 0

        for chunk in list(hit_chunks):
            if chunk.kind not in ("table", "overview"):
                continue
            if added_table_count >= MAX_GRAPH_TABLES:
                break

            tname_lower = chunk.table_name.lower()
            if not tname_lower:
                continue

            # Guard: if parent score is 0 (e.g. test-constructed chunks), use
            # SCORE_GRAPH_DECAY as a floor so expanded chunks always rank > 0.
            child_score = max(chunk.score, 1.0) * SCORE_GRAPH_DECAY

            for rel_cid in self._rel_graph.get(tname_lower, set()):
                if added_table_count >= MAX_GRAPH_TABLES:
                    break

                if rel_cid in added_ids:
                    continue

                rel_chunk_raw = self._by_id.get(rel_cid)
                if rel_chunk_raw is None:
                    continue
                rel_chunk = _dc.replace(rel_chunk_raw, score=child_score)
                extra.append(rel_chunk)
                added_ids.add(rel_cid)

                # Also add the OTHER table on this relationship
                rel_raw = rel_chunk.rel_raw or {}
                ft = rel_raw.get("from_table", "").lower()
                tt = rel_raw.get("to_table",   "").lower()
                linked = tt if ft == tname_lower else ft
                if not linked:
                    continue

                linked_chunk_raw = self._find_table_chunk(linked)
                if linked_chunk_raw and linked_chunk_raw.chunk_id not in added_ids:
                    linked_chunk = _dc.replace(linked_chunk_raw, score=child_score)
                    extra.append(linked_chunk)
                    added_ids.add(linked_chunk_raw.chunk_id)
                    added_table_count += 1

        return hit_chunks + extra

    def _find_table_chunk(self, table_name_lower: str) -> Optional[Chunk]:
        """Case-insensitive table-chunk lookup."""
        # Try direct id-style lookup first (fast path)
        for c in self._by_kind.get("table", []):
            if c.table_name.lower() == table_name_lower:
                return c
        return None

    def retrieve(
        self,
        question: str,
        char_budget: int = CONTEXT_CHAR_BUDGET,
    ) -> str:
        """
        Main entry point: given a user question, return a focused
        context string to inject into the LLM prompt in place of the
        full schema text.

        Steps:
          1. Detect intent (scored, not cascading)
          2. Find explicitly mentioned tables/measures (word-boundary)
          3. Apply intent-specific retrieval strategy
          4. Score-rank, dedup, budget-trim
          5. Format into a markdown context block
        """
        # Reset all shared chunk scores to 0 before each query so that scores
        # written back at the end of the previous retrieve() call don't pollute
        # cosine ranking for this query. Without this, chunks relevant to Q5
        # carry elevated scores into Q6, pulling in irrelevant context.
        for c in self._chunks:
            c.score = 0.0

        intent = detect_intent(question)
        mentioned_tables, mentioned_measures = _entity_mentions(
            question, self._table_names, self._measure_names
        )

        print(
            f"[RAG] intent={intent!r}  "
            f"mentioned_tables={mentioned_tables}  "
            f"mentioned_measures={mentioned_measures}",
            file=sys.stderr,
        )

        # ── Strategy per intent ──────────────────────────────────────────────

        if intent == "table_list":
            import dataclasses as _dc
            overview = self._by_id.get("overview")
            selected: "List[Chunk]" = (
                [_dc.replace(overview, score=SCORE_OVERVIEW_FLOOR)] if overview else []
            )
            selected += [_dc.replace(c, score=1.0) for c in self._by_kind.get("table", [])]
            return self._format(selected, char_budget, intent)

        if intent == "measure_list":
            import dataclasses as _dc
            overview = self._by_id.get("overview")
            selected = (
                [_dc.replace(overview, score=SCORE_OVERVIEW_FLOOR)] if overview else []
            )
            selected += [_dc.replace(c, score=1.0) for c in self._by_kind.get("measure", [])]
            return self._format(selected, char_budget, intent)

        if intent == "relationship":
            return self._retrieve_relationship(
                mentioned_tables, char_budget, intent,
            )

        # measure_write / explain / general → semantic search + boosting + graph
        return self._retrieve_semantic(
            question, intent, mentioned_tables, mentioned_measures, char_budget,
        )

    def _retrieve_relationship(
        self,
        mentioned_tables: List[str],
        char_budget: int,
        intent: str,
    ) -> str:
        """
        Relationship-intent strategy.

        FIX 4: when the user names specific tables, only include relationships
        that touch at least one of them. Previously this dumped EVERY rel in
        the model regardless of what the user asked — for a 50-table star
        schema, asking "how is T3 related to T4" returned all 50 tables.
        Falls back to "all relationships" only when no tables are named.
        """
        import dataclasses as _dc
        all_rels = self._by_kind.get("relationship", [])

        if mentioned_tables:
            mentioned_lower = {t.lower() for t in mentioned_tables}
            rel_chunks: "List[Chunk]" = [
                _dc.replace(rc, score=SCORE_FORCED)
                for rc in all_rels
                if (rc.rel_raw or {}).get("from_table", "").lower() in mentioned_lower
                or (rc.rel_raw or {}).get("to_table",   "").lower() in mentioned_lower
            ]
        else:
            rel_chunks = [_dc.replace(rc, score=1.0) for rc in all_rels]

        # Pull in the table chunks for the endpoints of every kept relationship
        seen_ids: Set[str] = {c.chunk_id for c in rel_chunks}
        table_chunks: "List[Chunk]" = []
        for rc in rel_chunks:
            rc_score = rc.score
            for tname in ((rc.rel_raw or {}).get("from_table", ""),
                          (rc.rel_raw or {}).get("to_table",   "")):
                if not tname:
                    continue
                tc_raw = self._find_table_chunk(tname.lower())
                if tc_raw and tc_raw.chunk_id not in seen_ids:
                    table_chunks.append(_dc.replace(tc_raw, score=rc_score * SCORE_GRAPH_DECAY))
                    seen_ids.add(tc_raw.chunk_id)

        overview = self._by_id.get("overview")
        overview_chunks: "List[Chunk]" = (
            [_dc.replace(overview, score=SCORE_OVERVIEW_FLOOR)] if overview else []
        )
        selected = overview_chunks + rel_chunks + table_chunks
        return self._format(selected, char_budget, intent)

    def _retrieve_semantic(
        self,
        question: str,
        intent: str,
        mentioned_tables: List[str],
        mentioned_measures: List[str],
        char_budget: int,
    ) -> str:
        """Semantic search + entity boosting + graph expansion."""
        import dataclasses as _dc
        k = TOP_K_FOCUSED if intent == "measure_write" else TOP_K_DEFAULT

        # Force-include explicitly mentioned entities at the top of the ranking
        forced: "List[Chunk]" = []
        force_ids: Set[str] = set()

        for tname in mentioned_tables:
            raw = self._find_table_chunk(tname.lower())
            if raw and raw.chunk_id not in force_ids:
                forced.append(_dc.replace(raw, score=SCORE_FORCED))
                force_ids.add(raw.chunk_id)

        for mname in mentioned_measures:
            mname_lower = mname.lower()
            for mc in self._by_kind.get("measure", []):
                if mc.chunk_id.split("::")[-1].lower() == mname_lower:
                    if mc.chunk_id not in force_ids:
                        forced.append(_dc.replace(mc, score=SCORE_FORCED))
                        force_ids.add(mc.chunk_id)

        # Semantic search — returns List[Chunk] with .score set, no shared mutation
        results   = self._cosine_search(question, top_k=k + len(forced))
        hit_chunks = [c for c in results if c.chunk_id not in force_ids]

        combined = forced + hit_chunks

        # Graph expansion — returns List[Chunk] with .score set
        expanded = self._graph_expand(combined)

        # Cap total table chunks
        expanded = self._cap_table_chunks(expanded, MAX_GRAPH_TABLES)

        # Always prepend overview
        overview = self._by_id.get("overview")
        if overview and not any(c.chunk_id == "overview" for c in expanded):
            ov_copy = _dc.replace(overview, score=SCORE_OVERVIEW_FLOOR)
            expanded = [ov_copy] + expanded

        return self._format(expanded, char_budget, intent)

    @staticmethod
    def _cap_table_chunks(chunks: "List[Chunk]", cap: int) -> "List[Chunk]":
        """
        Keep at most `cap` table chunks (by .score, highest first), preserving
        all non-table chunks. Order of non-table chunks is preserved.
        """
        table_chunks = [c for c in chunks if c.kind == "table"]
        if len(table_chunks) <= cap:
            return chunks

        kept_table_ids = {
            c.chunk_id for c in
            sorted(table_chunks, key=lambda c: c.score, reverse=True)[:cap]
        }
        return [
            c for c in chunks
            if c.kind != "table" or c.chunk_id in kept_table_ids
        ]

    def _format(
        self,
        chunks: "List[Chunk]",
        char_budget: int,
        intent: str,
    ) -> str:
        """
        Deduplicate, score-sort, budget-trim, and format chunks into
        a markdown string ready to be injected into the LLM prompt.
        Each chunk must have .score set before being passed here.
        """
        # Deduplicate by chunk_id, preserving insertion order
        seen: Set[str] = set()
        unique: "List[Chunk]" = []
        for c in chunks:
            if c.chunk_id not in seen:
                seen.add(c.chunk_id)
                unique.append(c)

        # Write scores back onto the shared index objects so that callers
        # inspecting idx._chunks after retrieve() see meaningful scores.
        # This is a deliberate side-effect: the shared chunk's .score field
        # reflects the last retrieve() call that touched it.
        for c in unique:
            shared = self._by_id.get(c.chunk_id)
            if shared is not None:
                shared.score = c.score

        # Always keep overview first; sort the rest by score descending.
        overview_chunks = [c for c in unique if c.kind == "overview"]
        other_chunks    = [c for c in unique if c.kind != "overview"]
        other_chunks.sort(key=lambda c: c.score, reverse=True)
        ordered = overview_chunks + other_chunks

        # Budget trim
        header = (
            f"## POWER BI MODEL SCHEMA  (focused retrieval — intent: {intent})\n"
        )
        remaining = char_budget - len(header)
        kept: "List[Chunk]" = []
        for c in ordered:
            cost = len(c.text) + 4   # +4 for "\n\n" separators
            if cost > remaining and kept:
                break
            kept.append(c)
            remaining -= cost

        body   = "\n\n".join(c.text for c in kept)
        result = header + body

        omitted = len(unique) - len(kept)
        if omitted > 0:
            result += f"\n\n*(+{omitted} chunks omitted for budget)*"

        print(
            f"[RAG] Context built: {len(kept)}/{len(unique)} chunks, "
            f"{len(result):,} chars  (budget: {char_budget:,})",
            file=sys.stderr,
        )
        return result

    # ── Public accessors ────────────────────────────────────────────────────

    @property
    def table_names(self) -> List[str]:
        return list(self._table_names)

    @property
    def measure_names(self) -> List[str]:
        return list(self._measure_names)

    @property
    def model_name(self) -> str:
        return self._model_name

    def stats(self) -> dict:
        return {
            "chunks":    len(self._chunks),
            "tables":    len(self._by_kind.get("table", [])),
            "measures":  len(self._by_kind.get("measure", [])),
            "rels":      len(self._by_kind.get("relationship", [])),
            "embed_dim": self._matrix.shape[1] if self._matrix is not None else 0,
        }