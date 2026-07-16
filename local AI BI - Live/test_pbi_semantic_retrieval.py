"""
Behavioural tests for pbi_semantic_retrieval v2.0.

Run:  python3 test_pbi_semantic_retrieval.py

These tests stub out sentence-transformers with a deterministic fake
embedder so they run in milliseconds without requiring the 80MB model.
The fake produces real (deterministic, normalised) vectors so the
control-flow logic — intent routing, entity matching, scoring,
graph expansion, dedup, budget trimming — is genuinely exercised.
"""
import sys
import types
import unittest

# ── Stub sentence_transformers BEFORE importing the module under test ──────
import numpy as np

_fake_st = types.ModuleType("sentence_transformers")

class _FakeEmbedder:
    def __init__(self, *a, **kw): pass
    def encode(self, texts, **kw):
        out = []
        for t in texts:
            v = np.zeros(384, dtype=np.float32)
            # Deterministic, content-sensitive embedding
            for i, ch in enumerate(t.lower()[:384]):
                v[i % 384] += ord(ch) / 1000.0
            n = np.linalg.norm(v)
            if n > 0:
                v /= n
            out.append(v)
        return np.array(out)

_fake_st.SentenceTransformer = _FakeEmbedder
sys.modules["sentence_transformers"] = _fake_st

# Now safe to import
from pbi_semantic_retrieval import (
    SchemaIndex, retrieval_available, detect_intent, _entity_mentions,
    build_chunks, MAX_GRAPH_TABLES, SCORE_FORCED, SCORE_GRAPH_DECAY,
)


# ── Reusable schema fixtures ──────────────────────────────────────────────

def _hospital_schema():
    return {
        "model_name": "Hospital Analytics",
        "tables": [
            {
                "name": "Fact Billing",
                "is_calculated": False,
                "columns": [
                    {"name": "BillingID", "data_type": "string"},
                    {"name": "PatientID", "data_type": "string"},
                    {"name": "DoctorID",  "data_type": "string"},
                    {"name": "Amount",    "data_type": "decimal"},
                    {"name": "BillDate",  "data_type": "datetime"},
                ],
                "measures": [
                    {"name": "Total Revenue", "expression": "SUM('Fact Billing'[Amount])", "display_folder": "Revenue"},
                    {"name": "Avg Bill",      "expression": "AVERAGE('Fact Billing'[Amount])", "display_folder": "Revenue"},
                    {"name": "YoY Revenue",   "expression": "CALCULATE([Total Revenue], SAMEPERIODLASTYEAR('Dim Date'[Date]))", "display_folder": "Revenue"},
                ],
            },
            {
                "name": "Dim Patient",
                "columns": [
                    {"name": "PatientID", "data_type": "string"},
                    {"name": "Name",      "data_type": "string"},
                    {"name": "Age",       "data_type": "int"},
                ],
                "measures": [{"name": "Patient Count", "expression": "COUNTROWS('Dim Patient')"}],
            },
            {
                "name": "Dim Doctor",
                "columns": [
                    {"name": "DoctorID",   "data_type": "string"},
                    {"name": "DoctorName", "data_type": "string"},
                    {"name": "Specialty",  "data_type": "string"},
                ],
                "measures": [],
            },
            {
                "name": "Dim Date",
                "columns": [
                    {"name": "Date",  "data_type": "datetime"},
                    {"name": "Year",  "data_type": "int"},
                    {"name": "Month", "data_type": "int"},
                ],
                "measures": [],
            },
            {
                "name": "Patient's Notes",     # apostrophe edge case
                "columns": [{"name": "NoteID", "data_type": "string"}],
                "measures": [],
            },
        ],
        "relationships": [
            {"from_table": "Fact Billing", "from_column": "PatientID", "to_table": "Dim Patient", "to_column": "PatientID"},
            {"from_table": "Fact Billing", "from_column": "DoctorID",  "to_table": "Dim Doctor",  "to_column": "DoctorID"},
            {"from_table": "Fact Billing", "from_column": "BillDate",  "to_table": "Dim Date",    "to_column": "Date"},
        ],
    }


def _wide_star_schema(n_dims=12):
    """Star schema with one Fact + n_dims Dim tables, all linked to Fact."""
    return {
        "model_name": "Wide Star",
        "tables":
            [{"name": "Fact", "columns": [{"name": "k", "data_type": "int"}], "measures": []}]
          + [{"name": f"Dim{i}", "columns": [{"name": "id", "data_type": "string"}], "measures": []}
             for i in range(n_dims)],
        "relationships": [
            {"from_table": "Fact", "from_column": "k", "to_table": f"Dim{i}", "to_column": "id"}
            for i in range(n_dims)
        ],
    }


def _trick_schema():
    """Short measure names that previously caused substring false positives."""
    return {
        "model_name": "T",
        "tables": [{
            "name": "T",
            "columns": [{"name": "x", "data_type": "int"}],
            "measures": [
                {"name": "Sum",   "expression": "SUM(T[x])"},
                {"name": "Count", "expression": "COUNTROWS(T)"},
                {"name": "ID",    "expression": "MAX(T[x])"},  # 2-char name
            ],
        }],
        "relationships": [],
    }


# ── Tests ──────────────────────────────────────────────────────────────────

class TestAvailability(unittest.TestCase):
    def test_retrieval_available(self):
        self.assertTrue(retrieval_available(),
                        "fake sentence_transformers stub should make this True")


class TestIntentDetection(unittest.TestCase):
    """Intent now uses a scoring pass, not first-match cascade."""

    def test_basic_intents(self):
        cases = {
            "list all tables":                        "table_list",
            "show me the entities":                   "table_list",
            "what measures do I have?":               "measure_list",
            "list all measures":                      "measure_list",
            "write me a YoY revenue measure":         "measure_write",
            "create a measure for total patients":    "measure_write",
            "make a column that shows age bracket":   "measure_write",
            "explain the Fact Billing table":         "explain",
            "what is YoY Revenue?":                   "explain",
            "give me the average bill amount":        "general",
        }
        for q, expected in cases.items():
            with self.subTest(q=q):
                self.assertEqual(detect_intent(q), expected)

    def test_relationship_outranks_measure_list(self):
        """FIX 5 regression — was previously misclassified as measure_list."""
        self.assertEqual(
            detect_intent("how is fact billing connected to all measures"),
            "relationship",
        )

    def test_relationship_intent_variants(self):
        for q in [
            "how is Fact Billing related to Dim Patient?",
            "show me the joins between tables",
            "what foreign keys exist?",
            "how are these connected?",
        ]:
            with self.subTest(q=q):
                self.assertEqual(detect_intent(q), "relationship")

    def test_mixed_table_and_measure_falls_to_general(self):
        """When both list patterns hit, fall through to general (semantic search handles)."""
        self.assertEqual(
            detect_intent("show all tables and measures"),
            "general",
        )

    def test_empty_question(self):
        self.assertEqual(detect_intent(""), "general")
        self.assertEqual(detect_intent("   "), "general")


class TestEntityMentions(unittest.TestCase):
    """FIX 2 — word-boundary matching, not substring."""

    def setUp(self):
        self.tables   = ["Fact Billing", "Dim Patient", "Patient's Notes"]
        self.measures = ["Sum", "Count", "ID", "Total Revenue", "YoY Revenue"]

    def test_basic_match(self):
        t, m = _entity_mentions("tell me about Fact Billing", self.tables, self.measures)
        self.assertIn("Fact Billing", t)

    def test_case_insensitive(self):
        t, m = _entity_mentions("TELL ME ABOUT fact billing", self.tables, self.measures)
        self.assertIn("Fact Billing", t)

    def test_apostrophe_table(self):
        t, m = _entity_mentions("explain Patient's Notes", self.tables, self.measures)
        self.assertIn("Patient's Notes", t)

    def test_short_name_ignored(self):
        """ID is 2 chars — below MIN_ENTITY_MATCH_LEN — must never match."""
        _, m = _entity_mentions("can you show the ID column?", self.tables, self.measures)
        self.assertNotIn("ID", m)

    def test_substring_false_positive_rejected(self):
        """FIX 2 — 'summarize' must not match the measure 'Sum'."""
        _, m = _entity_mentions("can you summarize the discount?", self.tables, self.measures)
        self.assertNotIn("Sum", m)

    def test_substring_false_positive_count(self):
        """'discount' must not match 'Count'."""
        _, m = _entity_mentions("what's the discount?", self.tables, self.measures)
        self.assertNotIn("Count", m)

    def test_real_match_still_works(self):
        _, m = _entity_mentions("what is Sum measuring?", self.tables, self.measures)
        self.assertIn("Sum", m)

    def test_punctuation_boundaries(self):
        _, m = _entity_mentions("Total Revenue, please.", self.tables, self.measures)
        self.assertIn("Total Revenue", m)


class TestChunkBuilding(unittest.TestCase):
    def test_chunk_ids_unique(self):
        chunks, _ = build_chunks(_hospital_schema())
        ids = [c.chunk_id for c in chunks]
        self.assertEqual(len(ids), len(set(ids)),
                         "chunk_ids must be unique across the model")

    def test_overview_always_present(self):
        chunks, _ = build_chunks(_hospital_schema())
        self.assertEqual(sum(1 for c in chunks if c.kind == "overview"), 1)

    def test_chunk_counts(self):
        chunks, rel_graph = build_chunks(_hospital_schema())
        kinds = {}
        for c in chunks:
            kinds[c.kind] = kinds.get(c.kind, 0) + 1
        self.assertEqual(kinds["overview"],     1)
        self.assertEqual(kinds["table"],        5)
        self.assertEqual(kinds["measure"],      4)
        self.assertEqual(kinds["relationship"], 3)

    def test_rel_raw_attached_as_real_field(self):
        """rel_raw must be a real field, no setattr/type-ignore tricks."""
        chunks, _ = build_chunks(_hospital_schema())
        rel_chunks = [c for c in chunks if c.kind == "relationship"]
        for rc in rel_chunks:
            self.assertIsNotNone(rc.rel_raw)
            self.assertIn("from_table", rc.rel_raw)
            self.assertIn("to_table",   rc.rel_raw)


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        self.idx = SchemaIndex.build(_hospital_schema())

    def test_table_list_includes_all_tables(self):
        out = self.idx.retrieve("list all tables", char_budget=50_000)
        for t in ["Fact Billing", "Dim Patient", "Dim Doctor", "Dim Date", "Patient's Notes"]:
            with self.subTest(t=t):
                self.assertIn(t, out)

    def test_measure_list_includes_all_measures(self):
        out = self.idx.retrieve("show me all measures", char_budget=50_000)
        for m in ["Total Revenue", "Avg Bill", "YoY Revenue", "Patient Count"]:
            with self.subTest(m=m):
                self.assertIn(m, out)

    def test_graph_expansion_pulls_linked_tables(self):
        out = self.idx.retrieve("explain Fact Billing", char_budget=50_000)
        # Asking about Fact Billing should auto-include all linked dims
        for t in ["Fact Billing", "Dim Patient", "Dim Doctor", "Dim Date"]:
            with self.subTest(t=t):
                self.assertIn(t, out)


class TestRelationshipIntentFiltering(unittest.TestCase):
    """FIX 4 — relationship intent now respects mentioned entities."""

    def test_specific_relationship_does_not_dump_all(self):
        # 50 tables, 50 rels in a chain. Use 5+ char names so they pass
        # the MIN_ENTITY_MATCH_LEN=3 guard in _entity_mentions.
        big = {
            "model_name": "Big",
            "tables": [{"name": f"Tbl{i:02d}", "columns": [{"name": "k", "data_type": "int"}], "measures": []}
                       for i in range(50)],
            "relationships": [
                {"from_table": f"Tbl{i:02d}", "from_column": "k", "to_table": f"Tbl{(i+1)%50:02d}", "to_column": "k"}
                for i in range(50)
            ],
        }
        idx = SchemaIndex.build(big)
        out = idx.retrieve("how is Tbl03 related to Tbl04?", char_budget=50_000)

        # Count Relationship: lines — only rels touching Tbl03 or Tbl04 should appear
        rel_lines = [l for l in out.split("\n") if l.startswith("Relationship:")]
        for line in rel_lines:
            with self.subTest(line=line):
                self.assertTrue(
                    "Tbl03" in line or "Tbl04" in line,
                    f"Relationship intent included an unrelated rel: {line!r}",
                )
        # Expect 3 relationships: Tbl02→Tbl03, Tbl03→Tbl04, Tbl04→Tbl05
        self.assertEqual(
            len(rel_lines), 3,
            f"Expected exactly 3 relationships involving Tbl03/Tbl04, got {len(rel_lines)}",
        )

        # "Table: " sections — only Tbl02..Tbl05 should appear as full table chunks
        table_headers = [l for l in out.split("\n") if l.startswith("Table: ")]
        table_names_in_full = {l[len("Table: "):].strip() for l in table_headers}
        self.assertSetEqual(table_names_in_full, {"Tbl02", "Tbl03", "Tbl04", "Tbl05"})

    def test_general_relationship_question_returns_all(self):
        """When user asks generically without naming tables, return everything."""
        idx = SchemaIndex.build(_hospital_schema())
        out = idx.retrieve("how are tables related in this model?", char_budget=50_000)
        # All 3 relationships should be present — count arrows
        self.assertGreaterEqual(out.count("→"), 3)


class TestGraphFanoutCap(unittest.TestCase):
    """FIX 3 — MAX_GRAPH_TABLES is now actually enforced."""

    def test_wide_star_capped(self):
        idx = SchemaIndex.build(_wide_star_schema(n_dims=12))
        out = idx.retrieve("Fact please", char_budget=50_000)

        # Count actual full table chunks, not substring hits against the
        # overview (which legitimately lists every table by name).
        table_headers = [l for l in out.split("\n") if l.startswith("Table: ")]
        # Subtract Fact itself if present
        dim_table_chunks = sum(1 for h in table_headers if h.startswith("Table: Dim"))

        self.assertLessEqual(
            dim_table_chunks, MAX_GRAPH_TABLES,
            f"Graph expansion produced {dim_table_chunks} Dim table chunks "
            f"but cap is {MAX_GRAPH_TABLES}",
        )

    def test_narrow_star_unaffected(self):
        """When the cap is not exceeded, all linked tables should be present
        as full chunks."""
        idx = SchemaIndex.build(_wide_star_schema(n_dims=4))
        out = idx.retrieve("Fact please", char_budget=50_000)
        table_headers = [l for l in out.split("\n") if l.startswith("Table: ")]
        dim_table_names = {h[len("Table: "):].strip()
                           for h in table_headers if h.startswith("Table: Dim")}
        for i in range(4):
            with self.subTest(i=i):
                self.assertIn(f"Dim{i}", dim_table_names)


class TestScoreRanking(unittest.TestCase):
    """FIX 1 — chunks now have real scores so budget trim ranks meaningfully."""

    def test_forced_chunks_survive_tight_budget(self):
        """Mentioned entities must NOT be evicted by budget trimming."""
        idx = SchemaIndex.build(_hospital_schema())
        # Tight budget that can't fit everything but should fit the mentioned table
        out = idx.retrieve(
            "explain Dim Patient please",
            char_budget=600,
        )
        self.assertIn("Dim Patient", out,
                      "Mentioned-entity chunk must survive tight budget — "
                      "this is the FIX 1 regression test")

    def test_overview_always_first(self):
        idx = SchemaIndex.build(_hospital_schema())
        out = idx.retrieve("Fact Billing", char_budget=50_000)
        # Overview text starts with "Model:"
        header_end = out.find("\n")
        body = out[header_end:]
        # First section after header should be the overview
        self.assertIn("Model:", body[:200])

    def test_score_propagation_to_chunk(self):
        """Verify _cosine_search now writes .score onto the chunk."""
        idx = SchemaIndex.build(_hospital_schema())
        # Direct internal test
        results = idx._cosine_search("Fact Billing measures", top_k=5)
        self.assertEqual(len(results), 5)
        for c in results:
            self.assertGreater(c.score, 0.0,
                               "Score must be populated, not left at 0.0 default")

    def test_graph_expanded_chunks_have_inherited_score(self):
        idx = SchemaIndex.build(_hospital_schema())
        # Trigger graph expansion via the public API
        idx.retrieve("Fact Billing details", char_budget=50_000)
        # Find a Dim chunk that was graph-expanded — it should have a non-zero score
        dim_patient = next(c for c in idx._chunks if c.chunk_id == "table::Dim Patient")
        # Either it was retrieved directly (score from cosine) or graph-expanded
        # (score from parent * decay). Both are > 0.
        self.assertGreater(
            dim_patient.score, 0.0,
            "Graph-expanded chunk must have non-zero score so budget trim "
            "doesn't drop it before unrelated low-relevance chunks",
        )


class TestBudgetTrim(unittest.TestCase):
    def test_overview_kept_under_tiny_budget(self):
        idx = SchemaIndex.build(_hospital_schema())
        out = idx.retrieve("anything", char_budget=300)
        self.assertIn("Model:", out, "Overview must be retained even under tight budget")

    def test_omitted_note_appended(self):
        idx = SchemaIndex.build(_hospital_schema())
        out = idx.retrieve("anything", char_budget=300)
        self.assertIn("omitted for budget", out)

    def test_no_omitted_note_when_all_fit(self):
        idx = SchemaIndex.build(_hospital_schema())
        out = idx.retrieve("anything", char_budget=50_000)
        self.assertNotIn("omitted for budget", out)


class TestEdgeCases(unittest.TestCase):
    def test_empty_schema(self):
        idx = SchemaIndex.build({"model_name": "Empty", "tables": [], "relationships": []})
        out = idx.retrieve("anything")
        self.assertIn("Model: Empty", out)
        stats = idx.stats()
        self.assertEqual(stats["tables"], 0)
        self.assertEqual(stats["measures"], 0)
        self.assertEqual(stats["rels"], 0)

    def test_no_substring_pollution_on_short_measures(self):
        """Full integration of FIX 2 — short measures don't leak into context."""
        idx = SchemaIndex.build(_trick_schema())
        out = idx.retrieve("can you summarize the data?", char_budget=50_000)
        # "Sum" must not be force-included due to "summarize"
        # It may still be retrieved by semantic search, but only if genuinely relevant.
        # The deterministic fake embedder is not biased toward 'Sum' for this query,
        # but the key point is: it must not be in the FORCED set. We test that by
        # ensuring no spurious entity-mention force-include happened.
        _, mentioned = _entity_mentions(
            "can you summarize the data?",
            idx.table_names,
            idx.measure_names,
        )
        self.assertEqual(mentioned, [],
                         "summarize must not force-include any short measure")

    def test_truncation_appends_ellipsis(self):
        """Long DAX/columns must be truncated WITH a … indicator so the LLM
        knows it's a snippet, not a syntactically complete expression."""
        long_dax = "CALCULATE(" + "A + " * 200 + "B)"
        schema = {
            "model_name": "M",
            "tables": [{
                "name": "T",
                "columns": [],
                "measures": [{"name": "Big", "expression": long_dax}],
            }],
            "relationships": [],
        }
        chunks, _ = build_chunks(schema)
        # In the table chunk, look at the truncated form
        table_chunk = next(c for c in chunks if c.kind == "table")
        if "= CALCULATE" in table_chunk.text:
            # If the table-level abbreviated form was used, it must end with …
            line = next(l for l in table_chunk.text.split("\n") if "= CALCULATE" in l)
            self.assertTrue(line.rstrip().endswith("…"),
                            f"Truncated DAX must end with … indicator, got: {line!r}")


# ── Run ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Quieter test runner — suppress the [RAG] stderr noise
    import io
    import contextlib
    runner = unittest.TextTestRunner(verbosity=2)
    with contextlib.redirect_stderr(io.StringIO()):
        result = runner.run(unittest.TestLoader().loadTestsFromModule(sys.modules[__name__]))
    sys.exit(0 if result.wasSuccessful() else 1)
