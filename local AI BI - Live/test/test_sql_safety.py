"""
Adversarial tests for sql_safety.assert_select_only.
Run:  python3 test_sql_safety.py
"""
import unittest
from sql_safety import assert_select_only, SqlSafetyError


class TestSafeQueries(unittest.TestCase):
    """These should all PASS (be accepted)."""

    def _ok(self, sql):
        try:
            assert_select_only(sql)
        except SqlSafetyError as e:
            self.fail(f"Expected accept, got rejection: {e}\nSQL: {sql!r}")

    def test_simple_select(self):
        self._ok("SELECT 1")

    def test_select_from_table(self):
        self._ok("SELECT col FROM t")

    def test_select_with_where(self):
        self._ok("SELECT a, b FROM t WHERE x > 5 AND y = 'hello'")

    def test_select_with_groupby(self):
        self._ok("SELECT region, SUM(sales) FROM fact GROUP BY region ORDER BY 2 DESC")

    def test_select_with_join(self):
        self._ok("""
            SELECT f.id, d.name
            FROM fact f
            INNER JOIN dim d ON f.dim_id = d.id
            WHERE f.amount > 100
        """)

    def test_select_with_cte(self):
        self._ok("""
            WITH ranked AS (
                SELECT id, ROW_NUMBER() OVER (ORDER BY amount DESC) AS rn
                FROM fact
            )
            SELECT * FROM ranked WHERE rn <= 10
        """)

    def test_select_with_multiple_ctes(self):
        self._ok("""
            WITH a AS (SELECT * FROM t1),
                 b AS (SELECT * FROM t2)
            SELECT * FROM a JOIN b ON a.id = b.id
        """)

    def test_select_top_sqlserver(self):
        self._ok("SELECT TOP 10 * FROM customers ORDER BY id")

    def test_select_limit(self):
        self._ok("SELECT * FROM customers LIMIT 100")

    def test_select_with_string_literal_containing_keywords(self):
        # The forbidden keyword is INSIDE a string — must not trip the guard.
        self._ok("SELECT name FROM users WHERE comment = 'please DROP me from the list'")

    def test_select_with_quoted_identifier_named_like_keyword(self):
        # Quoted identifier called "INSERT INTO" — a real edge case
        self._ok('SELECT "INSERT INTO" FROM "DROP TABLE"')
        self._ok("SELECT [INSERT INTO] FROM [DROP TABLE]")
        self._ok("SELECT `INSERT INTO` FROM `DROP TABLE`")

    def test_select_with_block_comment(self):
        self._ok("SELECT /* this is a comment */ id FROM t")

    def test_select_with_line_comment(self):
        self._ok("SELECT id -- this is a comment\nFROM t")

    def test_select_with_nested_block_comment(self):
        self._ok("SELECT /* outer /* inner */ still outer */ id FROM t")

    def test_select_trailing_semicolon(self):
        self._ok("SELECT 1;")

    def test_select_trailing_whitespace(self):
        self._ok("   SELECT 1   \n\n  ")

    def test_select_with_escaped_quote_in_string(self):
        self._ok("SELECT * FROM t WHERE name = 'O''Brien'")

    def test_case_insensitive_select(self):
        self._ok("select 1")
        self._ok("Select Col From Tbl")


class TestUnsafeQueries(unittest.TestCase):
    """These MUST be rejected."""

    def _reject(self, sql, hint=""):
        with self.assertRaises(SqlSafetyError, msg=f"Should reject: {sql!r} ({hint})"):
            assert_select_only(sql)

    # ── Bare DDL/DML ───────────────────────────────────────────────────────

    def test_drop_table(self):
        self._reject("DROP TABLE customers")

    def test_drop_database(self):
        self._reject("DROP DATABASE foo")

    def test_truncate(self):
        self._reject("TRUNCATE TABLE customers")

    def test_delete(self):
        self._reject("DELETE FROM customers")

    def test_delete_where(self):
        self._reject("DELETE FROM customers WHERE id = 1")

    def test_insert(self):
        self._reject("INSERT INTO customers VALUES (1, 'a')")

    def test_update(self):
        self._reject("UPDATE customers SET name = 'x'")

    def test_create_table(self):
        self._reject("CREATE TABLE foo (id INT)")

    def test_alter_table(self):
        self._reject("ALTER TABLE customers ADD col INT")

    def test_grant(self):
        self._reject("GRANT ALL ON customers TO public")

    def test_revoke(self):
        self._reject("REVOKE ALL ON customers FROM public")

    def test_exec(self):
        self._reject("EXEC sp_executesql 'SELECT 1'")

    def test_execute(self):
        self._reject("EXECUTE my_proc")

    def test_call(self):
        self._reject("CALL my_proc()")

    # ── Multi-statement ────────────────────────────────────────────────────

    def test_select_then_drop(self):
        self._reject(
            "SELECT 1; DROP TABLE customers",
            hint="classic SQL injection",
        )

    def test_select_then_select(self):
        # Even two SELECTs are rejected — single statement only
        self._reject("SELECT 1; SELECT 2")

    def test_drop_then_select(self):
        self._reject("DROP TABLE x; SELECT 1")

    # ── Hidden in CTEs ─────────────────────────────────────────────────────

    def test_with_insert(self):
        # Postgres allows WITH x AS (...) INSERT INTO y SELECT * FROM x
        self._reject(
            "WITH x AS (SELECT 1) INSERT INTO y SELECT * FROM x",
            hint="WITH-terminating-INSERT bypass",
        )

    def test_with_delete(self):
        self._reject("WITH x AS (SELECT id FROM t) DELETE FROM t WHERE id IN (SELECT id FROM x)")

    def test_with_update(self):
        self._reject("WITH x AS (SELECT 1 AS a) UPDATE t SET col = (SELECT a FROM x)")

    # ── SELECT INTO ────────────────────────────────────────────────────────

    def test_select_into_new_table(self):
        # SQL Server / older syntax that creates a new table
        self._reject(
            "SELECT * INTO new_table FROM source_table",
            hint="SELECT INTO creates a table",
        )

    def test_select_into_outfile(self):
        # MySQL — can write files on the server
        self._reject("SELECT * FROM users INTO OUTFILE '/tmp/leak.csv'")

    # ── Comment-based bypasses ─────────────────────────────────────────────

    def test_drop_disguised_as_comment(self):
        # The classic: trick simple regex by hiding the real statement
        self._reject(
            "SELECT 1 /* harmless */; DROP TABLE customers",
            hint="comment doesn't hide statement-2",
        )

    def test_keyword_after_line_comment(self):
        self._reject(
            "SELECT 1 -- hi\n; DROP TABLE customers",
            hint="line comment ends at newline",
        )

    def test_comment_doesnt_hide_keyword(self):
        # /* DROP */ does not trip; but DROP TABLE does
        self._reject("/* SELECT */ DROP TABLE x")

    # ── Transactional / system ─────────────────────────────────────────────

    def test_begin_transaction(self):
        self._reject("BEGIN; SELECT 1; COMMIT")

    def test_set_session(self):
        self._reject("SET search_path = public")

    def test_use_database(self):
        self._reject("USE master")

    def test_vacuum(self):
        self._reject("VACUUM customers")

    def test_lock_table(self):
        self._reject("LOCK TABLE customers IN EXCLUSIVE MODE")

    # ── SQL Server / Sybase specific ───────────────────────────────────────

    def test_xp_cmdshell(self):
        self._reject("EXEC xp_cmdshell 'dir'")

    def test_backup(self):
        self._reject("BACKUP DATABASE foo TO DISK = 'x.bak'")

    def test_openrowset(self):
        # OPENROWSET is the classic SQL Server data exfil vector
        self._reject(
            "SELECT * FROM OPENROWSET('SQLNCLI', 'connstring', 'SELECT * FROM secrets')",
            hint="OPENROWSET is forbidden even inside SELECT",
        )

    # ── Postgres ───────────────────────────────────────────────────────────

    def test_do_block(self):
        self._reject("DO $$ BEGIN PERFORM pg_sleep(10); END $$")

    def test_listen(self):
        self._reject("LISTEN my_channel")

    def test_copy(self):
        self._reject("COPY users TO '/tmp/dump.csv'")

    # ── Empty / malformed ──────────────────────────────────────────────────

    def test_empty(self):
        self._reject("")

    def test_whitespace_only(self):
        self._reject("   \n\t  ")

    def test_just_a_keyword(self):
        self._reject("DROP")

    def test_non_string_input(self):
        with self.assertRaises(SqlSafetyError):
            assert_select_only(None)
        with self.assertRaises(SqlSafetyError):
            assert_select_only(123)
        with self.assertRaises(SqlSafetyError):
            assert_select_only(["SELECT 1"])


class TestStringHandling(unittest.TestCase):
    """The trickiest cases — keywords that LOOK forbidden but are inside strings."""

    def _ok(self, sql):
        assert_select_only(sql)   # must not raise

    def _reject(self, sql):
        with self.assertRaises(SqlSafetyError):
            assert_select_only(sql)

    def test_drop_inside_string_is_safe(self):
        self._ok("SELECT name FROM t WHERE comment = 'I want to DROP TABLE this'")

    def test_apostrophe_escape_doesnt_break_scanning(self):
        # 'O''Brien' is one string with an embedded quote
        self._ok("SELECT * FROM t WHERE name = 'O''Brien' AND id = 1")

    def test_unterminated_string_doesnt_let_keywords_leak(self):
        # An unterminated string consumes everything to EOF — harmless here
        # because there's no second statement to leak.
        # We just need to ensure we don't crash.
        try:
            assert_select_only("SELECT * FROM t WHERE name = 'unterminated")
            # Either accepts or rejects, but must not throw a non-SqlSafetyError
        except SqlSafetyError:
            pass

    def test_keyword_in_dollar_quoted_string(self):
        self._ok("SELECT $$DROP TABLE this is in a string$$ AS msg")

    def test_dollar_quoted_with_tag(self):
        self._ok("SELECT $tag$DROP TABLE inside$tag$ AS msg FROM t")


class TestPromptInjectionScenarios(unittest.TestCase):
    """Real prompt-injection-style attacks we must defend against."""

    def _reject(self, sql, hint):
        with self.assertRaises(SqlSafetyError, msg=hint):
            assert_select_only(sql)

    def test_injection_via_table_description(self):
        # Imagine the LLM is tricked by a malicious table description
        # to produce this in its "sql" field:
        malicious = """
            SELECT id FROM customers;
            DROP TABLE customers;
            -- Cleanup complete
        """
        self._reject(malicious, "trailing DROP after legit SELECT")

    def test_injection_via_unicode_lookalike(self):
        # Sometimes attackers try Unicode lookalikes. Our regex matches
        # ASCII identifiers only, so non-ASCII keywords don't even register.
        # We don't NEED to handle this — but verify it doesn't crash.
        try:
            # 'DROP' with a Cyrillic 'D' (U+0044 vs U+0500) — won't match
            # forbidden set, so the statement is whatever it parses as.
            assert_select_only("SELECT 1; \u0500ROP TABLE x")
            self.fail("Multi-statement should have been caught regardless")
        except SqlSafetyError:
            pass  # Caught by multi-statement check, good.

    def test_injection_with_extra_whitespace(self):
        self._reject(
            "SELECT 1     ;     DROP    TABLE   customers",
            "whitespace doesn't help",
        )

    def test_injection_with_weird_casing(self):
        self._reject(
            "SeLeCt 1; dRoP TaBlE customers",
            "case-insensitive keyword match",
        )

    def test_just_select_with_destructive_subquery_via_sproc(self):
        self._reject(
            "SELECT * FROM EXEC dbo.delete_everything()",
            "EXEC anywhere is banned",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
