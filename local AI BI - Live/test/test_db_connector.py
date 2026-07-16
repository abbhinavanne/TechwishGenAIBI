"""
Tests for db_connector identifier validation (FIX 1.1).

Run:  python3 test_db_connector.py

The point of these tests is to lock down the gate that protects
SHOW TABLES IN <schema> and DESCRIBE TABLE <schema>.<table> from
SQL injection. The driver-level query execution is mocked.
"""
import unittest
from unittest.mock import MagicMock

from db_connector import (
    _check_ident, InvalidIdentifierError,
    _get_tables, _get_columns, _get_relationships,
    _ph,
)


class TestIdentifierValidation(unittest.TestCase):
    """Direct tests of _check_ident."""

    def test_simple_lowercase(self):
        self.assertEqual(_check_ident("foo"), "foo")

    def test_simple_uppercase(self):
        self.assertEqual(_check_ident("FOO"), "FOO")

    def test_with_underscore(self):
        self.assertEqual(_check_ident("my_table"), "my_table")

    def test_starts_with_underscore(self):
        self.assertEqual(_check_ident("_internal"), "_internal")

    def test_with_digits(self):
        self.assertEqual(_check_ident("table_2024_q1"), "table_2024_q1")

    def test_max_length(self):
        self.assertEqual(_check_ident("a" * 128), "a" * 128)

    # ── Rejections ─────────────────────────────────────────────────────────

    def test_rejects_starting_digit(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("2024_table")

    def test_rejects_space(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("my table")

    def test_rejects_quote(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("foo'bar")

    def test_rejects_double_quote(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident('foo"bar')

    def test_rejects_semicolon(self):
        with self.assertRaises(InvalidIdentifierError) as ctx:
            _check_ident("public; DROP TABLE customers; --")
        self.assertIn("Invalid", str(ctx.exception))

    def test_rejects_backtick(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("foo`bar")

    def test_rejects_dash(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("my-table")

    def test_rejects_dot(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("schema.table")

    def test_rejects_empty(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("")

    def test_rejects_too_long(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("a" * 129)

    def test_rejects_none(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident(None)  # type: ignore[arg-type]

    def test_rejects_int(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident(42)  # type: ignore[arg-type]

    def test_rejects_bytes(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident(b"foo")  # type: ignore[arg-type]

    def test_rejects_unicode_lookalike(self):
        # Cyrillic 'а' looks like Latin 'a' — must reject
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("foo\u0430bar")

    def test_rejects_null_byte(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("foo\x00bar")

    def test_rejects_newline(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("foo\nbar")


class TestPlaceholderMap(unittest.TestCase):
    def test_known_drivers(self):
        self.assertEqual(_ph("snowflake"),  "%s")
        self.assertEqual(_ph("sqlserver"),  "?")
        self.assertEqual(_ph("databricks"), "?")

    def test_unknown_driver_safe_default(self):
        self.assertEqual(_ph("postgres"), "?")


class TestGetTables(unittest.TestCase):
    """Verify _get_tables uses parameter binding, not interpolation."""

    def _mock_conn(self):
        cur = MagicMock()
        cur.fetchall.return_value = [("orders",), ("customers",)]
        conn = MagicMock()
        conn.cursor.return_value = cur
        return conn, cur

    def test_snowflake_uses_parameter_binding(self):
        conn, cur = self._mock_conn()
        result = _get_tables(conn, "snowflake", "public")

        self.assertEqual(result, ["orders", "customers"])
        # Verify execute was called with sql + params, NOT interpolated
        cur.execute.assert_called_once()
        args = cur.execute.call_args
        sql = args.args[0]
        params = args.args[1] if len(args.args) > 1 else args.kwargs.get("parameters")

        self.assertIn("%s", sql, "Snowflake should use %s placeholder")
        self.assertNotIn("public", sql, "Schema name must NOT be in the SQL string")
        self.assertEqual(params, ("PUBLIC",), "Schema must be passed as parameter")

    def test_sqlserver_uses_parameter_binding(self):
        conn, cur = self._mock_conn()
        _get_tables(conn, "sqlserver", "dbo")

        cur.execute.assert_called_once()
        args = cur.execute.call_args
        sql = args.args[0]
        params = args.args[1] if len(args.args) > 1 else args.kwargs.get("parameters")

        self.assertIn("?", sql, "SQL Server should use ? placeholder")
        self.assertNotIn("dbo", sql, "Schema name must NOT be in the SQL string")
        self.assertEqual(params, ("dbo",))

    def test_databricks_interpolates_validated_identifier(self):
        # Databricks: SHOW TABLES IN doesn't accept params, so the
        # ALREADY-VALIDATED schema name is interpolated. This is safe
        # because the caller called _check_ident first.
        conn, _ = self._mock_conn()
        # Mock different return shape for databricks (db, tableName, isTemp)
        cur = conn.cursor.return_value
        cur.fetchall.return_value = [("default", "orders", False),
                                     ("default", "customers", False)]

        result = _get_tables(conn, "databricks", "analytics")

        self.assertEqual(result, ["orders", "customers"])
        cur.execute.assert_called_once()
        sql = cur.execute.call_args.args[0]
        # The validated schema IS in the SQL — wrapped in backticks.
        self.assertIn("`analytics`", sql)
        # No params for SHOW TABLES IN
        self.assertEqual(len(cur.execute.call_args.args), 1)


class TestGetColumns(unittest.TestCase):
    """Verify _get_columns uses parameter binding for snowflake/sqlserver
    and validated-identifier interpolation for databricks."""

    def _mock_conn(self, rows):
        cur = MagicMock()
        cur.fetchall.return_value = rows
        conn = MagicMock()
        conn.cursor.return_value = cur
        return conn, cur

    def test_snowflake_two_params(self):
        conn, cur = self._mock_conn([
            ("id",   "NUMBER",  "NO"),
            ("name", "VARCHAR", "YES"),
        ])
        result = _get_columns(conn, "snowflake", "public", "orders")

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], {"name": "id",   "data_type": "NUMBER",  "nullable": False})
        self.assertEqual(result[1], {"name": "name", "data_type": "VARCHAR", "nullable": True})

        sql    = cur.execute.call_args.args[0]
        params = cur.execute.call_args.args[1]
        self.assertEqual(sql.count("%s"), 2,
                         "Two %s placeholders for schema + table")
        self.assertEqual(params, ("PUBLIC", "orders"))
        self.assertNotIn("public", sql.lower(),
                         "Schema name must not appear in the SQL string")
        self.assertNotIn("orders", sql,
                         "Table name must not appear in the SQL string")

    def test_sqlserver_two_params(self):
        conn, cur = self._mock_conn([("id", "INT", "NO")])
        _get_columns(conn, "sqlserver", "dbo", "customers")

        sql    = cur.execute.call_args.args[0]
        params = cur.execute.call_args.args[1]
        self.assertEqual(sql.count("?"), 2)
        self.assertEqual(params, ("dbo", "customers"))

    def test_databricks_interpolates_both_identifiers(self):
        conn, cur = self._mock_conn([
            ("id",   "BIGINT", "NO"),
            ("# Partition Information", None, None),
            ("name", "STRING", "YES"),
        ])
        result = _get_columns(conn, "databricks", "analytics", "events")

        # The "# ..." row should be filtered out by the parser
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["name"], "id")
        self.assertEqual(result[1]["name"], "name")

        sql = cur.execute.call_args.args[0]
        self.assertIn("`analytics`", sql)
        self.assertIn("`events`", sql)


class TestGetRelationships(unittest.TestCase):
    def test_sqlserver_uses_parameter_binding(self):
        cur = MagicMock()
        cur.fetchall.return_value = [
            ("FK_Orders_Customers", "Orders", "CustomerID",
             "Customers", "CustomerID"),
        ]
        conn = MagicMock()
        conn.cursor.return_value = cur

        rels = _get_relationships(conn, "sqlserver", "dbo")

        self.assertEqual(len(rels), 1)
        self.assertEqual(rels[0]["from_table"],  "Orders")
        self.assertEqual(rels[0]["to_table"],    "Customers")

        sql    = cur.execute.call_args.args[0]
        params = cur.execute.call_args.args[1]
        self.assertIn("?", sql)
        self.assertEqual(params, ("dbo",))
        # 'dbo' must not be in the SQL itself
        self.assertNotIn("'dbo'", sql)

    def test_other_sources_return_empty(self):
        # Snowflake/Databricks aren't supported for FK extraction yet —
        # must return [] without raising.
        conn = MagicMock()
        self.assertEqual(_get_relationships(conn, "snowflake",  "x"), [])
        self.assertEqual(_get_relationships(conn, "databricks", "x"), [])

    def test_swallows_driver_errors(self):
        cur = MagicMock()
        cur.execute.side_effect = Exception("permission denied on sys.foreign_keys")
        conn = MagicMock()
        conn.cursor.return_value = cur

        # Best-effort: returns [] on any error
        result = _get_relationships(conn, "sqlserver", "dbo")
        self.assertEqual(result, [])


class TestInjectionAttempts(unittest.TestCase):
    """Adversarial: verify that classic injection payloads are rejected
    at the validation gate before any SQL is constructed."""

    def test_classic_drop_payload(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("public'; DROP TABLE customers; --")

    def test_quote_escape_attempt(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("foo' OR '1'='1")

    def test_comment_injection(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("foo /* bar */ baz")

    def test_union_injection(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("foo UNION SELECT 1")

    def test_backtick_injection(self):
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("foo`; DROP TABLE x; --")

    def test_databricks_payload_via_table_name(self):
        # If a database somehow returned a table name with bad characters,
        # _check_ident would reject it before it could be interpolated
        # into SHOW TABLES IN / DESCRIBE TABLE. Verified directly:
        with self.assertRaises(InvalidIdentifierError):
            _check_ident("orders` ; DROP TABLE customers ; --")


if __name__ == "__main__":
    unittest.main(verbosity=2)
