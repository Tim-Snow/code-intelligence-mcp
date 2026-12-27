"""Unit tests for the read-only SQLite database intelligence tools.

Covers database discovery (magic-header validation, excluded directories,
index-path skipping), schema inspection, foreign-key relationships,
migration-script detection, SQL statement search, read-only query
execution and query plans, plus handler-level pagination and error
payloads. Runs without Qdrant/Ollama.
"""

import asyncio
import json
import sqlite3
import threading
from types import SimpleNamespace

import pytest

from code_intelligence import database as dbops
from code_intelligence.database import DatabaseError
from code_intelligence.tools.database import db_explain as server_db_explain
from code_intelligence.tools.database import db_inspect_schema as server_db_inspect_schema
from code_intelligence.tools.database import db_list_databases as server_db_list_databases
from code_intelligence.tools.database import db_migrations as server_db_migrations
from code_intelligence.tools.database import db_query as server_db_query
from code_intelligence.tools.database import db_relationships as server_db_relationships
from code_intelligence.tools.database import db_search_sql as server_db_search_sql


@pytest.fixture
def project(tmp_path):
    """A project root with one SQLite database, decoys and migration files."""
    root = tmp_path / "proj"
    (root / "data").mkdir(parents=True)

    conn = sqlite3.connect(root / "data" / "app.db")
    conn.executescript(
        """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL
        );
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            total REAL
        );
        CREATE INDEX idx_orders_user ON orders(user_id);
        CREATE VIEW active_orders AS SELECT * FROM orders WHERE total > 0;
        INSERT INTO users (name) VALUES ('alice'), ('bob');
        INSERT INTO orders (user_id, total) VALUES (1, 9.5), (2, 0), (1, 3);
        """
    )
    conn.commit()
    conn.close()

    # Not a SQLite file: wrong magic header.
    (root / "junk.db").write_bytes(b"NOT A SQLITE FILE" * 8)
    # Excluded directory: never discovered.
    (root / "node_modules").mkdir()
    (root / "node_modules" / "dep.sqlite").write_bytes(b"SQLite format 3\x00" + b"\0" * 32)
    # Project index directory: skipped even with a SQLite header.
    index_path = tmp_path / "idx"
    index_path.mkdir()
    conn = sqlite3.connect(index_path / "lexical.db")
    conn.execute("CREATE TABLE t (x)")
    conn.commit()
    conn.close()

    # Migration scripts across conventions.
    (root / "migrations").mkdir()
    (root / "migrations" / "0002_add_totals.sql").write_text(
        "ALTER TABLE orders ADD COLUMN total REAL;\n"
    )
    (root / "alembic").mkdir()
    (root / "alembic" / "versions").mkdir()
    (root / "alembic" / "versions" / "abc123_init.py").write_text("def upgrade():\n    pass\n")
    (root / "db" / "migrate").mkdir(parents=True)
    (root / "db" / "migrate" / "0001_init.up.sql").write_text(
        "CREATE TABLE users (id INTEGER PRIMARY KEY);\n"
    )
    (root / "V1__create_users.sql").write_text("CREATE TABLE users (id INTEGER PRIMARY KEY);\n")

    # A plain SQL file with commented statements.
    (root / "queries").mkdir()
    (root / "queries" / "report.sql").write_text(
        "-- daily report\n"
        "SELECT u.name, COUNT(o.id) AS orders\n"
        "FROM users u JOIN orders o ON o.user_id = u.id\n"
        "GROUP BY u.id;\n"
        "/* bulk cleanup */\n"
        "DELETE FROM orders WHERE total = 0;\n"
    )
    return SimpleNamespace(root=root, index_path=index_path)


def _run(coro):
    return asyncio.run(coro)


def _state(project) -> SimpleNamespace:
    runtime = SimpleNamespace(
        name="proj",
        root=project.root,
        index_path=project.index_path,
        excluded_dirs=frozenset(),
    )
    return SimpleNamespace(
        lock=threading.RLock(),
        projects={"proj": runtime},
        db_timeout=30,
        db_max_query_rows=200,
        db_max_scan_files=2000,
    )


def _call(handler, state, **kwargs) -> dict:
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    return json.loads(_run(handler(ctx, **kwargs)))


def test_discover_databases(project):
    result = dbops.discover_databases(project.root, index_path=project.index_path)
    assert [entry["path"] for entry in result["databases"]] == ["data/app.db", "lexical.db"]
    assert result["databases"][0]["size_bytes"] > 0
    assert result["databases"][0]["index_store"] is False
    assert result["databases"][1]["index_store"] is True
    assert result["truncated"] is False


def test_inspect_schema(project):
    result = dbops.inspect_schema(project.root, "data/app.db", index_path=project.index_path)
    tables = {table["name"]: table for table in result["tables"]}
    assert set(tables) == {"users", "orders"}
    assert [column["name"] for column in tables["users"]["columns"]] == ["id", "name"]
    pk = [column for column in tables["users"]["columns"] if column["primary_key"]]
    assert [column["name"] for column in pk] == ["id"]
    assert tables["orders"]["indexes"][0]["name"] == "idx_orders_user"
    assert result["views"] == ["active_orders"]
    assert result["truncated"] is False


def test_relationships(project):
    result = dbops.relationships(project.root, "data/app.db", index_path=project.index_path)
    assert result["relationships"] == [
        {
            "table": "orders",
            "column": "user_id",
            "references_table": "users",
            "references_column": "id",
            "on_update": "NO ACTION",
            "on_delete": "CASCADE",
        }
    ]


def test_find_migrations(project):
    result = dbops.find_migrations(project.root, index_path=project.index_path)
    by_path = {entry["path"]: entry["framework"] for entry in result["migrations"]}
    assert by_path == {
        "V1__create_users.sql": "flyway",
        "alembic/versions/abc123_init.py": "alembic",
        "db/migrate/0001_init.up.sql": "golang-migrate",
        "migrations/0002_add_totals.sql": "numbered-sql",
    }


def test_search_sql_literal(project):
    result = dbops.search_sql(project.root, "count(o.id)", index_path=project.index_path)
    assert len(result["matches"]) == 1
    match = result["matches"][0]
    assert match["file"] == "queries/report.sql"
    assert match["kind"] == "SELECT"
    assert "GROUP BY" in match["statement"]


def test_search_sql_regex_and_kinds(project):
    result = dbops.search_sql(
        project.root, r"^\s*DELETE\s+FROM", regex=True, index_path=project.index_path
    )
    assert len(result["matches"]) == 1
    assert result["matches"][0]["kind"] == "DELETE"
    assert result["matches"][0]["file"] == "queries/report.sql"


def test_search_sql_empty_query(project):
    with pytest.raises(DatabaseError):
        dbops.search_sql(project.root, "", index_path=project.index_path)


def test_search_sql_scan_cap(project):
    full = dbops.search_sql(project.root, "alter table", index_path=project.index_path)
    assert [match["file"] for match in full["matches"]] == ["migrations/0002_add_totals.sql"]
    capped = dbops.search_sql(
        project.root, "alter table", max_scan_files=1, index_path=project.index_path
    )
    assert capped["matches"] == []


def test_run_query_read_only(project):
    result = dbops.run_query(
        project.root,
        "SELECT name FROM users ORDER BY name",
        database="data/app.db",
        index_path=project.index_path,
    )
    assert result["columns"] == ["name"]
    assert result["rows"] == [["alice"], ["bob"]]
    assert result["row_count"] == 2
    assert result["truncated"] is False


def test_run_query_row_cap(project):
    result = dbops.run_query(
        project.root,
        "SELECT id FROM users ORDER BY id",
        database="data/app.db",
        max_rows=1,
        index_path=project.index_path,
    )
    assert result["rows"] == [[1]]
    assert result["truncated"] is True


def test_run_query_rejects_writes(project):
    with pytest.raises(DatabaseError, match="Read-only"):
        dbops.run_query(project.root, "DELETE FROM users", index_path=project.index_path)
    with pytest.raises(DatabaseError, match="one statement"):
        dbops.run_query(project.root, "SELECT 1; SELECT 2", index_path=project.index_path)
    with pytest.raises(DatabaseError, match="empty"):
        dbops.run_query(project.root, "  ", index_path=project.index_path)


def test_run_query_trailing_semicolon(project):
    result = dbops.run_query(
        project.root,
        "SELECT COUNT(*) FROM users;",
        database="data/app.db",
        index_path=project.index_path,
    )
    assert result["rows"] == [[2]]


def test_explain_query(project):
    result = dbops.explain_query(
        project.root,
        "SELECT * FROM orders WHERE user_id = 1",
        database="data/app.db",
        index_path=project.index_path,
    )
    details = " ".join(row["detail"] for row in result["plan"])
    assert "orders" in details
    assert result["truncated"] is False


def test_ambiguous_database_error(project):
    extra = project.root / "other.sqlite3"
    conn = sqlite3.connect(extra)
    conn.execute("CREATE TABLE t (x)")
    conn.commit()
    conn.close()
    with pytest.raises(DatabaseError, match="multiple databases"):
        dbops.run_query(project.root, "SELECT 1", index_path=project.index_path)
    with pytest.raises(DatabaseError, match="Unknown database"):
        dbops.run_query(project.root, "SELECT 1", database="nope.db", index_path=project.index_path)
    result = dbops.run_query(
        project.root, "SELECT 1", database="other.sqlite3", index_path=project.index_path
    )
    assert result["rows"] == [[1]]


def test_no_databases_error(tmp_path):
    with pytest.raises(DatabaseError, match="No SQLite database"):
        dbops.discover_databases(tmp_path)
        dbops.inspect_schema(tmp_path)


def test_handler_db_list_databases_paged(project):
    payload = _call(server_db_list_databases, _state(project), limit=1, offset=0)
    assert payload["count"] == 1
    assert payload["total_available"] == 2
    # A second database exists beyond the page, so the page is truncated.
    assert payload["truncated"] is True
    assert payload["databases"][0]["path"] == "data/app.db"


def test_handler_db_list_databases_cap_reports_unknown_total(tmp_path, monkeypatch):
    """A capped discovery must not present the capped length as the total."""
    root = tmp_path / "proj"
    root.mkdir()
    for name in ("one.db", "two.db", "three.db"):
        conn = sqlite3.connect(root / name)
        conn.execute("CREATE TABLE t (x)")
        conn.commit()
        conn.close()
    monkeypatch.setattr(dbops, "MAX_DISCOVERED", 2)
    (tmp_path / "idx").mkdir()
    project = SimpleNamespace(root=root, index_path=tmp_path / "idx")

    payload = _call(server_db_list_databases, _state(project), limit=10, offset=0)
    assert payload["count"] == 2
    # Discovery hit the cap, so the true total is unknown.
    assert payload["total_available"] is None


def test_handler_db_query_error_payload(project):
    payload = _call(server_db_query, _state(project), sql="UPDATE users SET name = 'x'")
    assert "Read-only" in payload["error"]
    assert payload["project"] == "proj"


def test_handler_db_query_rejects_non_positive_max_rows(project):
    payload = _call(server_db_query, _state(project), sql="SELECT id FROM users", max_rows=0)
    assert "max_rows must be at least 1" in payload["error"]
    assert payload["project"] == "proj"


def test_handler_db_search_sql_paged(project):
    payload = _call(server_db_search_sql, _state(project), query="select", limit=1, offset=0)
    assert payload["count"] == 1
    assert payload["total_available"] is None or payload["total_available"] >= 1
    assert payload["matches"][0]["kind"] in {"SELECT", "CREATE"}


def test_handler_db_inspect_schema(project):
    payload = _call(server_db_inspect_schema, _state(project), database="data/app.db")
    assert payload["project"] == "proj"
    assert payload["database"] == "data/app.db"
    assert {table["name"] for table in payload["tables"]} == {"users", "orders"}


def test_handler_db_relationships(project):
    payload = _call(server_db_relationships, _state(project), database="data/app.db")
    assert payload["relationships"][0]["references_table"] == "users"


def test_handler_db_explain(project):
    payload = _call(
        server_db_explain,
        _state(project),
        sql="SELECT * FROM orders WHERE user_id = 1",
        database="data/app.db",
    )
    assert payload["plan"]
    assert "detail" in payload["plan"][0]


def test_handler_db_migrations_paged(project):
    payload = _call(server_db_migrations, _state(project), limit=10)
    assert payload["count"] == 4
    assert payload["total_available"] == 4
    frameworks = {entry["framework"] for entry in payload["migrations"]}
    assert "flyway" in frameworks


# --- validate_readonly_sql -------------------------------------------------


def test_validate_readonly_allows_with_select():
    assert dbops.validate_readonly_sql("WITH x AS (SELECT 1) SELECT * FROM x")


def test_validate_readonly_rejects_with_insert():
    with pytest.raises(DatabaseError, match="must not modify data"):
        dbops.validate_readonly_sql("WITH x AS (SELECT 1) INSERT INTO users VALUES (1)")


def test_validate_readonly_rejects_pragma():
    with pytest.raises(DatabaseError, match="Read-only"):
        dbops.validate_readonly_sql("PRAGMA table_info(users)")


def test_validate_readonly_allows_semicolon_inside_string():
    assert dbops.validate_readonly_sql("SELECT * FROM users WHERE name = 'a;b'") == (
        "SELECT * FROM users WHERE name = 'a;b'"
    )


def test_validate_readonly_rejects_two_statements():
    with pytest.raises(DatabaseError, match="Exactly one statement"):
        dbops.validate_readonly_sql("SELECT 1; SELECT 2")
