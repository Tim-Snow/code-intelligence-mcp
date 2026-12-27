"""Tests for the index lexical store's visibility in the ``db_*`` tools.

The project's own ``lexical.db`` lives in the index directory, outside the
project root, so discovery cannot find it by walking. It is offered as a
synthetic entry (``path`` ``lexical.db``, ``index_store`` true) so listing,
selection, schema inspection and read-only queries can target it.
"""

import sqlite3

import pytest

from code_intelligence import database as databaseops
from code_intelligence.database import INDEX_DATABASE_NAME, DatabaseError


@pytest.fixture
def layout(tmp_path):
    """A project root plus an index directory holding a lexical.db."""
    root = tmp_path / "proj"
    root.mkdir()
    index_path = tmp_path / "idx"
    index_path.mkdir()
    conn = sqlite3.connect(index_path / INDEX_DATABASE_NAME)
    conn.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, rel TEXT, hash TEXT)")
    conn.execute("INSERT INTO chunks (rel, hash) VALUES ('a.py', 'abc')")
    conn.commit()
    conn.close()
    return root, index_path


def test_discovery_lists_index_store(layout):
    root, index_path = layout
    result = databaseops.discover_databases(root, index_path=index_path)
    assert result["databases"] == [
        {
            "path": INDEX_DATABASE_NAME,
            "size_bytes": result["databases"][0]["size_bytes"],
            "index_store": True,
        }
    ]


def test_discovery_marks_walked_files_not_index_store(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    conn = sqlite3.connect(root / "data.sqlite")
    conn.execute("CREATE TABLE t (x)")
    conn.commit()
    conn.close()
    result = databaseops.discover_databases(root)
    assert result["databases"][0]["index_store"] is False


def test_resolve_selects_index_store_by_synthetic_name(layout):
    root, index_path = layout
    path = databaseops.resolve_database(root, INDEX_DATABASE_NAME, index_path=index_path)
    assert path == index_path / INDEX_DATABASE_NAME


def test_query_runs_against_index_store(layout):
    root, index_path = layout
    result = databaseops.run_query(
        root, "SELECT rel, hash FROM chunks", database=INDEX_DATABASE_NAME, index_path=index_path
    )
    assert result["database"] == INDEX_DATABASE_NAME
    assert result["rows"] == [["a.py", "abc"]]


def test_ambiguous_without_argument_lists_index_store(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    conn = sqlite3.connect(root / "app.db")
    conn.execute("CREATE TABLE t (x)")
    conn.commit()
    conn.close()
    index_path = tmp_path / "idx"
    index_path.mkdir()
    (index_path / INDEX_DATABASE_NAME).write_bytes(b"SQLite format 3\x00" + b"\x00" * 64)
    with pytest.raises(DatabaseError, match="lexical.db"):
        databaseops.resolve_database(root, None, index_path=index_path)


def test_missing_index_store_stays_absent(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    index_path = tmp_path / "idx"
    index_path.mkdir()
    result = databaseops.discover_databases(root, index_path=index_path)
    assert result["databases"] == []


def test_schema_inspection_reports_index_store(layout):
    root, index_path = layout
    result = databaseops.inspect_schema(root, INDEX_DATABASE_NAME, index_path=index_path)
    assert result["database"] == INDEX_DATABASE_NAME
    assert [table["name"] for table in result["tables"]] == ["chunks"]
