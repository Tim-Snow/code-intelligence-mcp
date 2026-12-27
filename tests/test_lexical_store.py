"""Tests for the lexical store's chunk storage layout.

Chunk content lives in the plain, indexed ``code_chunks`` table; the FTS5
table is external-content over it with synced rowids. These tests cover the
write paths, the index-backed lookup plans and the legacy migration.
"""

import sqlite3

from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.storage.lexical import LexicalStore

PROJECT = "test-project"


def make_chunk(symbol_id, file_path, symbol_name):
    return CodeChunk(
        project=PROJECT,
        file_path=file_path,
        language="python",
        symbol_name=symbol_name,
        symbol_kind="function",
        parent_context=None,
        start_line=1,
        end_line=3,
        source=f"def {symbol_name}(): pass",
        symbol_id=symbol_id,
        qualified_name=symbol_name,
    )


def _counts(store):
    plain = store.fetchone("SELECT COUNT(*) AS n FROM code_chunks")["n"]
    fts = store.fetchone("SELECT COUNT(*) AS n FROM code_chunks_fts")["n"]
    return plain, fts


def test_write_paths_keep_tables_in_sync(tmp_path):
    store = LexicalStore(tmp_path / "lexical.db")
    try:
        chunks = [
            make_chunk("a-1", "src/example.py", "alpha"),
            make_chunk("a-2", "src/example.py", "beta"),
        ]
        store.replace_file(PROJECT, "src/example.py", chunks)
        assert _counts(store) == (2, 2)

        store.replace_file(PROJECT, "src/example.py", [])
        assert _counts(store) == (0, 0)

        store.replace_file(PROJECT, "src/example.py", chunks)
        store.delete_file(PROJECT, "src/example.py")
        assert _counts(store) == (0, 0)
        assert store.search("alpha", project=PROJECT) == []
    finally:
        store.close()


def test_filtered_lookups_use_indexes(tmp_path):
    store = LexicalStore(tmp_path / "lexical.db")
    try:
        store.replace_file(
            PROJECT,
            "src/example.py",
            [make_chunk("a-1", "src/example.py", "alpha")],
        )
        for where, parameter, index in [
            ("project = ? AND file_path = ?", "src/example.py", "idx_code_chunks_project_file"),
            ("project = ? AND symbol_id = ?", "a-1", "idx_code_chunks_project_symbol_id"),
            ("project = ? AND symbol_name = ?", "alpha", "idx_code_chunks_project_symbol_name"),
        ]:
            plan = [
                row[-1]
                for row in store.fetchall(
                    f"EXPLAIN QUERY PLAN SELECT symbol_id FROM code_chunks WHERE {where}",
                    (PROJECT, parameter),
                )
            ]
            assert any(index in line for line in plan), plan
    finally:
        store.close()


_LEGACY_FTS = """
    CREATE VIRTUAL TABLE code_chunks_fts
    USING fts5(
        symbol_id UNINDEXED,
        project UNINDEXED,
        file_path,
        language UNINDEXED,
        symbol_name,
        qualified_name,
        symbol_kind UNINDEXED,
        start_line UNINDEXED,
        end_line UNINDEXED,
        normalized_symbol UNINDEXED,
        normalized_qualified UNINDEXED,
        source,
        normalized_text
    )
"""


def test_legacy_database_migrates_without_losing_chunks(tmp_path):
    db_path = tmp_path / "lexical.db"
    legacy = sqlite3.connect(db_path)
    try:
        legacy.execute(_LEGACY_FTS)
        legacy.execute(
            """
            INSERT INTO code_chunks_fts (
                symbol_id, project, file_path, language, symbol_name,
                qualified_name, symbol_kind, start_line, end_line,
                normalized_symbol, normalized_qualified, source,
                normalized_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy-1",
                PROJECT,
                "src/old.py",
                "python",
                "widget",
                "widget",
                "function",
                1,
                3,
                "widget",
                "widget",
                "def widget(): pass",
                "widget def widget(): pass src/old.py",
            ),
        )
        legacy.commit()
    finally:
        legacy.close()

    store = LexicalStore(db_path)
    try:
        # Content survived the migration and is queryable both ways.
        assert store.count(PROJECT) == 1
        assert store.file_records(PROJECT) == [("src/old.py", "legacy-1", "def widget(): pass")]
        hits = store.search("widget", project=PROJECT)
        assert [row["symbol_id"] for row in hits] == ["legacy-1"]

        # The FTS index was rebuilt over the migrated content.
        assert _counts(store) == (1, 1)

        # Post-migration writes keep both tables aligned.
        store.replace_file(
            PROJECT,
            "src/new.py",
            [make_chunk("new-1", "src/new.py", "gamma")],
        )
        assert _counts(store) == (2, 2)
        assert store.count(PROJECT) == 2
    finally:
        store.close()
