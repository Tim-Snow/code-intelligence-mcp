import threading

import pytest

from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.embedding import EmbeddedChunk
from code_intelligence.storage.qdrant import CodeVectorStore

QDRANT_URL = "http://localhost:6333"


@pytest.fixture(scope="module")
def qdrant_available():
    """Skip the server-backed tests when Qdrant is not running."""
    from qdrant_client import QdrantClient

    client = QdrantClient(url=QDRANT_URL, timeout=3)

    try:
        client.get_collections()
    except Exception as exc:
        pytest.skip(
            f"Qdrant server is not reachable at {QDRANT_URL} ({exc}); "
            "start it with: docker compose up -d"
        )
    finally:
        client.close()


def make_vector_store(suffix: str) -> CodeVectorStore:
    """Create a uniquely named test collection on the shared server."""
    import uuid

    collection_name = f"test_{suffix}_{uuid.uuid4().hex[:8]}"

    return CodeVectorStore(
        url=QDRANT_URL,
        collection_name=collection_name,
        dimensions=3,
    )
from code_intelligence.storage.manifest import (
    file_hash,
    load_manifest,
    save_manifest,
    compare_files,
)

def make_chunk(symbol_id, file_path, symbol_name):
    return CodeChunk(
        project="test-project",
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


def test_replace_file_replaces_old_chunks(tmp_path):
    store = LexicalStore(tmp_path / "lexical.db")

    try:
        old_chunks = [
            make_chunk("old-1", "src/example.py", "old_function"),
            make_chunk("old-2", "src/example.py", "old_helper"),
        ]
        store.replace_file("test-project", "src/example.py", old_chunks)

        new_chunks = [
            make_chunk("new-1", "src/example.py", "new_function"),
        ]
        store.replace_file("test-project", "src/example.py", new_chunks)

        rows = store.connection.execute(
            """
            SELECT symbol_id, symbol_name
            FROM code_chunks_fts
            WHERE project = ? AND file_path = ?
            """,
            ("test-project", "src/example.py"),
        ).fetchall()

        assert len(rows) == 1
        assert rows[0]["symbol_id"] == "new-1"
        assert rows[0]["symbol_name"] == "new_function"

    finally:
        store.close()


def test_replace_file_preserves_other_files(tmp_path):
    store = LexicalStore(tmp_path / "lexical.db")

    try:
        store.replace_file(
            "test-project",
            "src/one.py",
            [make_chunk("one-1", "src/one.py", "one_function")],
        )
        store.replace_file(
            "test-project",
            "src/two.py",
            [make_chunk("two-1", "src/two.py", "two_function")],
        )

        store.replace_file(
            "test-project",
            "src/one.py",
            [make_chunk("one-2", "src/one.py", "updated_function")],
        )

        rows = store.connection.execute(
            """
            SELECT file_path, symbol_id
            FROM code_chunks_fts
            WHERE project = ?
            ORDER BY file_path
            """,
            ("test-project",),
        ).fetchall()

        assert [(row["file_path"], row["symbol_id"]) for row in rows] == [
            ("src/one.py", "one-2"),
            ("src/two.py", "two-1"),
        ]

    finally:
        store.close()


def make_embedded_chunk(symbol_id, file_path, symbol_name, vector):
    chunk = make_chunk(symbol_id, file_path, symbol_name)
    return EmbeddedChunk(chunk=chunk, vector=vector)


def test_vector_replace_file_removes_obsolete_vectors(qdrant_available):
    store = make_vector_store("replace_obsolete")

    try:
        store.replace_file(
            "test-project",
            "src/example.py",
            [
                make_embedded_chunk("old-1", "src/example.py", "old_one", [1.0, 0.0, 0.0]),
                make_embedded_chunk("old-2", "src/example.py", "old_two", [0.0, 1.0, 0.0]),
            ],
        )

        store.replace_file(
            "test-project",
            "src/example.py",
            [
                make_embedded_chunk("new-1", "src/example.py", "new_one", [0.0, 0.0, 1.0]),
            ],
        )

        results = store.search(
            vector=[0.0, 0.0, 1.0],
            limit=10,
            project="test-project",
        )

        assert len(results) == 1
        assert results[0]["symbol_id"] == "new-1"

    finally:
        store.client.delete_collection(store.collection_name)
        store.close()


def test_vector_replace_file_preserves_other_files(qdrant_available):
    store = make_vector_store("preserves_other")

    try:
        store.replace_file(
            "test-project",
            "src/one.py",
            [
                make_embedded_chunk("one-1", "src/one.py", "one_function", [1.0, 0.0, 0.0]),
            ],
        )

        store.replace_file(
            "test-project",
            "src/two.py",
            [
                make_embedded_chunk("two-1", "src/two.py", "two_function", [0.0, 1.0, 0.0]),
            ],
        )

        store.replace_file(
            "test-project",
            "src/one.py",
            [
                make_embedded_chunk("one-2", "src/one.py", "updated_function", [0.0, 0.0, 1.0]),
            ],
        )

        records, _ = store.client.scroll(
            collection_name=store.collection_name,
            scroll_filter=None,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )

        by_symbol = {
            record.payload["symbol_id"]: record.payload
            for record in records
        }

        assert set(by_symbol) == {"one-2", "two-1"}
        assert by_symbol["two-1"]["file_path"] == "src/two.py"
        assert by_symbol["one-2"]["file_path"] == "src/one.py"
        assert store.count() == 2

    finally:
        store.client.delete_collection(store.collection_name)
        store.close()


from code_intelligence.indexing import index_file


def test_index_file_replaces_both_stores(tmp_path):
    source_file = tmp_path / "example.py"
    source_file.write_text(
        "def new_function():\n"
        "    return 42\n"
    )

    class FakeEmbedder:
        def embed_chunks(self, chunks):
            return [
                EmbeddedChunk(chunk=chunk, vector=[1.0, 0.0, 0.0])
                for chunk in chunks
            ]

    class FakeVectorStore:
        def __init__(self):
            self.replaced = None

        def replace_file(self, project, file_path, embedded):
            self.replaced = (project, file_path, embedded)

    lexical_store = LexicalStore(tmp_path / "lexical.db")
    vector_store = FakeVectorStore()

    try:
        count = index_file(
            project="test-project",
            file_path=source_file,
            relative_path="example.py",
            language="python",
            embedder=FakeEmbedder(),
            vector_store=vector_store,
            lexical_store=lexical_store,
        )

        rows = lexical_store.connection.execute(
            """
            SELECT symbol_name
            FROM code_chunks_fts
            WHERE project = ? AND file_path = ?
            """,
            ("test-project", "example.py"),
        ).fetchall()

        assert count == 1
        assert [row["symbol_name"] for row in rows] == ["new_function"]

        assert vector_store.replaced is not None
        assert len(vector_store.replaced[2]) == 1
        assert vector_store.replaced[2][0].chunk.symbol_name == "new_function"

    finally:
        lexical_store.close()


def test_file_hash_changes_when_content_changes(tmp_path):
    source = tmp_path / "example.py"
    source.write_text("print('first')")

    first_hash = file_hash(source)

    source.write_text("print('second')")

    second_hash = file_hash(source)

    assert first_hash != second_hash


def test_manifest_round_trip(tmp_path):
    manifest_path = tmp_path / "index" / "file_manifest.json"
    expected = {
        "src/one.py": "hash-one",
        "src/two.py": "hash-two",
    }

    save_manifest(manifest_path, expected)

    assert load_manifest(manifest_path) == expected


def test_missing_manifest_returns_empty_dict(tmp_path):
    assert load_manifest(tmp_path / "missing.json") == {}


def test_compare_files_detects_changed_deleted_and_unchanged(tmp_path):
    from types import SimpleNamespace

    unchanged_file = tmp_path / "unchanged.py"
    unchanged_file.write_text("print('same')")

    modified_file = tmp_path / "modified.py"
    modified_file.write_text("print('new content')")

    new_file = tmp_path / "new.py"
    new_file.write_text("print('new file')")

    files = [
        SimpleNamespace(path=unchanged_file, relative_path="unchanged.py"),
        SimpleNamespace(path=modified_file, relative_path="modified.py"),
        SimpleNamespace(path=new_file, relative_path="new.py"),
    ]

    previous = {
        "unchanged.py": file_hash(unchanged_file),
        "modified.py": "old-hash",
        "deleted.py": "deleted-hash",
    }

    current, changed, deleted, unchanged = compare_files(
        tmp_path,
        files,
        previous,
    )

    assert set(changed) == {"modified.py", "new.py"}
    assert deleted == {"deleted.py"}
    assert unchanged == {"unchanged.py"}
    assert set(current) == {
        "unchanged.py",
        "modified.py",
        "new.py",
    }


def test_lexical_delete_project_preserves_other_projects(tmp_path):
    store = LexicalStore(tmp_path / "lexical.db")
    try:
        store.replace_file(
            "first-project",
            "src/one.py",
            [make_chunk("first-1", "src/one.py", "first_function")],
        )
        store.replace_file(
            "second-project",
            "src/two.py",
            [make_chunk("second-1", "src/two.py", "second_function")],
        )

        store.delete_project("first-project")

        assert store.count("first-project") == 0
        assert store.count("second-project") == 1
    finally:
        store.close()


def test_vector_delete_project_preserves_other_projects(qdrant_available):
    store = make_vector_store("delete_project")
    try:
        store.replace_file(
            "first-project",
            "src/one.py",
            [make_embedded_chunk("first-1", "src/one.py", "first", [1.0, 0.0, 0.0])],
        )
        store.replace_file(
            "second-project",
            "src/two.py",
            [make_embedded_chunk("second-1", "src/two.py", "second", [0.0, 1.0, 0.0])],
        )

        store.delete_project("first-project")

        results = store.search(
            vector=[0.0, 1.0, 0.0],
            limit=10,
            project="second-project",
        )
        assert [item["symbol_id"] for item in results] == ["second-1"]
        assert store.count() == 1
    finally:
        store.client.delete_collection(store.collection_name)
        store.close()


def test_vector_file_records_and_reset(qdrant_available):
    store = make_vector_store("records_reset")
    try:
        store.replace_file(
            "test-project",
            "src/one.py",
            [make_embedded_chunk("one-1", "src/one.py", "one", [1.0, 0.0, 0.0])],
        )
        assert store.file_records("test-project") == [
            ("src/one.py", "one-1", "def one(): pass")
        ]
        assert store.file_records("other-project") == []

        store.reset()

        assert store.count() == 0
    finally:
        store.client.delete_collection(store.collection_name)
        store.close()


def test_vector_replace_file_serializes_concurrent_writers(qdrant_available, tmp_path):
    """Two threads replacing the same file must leave exactly one version.

    The upsert-then-delete sequence in ``replace_file`` can interleave and
    leave mixed or duplicated points unless writers of the same file are
    serialized. The store's per-file write lock must guarantee that.
    """
    import uuid

    collection_name = f"test_concurrent_{uuid.uuid4().hex[:8]}"
    store = CodeVectorStore(
        url=QDRANT_URL,
        collection_name=collection_name,
        dimensions=3,
        index_path=tmp_path / "index",
    )

    try:
        def writer_chunks(writer: int):
            return [
                make_embedded_chunk(
                    f"writer-{writer}-{i}",
                    "src/example.py",
                    f"writer{writer}_chunk_{i}",
                    [float(i), float(writer), 0.0],
                )
                for i in range(10)
            ]

        versions = {
            writer: {
                chunk.chunk.symbol_id for chunk in writer_chunks(writer)
            }
            for writer in (1, 2)
        }

        rounds = 8

        for _ in range(rounds):
            barrier = threading.Barrier(2)

            def worker(writer: int) -> None:
                barrier.wait()
                store.replace_file(
                    "test-project",
                    "src/example.py",
                    writer_chunks(writer),
                )

            threads = [
                threading.Thread(target=worker, args=(writer,))
                for writer in (1, 2)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            assert store.count() == len(next(iter(versions.values())))

            records, _ = store.client.scroll(
                collection_name=collection_name,
                scroll_filter=None,
                limit=20,
                with_payload=True,
                with_vectors=False,
            )
            symbols = {record.payload["symbol_id"] for record in records}

            # Exactly one writer's complete chunk set survives: no mixed
            # versions, no leftover points from the other writer.
            assert symbols in versions.values(), symbols
    finally:
        store.client.delete_collection(collection_name)
        store.close()
