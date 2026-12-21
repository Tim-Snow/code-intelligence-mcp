"""Recovery and cross-process coordination. Runs without Qdrant or Ollama."""

import asyncio
import logging
import sqlite3
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from code_intelligence import navigation as nav
from code_intelligence.embedding import EmbeddedChunk
from code_intelligence.indexing import index_file
from code_intelligence.locking import IndexBusy, project_lock
from code_intelligence.reconcile import check_project, reconcile_project
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.watcher import ProjectWatcher

PROJECT = "test-project"


class FakeEmbedder:
    model = "fake"

    def __init__(self):
        self.files = []

    def embed_chunks(self, chunks):
        self.files.extend({chunk.file_path for chunk in chunks})
        return [EmbeddedChunk(chunk=chunk, vector=[1.0]) for chunk in chunks]


class MemoryVectorStore:
    def __init__(self):
        self.files = {}
        self.fail = False

    def replace_file(self, _project, path, embedded):
        self.files[path] = [
            (path, item.chunk.symbol_id, item.chunk.source)
            for item in embedded
        ]
        if self.fail:
            raise ConnectionError("lost connection after upsert")

    def delete_file(self, _project, path):
        self.files.pop(path, None)

    def file_records(self, _project):
        return [row for rows in self.files.values() for row in rows]

    def count(self):
        return len(self.file_records(PROJECT))

    def reset(self):
        self.files.clear()


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    (root / "a.py").write_text("def alpha(): pass\n")
    env = SimpleNamespace(
        root=root,
        index_path=tmp_path / "index",
        vector=MemoryVectorStore(),
        lexical=LexicalStore(tmp_path / "index" / "lexical.db"),
        embedder=FakeEmbedder(),
    )
    yield env
    env.lexical.close()


def reconcile(env, excluded_dirs=frozenset()):
    env.embedder.files.clear()
    return reconcile_project(
        PROJECT, env.root, env.index_path,
        env.vector, env.lexical, env.embedder, 1,
        excluded_dirs=excluded_dirs,
    )


def watcher_index(env, name):
    index_file(
        PROJECT, env.root / name, name, "python",
        env.embedder, env.vector, env.lexical,
    )


def indexed_sources(env):
    return sorted(source for _, _, source in env.lexical.file_records(PROJECT))


def is_consistent(env, excluded_dirs=frozenset()):
    return check_project(
        PROJECT, env.root, env.index_path, env.vector, env.lexical,
        excluded_dirs,
    )[0].consistent


def test_unchanged_files_are_not_embedded_again(env):
    reconcile(env)
    reconcile(env)
    assert env.embedder.files == []


def test_file_added_by_watcher_then_deleted_offline_is_removed(env):
    reconcile(env)
    (env.root / "b.py").write_text("def ghost(): pass\n")
    watcher_index(env, "b.py")
    (env.root / "b.py").unlink()

    reconcile(env)

    assert indexed_sources(env) == ["def alpha(): pass"]
    assert "b.py" not in env.vector.files


def test_edit_reverted_offline_is_reindexed(env):
    reconcile(env)
    (env.root / "a.py").write_text("def edited(): pass\n")
    watcher_index(env, "a.py")
    (env.root / "a.py").write_text("def alpha(): pass\n")

    reconcile(env)

    assert indexed_sources(env) == ["def alpha(): pass"]


def test_interrupted_update_is_repaired(env):
    reconcile(env)
    (env.root / "a.py").write_text("def omega(): pass\n")
    env.vector.fail = True
    with pytest.raises(ConnectionError):
        watcher_index(env, "a.py")
    assert env.lexical.file_hash(PROJECT, "a.py") == ""
    env.vector.fail = False

    reconcile(env)

    assert is_consistent(env)
    assert indexed_sources(env) == ["def omega(): pass"]


def test_divergence_with_equal_counts_repairs_only_that_file(env):
    (env.root / "b.py").write_text("def beta(): pass\n")
    reconcile(env)
    env.vector.files["b.py"] = [("b.py", "wrong-id", "stale")]

    report = reconcile(env)

    assert report.diverged == {"b.py"}
    assert env.embedder.files == ["b.py"]
    assert is_consistent(env)


def test_interrupted_edge_commit_is_repaired(env, monkeypatch):
    # Edge records commit before the chunk rows and hash. An interruption
    # between them leaves new edges with a pending hash, so reconciliation
    # reindexes the file and the pair never disagrees with a committed hash.
    reconcile(env)
    (env.root / "a.py").write_text(
        "def alpha():\n    return helper()\n\n\ndef helper():\n    return 1\n"
    )

    def fail_chunks(*args, **kwargs):
        raise ConnectionError("interrupted before chunk commit")

    monkeypatch.setattr(env.lexical, "replace_file", fail_chunks)
    with pytest.raises(ConnectionError):
        watcher_index(env, "a.py")
    assert env.lexical.file_hash(PROJECT, "a.py") == ""
    assert env.lexical.edges_for_name(PROJECT, "helper", "call")
    monkeypatch.undo()

    reconcile(env)

    assert is_consistent(env)
    assert env.lexical.file_hash(PROJECT, "a.py") != ""


def test_missing_edges_are_backfilled_without_reembedding(env):
    reconcile(env)  # indexes a.py: chunks plus its edge_state marker
    # Simulate lost edge records: chunks stay, the edge_state marker goes.
    env.lexical.connection.execute("DELETE FROM edge_state")
    env.lexical.connection.commit()

    report, _, _ = check_project(
        PROJECT, env.root, env.index_path, env.vector, env.lexical
    )
    assert report.missing_edges == {"a.py"}
    assert not report.consistent

    reconcile(env)  # should run the edge-only backfill path

    assert "a.py" in env.lexical.files_with_current_edges(PROJECT)
    assert env.embedder.files == []  # edge-only backfill must not re-embed
    assert is_consistent(env)


def test_legacy_receivers_are_backfilled_without_reembedding(env):
    # Simulate an index written before the receiver column: self-named call
    # edges keep NULL receivers and the edge_state rows are marked legacy.
    (env.root / "m.py").write_text(
        "def fetchall():\n    return cursor.fetchall()\n"
    )
    reconcile(env)
    env.embedder.files.clear()
    env.lexical.connection.execute("UPDATE symbol_edges SET receiver = NULL")
    env.lexical.connection.execute("UPDATE edge_state SET receivers = 0")
    env.lexical.connection.commit()

    report, _, _ = check_project(
        PROJECT, env.root, env.index_path, env.vector, env.lexical
    )
    assert report.missing_edges == {"a.py", "m.py"}
    # An unresolved receiver cannot be told from a bare call, so the false
    # one-element cycle is reported until the backfill runs.
    assert nav.call_cycles(env.lexical, PROJECT)["cycles"] == [["fetchall"]]

    reconcile(env)

    assert env.embedder.files == []  # edge-only backfill must not re-embed
    assert env.lexical.self_call_receivers(PROJECT, "fetchall") == ["cursor"]
    # With the receiver restored, the library-method collision is dropped.
    assert nav.call_cycles(env.lexical, PROJECT)["cycles"] == []
    assert is_consistent(env)


def test_pre_receiver_schema_is_migrated_and_backfilled(env):
    reconcile(env)
    env.lexical.close()
    # Rebuild the pre-receiver schema on the same database file.
    connection = sqlite3.connect(env.index_path / "lexical.db")
    connection.execute("ALTER TABLE symbol_edges DROP COLUMN receiver")
    connection.execute("ALTER TABLE edge_state DROP COLUMN receivers")
    connection.commit()
    connection.close()

    env.lexical = LexicalStore(env.index_path / "lexical.db")
    # The migration marks existing rows legacy: not receiver-aware yet.
    assert env.lexical.files_with_current_edges(PROJECT) == set()

    reconcile(env)

    assert env.embedder.files == []  # edge-only backfill must not re-embed
    assert env.lexical.files_with_current_edges(PROJECT) == {"a.py"}
    assert env.lexical.file_hash(PROJECT, "a.py")
    assert is_consistent(env)


def test_manifest_only_index_is_adopted_without_reembedding(env):
    reconcile(env)
    env.lexical.connection.execute("DELETE FROM file_state")
    env.lexical.connection.commit()

    reconcile(env)

    assert env.embedder.files == []
    assert env.lexical.file_hash(PROJECT, "a.py")


def test_manifest_is_ignored_when_both_stores_are_empty(env):
    reconcile(env)
    env.vector.reset()
    env.lexical.connection.execute("DELETE FROM code_chunks_fts")
    env.lexical.connection.execute("DELETE FROM code_chunks")
    env.lexical.connection.execute("DELETE FROM file_state")
    env.lexical.connection.commit()

    reconcile(env)

    assert indexed_sources(env) == ["def alpha(): pass"]


def test_project_lock_excludes_another_process(tmp_path):
    attempt = (
        "import sys\n"
        "from code_intelligence.locking import project_lock, IndexBusy\n"
        "try:\n"
        "    with project_lock(sys.argv[1], exclusive=False, blocking=False):\n"
        "        pass\n"
        "except IndexBusy:\n"
        "    sys.exit(3)\n"
    )
    command = [sys.executable, "-c", attempt, str(tmp_path)]

    with project_lock(tmp_path, exclusive=True):
        assert subprocess.run(command).returncode == 3
    assert subprocess.run(command).returncode == 0

    with project_lock(tmp_path, exclusive=False):
        assert subprocess.run(command).returncode == 0
        with pytest.raises(IndexBusy):
            with project_lock(tmp_path, exclusive=True, blocking=False):
                pass


def make_watcher(env):
    runtime = SimpleNamespace(
        root=env.root,
        index_path=env.index_path,
        excluded_dirs=frozenset(),
        vector_store=env.vector,
        lexical_store=env.lexical,
        index_lock=threading.RLock(),
        metrics_lock=threading.Lock(),
        indexed_files_total=0,
        indexed_chunks_total=0,
    )
    state = SimpleNamespace(
        projects={PROJECT: runtime},
        embedder=env.embedder,
        lock=threading.RLock(),
    )
    env.runtime = runtime
    watcher = ProjectWatcher(state, max_workers=1)
    watcher.watched_projects.add(PROJECT)
    return watcher


def test_watcher_defers_while_another_writer_holds_the_lock(env):
    watcher = make_watcher(env)
    key = (PROJECT, "a.py")

    async def dispatch():
        await watcher._dispatch(asyncio.get_running_loop(), key)

    with project_lock(env.index_path, exclusive=True):
        asyncio.run(dispatch())

    assert key in watcher.pending
    assert watcher.retry_attempts == {}
    assert env.vector.files == {}

    asyncio.run(dispatch())
    assert "a.py" in env.vector.files
    watcher.executor.shutdown()


def test_watcher_queues_files_of_a_removed_directory(env):
    (env.root / "pkg").mkdir()
    (env.root / "pkg" / "b.py").write_text("def beta(): pass\n")
    reconcile(env)
    watcher = make_watcher(env)
    (env.root / "pkg").rename(env.root.parent / "moved-away")

    watcher._process_file(PROJECT, "pkg")

    assert set(watcher.pending) == {(PROJECT, "pkg/b.py")}
    watcher._process_file(PROJECT, "pkg/b.py")
    assert "pkg/b.py" not in env.vector.files
    assert env.lexical.file_hash(PROJECT, "pkg/b.py") is None
    watcher.executor.shutdown()


def test_reconcile_removes_files_from_newly_excluded_directory(env):
    (env.root / "res").mkdir()
    (env.root / "res" / "13.txt").write_text("1\n2\n3\n")
    reconcile(env)
    assert "res/13.txt" in env.vector.files

    reconcile(env, excluded_dirs=frozenset({"res"}))

    assert "res/13.txt" not in env.vector.files
    assert env.lexical.file_hash(PROJECT, "res/13.txt") is None
    assert is_consistent(env, excluded_dirs=frozenset({"res"}))


def test_watcher_never_indexes_files_in_excluded_directory(env):
    (env.root / "res").mkdir()
    (env.root / "res" / "13.txt").write_text("1\n2\n3\n")
    watcher = make_watcher(env)
    runtime = env.runtime
    runtime.excluded_dirs = frozenset({"res"})

    # A file event inside the excluded directory is ignored entirely.
    watcher._process_file(PROJECT, "res/13.txt")
    assert set(watcher.pending) == set()
    assert "res/13.txt" not in env.vector.files

    # A pre-existing index entry is reconciled away via the tree path.
    runtime.excluded_dirs = frozenset()
    watcher_index(env, "res/13.txt")
    assert "res/13.txt" in env.vector.files
    runtime.excluded_dirs = frozenset({"res"})
    watcher._process_file(PROJECT, "res")
    assert set(watcher.pending) == {(PROJECT, "res/13.txt")}
    watcher._process_file(PROJECT, "res/13.txt")
    assert "res/13.txt" not in env.vector.files
    watcher.executor.shutdown()


def test_watcher_rename_replaces_old_path_in_both_stores(env):
    (env.root / "old.py").write_text(
        "def moved(): return 1\n\n\ndef caller(): return moved()\n"
    )
    watcher_index(env, "old.py")
    watcher = make_watcher(env)

    # A rename arrives as a move event carrying both paths.
    (env.root / "old.py").rename(env.root / "new.py")
    watcher.enqueue(PROJECT, env.root / "old.py")
    watcher.enqueue(PROJECT, env.root / "new.py")
    watcher._process_file(PROJECT, "old.py")
    watcher._process_file(PROJECT, "new.py")

    assert "old.py" not in env.vector.files
    assert env.lexical.file_hash(PROJECT, "old.py") is None
    assert "new.py" in env.vector.files
    assert env.lexical.file_hash(PROJECT, "new.py")

    # Call-graph edges cite the new path only; no stale-path rows remain.
    rows = env.lexical.edges_for_name(PROJECT, "moved")
    assert rows
    assert {row["src_file"] for row in rows} == {"new.py"}
    watcher.executor.shutdown()


def test_offline_rename_clears_stale_edges_and_state(env):
    (env.root / "old.py").write_text(
        "def moved(): return 1\n\n\ndef caller(): return moved()\n"
    )
    watcher_index(env, "old.py")
    reconcile(env)

    (env.root / "old.py").rename(env.root / "new.py")

    reconcile(env)

    assert "old.py" not in env.vector.files
    assert env.lexical.file_hash(PROJECT, "old.py") is None
    assert "new.py" in env.vector.files
    rows = env.lexical.edges_for_name(PROJECT, "moved")
    assert rows
    assert {row["src_file"] for row in rows} == {"new.py"}


def test_watcher_enqueue_drops_churn_under_excluded_dirs(env):
    (env.root / "res").mkdir()
    watcher = make_watcher(env)
    env.runtime.excluded_dirs = frozenset({"res"})

    # Events under an excluded directory with no index records never queue.
    watcher.enqueue(PROJECT, env.root / "res" / "scratch.bin")
    assert set(watcher.pending) == set()

    # Once records exist under the prefix (e.g. written before the config
    # change), events keep flowing so the records are reconciled away.
    (env.root / "res" / "13.txt").write_text("1\n2\n3\n")
    watcher_index(env, "res/13.txt")
    watcher.enqueue(PROJECT, env.root / "res" / "scratch.bin")
    assert set(watcher.pending) == {(PROJECT, "res/scratch.bin")}
    watcher.executor.shutdown()


def test_watcher_run_loop_drains_pending_backlog(env):
    watcher = make_watcher(env)
    for name in ("f1.py", "f2.py", "f3.py", "f4.py"):
        # Timestamps already past the debounce window.
        watcher.pending[(PROJECT, name)] = time.monotonic() - 5.0

    async def scenario():
        task = asyncio.create_task(watcher.run())
        for _ in range(100):
            await asyncio.sleep(0.05)
            if not watcher.pending:
                break
        watcher.stop_event.set()
        await task

    asyncio.run(scenario())

    assert watcher.pending == {}
    assert watcher.tasks == {}


def test_watcher_run_loop_crash_is_logged(env, monkeypatch, caplog):
    watcher = make_watcher(env)

    def boom(_delay):
        raise RuntimeError("boom")

    monkeypatch.setattr(asyncio, "sleep", boom)

    with caplog.at_level(logging.ERROR, logger="code-intelligence.watcher"):
        with pytest.raises(RuntimeError, match="boom"):
            asyncio.run(watcher.run())

    assert "Watcher event loop crashed" in caplog.text


def test_watcher_ignores_deletes_under_git_directory(
    env, monkeypatch, caplog
):
    graph_dir = env.root / ".git" / "objects" / "info" / "commit-graphs"
    graph_dir.mkdir(parents=True)
    graph_file = graph_dir / "graph-abc123.graph"
    graph_file.write_text("commit-graph\n")
    watcher = make_watcher(env)

    removals = []
    monkeypatch.setattr(
        "code_intelligence.watcher.remove_file",
        lambda *args, **kwargs: removals.append(args[:2]),
    )

    # A commit rewrites the commit-graph: the old file vanishes and the
    # watcher receives a delete event. Nothing was ever indexed under .git,
    # so no removal may be attempted.
    graph_file.unlink()
    with caplog.at_level("INFO", logger="code-intelligence.watcher"):
        watcher._process_file(
            PROJECT, ".git/objects/info/commit-graphs/graph-abc123.graph"
        )

    assert removals == []
    assert set(watcher.pending) == set()
    assert "Removed file from index" not in caplog.text
    watcher.executor.shutdown()


def test_validate_excluded_dirs():
    from code_intelligence.discovery import validate_excluded_dirs

    assert validate_excluded_dirs(None) == frozenset()
    assert validate_excluded_dirs([]) == frozenset()
    assert validate_excluded_dirs(["res"]) == frozenset({"res"})
    assert validate_excluded_dirs([" res ", "data"]) == frozenset({"res", "data"})
    for invalid in (["a/b"], [".."], [""], 42, ["ok", "a/b"]):
        with pytest.raises(ValueError):
            validate_excluded_dirs(invalid)


def test_watcher_skips_unchanged_and_removes_oversized_files(env, monkeypatch):
    from code_intelligence import discovery

    reconcile(env)
    env.embedder.files.clear()
    watcher = make_watcher(env)

    watcher._process_file(PROJECT, "a.py")
    assert env.embedder.files == []

    monkeypatch.setattr(discovery, "MAX_FILE_SIZE", 1)
    watcher._process_file(PROJECT, "a.py")
    assert env.vector.files == {}
    assert env.lexical.count(PROJECT) == 0
    watcher.executor.shutdown()
