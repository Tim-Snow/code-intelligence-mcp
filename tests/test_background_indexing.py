"""Background whole-project indexing. Runs without Qdrant or Ollama."""

import threading
from types import SimpleNamespace

import pytest

from code_intelligence.background_indexing import BackgroundIndexer
from code_intelligence.embedding import EmbeddedChunk
from code_intelligence.storage.lexical import LexicalStore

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
        self.closed = False
        self.close_after = threading.Event()

    def replace_file(self, _project, path, embedded):
        self.files[path] = [
            (path, item.chunk.symbol_id, item.chunk.source)
            for item in embedded
        ]

    def delete_file(self, _project, path):
        self.files.pop(path, None)

    def file_records(self, _project):
        return [row for rows in self.files.values() for row in rows]

    def count(self):
        return len(self.file_records(PROJECT))

    def reset(self):
        self.files.clear()

    def close(self):
        self.close_after.set()
        self.closed = True


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    (root / "a.py").write_text("def alpha(): pass\n")
    (root / "b.py").write_text("def beta(): pass\n")
    env = SimpleNamespace(
        root=root,
        index_path=tmp_path / "index",
        vector=MemoryVectorStore(),
        lexical=LexicalStore(tmp_path / "index" / "lexical.db"),
        embedder=FakeEmbedder(),
    )
    env.runtime = SimpleNamespace(
        root=env.root,
        index_path=env.index_path,
        vector_store=env.vector,
        lexical_store=env.lexical,
        dimensions=1,
        excluded_dirs=frozenset(),
        index_state="indexing",
        index_done=0,
        index_total=0,
        index_error=None,
        on_indexed=None,
    )
    yield env
    env.lexical.close()


def indexed_sources(env):
    return sorted({source for row in env.vector.file_records(PROJECT)
                   for source in [row[2]]})


def test_submit_runs_in_background_and_reports_ready(env):
    env.embedder.files.append(None)  # mark: first embed batch is for a.py/b.py
    indexer = BackgroundIndexer()

    future = indexer.submit(PROJECT, env.runtime, env.embedder)
    assert not future.done()  # running on the worker, not this thread

    assert indexer.wait_project(PROJECT, timeout=10)
    assert env.runtime.index_state == "ready"
    assert env.runtime.index_done == 2
    assert env.runtime.index_total == 2
    assert env.runtime.index_error is None
    assert indexed_sources(env) == ["def alpha(): pass", "def beta(): pass"]
    indexer.shutdown(timeout=5)


def test_resubmit_while_in_flight_reuses_the_job(env, monkeypatch):
    from code_intelligence import reconcile as reconcile_module

    gate = threading.Event()
    original = reconcile_module.reconcile_project

    def slow(*args, **kwargs):
        kwargs["on_progress"](0, 0)
        gate.wait(timeout=10)
        return original(*args, **kwargs)

    # The indexer binds reconcile_project at call time, so patch the module.
    import code_intelligence.background_indexing as bi

    monkeypatch.setattr(bi, "reconcile_project", slow)

    indexer = BackgroundIndexer()
    first = indexer.submit(PROJECT, env.runtime, env.embedder)
    second = indexer.submit(PROJECT, env.runtime, env.embedder)

    assert first is second
    gate.set()
    assert indexer.wait_project(PROJECT, timeout=10)
    indexer.shutdown(timeout=5)


def test_stop_aborts_job_and_keeps_indexing_state(env, monkeypatch):
    import code_intelligence.background_indexing as bi
    import time as _time

    started = threading.Event()

    def aborting(*args, **kwargs):
        # Mimic reconcile_project's per-file stop_check polling: keep
        # checking until the stop flag is set, at which point stop_check
        # raises IndexingStopped and the job aborts before finishing.
        started.set()
        stop_check = kwargs.get("stop_check")
        deadline = _time.monotonic() + 20
        while _time.monotonic() < deadline:
            if stop_check is not None:
                stop_check()
            _time.sleep(0.05)
        raise AssertionError("stop flag was never set")

    monkeypatch.setattr(bi, "reconcile_project", aborting)

    indexer = BackgroundIndexer()
    indexer.submit(PROJECT, env.runtime, env.embedder)
    assert started.wait(timeout=10)

    # stop_project sets the flag and blocks until the job notices it.
    indexer.stop_project(PROJECT, timeout=10)

    # The job aborted before finishing, so state must not be "ready".
    assert env.runtime.index_state == "indexing"
    assert env.runtime.index_error is None
    indexer.shutdown(timeout=5)


def test_failure_records_error_state(env, monkeypatch):
    import code_intelligence.background_indexing as bi

    def failing(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(bi, "reconcile_project", failing)

    indexer = BackgroundIndexer()
    indexer.submit(PROJECT, env.runtime, env.embedder)
    assert indexer.wait_project(PROJECT, timeout=10)

    assert env.runtime.index_state == "error"
    assert env.runtime.index_error is not None
    assert "RuntimeError" in env.runtime.index_error
    assert "boom" in env.runtime.index_error
    indexer.shutdown(timeout=5)


def test_shutdown_waits_for_running_job_before_close(env, monkeypatch):
    import code_intelligence.background_indexing as bi

    original = bi.reconcile_project
    started = threading.Event()
    release = threading.Event()

    def block_until_released(*args, **kwargs):
        started.set()
        release.wait(timeout=10)
        return original(*args, **kwargs)

    monkeypatch.setattr(bi, "reconcile_project", block_until_released)

    indexer = BackgroundIndexer()
    indexer.submit(PROJECT, env.runtime, env.embedder)
    assert started.wait(timeout=10)

    def finish_and_close():
        # Let the job finish writing, then the caller closes the store.
        release.set()
        assert indexer.wait_project(PROJECT, timeout=10)
        env.vector.close()

    closer = threading.Thread(target=finish_and_close)
    closer.start()
    closer.join(timeout=15)

    # shutdown must only return after the running job has completed
    indexer.shutdown(timeout=5)
    assert env.vector.closed
    assert env.vector.files, "job must finish writing before the store closes"