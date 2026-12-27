"""Tests for the ``reindex_project`` MCP tool.

Covers submission to the background indexer, fire-and-forget and bounded
wait semantics, the full-rebuild reset path, timeout reporting and project
resolution errors. The indexer and stores are stubbed; no Qdrant/Ollama.
"""

import asyncio
import json
import threading
from types import SimpleNamespace

from code_intelligence.tools.diagnostics import reindex_project


def _make_state(tmp_path, *, wait_result=True):
    """Build a fake lifespan state with one runtime and a stub indexer."""
    root = tmp_path / "proj"
    root.mkdir()
    index_path = tmp_path / "idx"
    index_path.mkdir()

    recorded = {"submitted": [], "waited": [], "reset": False, "rebuilt": False}

    class StubIndexer:
        def submit(self, name, runtime, embedder):
            recorded["submitted"].append(name)

        def wait_project(self, name, timeout):
            recorded["waited"].append((name, timeout))
            # The real BackgroundIndexer marks the project ready when its
            # job finishes; mirror that for the post-wait summary.
            state.projects[name].index_state = (
                "ready" if wait_result else state.projects[name].index_state
            )
            return wait_result

    runtime = SimpleNamespace(
        name="proj",
        root=root,
        index_path=index_path,
        index_lock=threading.RLock(),
        metrics_lock=threading.Lock(),
        index_state="ready",
        index_done=0,
        index_total=0,
        index_error=None,
        last_indexed_at=None,
        last_error=None,
        lexical_store=SimpleNamespace(
            count=lambda name: 3,
            rebuild=lambda chunks: recorded.__setitem__("rebuilt", True),
        ),
        vector_store=SimpleNamespace(
            count=lambda: 3,
            reset=lambda: recorded.__setitem__("reset", True),
        ),
    )
    state = SimpleNamespace(
        lock=threading.RLock(),
        projects={"proj": runtime},
        embedder=object(),
        indexer=StubIndexer(),
    )
    return state, recorded


def _call(state, **kwargs):
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    return json.loads(asyncio.run(reindex_project(ctx, **kwargs)))


def test_reindex_submits_and_waits(tmp_path):
    state, recorded = _make_state(tmp_path)
    payload = _call(state)
    assert recorded["submitted"] == ["proj"]
    assert recorded["waited"] == [("proj", 600.0)]
    assert payload["project"] == "proj"
    assert payload["requested"] == "reconcile"
    assert payload["finished"] is True
    assert payload["timed_out"] is False
    assert payload["counts_match"] is True
    assert payload["indexing"]["state"] == "ready"


def test_reindex_fire_and_forget(tmp_path):
    state, recorded = _make_state(tmp_path)
    payload = _call(state, wait=False)
    assert payload["queued"] is True
    assert recorded["submitted"] == ["proj"]
    assert recorded["waited"] == []


def test_reindex_timeout_reports(tmp_path):
    state, recorded = _make_state(tmp_path, wait_result=False)
    payload = _call(state, timeout=5)
    assert recorded["waited"] == [("proj", 5)]
    assert payload["finished"] is False
    assert payload["timed_out"] is True


def test_reindex_full_resets_state(tmp_path):
    state, recorded = _make_state(tmp_path)
    (state.projects["proj"].index_path / "file_manifest.json").write_text("{}")
    payload = _call(state, full=True)
    assert payload["requested"] == "full"
    assert recorded["reset"] is True
    assert recorded["rebuilt"] is True
    assert not (state.projects["proj"].index_path / "file_manifest.json").exists()


def test_reindex_full_busy_lock_not_queued(tmp_path):
    """A held project lock aborts the full rebuild after a bounded wait."""
    import fcntl

    state, recorded = _make_state(tmp_path)
    lock_path = state.projects["proj"].index_path / "index.lock"
    handle = lock_path.open("a")
    fcntl.flock(handle, fcntl.LOCK_EX)
    try:
        payload = _call(state, full=True, timeout=0.2)
        assert payload["queued"] is False
        assert "lock" in payload["error"]
        assert recorded["submitted"] == []
        assert recorded["reset"] is False
        assert recorded["rebuilt"] is False
        assert recorded["waited"] == []
    finally:
        handle.close()


def test_reindex_unknown_project(tmp_path):
    state, recorded = _make_state(tmp_path)
    payload = _call(state, project="nope")
    assert "Unknown project" in payload["error"]
    assert payload["available_projects"] == ["proj"]
    assert recorded["submitted"] == []


def test_reindex_without_indexer(tmp_path):
    state, _ = _make_state(tmp_path)
    state.indexer = None
    payload = _call(state)
    assert "not available" in payload["error"]
