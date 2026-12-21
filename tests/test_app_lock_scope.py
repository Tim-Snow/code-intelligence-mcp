"""Handlers whose heavy work must not hold ``state.lock`` across it.

The hybrid retriever performs network I/O (Ollama embedding + Qdrant,
seconds-scale) and the scan/graph-analysis handlers walk large lexical
tables. While they run, other tools across unrelated projects must not
stall behind the global app lock; ``runtime.index_lock`` guards store
consistency instead. Each test installs a stub that probes ``state.lock``
from a separate thread during the heavy call — a same-thread probe would
be re-entered through the ``RLock`` and prove nothing — and asserts the
probe acquired the lock.
"""

import asyncio
import threading
from types import SimpleNamespace

from code_intelligence import dataflow
from code_intelligence import server
from code_intelligence.app import AppContext

# A single result row with the fields the handlers and the ADR grouping
# helper read, so the stubs exercise the real row-building code paths.
_SAMPLE_ROW = {
    "symbol_id": "docs/adr/0001.md:1:1",
    "symbol_name": "Decision record",
    "symbol_kind": "adr",
    "language": "markdown",
    "file_path": "docs/adr/0001.md",
    "start_line": 1,
    "end_line": 20,
    "preview": "# Decision record",
    "source": "# Decision record\n\n## Status\n\nAccepted\n",
}


class _LockProbingRetriever:
    """Records whether ``state.lock`` was free during each search call."""

    def __init__(self, app_lock):
        self._app_lock = app_lock
        self.probes: list[bool] = []

    def search(self, **_kwargs):
        acquired = threading.Event()

        def probe():
            if self._app_lock.acquire(timeout=5):
                acquired.set()
                self._app_lock.release()

        thread = threading.Thread(target=probe)
        thread.start()
        thread.join(10)
        self.probes.append(acquired.is_set())
        return [_SAMPLE_ROW]


def _make_ctx():
    """Build a fake MCP ``ctx`` whose retriever probes the app lock."""
    app_lock = threading.RLock()
    retriever = _LockProbingRetriever(app_lock)
    lexical_store = SimpleNamespace(
        fetchall=lambda _sql, _params: [_SAMPLE_ROW],
        fetchone=lambda _sql, _params: {"total": 1},
        search=lambda **_kwargs: [_SAMPLE_ROW],
        # Call-edge walks (nav.callers / nav.impact) see no edges.
        edges_for_name=lambda *_args, **_kwargs: [],
    )
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root="proj",
        retriever=retriever,
        lexical_store=lexical_store,
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=app_lock,
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    return ctx, retriever


def _assert_lock_free(handler, *args, **kwargs):
    ctx, retriever = _make_ctx()
    handler(*args, ctx, **kwargs)
    assert retriever.probes, "retriever.search was not called"
    assert all(retriever.probes), "state.lock was held during retriever.search"


def test_search_code_releases_app_lock_during_retrieval():
    _assert_lock_free(server.search_code, "q")


def test_search_docs_releases_app_lock_during_retrieval():
    _assert_lock_free(server.search_docs, "q")


def test_search_adrs_releases_app_lock_during_retrieval():
    _assert_lock_free(server.search_adrs, "q")


def test_find_related_decisions_releases_app_lock_during_retrieval():
    _assert_lock_free(server.find_related_decisions, "q")


def test_investigate_symbol_releases_app_lock_during_retrieval():
    # callers/impact sections need a full lexical store; this test targets
    # lock scope, so only the decisions section drives the probing retriever.
    _assert_lock_free(
        server.investigate_symbol,
        "Decision record",
        include_callers=False,
        include_impact=False,
    )
# ---------------------------------------------------------------------------
# Scan/walk tools: lexical queries and graph walks must not hold
# ``state.lock`` across them either.
# ---------------------------------------------------------------------------


def _probe_lock(app_lock) -> bool:
    """Acquire ``app_lock`` from another thread; report whether it was free.

    A same-thread probe would be re-entered through the ``RLock`` and prove
    nothing, so the probe always runs on a separate thread.
    """
    acquired = threading.Event()

    def probe():
        if app_lock.acquire(timeout=5):
            acquired.set()
            app_lock.release()

    thread = threading.Thread(target=probe)
    thread.start()
    thread.join(10)
    return acquired.is_set()


class _LockProbingLexicalStore:
    """Lexical store stub whose reads probe the app lock."""

    def __init__(self, app_lock):
        self._app_lock = app_lock
        self.probes: list[bool] = []

    def fetchall(self, _sql, _params):
        self.probes.append(_probe_lock(self._app_lock))
        return []

    def count(self, _project):
        self.probes.append(_probe_lock(self._app_lock))
        return 0

    def edge_count(self, _project):
        return 0

    def file_states(self, _project):
        return {}


def _make_probing_ctx(app_lock, *, index_path=None):
    """Fake ctx whose lexical reads probe the app lock during handler runs."""
    store = _LockProbingLexicalStore(app_lock)
    runtime = SimpleNamespace(
        name="proj",
        root="proj",
        index_path=index_path,
        index_lock=threading.RLock(),
        metrics_lock=threading.RLock(),
        vector_store=SimpleNamespace(count=lambda: 0),
        retriever=SimpleNamespace(search=lambda **_: []),
        lexical_store=store,
        last_indexed_at=None,
        last_error=None,
        indexed_files_total=0,
        indexed_chunks_total=0,
        failed_files_total=0,
        index_state="ready",
        index_done=0,
        index_total=0,
        index_error=None,
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=app_lock,
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    return ctx, store


def test_search_todos_releases_app_lock_during_scan():
    app_lock = threading.RLock()
    ctx, store = _make_probing_ctx(app_lock)
    server.search_todos(ctx)
    assert store.probes, "lexical scan did not run"
    assert all(store.probes), "state.lock was held during the chunk scan"


def test_index_status_releases_app_lock_during_counts(tmp_path):
    app_lock = threading.RLock()
    ctx, store = _make_probing_ctx(app_lock, index_path=tmp_path / "index")
    server.index_status(ctx)
    assert store.probes, "count queries did not run"
    assert all(store.probes), "state.lock was held during count/metadata reads"


def test_graph_analytics_release_app_lock_during_walks(monkeypatch):
    from code_intelligence.tools import graph as graph_tools

    app_lock = threading.RLock()
    ctx, _store = _make_probing_ctx(app_lock)
    probes: list[bool] = []

    # Each walk stub records whether ``state.lock`` was free while it ran
    # and returns an empty result in the shape its handler expects.
    results = {
        "entry_points": "entries",
        "dead_code": "dead_code",
        "hotspots": "hotspots",
        "call_cycles": "cycles",
    }
    for name, key in results.items():
        monkeypatch.setattr(
            graph_tools.nav,
            name,
            lambda store, project, fetch_count, _key=key: (
                probes.append(_probe_lock(app_lock))
                or {_key: [], "truncated": False, "granularity": "symbol"}
            ),
        )
        probes.clear()
        getattr(server, name)(ctx)
        assert probes, f"{name} walk did not run"
        assert all(probes), f"state.lock was held during the {name} walk"


def test_navigate_traceback_releases_app_lock_during_walks(monkeypatch):
    from code_intelligence.tools import graph as graph_tools

    app_lock = threading.RLock()
    ctx, _store = _make_probing_ctx(app_lock)
    probes: list[bool] = []

    def fake_navigate(store, project, text, **kwargs):
        probes.append(_probe_lock(app_lock))
        return {
            "exception": None,
            "frame_count": 1,
            "truncated": False,
            "frames": [{"file": "a.py", "line": 3, "function": "main"}],
            "call_chain": ["main"],
        }

    monkeypatch.setattr(graph_tools.tnav, "navigate", fake_navigate)
    asyncio.run(
        server.navigate_traceback(ctx, traceback="Traceback:\n  File ...")
    )
    assert probes, "navigation did not run"
    assert all(probes), "state.lock was held during traceback navigation"


# ---------------------------------------------------------------------------
# Data-flow tools: file reads and tree-sitter parses run in worker threads.
# ---------------------------------------------------------------------------


def test_dataflow_trace_releases_app_lock_during_trace(monkeypatch):
    app_lock = threading.RLock()
    ctx, _store = _make_probing_ctx(app_lock)
    probes: list[bool] = []

    def fake_trace(store, project, root, symbol_id, variable, max_depth, limit):
        probes.append(_probe_lock(app_lock))
        return {
            "symbol_id": symbol_id,
            "symbol_name": "main",
            "file_path": "a.py",
            "language": "python",
            "start_line": 1,
            "end_line": 5,
            "variable": variable,
            "max_depth": max_depth,
            "count": 0,
            "truncated": False,
            "steps": [],
        }

    monkeypatch.setattr(dataflow, "trace_data_flow", fake_trace)
    asyncio.run(server.dataflow_trace("sym", ctx))
    assert probes, "trace did not run"
    assert all(probes), "state.lock was held during the data-flow trace"


def test_data_flow_releases_app_lock_during_parse(monkeypatch, tmp_path):
    from code_intelligence.tools import flow as flow_tools

    app_lock = threading.RLock()
    root = tmp_path / "proj"
    root.mkdir()
    (root / "a.py").write_text("def main():\n    return 1\n")
    probes: list[bool] = []

    def fake_flows(language, source, variable, limit):
        probes.append(_probe_lock(app_lock))
        return [], False

    monkeypatch.setattr(flow_tools, "function_flows", fake_flows)
    row = {
        "symbol_id": "a.py::main",
        "symbol_name": "main",
        "file_path": "a.py",
        "language": "python",
        "start_line": 1,
        "end_line": 2,
    }
    runtime = SimpleNamespace(
        name="proj",
        root=root,
        index_lock=threading.RLock(),
        lexical_store=SimpleNamespace(fetchone=lambda _sql, _params: row),
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=app_lock,
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    asyncio.run(server.data_flow("a.py::main", ctx))
    assert probes, "parse did not run"
    assert all(probes), "state.lock was held during the data-flow parse"