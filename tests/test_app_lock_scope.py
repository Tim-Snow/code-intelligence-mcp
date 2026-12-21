"""Retrieval in the search tools must not hold ``state.lock`` across it.

The hybrid retriever performs network I/O (Ollama embedding + Qdrant,
seconds-scale). While it runs, other tools across unrelated projects must
not stall behind the global app lock; ``runtime.index_lock`` guards store
consistency instead. Each test installs a retriever stub that probes
``state.lock`` from a separate thread during ``search`` — a same-thread
probe would be re-entered through the ``RLock`` and prove nothing — and
asserts the probe acquired the lock.
"""

import threading
from types import SimpleNamespace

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