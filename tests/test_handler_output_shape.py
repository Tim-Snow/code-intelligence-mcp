"""Tests for the opt-in ``verbose`` gating on the search/symbol handlers.

``search_code``, ``search_docs``, ``search_adrs`` and ``find_symbol`` return a
trimmed row by default (location fields only) and only expose the retrieval
diagnostics (``symbol_id``, and for ``search_code`` ``rrf_score``,
``semantic_rank``, ``lexical_rank``) when ``verbose=True`` is passed.
"""

import json
import threading
from types import SimpleNamespace

from code_intelligence import server


# A single result row carrying every field a handler might emit, so the
# handlers' per-field selection (not our fixture) is what under test.
_SAMPLE_ROW = {
    "symbol_id": "abc123def456",
    "rrf_score": 0.5,
    "semantic_rank": 1,
    "lexical_rank": 2,
    "symbol_name": "main",
    "qualified_name": "pkg.main",
    "symbol_kind": "function",
    "language": "python",
    "file_path": "a.py",
    "start_line": 1,
    "end_line": 10,
    "parent_context": "class A",
    "preview": "def main(): ...",
    "source": "def main(): ...\n    return 1",
}


def _make_ctx() -> SimpleNamespace:
    """Build a fake MCP ``ctx`` whose lifespan state owns one runtime.

    The runtime's retriever and lexical store are stubbed to return
    ``_SAMPLE_ROW`` regardless of the query, so the handlers' own row-building
    logic is what determines the output shape.
    """
    retriever = SimpleNamespace(search=lambda **_kwargs: [_SAMPLE_ROW])
    lexical_store = SimpleNamespace(fetchall=lambda _sql, _params: [_SAMPLE_ROW])
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        retriever=retriever,
        lexical_store=lexical_store,
    )
    state = server.AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    return SimpleNamespace(
        request_context=SimpleNamespace(lifespan_context=state)
    )


def _results(handler, *args, **kwargs):
    payload = json.loads(handler(*args, **kwargs))
    return payload["results"]


def test_search_code_omits_diagnostics_by_default():
    rows = _results(server.search_code, "q", _make_ctx())
    row = rows[0]
    for key in ("symbol_id", "rrf_score", "semantic_rank", "lexical_rank"):
        assert key not in row
    for key in (
        "symbol_name",
        "qualified_name",
        "symbol_kind",
        "language",
        "file_path",
        "start_line",
        "end_line",
        "parent_context",
        "preview",
    ):
        assert key in row


def test_search_code_includes_diagnostics_when_verbose():
    row = _results(server.search_code, "q", _make_ctx(), verbose=True)[0]
    assert row["symbol_id"] == _SAMPLE_ROW["symbol_id"]
    assert row["rrf_score"] == _SAMPLE_ROW["rrf_score"]
    assert row["semantic_rank"] == _SAMPLE_ROW["semantic_rank"]
    assert row["lexical_rank"] == _SAMPLE_ROW["lexical_rank"]


def test_search_docs_omits_symbol_id_by_default():
    row = _results(server.search_docs, "q", _make_ctx())[0]
    assert "symbol_id" not in row
    for key in (
        "symbol_name",
        "symbol_kind",
        "language",
        "file_path",
        "start_line",
        "end_line",
        "preview",
    ):
        assert key in row


def test_search_docs_includes_symbol_id_when_verbose():
    row = _results(server.search_docs, "q", _make_ctx(), verbose=True)[0]
    assert row["symbol_id"] == _SAMPLE_ROW["symbol_id"]


def test_search_adrs_omits_symbol_id_by_default():
    row = _results(server.search_adrs, "q", _make_ctx())[0]
    assert "symbol_id" not in row
    for key in ("symbol_name", "file_path", "start_line", "end_line", "preview"):
        assert key in row


def test_search_adrs_includes_symbol_id_when_verbose():
    row = _results(server.search_adrs, "q", _make_ctx(), verbose=True)[0]
    assert row["symbol_id"] == _SAMPLE_ROW["symbol_id"]


def test_find_symbol_omits_symbol_id_by_default():
    row = _results(server.find_symbol, "main", _make_ctx())[0]
    assert "symbol_id" not in row
    for key in (
        "symbol_name",
        "qualified_name",
        "symbol_kind",
        "language",
        "file_path",
        "start_line",
        "end_line",
    ):
        assert key in row


def test_find_symbol_includes_symbol_id_when_verbose():
    row = _results(server.find_symbol, "main", _make_ctx(), verbose=True)[0]
    assert row["symbol_id"] == _SAMPLE_ROW["symbol_id"]
