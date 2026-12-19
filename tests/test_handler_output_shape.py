"""Tests for the opt-in ``verbose`` gating and the pagination envelope.

All five Phase-1 handlers return a uniform pagination envelope with
``count``, ``offset``, ``total_available`` and ``truncated`` keys.
The ``verbose`` flag gates ``symbol_id`` and retrieval diagnostics.
"""

import json
import threading
from types import SimpleNamespace

from code_intelligence import server


# A single result row carrying every field a handler might emit, so the
# handlers' per-field selection (not our fixture) is what under test.
_SAMPLE_ROW = {
    "symbol_id": "a.py:1:1",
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
    lexical_store = SimpleNamespace(
        fetchall=lambda _sql, _params: [_SAMPLE_ROW],
        # fetchone is called for COUNT(*) queries in find_symbol / get_file_structure
        fetchone=lambda _sql, _params: {"total": 1},
    )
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


def _payload(handler, *args, **kwargs):
    return json.loads(handler(*args, **kwargs))


def _assert_envelope_fields(payload: dict) -> None:
    """Assert the four required pagination-envelope keys are present."""
    for key in ("count", "offset", "total_available", "truncated"):
        assert key in payload, f"missing envelope key {key!r} in {payload}"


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


# ─── pagination envelope tests ────────────────────────────────────────────────


def test_search_code_envelope_offset_zero():
    payload = _payload(server.search_code, "q", _make_ctx(), limit=10, offset=0)
    _assert_envelope_fields(payload)
    assert payload["offset"] == 0
    assert payload["count"] == 1
    assert isinstance(payload["truncated"], bool)


def test_search_code_envelope_offset_past_end():
    # Stub returns 1 row; offset=5 is past the end → empty page, not truncated.
    payload = _payload(server.search_code, "q", _make_ctx(), limit=10, offset=5)
    _assert_envelope_fields(payload)
    assert payload["offset"] == 5
    assert payload["count"] == 0
    assert payload["truncated"] is False


def test_search_docs_envelope_fields():
    payload = _payload(server.search_docs, "q", _make_ctx(), limit=5, offset=0)
    _assert_envelope_fields(payload)
    assert payload["offset"] == 0
    assert payload["count"] == 1
    assert isinstance(payload["truncated"], bool)


def test_search_adrs_envelope_fields():
    payload = _payload(server.search_adrs, "q", _make_ctx(), limit=5, offset=0)
    _assert_envelope_fields(payload)
    assert payload["offset"] == 0
    assert payload["count"] == 1
    assert isinstance(payload["truncated"], bool)


def test_find_symbol_envelope_fields():
    payload = _payload(server.find_symbol, "main", _make_ctx(), limit=10, offset=0)
    _assert_envelope_fields(payload)
    assert payload["offset"] == 0
    assert payload["count"] == 1
    # fetchone stub returns {"total": 1} → exact total
    assert payload["total_available"] == 1
    assert payload["truncated"] is False


def test_find_symbol_envelope_offset_past_end():
    # offset=10 with limit=5 → window is [10:15] of 1 stub row → empty page
    payload = _payload(server.find_symbol, "main", _make_ctx(), limit=5, offset=10)
    _assert_envelope_fields(payload)
    assert payload["offset"] == 10
    assert payload["count"] == 0
    assert payload["truncated"] is False


def test_get_file_structure_envelope_fields():
    payload = _payload(
        server.get_file_structure, "a.py", _make_ctx(), limit=10, offset=0
    )
    _assert_envelope_fields(payload)
    assert payload["offset"] == 0
    assert payload["count"] == 1
    # fetchone stub returns {"total": 1} → exact total
    assert payload["total_available"] == 1
    assert payload["truncated"] is False


def test_get_file_structure_envelope_offset_past_end():
    payload = _payload(
        server.get_file_structure, "a.py", _make_ctx(), limit=10, offset=200
    )
    _assert_envelope_fields(payload)
    assert payload["offset"] == 200
    assert payload["count"] == 0
    assert payload["truncated"] is False
