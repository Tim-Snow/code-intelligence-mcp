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
        root="proj",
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


def test_get_symbol_omits_internal_normalized_columns():
    # The stub returns a full FTS row including the internal normalized_*
    # columns; get_symbol selects explicit user-facing columns instead.
    full_row = {
        **_SAMPLE_ROW,
        "normalized_symbol": "main",
        "normalized_qualified": "pkg main",
        "normalized_text": "main pkg main a.py def main",
        "project": "proj",
    }
    def fake_fetchone(sql, _params):
        # Emulate the query's column selection so a ``SELECT *`` regression
        # (leaking the internal normalized_* columns) is caught by the test.
        selection = sql.split("SELECT", 1)[1].split("FROM", 1)[0].strip()
        columns = list(full_row) if "*" in selection else [
            column.strip() for column in selection.split(",")
        ]
        return {key: full_row[key] for key in columns if key in full_row}

    lexical_store = SimpleNamespace(fetchone=fake_fetchone)
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root="proj",
        retriever=SimpleNamespace(search=lambda **_: []),
        lexical_store=lexical_store,
    )
    state = server.AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))

    payload = _payload(server.get_symbol, "a.py:1:1", ctx)
    assert "error" not in payload
    for key in (
        "symbol_id", "symbol_name", "qualified_name", "symbol_kind",
        "language", "file_path", "start_line", "end_line", "source",
    ):
        assert key in payload, f"missing user-facing key {key!r}"
    for key in ("normalized_symbol", "normalized_qualified", "normalized_text", "project"):
        assert key not in payload, f"internal column {key!r} leaked into output"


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


# ─── Phase 2b: call-graph / dataflow envelope tests ──────────────────────────
#
# These handlers delegate row materialisation to the ``navigation`` and
# ``dataflow`` modules, then slice through the shared pagination envelope.
# The module functions are monkey-patched so the slice, echoed offset and
# ``total_available`` logic is what is under test.


def test_trace_symbol_envelope(monkeypatch):
    hops = [{"depth": i, "callers": []} for i in range(5)]
    monkeypatch.setattr(
        server.nav,
        "trace_symbol",
        lambda *a, **k: {"hops": hops, "truncated": False, "count": 5, "max_depth": 3},
    )
    payload = _payload(server.trace_symbol, "main", _make_ctx(), limit=2, offset=0)
    _assert_envelope_fields(payload)
    assert payload["offset"] == 0
    assert payload["count"] == 2
    assert payload["total_available"] == 5
    assert payload["truncated"] is True
    assert payload["hops"] == hops[:2]


def test_trace_symbol_envelope_offset_past_end(monkeypatch):
    hops = [{"depth": i, "callers": []} for i in range(5)]
    monkeypatch.setattr(
        server.nav,
        "trace_symbol",
        lambda *a, **k: {"hops": hops, "truncated": False, "count": 5, "max_depth": 3},
    )
    payload = _payload(server.trace_symbol, "main", _make_ctx(), limit=2, offset=10)
    _assert_envelope_fields(payload)
    assert payload["count"] == 0
    assert payload["total_available"] == 5
    assert payload["truncated"] is False
    assert payload["hops"] == []


def test_trace_symbol_envelope_unknown_total(monkeypatch):
    # nav reports it was cut short -> total unknown -> heuristic truncated flag.
    hops = [{"depth": i, "callers": []} for i in range(4)]
    monkeypatch.setattr(
        server.nav,
        "trace_symbol",
        lambda *a, **k: {"hops": hops, "truncated": True, "count": 4, "max_depth": 3},
    )
    payload = _payload(server.trace_symbol, "main", _make_ctx(), limit=4, offset=0)
    _assert_envelope_fields(payload)
    assert payload["total_available"] is None
    assert payload["count"] == 4
    assert payload["truncated"] is True  # count == limit heuristic


def test_impact_envelope(monkeypatch):
    nodes = [{"symbol_name": f"s{i}", "depth": 1, "definition": []} for i in range(6)]
    monkeypatch.setattr(
        server.nav, "impact", lambda *a, **k: {"nodes": nodes, "truncated": False, "ambiguous": False}
    )
    payload = _payload(server.impact, "main", _make_ctx(), limit=3, offset=0)
    _assert_envelope_fields(payload)
    assert payload["count"] == 3
    assert payload["total_available"] == 6
    assert payload["truncated"] is True
    assert payload["nodes"] == nodes[:3]
    assert payload["ambiguous"] is False


def test_impact_symbol_id_resolution_passthrough(monkeypatch):
    nodes = [{"symbol_name": "run", "depth": 1, "files": ["caller.py"]}]
    monkeypatch.setattr(
        server.nav,
        "impact",
        lambda *a, **k: {
            "nodes": nodes,
            "truncated": False,
            "ambiguous": True,
            "symbol_id": k["symbol_id"],
            "file_path": "one.py",
        },
    )
    payload = _payload(
        server.impact, "main", _make_ctx(), symbol_id="one.py::main", limit=10, offset=0
    )
    assert payload["symbol_id"] == "one.py::main"
    assert payload["file_path"] == "one.py"
    assert payload["ambiguous"] is True
    assert payload["nodes"] == nodes


def test_impact_unknown_symbol_id_error(monkeypatch):
    monkeypatch.setattr(
        server.nav,
        "impact",
        lambda *a, **k: {"error": f"Symbol not found: {k['symbol_id']}", "symbol_id": k["symbol_id"]},
    )
    payload = _payload(
        server.impact, "main", _make_ctx(), symbol_id="ghost::main", limit=10, offset=0
    )
    assert "error" in payload
    assert payload["symbol_id"] == "ghost::main"
    assert "nodes" not in payload


def test_entry_points_envelope(monkeypatch):
    entries = [{"symbol_name": f"e{i}", "definition": []} for i in range(5)]
    monkeypatch.setattr(
        server.nav,
        "entry_points",
        lambda *a, **k: {
            "entries": entries,
            "truncated": False,
            "granularity": "symbol",
        },
    )
    payload = _payload(server.entry_points, _make_ctx(), limit=2, offset=1)
    _assert_envelope_fields(payload)
    assert payload["offset"] == 1
    assert payload["count"] == 2
    assert payload["total_available"] == 5
    assert payload["truncated"] is True
    assert payload["entries"] == entries[1:3]


def test_hotspots_envelope_exact_total(monkeypatch):
    hot = [{"symbol_name": f"h{i}", "fan_in": i + 1} for i in range(5)]
    monkeypatch.setattr(
        server.nav,
        "hotspots",
        lambda *a, **k: {"hotspots": hot, "granularity": "symbol", "count": 5},
    )
    # len(hot) < fetch_count (offset 0 + limit 10) -> exact total known.
    payload = _payload(server.hotspots, _make_ctx(), limit=10, offset=0)
    _assert_envelope_fields(payload)
    assert payload["total_available"] == 5
    assert payload["count"] == 5
    assert payload["truncated"] is False
    assert payload["hotspots"] == hot


def test_hotspots_envelope_unknown_total(monkeypatch):
    hot = [{"symbol_name": f"h{i}"} for i in range(10)]
    monkeypatch.setattr(
        server.nav,
        "hotspots",
        lambda *a, **k: {"hotspots": hot, "granularity": "symbol", "count": 10},
    )
    # len(hot) == fetch_count (offset 0 + limit 10) -> total unknown.
    payload = _payload(server.hotspots, _make_ctx(), limit=10, offset=0)
    _assert_envelope_fields(payload)
    assert payload["total_available"] is None
    assert payload["count"] == 10
    assert payload["truncated"] is True  # count == limit heuristic


def test_call_cycles_envelope(monkeypatch):
    cycles = [[f"s{i}"] for i in range(4)]
    monkeypatch.setattr(
        server.nav,
        "call_cycles",
        lambda *a, **k: {
            "cycles": cycles,
            "truncated": False,
            "granularity": "symbol",
        },
    )
    payload = _payload(server.call_cycles, _make_ctx(), limit=2, offset=0)
    _assert_envelope_fields(payload)
    assert payload["count"] == 2
    assert payload["total_available"] == 4
    assert payload["truncated"] is True
    assert payload["cycles"] == cycles[:2]


def test_dataflow_trace_envelope(monkeypatch):
    steps = [{"src": "main", "dst": "use", "line": i + 1} for i in range(5)]
    result = {
        "symbol_id": "a.py:1:1",
        "symbol_name": "main",
        "file_path": "a.py",
        "language": "python",
        "start_line": 1,
        "end_line": 10,
        "variable": "x",
        "max_depth": 3,
        "count": 5,
        "truncated": False,
        "steps": steps,
    }
    monkeypatch.setattr(server.dataflow, "trace_data_flow", lambda *a, **k: result)
    payload = _payload(server.dataflow_trace, "a.py:1:1", _make_ctx(), limit=2, offset=0)
    _assert_envelope_fields(payload)
    assert payload["count"] == 2
    assert payload["total_available"] == 5
    assert payload["truncated"] is True
    assert payload["steps"] == steps[:2]
    assert payload["symbol_name"] == "main"


def test_graph_summary_envelope(monkeypatch):
    nodes = [f"n{i}" for i in range(5)]
    monkeypatch.setattr(
        server.nav,
        "graph_summary",
        lambda *a, **k: {
            "nodes": nodes,
            "edges": [],
            "node_count": 5,
            "edge_count": 0,
            "max_depth": 2,
            "truncated": False,
            "edge_type": "all",
            "edges_truncated": False,
        },
    )
    payload = _payload(server.graph_summary, "main", _make_ctx(), limit=2, offset=0)
    _assert_envelope_fields(payload)
    assert payload["count"] == 2
    assert payload["total_available"] == 5
    assert payload["truncated"] is True
    assert payload["nodes"] == nodes[:2]
    assert payload["edge_type"] == "all"
    assert payload["edges_truncated"] is False


def test_graph_summary_forwards_edge_filter(monkeypatch):
    seen: dict = {}

    def fake_nav(*args, **kwargs):
        seen.update(kwargs)
        return {
            "nodes": ["main"],
            "edges": [],
            "node_count": 1,
            "edge_count": 0,
            "max_depth": kwargs.get("max_depth", 2),
            "truncated": False,
            "edge_type": kwargs.get("edge_type", "all"),
            "edges_truncated": False,
        }

    monkeypatch.setattr(server.nav, "graph_summary", fake_nav)
    payload = _payload(
        server.graph_summary, "main", _make_ctx(), edge_type="call", edge_limit=50
    )
    assert seen["edge_type"] == "call"
    assert seen["edge_limit"] == 50
    assert payload["edge_type"] == "call"


def test_graph_summary_rejects_invalid_edge_type(monkeypatch):
    called = {"nav": False}

    def fake_nav(*args, **kwargs):
        called["nav"] = True
        return {
            "nodes": ["main"],
            "edges": [],
            "node_count": 1,
            "edge_count": 0,
            "max_depth": 2,
            "truncated": False,
            "edge_type": "all",
            "edges_truncated": False,
        }

    monkeypatch.setattr(server.nav, "graph_summary", fake_nav)
    payload = _payload(server.graph_summary, "main", _make_ctx(), edge_type="import")
    assert "error" in payload
    assert called["nav"] is False


def test_data_flow_envelope(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("def main(x):\n    return x\n")
    row = {
        "symbol_id": "a.py:1:1",
        "symbol_name": "main",
        "file_path": "a.py",
        "language": "python",
        "start_line": 1,
        "end_line": 2,
    }
    flows = [{"line": i, "kind": "use"} for i in range(4)]
    monkeypatch.setattr(server, "function_flows", lambda *a, **k: (flows, False))

    lexical_store = SimpleNamespace(fetchone=lambda _sql, _params: row)
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root=tmp_path,
        retriever=SimpleNamespace(search=lambda **_: []),
        lexical_store=lexical_store,
    )
    state = server.AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))

    payload = _payload(server.data_flow, "a.py:1:1", ctx, limit=2, offset=0)
    _assert_envelope_fields(payload)
    assert payload["count"] == 2
    assert payload["total_available"] == 4
    assert payload["truncated"] is True
    assert payload["flows"] == flows[:2]
    assert payload["symbol_name"] == "main"


# ---------------------------------------------------------------------------
# Docs list handlers (get_doc_config list mode + list_docs)
# ---------------------------------------------------------------------------

def test_get_config_returns_live_project_config():
    ctx = _make_ctx()
    ctx.request_context.lifespan_context.configured_projects["proj"] = {
        "path": "/repo/proj",
        "index_path": "/indexes/proj",
        "languages": ["python"],
        "enabled": True,
    }
    payload = _payload(server.get_config, ctx, "proj")
    assert payload["project"] == "proj"
    assert payload["config"]["path"] == "/repo/proj"
    assert payload["config"]["index_path"] == "/indexes/proj"
    assert payload["config"]["enabled"] is True


def test_get_config_falls_back_to_runtime_without_config_entry():
    runtime = SimpleNamespace(
        name="proj",
        root="/repo/proj",
        index_path="/indexes/proj",
    )
    state = server.AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    payload = _payload(server.get_config, ctx, "proj")
    assert payload["project"] == "proj"
    assert payload["config"]["path"] == "/repo/proj"
    assert payload["config"]["index_path"] == "/indexes/proj"
    assert payload["config"]["enabled"] is True


def test_get_doc_config_list_envelope_offset_zero():
    ctx = _make_ctx()
    payload = _payload(server.get_doc_config, ctx, "proj", limit=10, offset=0)
    _assert_envelope_fields(payload)
    assert payload["count"] == 1
    assert payload["total_available"] == 1
    assert payload["truncated"] is False
    assert payload["files"]


def test_get_doc_config_list_envelope_past_end():
    ctx = _make_ctx()
    payload = _payload(server.get_doc_config, ctx, "proj", limit=10, offset=99)
    _assert_envelope_fields(payload)
    assert payload["count"] == 0
    assert payload["total_available"] == 1
    assert payload["truncated"] is False


def test_list_docs_envelope_offset_zero():
    ctx = _make_ctx()
    payload = _payload(server.list_docs, ctx, "proj", limit=10, offset=0)
    _assert_envelope_fields(payload)
    assert payload["count"] == 1
    assert payload["total_available"] == 1
    assert payload["truncated"] is False
    assert payload["files"]


def test_list_docs_envelope_past_end():
    ctx = _make_ctx()
    payload = _payload(server.list_docs, ctx, "proj", limit=10, offset=99)
    _assert_envelope_fields(payload)
    assert payload["count"] == 0
    assert payload["total_available"] == 1
    assert payload["truncated"] is False
