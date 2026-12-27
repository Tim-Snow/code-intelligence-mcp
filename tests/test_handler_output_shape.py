"""Tests for the opt-in ``verbose`` gating and the pagination envelope.

All five Phase-1 handlers return a uniform pagination envelope with
``count``, ``offset``, ``total_available`` and ``truncated`` keys.
The ``verbose`` flag gates ``symbol_id`` and retrieval diagnostics.
"""

import asyncio
import json
import sqlite3
import threading
from types import SimpleNamespace

from code_intelligence import dataflow, navigation, server
from code_intelligence.app import AppContext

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
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))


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
        columns = (
            list(full_row)
            if "*" in selection
            else [column.strip() for column in selection.split(",")]
        )
        return {key: full_row[key] for key in columns if key in full_row}

    lexical_store = SimpleNamespace(fetchone=fake_fetchone)
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root="proj",
        retriever=SimpleNamespace(search=lambda **_: []),
        lexical_store=lexical_store,
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))

    payload = _payload(server.get_symbol, "a.py:1:1", ctx)
    assert "error" not in payload
    for key in (
        "symbol_id",
        "symbol_name",
        "qualified_name",
        "symbol_kind",
        "language",
        "file_path",
        "start_line",
        "end_line",
        "source",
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
    payload = _payload(server.get_file_structure, "a.py", _make_ctx(), limit=10, offset=0)
    _assert_envelope_fields(payload)
    assert payload["offset"] == 0
    assert payload["count"] == 1
    # fetchone stub returns {"total": 1} → exact total
    assert payload["total_available"] == 1
    assert payload["truncated"] is False


def test_get_file_structure_envelope_offset_past_end():
    payload = _payload(server.get_file_structure, "a.py", _make_ctx(), limit=10, offset=200)
    _assert_envelope_fields(payload)
    assert payload["offset"] == 200
    assert payload["count"] == 0
    assert payload["truncated"] is False


def test_get_file_structure_absolute_path_error_carries_project():
    payload = _payload(server.get_file_structure, "/etc/a.py", _make_ctx())
    assert "relative" in payload["error"]
    assert payload["project"] == "proj"


# ─── Phase 2b: call-graph / dataflow envelope tests ──────────────────────────
#
# These handlers delegate row materialisation to the ``navigation`` and
# ``dataflow`` modules, then slice through the shared pagination envelope.
# The module functions are monkey-patched so the slice, echoed offset and
# ``total_available`` logic is what is under test.


def test_trace_symbol_envelope(monkeypatch):
    hops = [{"depth": i, "callers": []} for i in range(5)]
    monkeypatch.setattr(
        navigation,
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
        navigation,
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
        navigation,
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
        navigation,
        "impact",
        lambda *a, **k: {"nodes": nodes, "truncated": False, "ambiguous": False},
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
        navigation,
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
        navigation,
        "impact",
        lambda *a, **k: {
            "error": f"Symbol not found: {k['symbol_id']}",
            "symbol_id": k["symbol_id"],
        },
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
        navigation,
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


def test_dead_code_envelope(monkeypatch):
    dead = [{"symbol_name": f"d{i}", "definition": []} for i in range(5)]
    monkeypatch.setattr(
        navigation,
        "dead_code",
        lambda *a, **k: {
            "dead_code": dead,
            "truncated": False,
            "granularity": "symbol",
        },
    )
    payload = _payload(server.dead_code, _make_ctx(), limit=2, offset=1)
    _assert_envelope_fields(payload)
    assert payload["offset"] == 1
    assert payload["count"] == 2
    assert payload["total_available"] == 5
    assert payload["truncated"] is True
    assert payload["dead_code"] == dead[1:3]


def test_hotspots_envelope_exact_total(monkeypatch):
    hot = [{"symbol_name": f"h{i}", "fan_in": i + 1} for i in range(5)]
    monkeypatch.setattr(
        navigation,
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
        navigation,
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
        navigation,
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
    monkeypatch.setattr(dataflow, "trace_data_flow", lambda *a, **k: result)
    payload = json.loads(
        asyncio.run(server.dataflow_trace("a.py:1:1", _make_ctx(), limit=2, offset=0))
    )
    _assert_envelope_fields(payload)
    assert payload["count"] == 2
    assert payload["total_available"] == 5
    assert payload["truncated"] is True
    assert payload["steps"] == steps[:2]
    assert payload["symbol_name"] == "main"


def test_graph_summary_envelope(monkeypatch):
    nodes = [f"n{i}" for i in range(5)]
    monkeypatch.setattr(
        navigation,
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

    monkeypatch.setattr(navigation, "graph_summary", fake_nav)
    payload = _payload(server.graph_summary, "main", _make_ctx(), edge_type="call", edge_limit=50)
    assert seen["edge_type"] == "call"
    assert seen["edge_limit"] == 50
    assert payload["edge_type"] == "call"


def test_graph_summary_default_edge_limit_is_small(monkeypatch):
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

    monkeypatch.setattr(navigation, "graph_summary", fake_nav)
    _payload(server.graph_summary, "main", _make_ctx())
    assert seen["edge_limit"] == 50


def test_graph_summary_nodes_only_omits_edges(monkeypatch):
    nodes = [f"n{i}" for i in range(3)]
    monkeypatch.setattr(
        navigation,
        "graph_summary",
        lambda *a, **k: {
            "nodes": nodes,
            "edges": [{"src": "n0", "dst": "n1", "edge_type": "call"}],
            "node_count": 3,
            "edge_count": 1,
            "max_depth": 2,
            "truncated": False,
            "edge_type": "all",
            "edges_truncated": False,
        },
    )
    payload = _payload(server.graph_summary, "main", _make_ctx(), nodes_only=True)
    assert "edges" not in payload
    assert payload["edge_count"] == 1
    assert payload["nodes"] == nodes
    _assert_envelope_fields(payload)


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

    monkeypatch.setattr(navigation, "graph_summary", fake_nav)
    payload = _payload(server.graph_summary, "main", _make_ctx(), edge_type="import")
    assert "error" in payload
    assert payload["project"] == "proj"
    assert called["nav"] is False


def test_graph_summary_rejects_invalid_max_depth(monkeypatch):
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

    monkeypatch.setattr(navigation, "graph_summary", fake_nav)
    payload = _payload(server.graph_summary, "main", _make_ctx(), max_depth=0)
    assert payload["error"] == "max_depth must be at least 1."
    assert payload["project"] == "proj"
    assert payload["symbol_name"] == "main"
    assert called["nav"] is False


def test_explain_module_rejects_absolute_path(monkeypatch):
    called = {"nav": False}

    def fake_nav(*args, **kwargs):
        called["nav"] = True
        return {
            "symbols": [],
            "imports": [],
            "importers": [],
            "callees": [],
            "truncated": False,
        }

    monkeypatch.setattr(navigation, "explain_module", fake_nav)
    payload = _payload(server.explain_module, "/abs/path.py", _make_ctx())
    assert "error" in payload
    assert payload["project"] == "proj"
    assert called["nav"] is False


# ---------------------------------------------------------------------------
# navigate_traceback (stack-trace navigation)
# ---------------------------------------------------------------------------


def _navigation_result(frames=None, call_chain=None):
    return {
        "exception": "ValueError: bad input",
        "frame_count": len(frames or []),
        "truncated": False,
        "frames": frames or [],
        "call_chain": call_chain or [],
    }


def _traceback_ctx() -> SimpleNamespace:
    """Fake ctx with a lexical store stub; navigation is monkeypatched."""
    lexical_store = SimpleNamespace(
        fetchall=lambda _sql, _params: [],
        fetchone=lambda _sql, _params: None,
    )
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root="/repo/proj",
        retriever=SimpleNamespace(search=lambda **_: []),
        lexical_store=lexical_store,
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))


def test_navigate_traceback_requires_input():
    payload = asyncio.run(server.navigate_traceback(_traceback_ctx()))
    assert "error" in json.loads(payload)


def test_navigate_traceback_single_trace_envelope(monkeypatch):
    from code_intelligence.tools import graph as graph_tools

    frames = [{"file": "a.py", "line": 3, "function": "main"}]
    monkeypatch.setattr(
        graph_tools.tnav,
        "navigate",
        lambda *a, **k: _navigation_result(frames, ["main"]),
    )
    payload = asyncio.run(
        server.navigate_traceback(_traceback_ctx(), traceback="Traceback:\n  ...")
    )
    data = json.loads(payload)
    _assert_envelope_fields(data)
    assert data["count"] == 1
    assert data["total_available"] == 1
    assert data["results"][0]["test"] is None
    assert data["results"][0]["call_chain"] == ["main"]


def test_navigate_traceback_chains_test_failures(monkeypatch):
    from code_intelligence.tools import graph as graph_tools

    run = {
        "failure_count": 2,
        "failures": [
            {"test": "test_a", "details": "tb A"},
            {"test": "test_b", "details": "tb B"},
        ],
    }
    monkeypatch.setattr(graph_tools.execops, "get_test_failures", lambda *a, **k: run)
    seen_texts: list[str] = []

    def fake_navigate(store, project, text, **kwargs):
        seen_texts.append(text)
        return _navigation_result([{"file": "a.py", "line": 1}], ["main"])

    monkeypatch.setattr(graph_tools.tnav, "navigate", fake_navigate)

    payload = asyncio.run(server.navigate_traceback(_traceback_ctx(), test_file="tests/test_a.py"))
    data = json.loads(payload)
    _assert_envelope_fields(data)
    assert data["count"] == 2
    # Exact pre-cap failure count is the total, not the navigated length.
    assert data["total_available"] == 2
    assert [entry["test"] for entry in data["results"]] == ["test_a", "test_b"]
    assert seen_texts == ["tb A", "tb B"]


def test_navigate_traceback_combined_mode_counts_explicit_traceback(monkeypatch):
    from code_intelligence.tools import graph as graph_tools

    run = {
        "failure_count": 2,
        "failures": [
            {"test": "test_a", "details": "tb A"},
            {"test": "test_b", "details": "tb B"},
        ],
    }
    monkeypatch.setattr(graph_tools.execops, "get_test_failures", lambda *a, **k: run)
    monkeypatch.setattr(
        graph_tools.tnav,
        "navigate",
        lambda *a, **k: _navigation_result([{"file": "a.py", "line": 1}], []),
    )

    payload = asyncio.run(
        server.navigate_traceback(
            _traceback_ctx(),
            traceback="Traceback:\n  ...",
            test_file="tests/test_a.py",
            limit=2,
            offset=0,
        )
    )
    data = json.loads(payload)
    _assert_envelope_fields(data)
    # Explicit traceback entry plus the two failures is the exact total.
    assert data["count"] == 2
    assert data["total_available"] == 3
    # One entry is still beyond the page, so it must be flagged truncated.
    assert data["truncated"] is True
    assert [entry["test"] for entry in data["results"]] == [None, "test_a"]

    # Paging to the final entry stays aligned and reports no truncation.
    payload = asyncio.run(
        server.navigate_traceback(
            _traceback_ctx(),
            traceback="Traceback:\n  ...",
            test_file="tests/test_a.py",
            limit=1,
            offset=2,
        )
    )
    data = json.loads(payload)
    assert data["count"] == 1
    assert data["total_available"] == 3
    assert data["truncated"] is False
    assert data["results"][0]["test"] == "test_b"


def test_navigate_traceback_rejects_invalid_max_depth(monkeypatch):
    from code_intelligence.tools import graph as graph_tools

    called = {"nav": False}

    def fake_navigate(*args, **kwargs):
        called["nav"] = True
        return _navigation_result([{"file": "a.py", "line": 1}], [])

    monkeypatch.setattr(graph_tools.tnav, "navigate", fake_navigate)
    payload = asyncio.run(
        server.navigate_traceback(_traceback_ctx(), traceback="Traceback:\n  ...", max_depth=0)
    )
    data = json.loads(payload)
    assert data["error"] == "max_depth must be at least 1."
    assert data["project"] == "proj"
    assert called["nav"] is False


def test_navigate_traceback_rejects_absolute_test_file():
    payload = asyncio.run(server.navigate_traceback(_traceback_ctx(), test_file="/etc/passwd"))
    assert "relative to the project root" in json.loads(payload)["error"]


def test_navigate_traceback_flags_failure_without_frames(monkeypatch):
    from code_intelligence.tools import graph as graph_tools

    run = {"failure_count": 1, "failures": [{"test": "test_a", "details": "no frames"}]}
    monkeypatch.setattr(graph_tools.execops, "get_test_failures", lambda *a, **k: run)
    monkeypatch.setattr(graph_tools.tnav, "navigate", lambda *a, **k: _navigation_result([], []))
    payload = asyncio.run(server.navigate_traceback(_traceback_ctx(), test_file="tests/test_a.py"))
    entry = json.loads(payload)["results"][0]
    assert "error" in entry
    assert entry["frame_count"] == 0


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
    from code_intelligence.tools import flow as flow_tools

    monkeypatch.setattr(flow_tools, "function_flows", lambda *a, **k: (flows, False))

    lexical_store = SimpleNamespace(fetchone=lambda _sql, _params: row)
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root=tmp_path,
        retriever=SimpleNamespace(search=lambda **_: []),
        lexical_store=lexical_store,
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))

    payload = json.loads(asyncio.run(server.data_flow("a.py:1:1", ctx, limit=2, offset=0)))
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
    state = AppContext(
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
    ctx = _make_grouped_config_ctx(
        [
            {"file_path": "config/app.yaml", "keys_blob": "server" + "\x1f" + "logging"},
        ]
    )
    payload = _payload(server.get_doc_config, ctx, "proj", limit=10, offset=0)
    _assert_envelope_fields(payload)
    assert payload["count"] == 1
    assert payload["total_available"] == 1
    assert payload["truncated"] is False
    assert payload["files"][0]["keys"] == ["server", "logging"]


def test_get_doc_config_list_envelope_past_end():
    ctx = _make_grouped_config_ctx(
        [
            {"file_path": "config/app.yaml", "keys_blob": "server"},
        ]
    )
    payload = _payload(server.get_doc_config, ctx, "proj", limit=10, offset=99)
    _assert_envelope_fields(payload)
    assert payload["count"] == 0
    assert payload["total_available"] == 1
    assert payload["truncated"] is False


def _make_grouped_config_ctx(rows: list) -> SimpleNamespace:
    """Fake ctx whose lexical store returns pre-aggregated doc-config rows
    (list mode GROUP BY output: ``file_path`` plus a unit-separator keys
    blob), mirroring the SQLite aggregation the handler runs."""
    lexical_store = SimpleNamespace(
        fetchall=lambda _sql, _params: list(rows),
        fetchone=lambda _sql, _params: {"total": len(rows)},
    )
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root="proj",
        retriever=SimpleNamespace(search=lambda **_: []),
        lexical_store=lexical_store,
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))


def test_get_doc_config_name_mode_returns_full_file_content():
    """Regression: a file path match must return every chunk, not just the first."""
    rows = [
        {
            "file_path": "config/app.yaml",
            "symbol_name": "server",
            "symbol_kind": "note",
            "start_line": 1,
            "end_line": 3,
            "source": "server:\n  port: 8080",
        },
        {
            "file_path": "config/app.yaml",
            "symbol_name": "logging",
            "symbol_kind": "note",
            "start_line": 4,
            "end_line": 6,
            "source": "logging:\n  level: info",
        },
        {
            "file_path": "config/other.yaml",
            "symbol_name": "server",
            "symbol_kind": "note",
            "start_line": 1,
            "end_line": 2,
            "source": "server:\n  port: 9090",
        },
    ]
    ctx = _make_config_ctx(rows)
    payload = _payload(server.get_doc_config, ctx, "proj", name="config/app.yaml")
    assert "error" not in payload
    assert payload["file_path"] == "config/app.yaml"
    assert payload["keys"] == ["logging", "server"]
    assert payload["start_line"] == 1
    assert payload["end_line"] == 6
    assert payload["content"] == "server:\n  port: 8080\n\nlogging:\n  level: info"
    assert payload["truncated"] is False


def test_get_doc_config_name_mode_key_match_returns_key_chunk():
    rows = [
        {
            "file_path": "config/app.yaml",
            "symbol_name": "logging",
            "symbol_kind": "note",
            "start_line": 4,
            "end_line": 6,
            "source": "logging:\n  level: info",
        },
    ]
    ctx = _make_config_ctx(rows)
    payload = _payload(server.get_doc_config, ctx, "proj", name="logging")
    assert payload["content"] == "logging:\n  level: info"
    assert payload["keys"] == ["logging"]


def test_get_doc_config_name_mode_lists_candidates_for_ambiguous_name():
    """Regression: a substring fallback matching several files must not
    silently return the first one; the candidates are listed instead."""
    rows = [
        {
            "file_path": "config/app.yaml",
            "symbol_name": "server",
            "symbol_kind": "note",
            "start_line": 1,
            "end_line": 3,
            "source": "server:\n  port: 8080",
        },
        {
            "file_path": "config/app-staging.yaml",
            "symbol_name": "server",
            "symbol_kind": "note",
            "start_line": 1,
            "end_line": 3,
            "source": "server:\n  port: 9090",
        },
    ]
    ctx = _make_config_ctx(rows)
    payload = _payload(server.get_doc_config, ctx, "proj", name="app")
    assert "multiple configuration files" in payload["error"]
    assert payload["files"] == ["config/app-staging.yaml", "config/app.yaml"]
    assert "content" not in payload


def _make_config_ctx(rows: list) -> SimpleNamespace:
    """Fake MCP ``ctx`` whose lexical store returns fixed doc-config chunks."""
    lexical_store = SimpleNamespace(
        fetchall=lambda _sql, _params: list(rows),
        fetchone=lambda _sql, _params: {"total": len({r["file_path"] for r in rows})},
    )
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root="proj",
        retriever=SimpleNamespace(search=lambda **_: []),
        lexical_store=lexical_store,
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))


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


def test_list_docs_offset_applied_once():
    """Regression: SQL must not apply OFFSET while ``paginate`` also slices.

    With 10 indexed doc files and ``offset=5, limit=5``, the caller must
    receive rows 5..9, not rows 10+ (which a double offset would return).
    """
    doc_files = [
        {
            "file_path": f"doc{i:02d}.md",
            "symbol_kind": "guide",
            "language": "markdown",
            "chunk_count": 1,
            "first_line": 1,
            "last_line": 2,
        }
        for i in range(10)
    ]
    lexical_store = SimpleNamespace(
        # The handler must request the whole window from row 0; emulate a
        # store that honours LIMIT (offset is ignored by the fixed SQL).
        fetchall=lambda _sql, _params: list(doc_files[: _params[-1]]),
        fetchone=lambda _sql, _params: {"total": 10},
    )
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root="proj",
        retriever=SimpleNamespace(search=lambda **_: []),
        lexical_store=lexical_store,
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    payload = _payload(server.list_docs, ctx, "proj", limit=5, offset=5)
    _assert_envelope_fields(payload)
    assert payload["count"] == 5
    assert payload["offset"] == 5
    assert payload["total_available"] == 10
    assert payload["truncated"] is False
    paths = [entry["file_path"] for entry in payload["files"]]
    assert paths == [f"doc{i:02d}.md" for i in range(5, 10)]


def test_list_docs_envelope_intermediate_offset():
    """Regression: a mid-set page must echo ``offset``, slice once and
    report ``truncated`` from the exact total, not the ``count == limit``
    heuristic.

    With 12 indexed doc files and ``offset=4, limit=4``, the caller must
    receive rows 4..7 with ``truncated`` True (rows remain after the page)
    and the exact ``total_available`` of 12.
    """
    doc_files = [
        {
            "file_path": f"doc{i:02d}.md",
            "symbol_kind": "guide",
            "language": "markdown",
            "chunk_count": 1,
            "first_line": 1,
            "last_line": 2,
        }
        for i in range(12)
    ]
    lexical_store = SimpleNamespace(
        # The handler fetches the window from row 0; emulate a store that
        # honours LIMIT (offset is ignored by the fixed SQL).
        fetchall=lambda _sql, _params: list(doc_files[: _params[-1]]),
        fetchone=lambda _sql, _params: {"total": 12},
    )
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root="proj",
        retriever=SimpleNamespace(search=lambda **_: []),
        lexical_store=lexical_store,
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    payload = _payload(server.list_docs, ctx, "proj", limit=4, offset=4)
    _assert_envelope_fields(payload)
    assert payload["count"] == 4
    assert payload["offset"] == 4
    assert payload["total_available"] == 12
    assert payload["truncated"] is True
    paths = [entry["file_path"] for entry in payload["files"]]
    assert paths == [f"doc{i:02d}.md" for i in range(4, 8)]


# ---------------------------------------------------------------------------
# get_readme per-section retrieval
# ---------------------------------------------------------------------------

_README_ROWS = [
    {
        "symbol_id": "README.md:1:3",
        "symbol_name": "Project",
        "qualified_name": "Project",
        "symbol_kind": "readme",
        "language": "markdown",
        "file_path": "README.md",
        "start_line": 1,
        "end_line": 3,
        "parent_context": "",
        "preview": "# Project",
        "source": "# Project\n\nIntro text.",
    },
    {
        "symbol_id": "README.md:5:20",
        "symbol_name": "Installation",
        "qualified_name": "Installation",
        "symbol_kind": "readme",
        "language": "markdown",
        "file_path": "README.md",
        "start_line": 5,
        "end_line": 20,
        "parent_context": "",
        "preview": "## Installation",
        "source": "## Installation\n\npip install ...",
    },
    {
        "symbol_id": "README.md:22:40",
        "symbol_name": "Installation notes",
        "qualified_name": "Installation notes",
        "symbol_kind": "readme",
        "language": "markdown",
        "file_path": "README.md",
        "start_line": 22,
        "end_line": 40,
        "parent_context": "",
        "preview": "## Installation notes",
        "source": "## Installation notes\n\nCaveats.",
    },
]


def _readme_ctx(rows: list | None = None):
    """Build a fake ctx whose lexical store returns per-section README rows."""
    readme_rows = _README_ROWS if rows is None else rows
    lexical_store = SimpleNamespace(fetchall=lambda _sql, _params: list(readme_rows))
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root="proj",
        retriever=SimpleNamespace(search=lambda **_: []),
        lexical_store=lexical_store,
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))


def test_get_readme_full_content_reports_truncation():
    row = {**_README_ROWS[0], "source": "x" * 60_000}
    payload = _payload(server.get_readme, _readme_ctx([row]), full=True)
    assert payload["truncated"] is True
    assert len(payload["content"]) == 50_000


def test_get_readme_short_full_content_reports_not_truncated():
    payload = _payload(server.get_readme, _readme_ctx(), full=True)
    assert payload["truncated"] is False


def test_get_readme_default_returns_section_index_without_content():
    payload = _payload(server.get_readme, _readme_ctx())
    assert "content" not in payload
    assert payload["file_path"] == "README.md"
    assert payload["count"] == 3
    names = [entry["name"] for entry in payload["sections"]]
    assert names == ["Project", "Installation", "Installation notes"]
    for entry in payload["sections"]:
        assert entry["start_line"] <= entry["end_line"]
        assert "source" not in entry


def test_get_readme_section_exact_match_returns_only_that_section():
    payload = _payload(server.get_readme, _readme_ctx(), section="installation")
    assert payload["section"] == "Installation"
    assert payload["start_line"] == 5
    assert payload["end_line"] == 20
    assert payload["content"] == _README_ROWS[1]["source"]
    assert "Caveats" not in payload["content"]


def test_get_readme_section_ambiguous_partial_reports_candidates():
    payload = _payload(server.get_readme, _readme_ctx(), section="instal")
    # "instal" is a partial match for two headings -> ambiguity error.
    assert payload.get("error", "").startswith("Section 'instal' is ambiguous")
    assert payload["available_sections"] == ["Installation", "Installation notes"]


def test_get_readme_section_unique_partial_match():
    payload = _payload(server.get_readme, _readme_ctx(), section="notes")
    assert payload["section"] == "Installation notes"
    assert payload["content"] == _README_ROWS[2]["source"]


def test_get_readme_section_not_found_lists_available_sections():
    payload = _payload(server.get_readme, _readme_ctx(), section="Nope")
    assert "error" in payload
    assert payload["available_sections"] == [
        "Installation",
        "Installation notes",
        "Project",
    ]


def test_get_readme_full_keeps_legacy_dump():
    payload = _payload(server.get_readme, _readme_ctx(), full=True)
    assert payload["sections"] == 3
    assert "<!-- Project (lines 1-3) -->" in payload["content"]
    assert "pip install" in payload["content"]


_NESTED_README_ROW = {
    "symbol_id": "docs/guide/README.md:1:5",
    "symbol_name": "Guide",
    "qualified_name": "Guide",
    "symbol_kind": "readme",
    "language": "markdown",
    "file_path": "docs/guide/README.md",
    "start_line": 1,
    "end_line": 5,
    "parent_context": "",
    "preview": "# Guide",
    "source": "# Guide\n\nNested readme content.",
}


def test_get_readme_single_file_omits_other_readme_files():
    payload = _payload(server.get_readme, _readme_ctx())
    assert "other_readme_files" not in payload


def test_get_readme_multiple_files_reports_other_candidates():
    ctx = _readme_ctx(list(_README_ROWS) + [_NESTED_README_ROW])
    payload = _payload(server.get_readme, ctx)
    assert payload["file_path"] == "README.md"
    assert payload["other_readme_files"] == ["docs/guide/README.md"]
    assert "other_readme_files" in payload["hint"]
    assert "file=" in payload["hint"]


def test_get_readme_file_selects_a_nested_readme():
    ctx = _readme_ctx(list(_README_ROWS) + [_NESTED_README_ROW])
    payload = _payload(server.get_readme, ctx, file="docs/guide/README.md")
    assert payload["file_path"] == "docs/guide/README.md"
    assert payload["count"] == 1
    assert payload["sections"][0]["name"] == "Guide"
    assert payload["other_readme_files"] == ["README.md"]


def test_get_readme_file_selects_nested_readme_section():
    ctx = _readme_ctx(list(_README_ROWS) + [_NESTED_README_ROW])
    payload = _payload(server.get_readme, ctx, file="docs/guide/README.md", section="guide")
    assert payload["section"] == "Guide"
    assert payload["content"] == _NESTED_README_ROW["source"]


def test_get_readme_unknown_file_lists_candidates():
    ctx = _readme_ctx(list(_README_ROWS) + [_NESTED_README_ROW])
    payload = _payload(server.get_readme, ctx, file="nope.md")
    assert payload["error"].startswith("README file 'nope.md' not found")
    assert payload["available_files"] == ["README.md", "docs/guide/README.md"]


def _explain_architecture_ctx() -> SimpleNamespace:
    """Fake ctx whose lexical store returns rows matching the handler's queries."""
    count_row = {"symbol_kind": "readme", "chunk_count": 2, "file_count": 1}
    section_row = {
        "file_path": "README.md",
        "symbol_name": "Install",
        "start_line": 5,
        "end_line": 10,
    }
    lexical_store = SimpleNamespace(
        fetchall=lambda sql, params: (
            [count_row]
            if "COUNT(*) AS chunk_count" in sql
            else ([section_row] if "start_line" in sql else [])
        )
    )
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root="proj",
        retriever=SimpleNamespace(search=lambda **_: []),
        lexical_store=lexical_store,
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))


def test_explain_architecture_payload_shape():
    payload = _payload(server.explain_architecture, _explain_architecture_ctx())
    assert payload["project"] == "proj"
    assert "doc_kinds" in payload
    assert "readme" in payload
    assert isinstance(payload["readme"]["sections"], list)
    for key in ("files", "truncated"):
        assert key in payload["adrs"]
        assert key in payload["guides"]
        assert key in payload["notes"]
    assert "hint" in payload


def _sqlite_row(mapping: dict) -> sqlite3.Row:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    select = ", ".join(f"? AS {key}" for key in mapping)
    return conn.execute(f"SELECT {select}", tuple(mapping.values())).fetchone()


def test_explain_architecture_handles_sqlite_row_records():
    # Regression: the handler once used row.get(...) on sqlite3.Row records,
    # which only dicts support; dict-based fakes masked the crash.
    count_row = _sqlite_row({"symbol_kind": "readme", "chunk_count": 2, "file_count": 1})
    section_row = _sqlite_row(
        {
            "file_path": "README.md",
            "symbol_name": "Install",
            "start_line": 5,
            "end_line": 10,
        }
    )
    lexical_store = SimpleNamespace(
        fetchall=lambda sql, params: (
            [count_row]
            if "COUNT(*) AS chunk_count" in sql
            else ([section_row] if "start_line" in sql else [])
        )
    )
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root="proj",
        retriever=SimpleNamespace(search=lambda **_: []),
        lexical_store=lexical_store,
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    payload = _payload(server.explain_architecture, ctx)
    assert payload["doc_kinds"]["readme"]["chunks"] == 2
    assert payload["doc_kinds"]["readme"]["files"] == 1
    assert payload["readme"]["file_path"] == "README.md"
    assert payload["readme"]["sections"][0]["name"] == "Install"


def test_find_related_decisions_title_is_the_record_heading():
    # The record's first section heading is its title, not the title of the
    # section the hit happened to match.
    payload = _payload(server.find_related_decisions, "q", _make_adr_ctx())
    assert payload["decisions"][0]["title"] == _SAMPLE_ROW["symbol_name"]


def test_find_related_decisions_envelope_fields():
    payload = _payload(server.find_related_decisions, "q", _make_ctx(), limit=5, offset=0)
    _assert_envelope_fields(payload)
    assert payload["query"] == "q"
    assert payload["project"] == "proj"
    assert isinstance(payload["decisions"], list)
    assert isinstance(payload["related_docs"], list)


def test_find_related_decisions_omits_symbol_id_by_default():
    row = _payload(server.find_related_decisions, "q", _make_adr_ctx())["decisions"][0]
    assert "symbol_id" not in row
    for key in (
        "title",
        "file_path",
        "start_line",
        "end_line",
        "sections_in_record",
        "status",
        "preview",
    ):
        assert key in row


def test_find_related_decisions_includes_symbol_id_when_verbose():
    row = _payload(server.find_related_decisions, "q", _make_adr_ctx(), verbose=True)["decisions"][
        0
    ]
    assert row["symbol_id"] == _SAMPLE_ROW["symbol_id"]


def test_find_related_decisions_groups_hits_by_record_file():
    # The stub returns the same row (one file_path) for every hit, so all
    # hits collapse into a single grouped decision.
    payload = _payload(server.find_related_decisions, "q", _make_adr_ctx())
    assert len(payload["decisions"]) == 1
    assert payload["decisions"][0]["file_path"] == _SAMPLE_ROW["file_path"]
    assert payload["decisions"][0]["status"] is None


def _make_adr_ctx() -> SimpleNamespace:
    """Fake ctx whose single doc-kind search returns one ADR record hit and
    one non-ADR hit, so the client-side split populates both lists."""
    adr_row = {**_SAMPLE_ROW, "symbol_kind": "adr"}
    note_row = {**_SAMPLE_ROW, "symbol_kind": "note", "symbol_id": "a.md:1:1"}
    retriever = SimpleNamespace(search=lambda **_kwargs: [adr_row, note_row])
    lexical_store = SimpleNamespace(
        fetchall=lambda _sql, _params: [_SAMPLE_ROW],
        fetchone=lambda _sql, _params: {"total": 1},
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
        lock=threading.RLock(),
        configured_projects={},
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))


def test_search_docs_rejects_unknown_kind():
    payload = _payload(server.search_docs, "q", _make_ctx(), kind="readmes")
    assert "kind must be one of" in payload["error"]
    for kind in ("readme", "api-spec", "adr", "guide", "note"):
        assert kind in payload["error"]


def test_list_docs_rejects_unknown_kind():
    payload = _payload(server.list_docs, _make_ctx(), kind="code")
    assert "kind must be one of" in payload["error"]


def test_every_tool_module_is_registered_on_the_shared_server():
    """Importing the tools package registers every handler module."""
    from code_intelligence.mcp_server import mcp

    names = {tool.name for tool in asyncio.run(mcp.list_tools())}
    expected = {
        # search
        "search_code",
        "search_todos",
        # docs
        "search_docs",
        "get_readme",
        "get_config",
        "get_doc_config",
        "list_docs",
        "explain_architecture",
        # adr
        "search_adrs",
        "find_related_decisions",
        "lint_adr",
        "get_adr",
        # symbols
        "find_symbol",
        "query_symbol_edges",
        "get_file_structure",
        "get_symbol",
        "rename_symbol",
        # filesystem
        "list_directory",
        "read_file",
        "read_files",
        "get_file_info",
        "find_files",
        "search_text",
        "get_directory_tree",
        "file_exists",
        "get_project_roots",
        "append_file",
        "write_file",
        "delete_file",
        # git
        "git_status",
        "git_diff",
        "git_log",
        "git_blame",
        "git_show",
        "git_changed_files",
        "git_commit_summary",
        "git_branch_context",
        "git_stage",
        "git_commit",
        "git_restore",
        "git_checkout",
        "generate_conventional_commit_message",
        # database
        "db_list_databases",
        "db_inspect_schema",
        "db_relationships",
        "db_migrations",
        "db_search_sql",
        "db_query",
        "db_explain",
        # diagnostics
        "index_status",
        "reindex_project",
        "get_service_status",
        "get_recent_logs",
        "search_logs",
        "get_application_errors",
        "inspect_process",
        "get_system_resources",
        "run_tests",
        "run_test_for_file",
        "run_build",
        "run_check",
        "get_test_failures",
        "get_coverage",
        # graph
        "graph_summary",
        "explain_module",
        "entry_points",
        "dead_code",
        "hotspots",
        "call_cycles",
        "impact",
        "trace_symbol",
        "callers",
        "callees",
        "references_in",
        "references_out",
        "importees",
        "importers",
        "navigate_traceback",
        # flow
        "data_flow",
        "dataflow_trace",
        # reports
        "investigate_symbol",
        "review_changes",
        "affected_tests",
        "generate_test_scaffold",
        # memory
        "memory_add",
        "memory_update",
        "memory_list",
        "memory_search",
        "memory_remove",
    }
    assert names == expected


# --- query_symbol_edges: same-name disambiguation, file filter, all_projects --


_EDGE_ROWS = [
    {"edge_type": "call", "src_file": "a.py", "src_line": 3, "src_symbol": "main", "detail": None},
    {
        "edge_type": "reference",
        "src_file": "b.py",
        "src_line": 9,
        "src_symbol": None,
        "detail": None,
    },
]

_DEFINITION_ROWS = [
    {
        "file_path": "a.py",
        "symbol_id": "a.py:1:0",
        "qualified_name": "pkg.helper",
        "symbol_kind": "function",
        "start_line": 1,
        "end_line": 2,
    },
    {
        "file_path": "c.py",
        "symbol_id": "c.py:1:0",
        "qualified_name": "other.helper",
        "symbol_kind": "function",
        "start_line": 1,
        "end_line": 2,
    },
]


def _make_edges_ctx(project_names=("proj",)):
    """A fake ctx whose edge-store stub records how it was queried.

    ``edges_for_name`` returns fresh copies so per-row ``project`` tagging
    in aggregate mode cannot leak between projects.
    """
    calls: list[dict] = []

    def edges_for_name(project, name, edge_type=None, limit=50, src_file=None):
        calls.append(
            {
                "project": project,
                "name": name,
                "edge_type": edge_type,
                "limit": limit,
                "src_file": src_file,
            }
        )
        return [dict(row) for row in _EDGE_ROWS]

    def definitions_for_name(project, name, limit=200):
        calls.append({"project": project, "definitions_for": name})
        return [dict(row) for row in _DEFINITION_ROWS]

    projects = {
        name: SimpleNamespace(
            name=name,
            index_lock=threading.RLock(),
            root="proj",
            retriever=SimpleNamespace(search=lambda **_kwargs: []),
            lexical_store=SimpleNamespace(
                edges_for_name=edges_for_name,
                definitions_for_name=definitions_for_name,
            ),
        )
        for name in project_names
    }
    state = AppContext(
        projects=projects,
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    return ctx, calls


def test_query_symbol_edges_reports_definitions_and_ambiguity():
    ctx, _calls = _make_edges_ctx()
    payload = _payload(server.query_symbol_edges, "helper", ctx)
    assert payload["project"] == "proj"
    assert payload["ambiguous"] is True
    assert [d["file_path"] for d in payload["definitions"]] == ["a.py", "c.py"]
    for key in ("file_path", "qualified_name", "symbol_kind", "start_line", "end_line"):
        assert key in payload["definitions"][0], f"definition missing {key!r}"
    _assert_envelope_fields(payload)
    assert payload["count"] == 2
    assert payload["total_available"] == 2


def test_query_symbol_edges_passes_file_path_filter():
    ctx, calls = _make_edges_ctx()
    payload = _payload(server.query_symbol_edges, "helper", ctx, file_path="pkg\\a.py")
    assert payload["file_path"] == "pkg/a.py"
    edge_call = next(c for c in calls if "src_file" in c)
    assert edge_call["src_file"] == "pkg/a.py"


def test_query_symbol_edges_rejects_non_relative_file_path():
    ctx, _calls = _make_edges_ctx()
    payload = _payload(server.query_symbol_edges, "helper", ctx, file_path="/etc/a.py")
    assert "relative" in payload["error"]
    payload = _payload(server.query_symbol_edges, "helper", ctx, file_path="a/../../b.py")
    assert "relative" in payload["error"]


def test_query_symbol_edges_all_projects_merges_and_tags():
    ctx, _calls = _make_edges_ctx(("alpha", "beta"))
    payload = _payload(server.query_symbol_edges, "helper", ctx, all_projects=True)
    assert payload["all_projects"] is True
    assert payload["count"] == 4
    assert {row["project"] for row in payload["results"]} == {"alpha", "beta"}
    assert {d["project"] for d in payload["definitions"]} == {"alpha", "beta"}
    assert payload["ambiguous"] is True
    _assert_envelope_fields(payload)


# ---------------------------------------------------------------------------
# Offset paging regression: the offset must be applied exactly once.
# ---------------------------------------------------------------------------


def _paging_ctx(rows_per_project: int = 5):
    """Fake ctx whose lexical store serves deterministic numbered rows.

    ``fetchall`` returns rows named ``row_0``..``row_{n-1}`` honouring the
    SQL ``LIMIT`` parameter only (no ``OFFSET`` in the SQL any more), so a
    handler that re-applied the offset in SQL would surface duplicate or
    skipped rows in the page. The COUNT stub stays below the handler's
    fetch window so the exact total is reported.
    """

    def fetchall(_sql, params):
        limit = params[-1]
        return [
            {
                "symbol_id": f"row_{i}:1:0",
                "symbol_name": f"row_{i}",
                "qualified_name": f"pkg.row_{i}",
                "symbol_kind": "function",
                "language": "python",
                "file_path": "a.py",
                "start_line": i + 1,
                "end_line": i + 1,
            }
            for i in range(min(limit, rows_per_project))
        ]

    lexical_store = SimpleNamespace(
        fetchall=fetchall,
        fetchone=lambda _sql, _params: {"total": rows_per_project},
    )
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root="proj",
        retriever=SimpleNamespace(search=lambda **_kwargs: []),
        lexical_store=lexical_store,
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))


def test_find_symbol_escapes_like_wildcards():
    # A name containing '%' or '_' must match literally, not act as a
    # LIKE pattern; the WHERE clause carries an ESCAPE clause and the
    # parameters carry escaped wildcards.
    seen: dict = {}

    def fetchall(_sql, params):
        seen["sql"] = _sql
        seen["params"] = params
        return [dict(_SAMPLE_ROW)]

    lexical_store = SimpleNamespace(
        fetchall=fetchall,
        fetchone=lambda _sql, _params: {"total": 1},
    )
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root="proj",
        retriever=SimpleNamespace(search=lambda **_kwargs: []),
        lexical_store=lexical_store,
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))

    payload = _payload(server.find_symbol, "we%rd_1", ctx)
    assert payload["count"] == 1
    assert "ESCAPE" in seen["sql"]
    # The partial mode runs the prefix pass first: the pattern carries the
    # escaped wildcards without a leading wildcard (index seekable) and the
    # escape backslash itself is doubled.
    assert "we\\%rd\\_1%" in seen["params"]


def _find_symbol_probe_ctx(seen: dict):
    """Fake ctx for find_symbol query-plan probing tests.

    ``fetchall``/``fetchone`` record which query mode ran: the substring
    (contains) patterns carry a leading wildcard, the prefix patterns do
    not. Prefix mode returns nothing; contains mode returns one row.
    """

    def is_contains(params):
        return any(isinstance(p, str) and p.startswith("%we") for p in params)

    def fetchall(_sql, params):
        seen.setdefault("queries", []).append("contains" if is_contains(params) else "prefix")
        if is_contains(params):
            return [dict(_SAMPLE_ROW)]
        return []

    def fetchone(_sql, params):
        return {"total": 1 if is_contains(params) else 0}

    lexical_store = SimpleNamespace(fetchall=fetchall, fetchone=fetchone)
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root="proj",
        retriever=SimpleNamespace(search=lambda **_kwargs: []),
        lexical_store=lexical_store,
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))


def test_find_symbol_falls_back_to_substring_when_no_prefix_match():
    # Prefix pass finds nothing; the handler falls back to the substring
    # query so compatibility is preserved.
    seen: dict = {}
    ctx = _find_symbol_probe_ctx(seen)
    payload = _payload(server.find_symbol, "we%rd_1", ctx)

    assert seen["queries"] == ["prefix", "contains"]
    assert payload["count"] == 1
    assert payload["total_available"] == 1


def test_find_symbol_prefix_match_skips_substring_scan():
    # When the prefix pass returns rows, the substring scan must not run.
    seen: dict = {"queries": [], "contains_rows": [dict(_SAMPLE_ROW)]}

    def fetchall(_sql, params):
        contains = any(isinstance(p, str) and p.startswith("%we") for p in params)
        seen["queries"].append("contains" if contains else "prefix")
        if contains:
            return seen["contains_rows"]
        return [dict(_SAMPLE_ROW)]

    lexical_store = SimpleNamespace(
        fetchall=fetchall,
        fetchone=lambda _sql, params: {"total": 1},
    )
    runtime = SimpleNamespace(
        name="proj",
        index_lock=threading.RLock(),
        root="proj",
        retriever=SimpleNamespace(search=lambda **_kwargs: []),
        lexical_store=lexical_store,
    )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))

    payload = _payload(server.find_symbol, "we%rd_1", ctx)
    assert seen["queries"] == ["prefix"]
    assert payload["count"] == 1


def test_find_symbol_offset_applied_once():
    payload = _payload(server.find_symbol, "row", _paging_ctx(), limit=1, offset=2)
    names = [row["symbol_name"] for row in payload["results"]]
    # Window [2:3] of the fetched rows exactly once — a double-applied
    # offset would have skipped to row_4 (or returned nothing).
    assert names == ["row_2"]
    assert payload["offset"] == 2
    # Total 5 fills the fetch window (offset+limit=3), so the exact total
    # is capped to None; the page content is what proves single offset.
    assert payload["total_available"] is None


def test_get_file_structure_offset_applied_once():
    payload = _payload(server.get_file_structure, "a.py", _paging_ctx(), limit=1, offset=2)
    names = [row["symbol_name"] for row in payload["symbols"]]
    assert names == ["row_2"]
    assert payload["offset"] == 2
    assert payload["total_available"] is None


def test_find_symbol_offset_exact_total_below_fetch_window():
    # COUNT total below the fetch window (offset+limit=3) keeps the exact
    # total. Only 2 indexed rows exist, so the [2:3] window is past the end
    # and the page is empty — a double-applied offset would instead have
    # hidden the exact total behind the cap heuristic.
    payload = _payload(
        server.find_symbol, "row", _paging_ctx(rows_per_project=2), limit=1, offset=2
    )
    assert payload["results"] == []
    assert payload["offset"] == 2
    assert payload["total_available"] == 2
