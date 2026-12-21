"""Tests for the ``all_projects`` aggregation mode and the structured
project-ambiguity hint.

Covers:
- Omitting ``project`` with several projects loaded (or passing an unknown
  name) returns an ``error`` plus an ``available_projects`` hint.
- ``all_projects=True`` on the read-only tools merges results across every
  loaded project, tagging each row with its ``project``.
- Single-project passthrough remains unchanged (no hint, no per-row tag).
- The ``dataflow_trace`` inner data-flow error still returns a plain
  ``error`` payload (not the structured ambiguity hint).
- The async filesystem tools (``find_files``, ``search_text``,
  ``get_directory_tree``) aggregate correctly under ``all_projects=True``.
"""

import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from code_intelligence import dataflow
from code_intelligence import server
from code_intelligence.app import AppContext


def _row_for(name: str, marker: str) -> dict:
    """A synthetic retrieval/symbol row that is unique per project."""
    return {
        "symbol_id": f"{name}-sym",
        "rrf_score": 0.5,
        "semantic_rank": 1,
        "lexical_rank": 2,
        "symbol_name": f"main_{name}",
        "qualified_name": f"{name}.main",
        "symbol_kind": "function",
        "language": "python",
        "file_path": f"{name}/main.py",
        "start_line": 1,
        "end_line": 5,
        "parent_context": "class A",
        "preview": f"def main_{name}(): ...",
        "source": f"def main_{name}():\n    return {marker}",
    }


def _make_runtime(name: str, root: Path) -> SimpleNamespace:
    """A stub runtime whose retriever and lexical store return one row."""
    row = _row_for(name, name)
    retriever = SimpleNamespace(search=lambda **_kwargs: [row])
    lexical_store = SimpleNamespace(
        fetchall=lambda _sql, _params: [row],
        fetchone=lambda _sql, _params: {"total": 1},
    )
    return SimpleNamespace(
        name=name,
        index_lock=threading.RLock(),
        retriever=retriever,
        lexical_store=lexical_store,
        root=root,
    )


def _make_ctx(project_names: list[str], roots: dict[str, Path]) -> SimpleNamespace:
    projects = {
        name: _make_runtime(name, roots.get(name, Path(".")))
        for name in project_names
    }
    state = AppContext(
        projects=projects,
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    return SimpleNamespace(
        request_context=SimpleNamespace(lifespan_context=state)
    )


def _payload(handler, *args, **kwargs):
    return json.loads(handler(*args, **kwargs))


async def _async_payload(handler, *args, **kwargs):
    return json.loads(await handler(*args, **kwargs))


# --- ambiguity / unknown-project hint ------------------------------------


def test_ambiguous_project_returns_available_projects_hint():
    ctx = _make_ctx(["alpha", "beta"], {})
    payload = _payload(server.search_code, "q", ctx)
    assert "error" in payload
    assert sorted(payload["available_projects"]) == ["alpha", "beta"]


def test_unknown_project_returns_available_projects_hint():
    ctx = _make_ctx(["alpha"], {})
    payload = _payload(server.search_code, "q", ctx, project="beta")
    assert "error" in payload
    assert payload["available_projects"] == ["alpha"]


def test_unknown_project_hint_on_find_symbol():
    ctx = _make_ctx(["alpha", "beta"], {})
    payload = _payload(server.find_symbol, "main", ctx, project="gamma")
    assert "error" in payload
    assert sorted(payload["available_projects"]) == ["alpha", "beta"]


def test_no_projects_returns_error_without_hint():
    ctx = _make_ctx([], {})
    payload = _payload(server.search_code, "q", ctx)
    assert "error" in payload
    assert "available_projects" not in payload


# --- all_projects aggregation (sync tools) --------------------------------


def test_search_code_all_projects_merges_and_tags():
    ctx = _make_ctx(["alpha", "beta"], {})
    payload = _payload(server.search_code, "q", ctx, all_projects=True)
    assert payload["all_projects"] is True
    assert payload["count"] == 2
    projects = {row["project"] for row in payload["results"]}
    assert projects == {"alpha", "beta"}


def test_search_code_all_projects_interleaves_round_robin():
    # Round-robin: with two results per project the merged page alternates,
    # so a dominant first project cannot fill the whole page.
    def _two_row_runtime(name: str) -> SimpleNamespace:
        rows = [_row_for(name, name), {**_row_for(name, name), "symbol_name": f"second_{name}"}]
        retriever = SimpleNamespace(search=lambda **_kwargs: rows)
        return SimpleNamespace(
            name=name,
            index_lock=threading.RLock(),
            retriever=retriever,
            lexical_store=SimpleNamespace(
                fetchall=lambda _sql, _params: rows,
                fetchone=lambda _sql, _params: {"total": 2},
            ),
            root=Path("."),
        )

    state = AppContext(
        projects={"alpha": _two_row_runtime("alpha"), "beta": _two_row_runtime("beta")},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    payload = _payload(server.search_code, "q", ctx, all_projects=True, limit=4)
    order = [row["project"] for row in payload["results"]]
    assert order == ["alpha", "beta", "alpha", "beta"]


def test_search_code_all_projects_exact_total_when_no_project_capped():
    # Two projects each return fewer rows than the fetch window (limit=2,
    # offset=0), so the merged total is exact even though it fills the page.
    def _one_row_runtime(name: str) -> SimpleNamespace:
        rows = [_row_for(name, name)]
        retriever = SimpleNamespace(search=lambda **_kwargs: rows)
        return SimpleNamespace(
            name=name,
            index_lock=threading.RLock(),
            retriever=retriever,
            lexical_store=SimpleNamespace(
                fetchall=lambda _sql, _params: rows,
                fetchone=lambda _sql, _params: {"total": 1},
            ),
            root=Path("."),
        )

    state = AppContext(
        projects={"alpha": _one_row_runtime("alpha"), "beta": _one_row_runtime("beta")},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    payload = _payload(
        server.search_code, "q", ctx, all_projects=True, limit=2, offset=0
    )
    assert payload["total_available"] == 2
    assert payload["count"] == 2
    assert payload["truncated"] is False


def test_search_code_all_projects_total_unknown_when_project_capped():
    # One project fills its fetch window (fetch_count=2) while the other
    # returns fewer rows: the capped project may hide further matches, so
    # the merged total is not exact.
    def _runtime(name: str, rows: list[dict]) -> SimpleNamespace:
        retriever = SimpleNamespace(search=lambda **_kwargs: rows)
        return SimpleNamespace(
            name=name,
            index_lock=threading.RLock(),
            retriever=retriever,
            lexical_store=SimpleNamespace(
                fetchall=lambda _sql, _params: rows,
                fetchone=lambda _sql, _params: {"total": len(rows)},
            ),
            root=Path("."),
        )

    alpha_rows = [
        _row_for("alpha", "alpha"),
        {**_row_for("alpha", "alpha"), "symbol_name": "second_alpha"},
    ]
    beta_rows = [_row_for("beta", "beta")]
    state = AppContext(
        projects={"alpha": _runtime("alpha", alpha_rows), "beta": _runtime("beta", beta_rows)},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    payload = _payload(
        server.search_code, "q", ctx, all_projects=True, limit=2, offset=0
    )
    assert payload["total_available"] is None
    assert payload["truncated"] is True


def test_find_symbol_all_projects_merges_and_tags():
    ctx = _make_ctx(["alpha", "beta"], {})
    payload = _payload(server.find_symbol, "main", ctx, all_projects=True)
    assert payload["all_projects"] is True
    assert payload["count"] == 2
    projects = {row["project"] for row in payload["results"]}
    assert projects == {"alpha", "beta"}


def test_search_code_single_project_passthrough_unchanged():
    ctx = _make_ctx(["alpha"], {})
    payload = _payload(server.search_code, "q", ctx)
    assert "error" not in payload
    assert "available_projects" not in payload
    assert payload["project"] == "alpha"
    # Single-project mode does not tag each row with a project.
    assert "project" not in payload["results"][0]


def test_search_code_single_project_explicit_no_hint():
    ctx = _make_ctx(["alpha", "beta"], {})
    payload = _payload(server.search_code, "q", ctx, project="alpha")
    assert "error" not in payload
    assert payload["project"] == "alpha"


# --- dataflow_trace error shape ------------------------------------------


def test_dataflow_trace_ambiguity_uses_hint():
    ctx = _make_ctx(["alpha", "beta"], {})
    payload = asyncio.run(_async_payload(server.dataflow_trace, "sym", ctx))
    assert "error" in payload
    assert sorted(payload["available_projects"]) == ["alpha", "beta"]


def test_dataflow_trace_inner_error_stays_plain(monkeypatch):
    ctx = _make_ctx(["alpha"], {})

    def _raise(*_args, **_kwargs):
        raise ValueError("bad symbol id")

    monkeypatch.setattr(dataflow, "trace_data_flow", _raise)
    payload = asyncio.run(
        _async_payload(server.dataflow_trace, "sym", ctx, project="alpha")
    )
    assert "error" in payload
    assert payload["project"] == "alpha"
    assert payload["symbol_id"] == "sym"
    assert "available_projects" not in payload


# --- all_projects aggregation (async filesystem tools) --------------------


@pytest.fixture
def project_roots(tmp_path: Path):
    roots: dict[str, Path] = {}
    for name in ("alpha", "beta"):
        root = tmp_path / name
        root.mkdir()
        (root / "module.py").write_text("def main():\n    return 'token'\n")
        (root / "notes.txt").write_text("hello token world\n")
        roots[name] = root
    return roots


def test_find_files_all_projects_merges(project_roots):
    ctx = _make_ctx(list(project_roots), project_roots)
    payload = asyncio.run(
        _async_payload(server.find_files, ctx, pattern="*.py", all_projects=True)
    )
    assert payload["all_projects"] is True
    assert payload["count"] == 2
    projects = {entry["project"] for entry in payload["files"]}
    assert projects == {"alpha", "beta"}
    assert all(entry["path"] == "module.py" for entry in payload["files"])


def test_find_files_single_project_unchanged(project_roots):
    ctx = _make_ctx(list(project_roots), project_roots)
    payload = asyncio.run(
        _async_payload(server.find_files, ctx, pattern="*.py", project="alpha")
    )
    # Non-all_projects mode goes through _filesystem_call.
    assert "all_projects" not in payload
    assert payload["count"] == 1


def test_find_files_recursive_flag_threads_through(project_roots):
    (project_roots["alpha"] / "pkg").mkdir()
    (project_roots["alpha"] / "pkg" / "sub.py").write_text("x = 1\n")
    ctx = _make_ctx(list(project_roots), project_roots)

    recursive = asyncio.run(
        _async_payload(server.find_files, ctx, pattern="*.py", project="alpha")
    )
    assert {entry["path"] for entry in recursive["files"]} == {
        "module.py",
        "pkg/sub.py",
    }
    assert recursive["expanded_pattern"] == "**/*.py"

    flat = asyncio.run(
        _async_payload(
            server.find_files,
            ctx,
            pattern="*.py",
            project="alpha",
            recursive=False,
        )
    )
    assert {entry["path"] for entry in flat["files"]} == {"module.py"}
    assert flat["expanded_pattern"] == "*.py"


def test_search_text_all_projects_merges(project_roots):
    ctx = _make_ctx(list(project_roots), project_roots)
    payload = asyncio.run(
        _async_payload(server.search_text, ctx, query="token", all_projects=True)
    )
    assert payload["all_projects"] is True
    assert payload["count"] == 4  # 'token' appears in two files per project
    projects = {entry["project"] for entry in payload["results"]}
    assert projects == {"alpha", "beta"}
    assert all("project" in entry for entry in payload["results"])


def test_search_text_all_projects_no_hint(project_roots):
    # all_projects=True must not raise the ambiguity hint with N projects.
    ctx = _make_ctx(list(project_roots), project_roots)
    payload = asyncio.run(
        _async_payload(server.search_text, ctx, query="token", all_projects=True)
    )
    assert "error" not in payload
    assert "available_projects" not in payload


def test_get_directory_tree_all_projects_merges(project_roots):
    ctx = _make_ctx(list(project_roots), project_roots)
    payload = asyncio.run(
        _async_payload(server.get_directory_tree, ctx, path=".", all_projects=True)
    )
    assert payload["all_projects"] is True
    names = {entry["project"] for entry in payload["projects"]}
    assert names == {"alpha", "beta"}
    assert all("tree" in entry for entry in payload["projects"])


# --- impact: per-project resolution errors must not be dropped -----------


def test_impact_all_projects_keeps_each_projects_error(monkeypatch):
    # alpha resolves, beta fails. The failure on beta must still surface
    # alongside alpha's nodes instead of being reset by the success.
    from code_intelligence import navigation

    def fake_impact(store, project, name, **kwargs):
        if project == "beta":
            return {"error": f"Symbol not found: {name}", "symbol_name": name}
        return {
            "nodes": [{"symbol_name": name, "depth": 1, "definition": []}],
            "truncated": False,
            "ambiguous": False,
        }

    monkeypatch.setattr(navigation, "impact", fake_impact)
    ctx = _make_ctx(["alpha", "beta"], {})
    payload = _payload(server.impact, "main", ctx, all_projects=True)
    assert payload["all_projects"] is True
    assert payload["count"] == 1
    assert payload["errors"][0]["project"] == "beta"
    assert "Symbol not found" in payload["errors"][0]["error"]


def test_impact_all_projects_all_errors_lists_every_failure(monkeypatch):
    from code_intelligence import navigation

    monkeypatch.setattr(
        navigation,
        "impact",
        lambda store, project, name, **kwargs: {
            "error": f"Symbol not found: {name}",
            "symbol_name": name,
        },
    )
    ctx = _make_ctx(["alpha", "beta"], {})
    payload = _payload(server.impact, "main", ctx, all_projects=True)
    assert "nodes" not in payload
    assert {entry["project"] for entry in payload["errors"]} == {"alpha", "beta"}


def test_impact_single_project_error_payload_unchanged(monkeypatch):
    from code_intelligence import navigation

    monkeypatch.setattr(
        navigation,
        "impact",
        lambda store, project, name, **kwargs: {
            "error": f"Symbol not found: {name}",
            "symbol_name": name,
        },
    )
    ctx = _make_ctx(["alpha"], {})
    payload = _payload(server.impact, "main", ctx, project="alpha")
    assert payload["error"] == "Symbol not found: main"
    assert payload["project"] == "alpha"
    assert "nodes" not in payload


def _make_mixed_doc_ctx(project_names: list[str]) -> SimpleNamespace:
    """Ctx for find_related_decisions: one search returns an ADR hit and a
    non-ADR hit per project, so both lists of the split are populated."""
    projects = {}
    for name in project_names:
        runtime = _make_runtime(name, Path("."))
        adr_row = {**_row_for(name, name), "symbol_kind": "adr"}
        note_row = {**_row_for(name, name), "symbol_kind": "note"}
        runtime.retriever = SimpleNamespace(
            search=lambda _adr=adr_row, _note=note_row, **_kwargs: [_adr, _note]
        )
        projects[name] = runtime
    state = AppContext(
        projects=projects,
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))


# --- all_projects on docs/adr tools ---------------------------------------


def test_search_docs_all_projects_merges_and_tags():
    ctx = _make_ctx(["alpha", "beta"], {})
    payload = _payload(server.search_docs, "q", ctx, all_projects=True)
    assert payload["all_projects"] is True
    assert payload["count"] == 2
    projects = {row["project"] for row in payload["results"]}
    assert projects == {"alpha", "beta"}


def test_search_docs_single_project_passthrough_unchanged():
    ctx = _make_ctx(["alpha"], {})
    payload = _payload(server.search_docs, "q", ctx)
    assert "all_projects" not in payload
    assert payload["project"] == "alpha"
    assert "project" not in payload["results"][0]


def test_search_adrs_all_projects_merges_and_tags():
    ctx = _make_ctx(["alpha", "beta"], {})
    payload = _payload(server.search_adrs, "q", ctx, all_projects=True)
    assert payload["all_projects"] is True
    assert payload["count"] == 2
    projects = {row["project"] for row in payload["results"]}
    assert projects == {"alpha", "beta"}


def test_find_related_decisions_all_projects_merges_and_tags():
    ctx = _make_mixed_doc_ctx(["alpha", "beta"])
    payload = _payload(server.find_related_decisions, "q", ctx, all_projects=True)
    assert payload["all_projects"] is True
    assert {row["project"] for row in payload["decisions"]} == {"alpha", "beta"}
    assert {row["project"] for row in payload["related_docs"]} == {"alpha", "beta"}


def test_find_related_decisions_single_project_passthrough_unchanged():
    ctx = _make_mixed_doc_ctx(["alpha"])
    payload = _payload(server.find_related_decisions, "q", ctx)
    assert "all_projects" not in payload
    assert payload["project"] == "alpha"
    assert "project" not in payload["decisions"][0]
    assert "project" not in payload["related_docs"][0]


# --- all_projects on edge-list navigation tools ----------------------------


def test_hotspots_all_projects_merges_and_tags(monkeypatch):
    from code_intelligence import navigation

    monkeypatch.setattr(
        navigation,
        "hotspots",
        lambda store, project, limit: {
            "granularity": "symbol",
            "count": 1,
            "hotspots": [{"symbol_name": f"hs_{project}"}],
        },
    )
    ctx = _make_ctx(["alpha", "beta"], {})
    payload = _payload(server.hotspots, ctx, all_projects=True)
    assert payload["all_projects"] is True
    assert payload["count"] == 2
    assert {row["project"] for row in payload["hotspots"]} == {"alpha", "beta"}
    assert payload["total_available"] == 2


def test_call_cycles_all_projects_merges_and_tags(monkeypatch):
    from code_intelligence import navigation

    monkeypatch.setattr(
        navigation,
        "call_cycles",
        lambda store, project, limit: {
            "granularity": "symbol",
            "count": 1,
            "truncated": False,
            "cycles": [[f"a_{project}", f"b_{project}"]],
        },
    )
    ctx = _make_ctx(["alpha", "beta"], {})
    payload = _payload(server.call_cycles, ctx, all_projects=True)
    assert payload["all_projects"] is True
    assert payload["count"] == 2
    entries = payload["cycles"]
    assert {row["project"] for row in entries} == {"alpha", "beta"}
    assert all("members" in row for row in entries)


def test_call_cycles_single_project_shape_unchanged(monkeypatch):
    from code_intelligence import navigation

    monkeypatch.setattr(
        navigation,
        "call_cycles",
        lambda store, project, limit: {
            "granularity": "symbol",
            "count": 1,
            "truncated": False,
            "cycles": [["a", "b"]],
        },
    )
    ctx = _make_ctx(["alpha"], {})
    payload = _payload(server.call_cycles, ctx, project="alpha")
    assert payload["cycles"] == [["a", "b"]]
    assert "all_projects" not in payload


def test_callers_all_projects_merges_and_tags(monkeypatch):
    from code_intelligence import navigation

    monkeypatch.setattr(
        navigation,
        "callers",
        lambda store, project, name, limit: [
            {"edge_type": "call", "src_file": f"{project}/x.py", "src_line": 1}
        ],
    )
    ctx = _make_ctx(["alpha", "beta"], {})
    payload = _payload(server.callers, "main", ctx, all_projects=True)
    assert payload["all_projects"] is True
    assert payload["count"] == 2
    assert {row["project"] for row in payload["results"]} == {"alpha", "beta"}


def test_references_in_all_projects_merges_and_tags(monkeypatch):
    from code_intelligence import navigation

    monkeypatch.setattr(
        navigation,
        "references_in",
        lambda store, project, name, limit: [
            {"edge_type": "reference", "src_file": f"{project}/x.py", "src_line": 2}
        ],
    )
    ctx = _make_ctx(["alpha", "beta"], {})
    payload = _payload(server.references_in, "main", ctx, all_projects=True)
    assert payload["all_projects"] is True
    assert payload["count"] == 2
    assert {row["project"] for row in payload["results"]} == {"alpha", "beta"}