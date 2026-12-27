"""Handler-level contract tests for the unified pagination envelope.

Verifies the ``total_available`` standard across paged MCP handlers:

- ``total_available`` is the exact total item count (or ``None`` when the
  backing data was bounded) — never the length of a truncated list.
- ``truncated`` is exact when a total is known (page not at the end of the
  set), falling back to the ``count == limit`` heuristic otherwise.
- An ``offset`` past the end yields an empty page with ``total_available``
  preserved.

Covers the git paged handlers (real git repo), the execution paged handlers
(``get_test_failures``/``get_coverage`` via stubbed ops), the filesystem
paged handlers (real temp directory), and — through stubbed stores and
walks — the hybrid search, graph, symbols, memory, database, docs and log
families, so every capped list tool is held to the same standard.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from code_intelligence import execution as execops
from code_intelligence.tools import diagnostics as diag_handlers
from code_intelligence.tools import filesystem as fs_handlers
from code_intelligence.tools import git as git_handlers

_STATE: SimpleNamespace | None = None


def _run(coro):
    return asyncio.run(coro)


def _call(handler, **kwargs) -> dict:
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=_STATE))
    payload = handler(ctx=ctx, **kwargs)
    if inspect.isawaitable(payload):
        payload = _run(payload)
    return json.loads(payload)


def _make_state(root: Path):
    runtime = SimpleNamespace(name="proj", root=root)
    return SimpleNamespace(
        lock=threading.RLock(),
        projects={"proj": runtime},
        git_timeout=30,
        execution_timeout=30,
        log_buffer=None,
        watcher=None,
    )


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def state(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")

    (repo / "a.py").write_text("print(1)\n", encoding="utf-8")
    _git(repo, "add", "a.py")
    _git(repo, "commit", "-q", "-m", "one")
    (repo / "b.py").write_text("print(2)\n", encoding="utf-8")
    _git(repo, "add", "b.py")
    _git(repo, "commit", "-q", "-m", "two")
    (repo / "c.py").write_text("print(3)\n", encoding="utf-8")
    _git(repo, "add", "c.py")
    _git(repo, "commit", "-q", "-m", "three")

    # Dirty worktree: a.py modified (unstaged), d.py untracked → 2 changed files.
    (repo / "a.py").write_text("print(10)\n", encoding="utf-8")
    (repo / "d.py").write_text("print(4)\n", encoding="utf-8")

    global _STATE
    _STATE = _make_state(repo)
    return _STATE


# --- git paged handlers (real repo) ----------------------------------------


def test_git_log_total_available_exact(state):
    result = _call(git_handlers.git_log, limit=2)
    assert result["count"] == 2
    assert result["truncated"] is True
    assert result["total_available"] == 3


def test_git_log_last_page_not_truncated(state):
    result = _call(git_handlers.git_log, limit=2, offset=2)
    assert result["count"] == 1
    assert result["truncated"] is False
    assert result["total_available"] == 3


def test_git_log_offset_past_end_keeps_total(state):
    result = _call(git_handlers.git_log, limit=10, offset=10)
    assert result["count"] == 0
    assert result["commits"] == []
    assert result["truncated"] is False
    assert result["total_available"] == 3


def test_git_status_total_available(state):
    full = _call(git_handlers.git_status, limit=100)
    assert full["count"] == 2
    assert full["truncated"] is False
    assert full["total_available"] == 2

    partial = _call(git_handlers.git_status, limit=1)
    assert partial["count"] == 1
    assert partial["truncated"] is True
    assert partial["total_available"] == 2


# --- coverage handler (stubbed op) ------------------------------------------


def test_get_coverage_total_files(state, monkeypatch):
    files = [
        {
            "file": f"src/m{i}.py",
            "statements": 10,
            "covered": 5,
            "missing": 5,
            "percent": 50.0,
            "missing_lines": [],
        }
        for i in range(250)
    ]

    def fake(root, file_path=None, package_dir=None, timeout=None):
        return {
            "language": "python",
            "scope": "project",
            "tests_success": True,
            "summary": {
                "files": 250,
                "statements": 2500,
                "covered": 1250,
                "missing": 1250,
                "percent": 50.0,
            },
            "files": files,
            "total_files": 250,
            "truncated_files": False,
            "output": "",
        }

    monkeypatch.setattr(execops, "get_coverage", fake)

    first = _call(diag_handlers.get_coverage, limit=100)
    assert len(first["files"]) == 100
    assert first["truncated"] is True
    assert first["total_available"] == 250
    assert first["total_files"] == 250

    last = _call(diag_handlers.get_coverage, limit=100, offset=200)
    assert len(last["files"]) == 50
    assert last["truncated"] is False
    assert last["total_available"] == 250


# --- filesystem paged handlers (real temp directory) -------------------------


def _set_root(root: Path) -> None:
    _STATE.projects["proj"].root = root


def test_list_directory_exact_total(state, tmp_path):
    root = tmp_path / "dirproj"
    root.mkdir()
    for i in range(8):
        (root / f"f{i}.txt").write_text("x", encoding="utf-8")
    _set_root(root)

    partial = _call(fs_handlers.list_directory, limit=3)
    assert partial["count"] == 3
    assert partial["truncated"] is True
    assert partial["total_available"] == 8

    tail = _call(fs_handlers.list_directory, limit=3, offset=6)
    assert tail["count"] == 2
    assert tail["truncated"] is False
    assert tail["total_available"] == 8


def test_list_directory_recursive_capped_total_is_none(state, tmp_path):
    root = tmp_path / "recproj"
    root.mkdir()
    for i in range(12):
        (root / f"f{i}.txt").write_text("x", encoding="utf-8")
    _set_root(root)

    result = _call(fs_handlers.list_directory, recursive=True, max_depth=10, limit=5)
    assert result["count"] == 5
    assert result["truncated"] is True
    assert result["total_available"] is None


def test_list_directory_recursive_complete_total(state, tmp_path):
    root = tmp_path / "recfull"
    root.mkdir()
    for i in range(12):
        (root / f"f{i}.txt").write_text("x", encoding="utf-8")
    _set_root(root)

    result = _call(fs_handlers.list_directory, recursive=True, max_depth=10, limit=50)
    assert result["count"] == 12
    assert result["truncated"] is False
    assert result["total_available"] == 12


# --- test-failures handler (stubbed op) -------------------------------------


def test_get_test_failures_exact_total(state, monkeypatch):
    failures = [
        {"test": f"tests/test_m.py::test_case_{i}", "type": "AssertionError"} for i in range(150)
    ]

    def fake(root, file_path=None, package_dir=None, timeout=None):
        return {
            "success": False,
            "runner": "pytest",
            "exit_code": 1,
            "summary": {"failed": 150},
            "failures": failures,
            "failure_count": 150,
            "stdout": "",
            "stderr": "",
        }

    monkeypatch.setattr(execops, "get_test_failures", fake)

    result = _call(diag_handlers.get_test_failures, limit=100)
    assert len(result["failures"]) == 100
    assert result["count"] == 100
    assert result["truncated"] is True
    assert result["total_available"] == 150
    assert result["failure_count"] == 150


def test_get_test_failures_offset_past_end(state, monkeypatch):
    failures = [f"test_{i}" for i in range(150)]

    def fake(root, file_path=None, package_dir=None, timeout=None):
        return {"success": False, "failures": failures, "failure_count": 150}

    monkeypatch.setattr(execops, "get_test_failures", fake)

    result = _call(diag_handlers.get_test_failures, limit=100, offset=150)
    assert result["failures"] == []
    assert result["count"] == 0
    assert result["truncated"] is False
    assert result["total_available"] == 150


# --- stub-state helper for the remaining families ----------------------------


def _set_state(**runtime_fields):
    """Install a stub single-project state with the given runtime fields."""
    runtime_fields.setdefault("index_lock", threading.RLock())
    runtime_fields.setdefault(
        "lexical_store",
        SimpleNamespace(fetchall=lambda _sql, _params: [], fetchone=lambda _sql, _params: None),
    )
    runtime = SimpleNamespace(name="proj", root=Path("."), **runtime_fields)
    global _STATE
    _STATE = SimpleNamespace(
        lock=threading.RLock(),
        projects={"proj": runtime},
        git_timeout=30,
        execution_timeout=30,
        log_buffer=None,
        watcher=None,
        lexical_weight=1.0,
    )
    return _STATE


def _rows(n: int) -> list[dict]:
    return [
        {"symbol_name": f"sym_{i}", "file_path": f"f{i}.py", "start_line": 1, "end_line": 2}
        for i in range(n)
    ]


# --- hybrid search family (stubbed retriever) --------------------------------


def test_search_code_exact_total_when_below_cap():
    from code_intelligence.tools import search as search_tools

    retriever = SimpleNamespace(search=lambda **_kwargs: _rows(2))
    _set_state(retriever=retriever, index_lock=threading.RLock())

    result = _call(search_tools.search_code, query="needle", limit=5)
    assert result["count"] == 2
    assert result["total_available"] == 2
    assert result["truncated"] is False


def test_search_code_capped_total_is_none():
    # The retriever fills the fetch window, so further matches may hide
    # and the true total is unknown.
    from code_intelligence.tools import search as search_tools

    retriever = SimpleNamespace(search=lambda **kwargs: _rows(kwargs["limit"]))
    _set_state(retriever=retriever, index_lock=threading.RLock())

    result = _call(search_tools.search_code, query="needle", limit=3)
    assert result["count"] == 3
    assert result["total_available"] is None
    assert result["truncated"] is True


# --- graph analytics family (stubbed walks) ----------------------------------


def test_entry_points_exact_and_capped_totals(monkeypatch):
    from code_intelligence.tools import graph as graph_tools

    _set_state()

    monkeypatch.setattr(
        graph_tools.nav,
        "entry_points",
        lambda store, project, fetch_count: {
            "entries": _rows(1),
            "truncated": False,
            "granularity": "symbol",
        },
    )
    exact = _call(graph_tools.entry_points, limit=5)
    assert exact["total_available"] == 1
    assert exact["truncated"] is False

    monkeypatch.setattr(
        graph_tools.nav,
        "entry_points",
        lambda store, project, fetch_count: {
            "entries": _rows(1),
            "truncated": True,
            "granularity": "symbol",
        },
    )
    capped = _call(graph_tools.entry_points, limit=5)
    assert capped["total_available"] is None


def test_hotspots_capped_total_is_none(monkeypatch):
    from code_intelligence.tools import graph as graph_tools

    _set_state()

    # A ranking that fills the fetch window hides further entries.
    monkeypatch.setattr(
        graph_tools.nav,
        "hotspots",
        lambda store, project, fetch_count: {
            "hotspots": _rows(fetch_count),
            "granularity": "symbol",
        },
    )
    capped = _call(graph_tools.hotspots, limit=5)
    assert capped["count"] == 5
    assert capped["total_available"] is None
    assert capped["truncated"] is True

    monkeypatch.setattr(
        graph_tools.nav,
        "hotspots",
        lambda store, project, fetch_count: {
            "hotspots": _rows(2),
            "granularity": "symbol",
        },
    )
    exact = _call(graph_tools.hotspots, limit=5)
    assert exact["total_available"] == 2
    assert exact["truncated"] is False


def test_callers_capped_total_is_none(monkeypatch):
    from code_intelligence.tools import graph as graph_tools

    _set_state()

    monkeypatch.setattr(
        graph_tools.nav,
        "callers",
        lambda store, project, name, fetch_count: _rows(fetch_count),
    )
    capped = _call(graph_tools.callers, symbol_name="sym", limit=5)
    assert capped["total_available"] is None

    monkeypatch.setattr(
        graph_tools.nav,
        "callers",
        lambda store, project, name, fetch_count: _rows(2),
    )
    exact = _call(graph_tools.callers, symbol_name="sym", limit=5)
    assert exact["total_available"] == 2
    assert exact["truncated"] is False


def test_graph_summary_totals_follow_truncated_flag(monkeypatch):
    from code_intelligence.tools import graph as graph_tools

    _set_state()

    def fake_walk(
        store, project, name, max_depth, fetch_count, edge_type="all", edge_limit=50, truncated=True
    ):
        return {
            "nodes": _rows(2),
            "truncated": truncated,
            "node_count": 2,
            "edge_count": 0,
            "edges": [],
            "edges_truncated": False,
            "max_depth": max_depth,
            "edge_type": edge_type,
        }

    monkeypatch.setattr(graph_tools.nav, "graph_summary", fake_walk)
    capped = _call(graph_tools.graph_summary, symbol_name="sym", limit=10)
    assert capped["total_available"] is None

    monkeypatch.setattr(
        graph_tools.nav,
        "graph_summary",
        lambda *args, **kwargs: fake_walk(*args, **kwargs, truncated=False),
    )
    exact = _call(graph_tools.graph_summary, symbol_name="sym", limit=10)
    assert exact["total_available"] == 2
    assert exact["truncated"] is False


# --- symbols family (stubbed lexical store) ----------------------------------


def test_get_file_structure_exact_total():
    from code_intelligence.tools import symbols as symbol_tools

    # The COUNT is below the fetch window, so the listing is complete.
    store = SimpleNamespace(
        fetchone=lambda _sql, _params: {"total": 3},
        fetchall=lambda _sql, _params: _rows(3),
    )
    _set_state(lexical_store=store, index_lock=threading.RLock())

    result = _call(symbol_tools.get_file_structure, file_path="a.py", limit=5)
    assert result["count"] == 3
    assert result["total_available"] == 3
    assert result["truncated"] is False


def test_get_file_structure_capped_total_is_none():
    from code_intelligence.tools import symbols as symbol_tools

    # The COUNT fills the fetch window, so the true total is unknown.
    store = SimpleNamespace(
        fetchone=lambda _sql, _params: {"total": 9},
        fetchall=lambda _sql, _params: _rows(5),
    )
    _set_state(lexical_store=store, index_lock=threading.RLock())

    result = _call(symbol_tools.get_file_structure, file_path="a.py", limit=5)
    assert result["count"] == 5
    assert result["total_available"] is None


# --- memory family (stubbed store) -------------------------------------------


def test_memory_list_exact_total():
    from code_intelligence.tools import memory as memory_tools

    store = SimpleNamespace(list_notes=lambda **_kwargs: (_rows(3), 12))
    _set_state(memory_store=store)

    result = _call(memory_tools.memory_list, limit=5)
    assert result["count"] == 3
    assert result["total_available"] == 12
    assert result["truncated"] is True


# --- database family (stubbed discovery) -------------------------------------


def test_db_list_databases_totals(monkeypatch):
    from code_intelligence import database as databaseops
    from code_intelligence.tools import database as database_tools

    _set_state(excluded_dirs=[], index_path=Path("index"))

    monkeypatch.setattr(
        databaseops,
        "discover_databases",
        lambda root, excluded, index_path: {
            "databases": _rows(3),
            "truncated": True,
        },
    )
    capped = _call(database_tools.db_list_databases, limit=10)
    assert capped["count"] == 3
    assert capped["total_available"] is None

    monkeypatch.setattr(
        databaseops,
        "discover_databases",
        lambda root, excluded, index_path: {
            "databases": _rows(3),
            "truncated": False,
        },
    )
    exact = _call(database_tools.db_list_databases, limit=10)
    assert exact["total_available"] == 3
    assert exact["truncated"] is False


# --- docs family (stubbed lexical store) -------------------------------------


def test_list_docs_exact_total():
    from code_intelligence.tools import docs as docs_tools

    store = SimpleNamespace(
        fetchone=lambda _sql, _params: {"total": 2},
        fetchall=lambda _sql, _params: _rows(2),
    )
    _set_state(lexical_store=store)

    result = _call(docs_tools.list_docs, limit=50)
    assert result["count"] == 2
    assert result["total_available"] == 2
    assert result["truncated"] is False


def test_list_docs_capped_page_keeps_exact_total():
    from code_intelligence.tools import docs as docs_tools

    store = SimpleNamespace(
        fetchone=lambda _sql, _params: {"total": 9},
        fetchall=lambda _sql, _params: _rows(2),
    )
    _set_state(lexical_store=store)

    result = _call(docs_tools.list_docs, limit=2)
    assert result["count"] == 2
    assert result["total_available"] == 9
    assert result["truncated"] is True


# --- log family (stubbed buffer) ---------------------------------------------


def _entries(n: int, level: str):
    from code_intelligence.diagnostics import LogEntry

    return [
        LogEntry(timestamp=1000.0 + i, level=level, logger="t", message=f"needle {i}")
        for i in range(n)
    ]


def test_search_logs_exact_total():
    _set_state()
    _STATE.log_buffer = SimpleNamespace(entries=lambda: _entries(12, "INFO"))

    partial = _call(diag_handlers.search_logs, query="needle", limit=5)
    assert partial["count"] == 5
    assert partial["total_available"] == 12
    assert partial["truncated"] is True

    full = _call(diag_handlers.search_logs, query="needle", limit=20)
    assert full["count"] == 12
    assert full["total_available"] == 12
    assert full["truncated"] is False


def test_get_application_errors_exact_total_despite_capped_page():
    # The errors page is capped at the fetch window, but the count is the
    # exact match total, so total_available stays exact.
    _set_state()
    _STATE.log_buffer = SimpleNamespace(entries=lambda: _entries(3, "ERROR"))

    result = _call(diag_handlers.get_application_errors, limit=2)
    assert result["count"] == 2
    assert result["total_available"] == 3
    assert result["truncated"] is True
