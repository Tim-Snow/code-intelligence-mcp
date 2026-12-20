"""Handler-level contract tests for the unified pagination envelope.

Verifies the ``total_available`` standard across paged MCP handlers:

- ``total_available`` is the exact total item count (or ``None`` when the
  backing data was bounded) — never the length of a truncated list.
- ``truncated`` is exact when a total is known (page not at the end of the
  set), falling back to the ``count == limit`` heuristic otherwise.
- An ``offset`` past the end yields an empty page with ``total_available``
  preserved.

Covers the git paged handlers (real git repo), the execution paged handlers
(``get_test_failures``/``get_coverage`` via stubbed ops), and the filesystem
paged handlers (real temp directory) through their public handler entry
points.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from code_intelligence import execution as execops
import code_intelligence.server  # noqa: F401  must precede tools import (circular)
from code_intelligence.tools import diagnostics as diag_handlers
from code_intelligence.tools import filesystem as fs_handlers
from code_intelligence.tools import git as git_handlers

_STATE: SimpleNamespace | None = None


def _run(coro):
    return asyncio.run(coro)


def _call(handler, **kwargs) -> dict:
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=_STATE))
    payload = _run(handler(ctx, **kwargs))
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
        {"file": f"src/m{i}.py", "statements": 10, "covered": 5,
         "missing": 5, "percent": 50.0, "missing_lines": []}
        for i in range(250)
    ]

    def fake(root, file_path=None, timeout=None):
        return {
            "language": "python",
            "scope": "project",
            "tests_success": True,
            "summary": {"files": 250, "statements": 2500, "covered": 1250,
                        "missing": 1250, "percent": 50.0},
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
        {"test": f"tests/test_m.py::test_case_{i}", "type": "AssertionError"}
        for i in range(150)
    ]

    def fake(root, file_path=None, timeout=None):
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

    def fake(root, file_path=None, timeout=None):
        return {"success": False, "failures": failures, "failure_count": 150}

    monkeypatch.setattr(execops, "get_test_failures", fake)

    result = _call(diag_handlers.get_test_failures, limit=100, offset=150)
    assert result["failures"] == []
    assert result["count"] == 0
    assert result["truncated"] is False
    assert result["total_available"] == 150