"""Tests for the affected_tests MCP tool and change_review core module.

Runs without Qdrant/Ollama: the lexical store is real (SQLite), the git
repository is a temp repo built with the git binary, and only the runtime
wrapper is stubbed. The run phase is exercised with a patched
``execution.run_tests`` so no test toolchain is required.
"""

import asyncio
import json
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from code_intelligence import execution, server
from code_intelligence.app import AppContext
from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.execution import ExecutionError
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.tools import reports

affected_tests = server.affected_tests

PROJECT = "affected-project"


class EdgeStub:
    def __init__(self, file, line, name, kind, symbol=None):
        self.src_file = file
        self.src_line = line
        self.dst_name = name
        self.edge_type = kind
        self.src_symbol = symbol


def _chunk(file, name, kind, start, end):
    return CodeChunk(
        project=PROJECT,
        file_path=file,
        language="python",
        symbol_name=name,
        symbol_kind=kind,
        parent_context=None,
        start_line=start,
        end_line=end,
        source=f"def {name}():\n    pass",
        symbol_id=f"{file}::{name}",
        qualified_name=name,
    )


def _make_ctx(store, root):
    """Build a fake MCP ctx whose runtime points at the temp git repo."""
    runtime = SimpleNamespace(
        name=PROJECT,
        index_lock=threading.RLock(),
        root=root,
        lexical_store=store,
        retriever=None,
    )
    state = AppContext(
        projects={PROJECT: runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))


def _run(coro):
    """Run a handler coroutine to completion (sync test convenience)."""
    return asyncio.run(coro)


@pytest.fixture
def store(tmp_path):
    """Index core.py and tests/test_core.py.

    core.py: helper (lines 1-2), run (lines 4-6); run calls helper at line 5.
    tests/test_core.py: test_run (lines 3-4) calls run at line 4;
    test_helper (lines 7-8) calls helper at line 8.
    """
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file(
        PROJECT,
        "core.py",
        [
            _chunk("core.py", "helper", "function", 1, 2),
            _chunk("core.py", "run", "function", 4, 6),
        ],
    )
    db.replace_file_edges(PROJECT, "core.py", [EdgeStub("core.py", 5, "helper", "call", "run")], [])
    db.replace_file(
        PROJECT,
        "tests/test_core.py",
        [
            _chunk("tests/test_core.py", "test_run", "function", 3, 4),
            _chunk("tests/test_core.py", "test_helper", "function", 7, 8),
        ],
    )
    db.replace_file_edges(
        PROJECT,
        "tests/test_core.py",
        [
            EdgeStub("tests/test_core.py", 4, "run", "call", "test_run"),
            EdgeStub("tests/test_core.py", 8, "helper", "call", "test_helper"),
        ],
        [],
    )
    yield db
    db.close()


@pytest.fixture
def repo(tmp_path):
    """Two-commit repo.

    Commit 1: core.py (helper, run) and tests/test_core.py.
    Commit 2: core.py line 2 (inside helper) and line 5 (inside run) changed.
    """
    root = tmp_path / "repo"
    root.mkdir()

    def run_git(*args):
        subprocess.run(["git", *args], cwd=str(root), check=True, capture_output=True)

    run_git("init", "-q", "-b", "main")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    (root / "core.py").write_text(
        "def helper():\n    return 1\n\ndef run():\n    return helper() + 1\n"
    )
    tests = root / "tests"
    tests.mkdir()
    (tests / "test_core.py").write_text(
        "from core import run, helper\n"
        "\n"
        "def test_run():\n    assert run() == 2\n"
        "\n"
        "def test_helper():\n    assert helper() == 1\n"
    )
    run_git("add", "-A")
    run_git("commit", "-q", "-m", "initial")

    (root / "core.py").write_text(
        "def helper():\n    return 42\n\ndef run():\n    return helper() + 2\n"
    )
    run_git("add", "-A")
    run_git("commit", "-q", "-m", "change helper and run")
    return root
    run_git("add", "-A")
    run_git("commit", "-q", "-m", "change helper and run")
    return root


def test_mapping_reaches_test_file_transitively(store, repo):
    """Editing helper reaches tests/test_core.py through run -> test_run."""
    ctx = _make_ctx(store, repo)
    payload = json.loads(_run(affected_tests("HEAD~1", ctx)))

    assert payload["project"] == PROJECT
    assert payload["counts"]["changed_symbols"] == 2
    assert payload["counts"]["test_files"] == 1
    assert payload["truncated"] is False

    entry = payload["test_files"][0]
    assert entry["file_path"] == "tests/test_core.py"
    assert entry["changed"] is False
    assert entry["exists"] is True
    # helper (direct via test_helper, transitive via run) and run (direct via
    # test_run, transitive via nothing further) both reach the test file.
    assert entry["symbols"] == ["helper", "run"]

    # core.py is not a test file, so it never appears in the mapping.
    assert all(e["file_path"] != "core.py" for e in payload["test_files"])


def test_changed_test_file_included_directly(store, repo):
    """A changed test file is affected even when its hunks touch no seed."""
    (repo / "tests" / "test_core.py").write_text(
        "from core import run, helper\n"
        "\n"
        "def test_run():\n    assert run() == 3\n"
        "\n"
        "def test_helper():\n    assert helper() == 1\n"
    )
    ctx = _make_ctx(store, repo)
    payload = json.loads(_run(affected_tests("HEAD", ctx)))

    entry = next(e for e in payload["test_files"] if e["file_path"] == "tests/test_core.py")
    assert entry["changed"] is True
    assert entry["exists"] is True
    # The worktree edit touches test_run's body; the seed reaches the file.
    assert "test_run" in entry["symbols"]


def test_max_symbols_truncation(store, repo):
    ctx = _make_ctx(store, repo)
    payload = json.loads(_run(affected_tests("HEAD~1", ctx, max_symbols=1)))

    assert payload["truncated"] is True
    assert payload["counts"]["changed_symbols"] == 2
    assert payload["counts"]["digested_symbols"] == 1


def _fake_run_results(calls, success=True):
    def fake_run_tests(root, file_path=None, timeout=None):
        calls.append(file_path)
        return {
            "runner": "pytest",
            "command": ["python", "-m", "pytest", file_path],
            "exit_code": 0 if success else 1,
            "success": success,
            "duration_s": 0.1,
            "stdout": "1 passed",
            "stderr": "",
            "truncated": False,
        }

    return fake_run_tests


def test_run_executes_affected_files(store, repo, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(execution, "run_tests", _fake_run_results(calls))
    ctx = _make_ctx(store, repo)
    payload = json.loads(_run(affected_tests("HEAD~1", ctx, run=True)))

    assert calls == ["tests/test_core.py"]
    assert payload["runs_truncated"] is False
    assert payload["runs_skipped"] == []
    assert payload["run_budget_s"] == reports._AFFECTED_RUN_BUDGET_S
    assert payload["all_tests_passed"] is True
    run = payload["test_runs"][0]
    assert run["file_path"] == "tests/test_core.py"
    assert run["success"] is True
    assert run["runner"] == "pytest"


def test_run_budget_skips_remaining_files(store, repo, monkeypatch):
    """The run phase honours an overall wall-time budget: the first bounded
    batch runs, later batches are skipped with reason ``budget``."""

    def slow_run(root, file_path=None, timeout=None):
        time.sleep(1.2)
        return {
            "runner": "pytest",
            "command": ["python", "-m", "pytest", file_path],
            "exit_code": 0,
            "success": True,
            "duration_s": 1.2,
            "stdout": "1 passed",
            "stderr": "",
            "truncated": False,
        }

    monkeypatch.setattr(execution, "run_tests", slow_run)
    test_files = [{"file_path": f"tests/test_{i}.py", "exists": True} for i in range(6)]
    runs, skipped, truncated = reports._run_affected_tests(
        repo, test_files, max_runs=10, timeout=60, budget_s=1
    )

    # The first batch of four runs concurrently (~1.2s), overrunning the
    # 1s budget; the second batch is skipped.
    assert len(runs) == reports._AFFECTED_RUN_WORKERS
    assert not truncated
    budget_skips = [s for s in skipped if s["reason"] == "budget"]
    assert len(budget_skips) == len(test_files) - len(runs)
    assert [s["file_path"] for s in budget_skips] == [
        entry["file_path"] for entry in test_files[len(runs) :]
    ]


def test_run_skips_missing_files(store, repo, monkeypatch):
    """A deleted test file is listed as affected but never run."""
    monkeypatch.setattr(
        execution,
        "run_tests",
        lambda root, file_path=None, timeout=None: pytest.fail("must not run"),
    )
    (repo / "tests" / "test_core.py").unlink()
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "drop test"], cwd=str(repo), check=True, capture_output=True
    )

    ctx = _make_ctx(store, repo)
    payload = json.loads(_run(affected_tests("HEAD~1", ctx, run=True)))

    entry = next(e for e in payload["test_files"] if e["file_path"] == "tests/test_core.py")
    assert entry["changed"] is True
    assert entry["exists"] is False
    assert payload["test_runs"] == []
    assert payload["runs_skipped"] == [{"file_path": "tests/test_core.py", "reason": "missing"}]
    assert payload["runs_truncated"] is False
    assert payload["all_tests_passed"] is None


def test_run_reports_failures(store, repo, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(execution, "run_tests", _fake_run_results(calls, success=False))
    ctx = _make_ctx(store, repo)
    payload = json.loads(_run(affected_tests("HEAD~1", ctx, run=True)))

    assert payload["all_tests_passed"] is False
    assert payload["test_runs"][0]["success"] is False


def test_run_propagates_execution_error(store, repo, monkeypatch):
    def boom(root, file_path=None, timeout=None):
        raise ExecutionError("No recognised test/build runner found.")

    monkeypatch.setattr(execution, "run_tests", boom)
    ctx = _make_ctx(store, repo)
    payload = json.loads(_run(affected_tests("HEAD~1", ctx, run=True)))

    assert payload["error"] == "No recognised test/build runner found."
    assert payload["project"] == PROJECT


def test_unknown_project_error(store, repo):
    ctx = _make_ctx(store, repo)
    payload = json.loads(_run(affected_tests("HEAD~1", ctx, project="nope")))
    assert "error" in payload
    assert payload["available_projects"] == [PROJECT]


def test_unknown_base_revision_error(store, repo):
    ctx = _make_ctx(store, repo)
    payload = json.loads(_run(affected_tests("nosuchref", ctx)))
    assert "error" in payload
    assert payload["project"] == PROJECT
