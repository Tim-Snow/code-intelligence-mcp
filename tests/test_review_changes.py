"""Tests for the review_changes MCP tool and change_review core module.

Runs without Qdrant/Ollama: the lexical store is real (SQLite), the git
repository is a temp repo built with the git binary, and only the runtime
wrapper is stubbed.
"""

import asyncio
import json
import subprocess
import threading
from types import SimpleNamespace

import pytest

from code_intelligence import server
from code_intelligence.app import AppContext
from code_intelligence.change_review import changed_line_ranges
from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.storage.lexical import LexicalStore

review_changes = server.review_changes

PROJECT = "review-project"


def _run(coro):
    """Run a coroutine to completion (review_changes is async)."""
    return asyncio.run(coro)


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


@pytest.fixture
def store(tmp_path):
    """Index core.py: helper (lines 1-2), run (lines 4-6); run calls
    helper at line 5. notes.py defines note (lines 1-2)."""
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
    db.replace_file(PROJECT, "notes.py", [_chunk("notes.py", "note", "function", 1, 2)])
    yield db
    db.close()


@pytest.fixture
def repo(tmp_path):
    """Two-commit repo.

    Commit 1: core.py (helper, run) and notes.py (note).
    Commit 2: core.py line 2 and line 6 changed (one line inside helper,
    one inside run); notes.py deleted.
    """
    root = tmp_path / "repo"
    root.mkdir()

    def run_git(*args):
        subprocess.run(["git", *args], cwd=str(root), check=True, capture_output=True)

    run_git("init", "-q", "-b", "main")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    (root / "core.py").write_text(
        "def helper():\n    return 1\n\ndef run():\n    helper()\n    return helper() + 1\n"
    )
    (root / "notes.py").write_text("def note():\n    return 2\n")
    run_git("add", "-A")
    run_git("commit", "-q", "-m", "initial")

    (root / "core.py").write_text(
        "def helper():\n    return 42\n\ndef run():\n    helper()\n    return helper() + 2\n"
    )
    (root / "notes.py").unlink()
    run_git("add", "-A")
    run_git("commit", "-q", "-m", "change helper and run, drop notes")
    return root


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


def test_changed_definitions_digest_with_impact_and_callers(store, repo):
    ctx = _make_ctx(store, repo)
    payload = json.loads(_run(review_changes("HEAD~1", ctx)))

    assert payload["project"] == PROJECT
    assert payload["counts"]["candidates"] == 2
    assert payload["truncated"] is False

    by_name = {entry["symbol_name"]: entry for entry in payload["changed_symbols"]}
    assert set(by_name) == {"helper", "run"}

    helper = by_name["helper"]
    assert helper["file_path"] == "core.py"
    assert helper["symbol_kind"] == "function"
    assert "run" in {node["symbol_name"] for node in helper["impact"]["nodes"]}
    assert helper["callers"]["count"] == 1
    assert helper["callers"]["files"] == ["core.py"]

    run = by_name["run"]
    assert run["callers"]["count"] == 0
    assert run["callers"]["files"] == []


def test_deleted_file_listed_without_digest(store, repo):
    ctx = _make_ctx(store, repo)
    payload = json.loads(_run(review_changes("HEAD~1", ctx)))

    statuses = {entry["path"]: entry["status"] for entry in payload["files"]}
    assert statuses["notes.py"] == "D"
    assert statuses["core.py"] == "M"
    assert all(entry["file_path"] != "notes.py" for entry in payload["changed_symbols"])


def test_worktree_changes_against_head(store, repo):
    (repo / "core.py").write_text(
        "def helper():\n    return 99\n\ndef run():\n    helper()\n    return helper() + 2\n"
    )
    ctx = _make_ctx(store, repo)
    payload = json.loads(_run(review_changes("HEAD", ctx)))

    names = {entry["symbol_name"] for entry in payload["changed_symbols"]}
    assert names == {"helper"}
    assert payload["head"] is None


def test_max_symbols_truncation(store, repo):
    ctx = _make_ctx(store, repo)
    payload = json.loads(_run(review_changes("HEAD~1", ctx, max_symbols=1)))

    assert payload["truncated"] is True
    assert payload["counts"]["candidates"] == 2
    assert len(payload["changed_symbols"]) == 1


def test_unknown_project_error(store, repo):
    ctx = _make_ctx(store, repo)
    payload = json.loads(_run(review_changes("HEAD~1", ctx, project="nope")))
    assert "error" in payload
    assert payload["available_projects"] == [PROJECT]


def test_unknown_base_revision_error(store, repo):
    ctx = _make_ctx(store, repo)
    payload = json.loads(_run(review_changes("nosuchref", ctx)))
    assert "error" in payload
    assert payload["project"] == PROJECT


def test_changed_line_ranges_parses_hunks_ignores_body_markers():
    diff = (
        "diff --git a/x.py b/x.py\n"
        "--- a/x.py\n"
        "+++ b/x.py\n"
        "@@ -1,1 +1,1 @@\n"
        "-def a()\n"
        "+def b()\n"
        "+++ not_a_header\n"
        "@@ -5,0 +9 @@\n"
        "+new\n"
        "@@ -20,3 +30,0 @@\n"
        "-gone\n"
    )
    assert changed_line_ranges(diff) == {"x.py": [(1, 1), (9, 9)]}


def test_changed_line_ranges_deleted_file_has_no_ranges():
    diff = (
        "diff --git a/x.py b/x.py\n"
        "--- a/x.py\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n"
        "-def a()\n"
        "-    pass\n"
    )
    assert changed_line_ranges(diff) == {}
