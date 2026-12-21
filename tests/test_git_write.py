"""Tests for the write-side git operations (stage, commit, checkout,
restore).

Covers the gitops functions on a real repository and the MCP handler
gating on ``git_write_enabled``. Runs without Qdrant/Ollama.
"""

import asyncio
import json
import subprocess
import threading
from types import SimpleNamespace

import pytest

from code_intelligence import git as gitops
from code_intelligence.git import GitError
from code_intelligence.tools import git as git_handlers


def _run(root, *args):
    subprocess.run(
        ["git", *args], cwd=str(root), check=True, capture_output=True
    )


@pytest.fixture
def repo(tmp_path):
    """A one-commit repo with a dirty worktree: a.py modified (unstaged),
    d.py staged (added), u.py untracked."""
    root = tmp_path / "repo"
    root.mkdir()
    _run(root, "init", "-q", "-b", "main")
    _run(root, "config", "user.name", "Test User")
    _run(root, "config", "user.email", "test@example.com")

    (root / "a.py").write_text("def one():\n    return 1\n")
    _run(root, "add", "-A")
    _run(root, "commit", "-q", "-m", "initial commit")

    (root / "a.py").write_text("def one():\n    return 99\n")
    (root / "d.py").write_text("def four():\n    return 4\n")
    _run(root, "add", "d.py")
    (root / "u.py").write_text("def five():\n    return 5\n")
    return root


# --- ops-level tests -------------------------------------------------------


def test_stage_paths(repo):
    result = gitops.stage(repo, paths=["d.py", "u.py"])
    by_path = {f["path"]: f["status"] for f in result["files"]}
    assert by_path["d.py"].strip() == "A"
    assert by_path["u.py"].strip() == "A"
    # a.py was not staged, so it stays unstaged.
    assert by_path["a.py"] == " M"
    assert result["counts"]["staged"] == 2


def test_stage_all(repo):
    result = gitops.stage(repo, all=True)
    by_path = {f["path"]: f["status"] for f in result["files"]}
    assert by_path["a.py"].strip() == "M"
    assert by_path["u.py"].strip() == "A"
    assert result["counts"]["unstaged"] == 0
    assert result["counts"]["untracked"] == 0


def test_stage_requires_target(repo):
    with pytest.raises(GitError, match="paths"):
        gitops.stage(repo)


def test_stage_rejects_traversal(repo):
    with pytest.raises(GitError, match="relative"):
        gitops.stage(repo, paths=["../outside.py"])


def test_commit_empty_raises(repo):
    _run(repo, "reset", "-q", "d.py")
    with pytest.raises(GitError, match="No staged changes"):
        gitops.commit(repo, "feat: nothing staged")


def test_commit_rejects_empty_message(repo):
    with pytest.raises(GitError, match="must not be empty"):
        gitops.commit(repo, "   ")


def test_commit_creates(repo):
    result = gitops.commit(repo, "feat: add d.py")
    assert result["subject"] == "feat: add d.py"
    assert result["files_changed"] == 1
    assert result["files"][0]["path"] == "d.py"
    # Only d.py was committed; a.py and u.py stay dirty.
    after = gitops.status(repo)
    by_path = {f["path"]: f["status"] for f in after["files"]}
    assert by_path == {"a.py": " M", "u.py": "??"}


def test_restore_discards_worktree_changes(repo):
    result = gitops.restore(repo, paths=["a.py"])
    by_path = {f["path"]: f["status"] for f in result["files"]}
    # a.py is back to its committed version, so it drops out of the status.
    assert "a.py" not in by_path
    assert result["counts"]["unstaged"] == 0
    # The staged d.py and the untracked u.py are untouched.
    assert result["counts"]["staged"] == 1
    assert result["counts"]["untracked"] == 1


def test_restore_keeps_staged_version(repo):
    _run(repo, "add", "a.py")
    (repo / "a.py").write_text("def one():\n    return 100\n")
    result = gitops.restore(repo, paths=["a.py"])
    assert (repo / "a.py").read_text() == "def one():\n    return 99\n"
    by_path = {f["path"]: f["status"] for f in result["files"]}
    # Only the staged version remains as a change.
    assert by_path["a.py"] == "M "


def test_restore_requires_paths(repo):
    with pytest.raises(GitError, match="paths"):
        gitops.restore(repo, paths=[])


def test_restore_rejects_traversal(repo):
    with pytest.raises(GitError, match="relative"):
        gitops.restore(repo, paths=["../outside.py"])


def test_checkout_creates_branch(repo):
    result = gitops.checkout(repo, "feature/x", create=True)
    assert result["branch"] == "feature/x"
    assert result["commit"]
    status = gitops.status(repo)
    assert status["branch"] == "feature/x"
    # Creating a branch keeps the worktree changes.
    assert status["counts"]["staged"] == 1


def test_checkout_existing_branch(repo):
    _run(repo, "branch", "older", "HEAD")
    _run(repo, "commit", "-q", "--allow-empty", "-m", "later")
    result = gitops.checkout(repo, "older")
    assert result["branch"] == "older"
    assert result["commit"] != ""


def test_checkout_unknown_ref_rejected(repo):
    with pytest.raises(GitError, match="Unknown git revision"):
        gitops.checkout(repo, "no-such-branch")


def test_checkout_dashed_ref_rejected(repo):
    with pytest.raises(GitError, match="Invalid branch"):
        gitops.checkout(repo, "-B")


# --- handler tests ----------------------------------------------------------


def _make_state(root, write_enabled: bool) -> SimpleNamespace:
    runtime = SimpleNamespace(name="proj", root=root)
    return SimpleNamespace(
        lock=threading.RLock(),
        projects={"proj": runtime},
        git_timeout=30,
        git_write_enabled=write_enabled,
    )


def _call(handler, state, **kwargs) -> dict:
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    payload = asyncio.run(handler(ctx, **kwargs))
    return json.loads(payload)


def test_handler_write_disabled(repo):
    state = _make_state(repo, write_enabled=False)
    result = _call(git_handlers.git_stage, state, all=True)
    assert "disabled" in result["error"]
    assert "git.write.enabled" in result["error"]


def test_handler_stage_enabled(repo):
    state = _make_state(repo, write_enabled=True)
    result = _call(git_handlers.git_stage, state, paths=["d.py"])
    assert result["project"] == "proj"
    by_path = {f["path"]: f["status"] for f in result["files"]}
    assert by_path["d.py"].strip() == "A"


def test_handler_commit_enabled(repo):
    state = _make_state(repo, write_enabled=True)
    staged = _call(git_handlers.git_stage, state, paths=["d.py"])
    assert staged["counts"]["staged"] == 1
    result = _call(git_handlers.git_commit, state, message="feat: add d.py")
    assert result["subject"] == "feat: add d.py"
    assert result["files"][0]["path"] == "d.py"


def test_handler_restore_enabled(repo):
    state = _make_state(repo, write_enabled=True)
    result = _call(git_handlers.git_restore, state, paths=["a.py"])
    assert result["project"] == "proj"
    by_path = {f["path"]: f["status"] for f in result["files"]}
    assert "a.py" not in by_path


def test_handler_checkout_enabled(repo):
    state = _make_state(repo, write_enabled=True)
    result = _call(git_handlers.git_checkout, state, ref="feature", create=True)
    assert result["branch"] == "feature"
    assert result["commit"]


def test_handler_unknown_project(repo):
    state = _make_state(repo, write_enabled=True)
    result = _call(git_handlers.git_stage, state, project="nope", all=True)
    assert "Unknown project" in result["error"]