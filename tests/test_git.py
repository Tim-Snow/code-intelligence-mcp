"""Unit tests for the read-only git intelligence queries. Runs without Qdrant/Ollama."""

import subprocess

import pytest

from code_intelligence import git as gitops
from code_intelligence.git import GitError
from code_intelligence.git_changeset import commit_message


def _run(root, *args):
    subprocess.run(
        ["git", *args], cwd=str(root), check=True, capture_output=True
    )


@pytest.fixture
def repo(tmp_path):
    """A three-commit repo with a dirty worktree.

    commit 1 (HEAD~2): a.py created (2 lines).
    commit 2 (HEAD~1): a.py line 2 changed, b.py added.
    commit 3 (HEAD):   b.py renamed to c.py and tweaked.

    Worktree vs HEAD: a.py modified (unstaged), c.py deleted (unstaged),
    d.py added (staged), u.py untracked.
    """
    root = tmp_path / "repo"
    root.mkdir()
    _run(root, "init", "-q", "-b", "main")
    _run(root, "config", "user.name", "Test User")
    _run(root, "config", "user.email", "test@example.com")

    (root / "a.py").write_text("def one():\n    return 1\n")
    _run(root, "add", "-A")
    _run(root, "commit", "-q", "-m", "initial commit")

    (root / "a.py").write_text("def one():\n    return 2\n")
    (root / "b.py").write_text("def two():\n    value = 2\n    return value\n")
    _run(root, "add", "-A")
    _run(root, "commit", "-q", "-m", "second commit")

    (root / "b.py").rename(root / "c.py")
    (root / "c.py").write_text("def two():\n    value = 3\n    return value\n")
    _run(root, "add", "-A")
    _run(root, "commit", "-q", "-m", "rename and tweak")

    (root / "a.py").write_text("def one():\n    return 99\n")
    (root / "c.py").unlink()
    (root / "d.py").write_text("def four():\n    return 4\n")
    _run(root, "add", "d.py")
    (root / "u.py").write_text("def five():\n    return 5\n")
    return root


def test_status(repo):
    result = gitops.status(repo)
    assert result["branch"] == "main"
    by_path = {f["path"]: f["status"] for f in result["files"]}
    assert by_path["a.py"] == " M"
    assert by_path["d.py"] == "A "
    assert by_path["c.py"] == " D"
    assert by_path["u.py"] == "??"
    assert result["counts"] == {"staged": 1, "unstaged": 2, "untracked": 1}


def test_status_excludes_untracked(repo):
    result = gitops.status(repo, untracked=False)
    assert all(f["status"] != "??" for f in result["files"])
    assert result["counts"]["untracked"] == 0


def test_status_rename_paths_are_unquoted(repo):
    """A staged rename reports both sides without porcelain quoting.

    Uses a clean sub-repo: rename detection needs the rename to be the
    only change so git pairs the delete/add into an R entry.
    """
    plain = repo.parent / "plain-rename"
    plain.mkdir()
    _run(plain, "init", "-q", "-b", "main")
    _run(plain, "config", "user.name", "Test User")
    _run(plain, "config", "user.email", "test@example.com")
    (plain / "keep.py").write_text("k = 1\n")
    (plain / "old.py").write_text("o = 1\n")
    _run(plain, "add", "-A")
    _run(plain, "commit", "-qm", "base")
    (plain / "old.py").rename(plain / "renamed.py")
    _run(plain, "add", "-A")

    result = gitops.status(plain)
    rename = next(f for f in result["files"] if f["old_path"])
    assert rename["path"] == "renamed.py"
    assert rename["old_path"] == "old.py"
    # No stray quote characters survive on either side.
    for field in ("path", "old_path"):
        assert '"' not in rename[field]


def test_status_quoted_rename_with_special_characters(repo):
    """Git quotes rename paths containing special characters; both sides
    must arrive unquoted."""
    weird = repo.parent / "weird-rename"
    weird.mkdir()
    _run(weird, "init", "-q", "-b", "main")
    _run(weird, "config", "user.name", "Test User")
    _run(weird, "config", "user.email", "test@example.com")
    (weird / "w eird (1).py").write_text("x = 1\n")
    (weird / "w eird (2).py").write_text("x = 1\n")
    _run(weird, "add", "-A")
    _run(weird, "commit", "-qm", "pair")
    _run(weird, "mv", "w eird (1).py", "n eird (1).py")

    result = gitops.status(weird)
    rename = next(f for f in result["files"] if f["old_path"])
    assert rename["path"] == "n eird (1).py"
    assert rename["old_path"] == "w eird (1).py"


def test_diff_worktree(repo):
    result = gitops.diff(repo)
    assert "return 99" in result["diff"]
    assert result["staged"] is False


def test_diff_staged(repo):
    result = gitops.diff(repo, staged=True)
    assert "def four" in result["diff"]
    assert "return 99" not in result["diff"]
    assert result["staged"] is True


def test_diff_base(repo):
    result = gitops.diff(repo, base="HEAD~1", file_path="a.py")
    assert "return 2" in result["diff"]
    assert "return 99" in result["diff"]
    assert result["staged"] is False


def test_diff_staged_and_base_rejected(repo):
    with pytest.raises(GitError, match="mutually exclusive"):
        gitops.diff(repo, staged=True, base="HEAD")


def test_diff_truncation(repo):
    full = gitops.diff(repo)
    assert full["truncated"] is False
    capped = gitops.diff(repo, max_chars=40)
    assert capped["truncated"] is True
    assert len(capped["diff"]) == 40


def test_log(repo):
    result = gitops.log(repo)
    subjects = [c["subject"] for c in result["commits"]]
    assert subjects == ["rename and tweak", "second commit", "initial commit"]
    assert result["commits"][0]["author"] == "Test User"
    assert result["commits"][0]["email"] == "test@example.com"
    assert len(result["commits"][0]["parents"]) == 1
    assert result["commits"][-1]["parents"] == []


def test_log_file_filter(repo):
    result = gitops.log(repo, file_path="a.py")
    assert [c["subject"] for c in result["commits"]] == [
        "second commit",
        "initial commit",
    ]


def test_log_limit(repo):
    result = gitops.log(repo, n=1)
    assert len(result["commits"]) == 1


def test_blame(repo):
    result = gitops.blame(repo, file_path="a.py")
    runs = result["runs"]
    assert [r["start_line"] for r in runs] == [1, 2]
    assert [r["end_line"] for r in runs] == [1, 2]
    assert runs[0]["summary"] == "initial commit"
    assert runs[1]["summary"] == "second commit"
    assert runs[0]["author"] == "Test User"


def test_blame_repeated_commit_runs(repo):
    """A commit recurring after another commit keeps author/date/summary."""
    (repo / "a.py").write_text(
        "def one():\n    a = 1\n    b = 2\n    c = 3\n    return a + b + c\n"
    )
    _run(repo, "add", "-A")
    _run(repo, "commit", "-q", "-m", "five lines")
    lines = (repo / "a.py").read_text().splitlines(keepends=True)
    lines[2] = "    b = 99\n"
    (repo / "a.py").write_text("".join(lines))
    _run(repo, "add", "-A")
    _run(repo, "commit", "-q", "-m", "change middle line")
    result = gitops.blame(repo, file_path="a.py")
    runs = result["runs"]
    # Line 1 predates the "five lines" commit (same content), so blame
    # attributes it to the initial commit. "Five lines" therefore appears
    # in two separate, non-adjacent runs.
    assert [(r["start_line"], r["end_line"]) for r in runs] == [
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 5),
    ]
    first = runs[1]
    repeated = runs[3]
    assert repeated["commit"] == first["commit"]
    assert first["author"] == "Test User"
    assert first["date"] is not None
    assert repeated["summary"] == "five lines"
    assert repeated["author"] == first["author"]
    assert repeated["date"] == first["date"]


def test_blame_range(repo):
    result = gitops.blame(repo, file_path="a.py", start_line=2, end_line=2)
    assert len(result["runs"]) == 1
    assert result["runs"][0]["start_line"] == 2


def test_blame_invalid_range(repo):
    with pytest.raises(GitError, match="start_line and end_line"):
        gitops.blame(repo, file_path="a.py", start_line=1)


def test_blame_missing_file(repo):
    with pytest.raises(GitError):
        gitops.blame(repo, file_path="nope.py")


def test_show_content_at_revision(repo):
    result = gitops.show(repo, file_path="a.py", revision="HEAD~2")
    assert result["content"] == "def one():\n    return 1\n"
    assert result["total_lines"] == 2
    assert result["binary"] is False
    assert result["truncated"] is False
    # HEAD carries the changed line; the worktree modification is not read.
    head = gitops.show(repo, file_path="a.py")
    assert "return 2" in head["content"]
    assert "return 99" not in head["content"]


def test_show_line_range(repo):
    result = gitops.show(repo, file_path="a.py", start_line=2, end_line=2)
    assert result["content"] == "    return 2\n"
    assert result["total_lines"] == 2
    assert result["start_line"] == 2
    assert result["end_line"] == 2


def test_show_range_must_be_paired(repo):
    with pytest.raises(GitError, match="start_line and end_line"):
        gitops.show(repo, file_path="a.py", start_line=1)
    with pytest.raises(GitError, match="1 <= start_line"):
        gitops.show(repo, file_path="a.py", start_line=2, end_line=1)


def test_show_truncation(repo):
    capped = gitops.show(repo, file_path="b.py", revision="HEAD~1", max_chars=40)
    assert capped["truncated"] is True
    assert len(capped["content"]) == 40


def test_show_binary_blob(repo):
    (repo / "blob.bin").write_bytes(b"\x00\x01binary\x00")
    _run(repo, "add", "blob.bin")
    _run(repo, "commit", "-q", "-m", "add blob")
    result = gitops.show(repo, file_path="blob.bin")
    assert result["binary"] is True
    assert result["content"] == ""
    assert result["total_lines"] == 1


def test_show_missing_file_or_ref(repo):
    with pytest.raises(GitError):
        gitops.show(repo, file_path="nope.py")
    with pytest.raises(GitError, match="Unknown git revision"):
        gitops.show(repo, file_path="a.py", revision="does-not-exist")


def test_changed_files_worktree(repo):
    result = gitops.changed_files(repo, base="HEAD")
    codes = {f["path"]: f["status"] for f in result["files"]}
    assert codes == {"a.py": "M", "c.py": "D", "d.py": "A"}
    # u.py is untracked, so it is not part of the index comparison.
    assert "u.py" not in codes


def test_changed_files_between(repo):
    result = gitops.changed_files(repo, base="HEAD~1", head="HEAD")
    files = {f["path"]: f for f in result["files"]}
    assert set(files) == {"c.py"}
    assert files["c.py"]["status"] == "R"
    assert files["c.py"]["old_path"] == "b.py"


def test_changed_files_bad_ref(repo):
    with pytest.raises(GitError, match="Unknown git revision"):
        gitops.changed_files(repo, base="no-such-branch")


def test_commit_summary(repo):
    result = gitops.commit_summary(repo, revision="HEAD~1")
    assert result["subject"] == "second commit"
    assert result["author"] == "Test User"
    assert result["files_changed"] == 2
    assert result["insertions"] == 4
    assert result["deletions"] == 1
    by_path = {f["path"]: f for f in result["files"]}
    assert by_path["a.py"] == {"path": "a.py", "insertions": 1, "deletions": 1}
    assert by_path["b.py"] == {"path": "b.py", "insertions": 3, "deletions": 0}


def test_commit_summary_root(repo):
    result = gitops.commit_summary(repo, revision="HEAD~2")
    assert result["subject"] == "initial commit"
    assert result["files_changed"] == 1
    assert result["insertions"] == 2


def test_commit_summary_body(repo):
    (repo / "note.txt").write_text("note\n")
    _run(repo, "add", "note.txt")
    _run(repo, "commit", "-q", "-m", "add note", "-m", "second paragraph")
    result = gitops.commit_summary(repo, revision="HEAD")
    assert result["subject"] == "add note"
    assert result["body"].strip() == "second paragraph"


def test_branch_context(repo):
    result = gitops.branch_context(repo)
    assert result["branch"] == "main"
    assert result["upstream"] is None
    assert "main" in [b["name"] for b in result["branches"]]
    assert result["recent_commits"][0]["subject"] == "rename and tweak"


def test_branch_context_upstream(repo):
    _run(repo, "branch", "tracking", "HEAD~2")
    _run(repo, "remote", "add", "origin", "/tmp/nonexistent-origin")
    _run(repo, "symbolic-ref", "refs/remotes/origin/tracking", "refs/heads/tracking")
    _run(repo, "config", "branch.main.remote", "origin")
    _run(repo, "config", "branch.main.merge", "refs/heads/tracking")
    result = gitops.branch_context(repo)
    assert result["upstream"] == "origin/tracking"
    assert result["ahead"] == 2
    assert result["behind"] == 0
    main = next(b for b in result["branches"] if b["name"] == "main")
    assert main["upstream"] == "origin/tracking"
    assert main["ahead"] == 2


def _set_upstream(repo, at):
    """Point branch.main at a fake origin/tracking ref created at ``at``."""
    _run(repo, "branch", "-f", "tracking", at)
    _run(repo, "remote", "add", "origin", "/tmp/nonexistent-origin")
    _run(repo, "symbolic-ref", "refs/remotes/origin/tracking", "refs/heads/tracking")
    _run(repo, "config", "branch.main.remote", "origin")
    _run(repo, "config", "branch.main.merge", "refs/heads/tracking")


def test_status_upstream_ahead(repo):
    _set_upstream(repo, "HEAD~2")
    result = gitops.status(repo)
    assert result["upstream"] == "origin/tracking"
    assert result["ahead"] == 2
    assert result["behind"] == 0


def test_status_upstream_behind(repo):
    _set_upstream(repo, "HEAD")
    _run(repo, "checkout", "-q", "tracking")
    (repo / "e.py").write_text("five = 5\n")
    _run(repo, "add", "e.py")
    _run(repo, "commit", "-q", "-m", "upstream extra commit")
    _run(repo, "checkout", "-q", "main")
    result = gitops.status(repo)
    assert result["ahead"] == 0
    assert result["behind"] == 1


def test_branch_context_upstream_behind(repo):
    _set_upstream(repo, "HEAD")
    _run(repo, "checkout", "-q", "tracking")
    (repo / "e.py").write_text("five = 5\n")
    _run(repo, "add", "e.py")
    _run(repo, "commit", "-q", "-m", "upstream extra commit")
    _run(repo, "checkout", "-q", "main")
    result = gitops.branch_context(repo)
    assert result["upstream"] == "origin/tracking"
    assert result["ahead"] == 0
    assert result["behind"] == 1
    main = next(b for b in result["branches"] if b["name"] == "main")
    assert main["ahead"] == 0
    assert main["behind"] == 1


def test_path_traversal_rejected(repo):
    with pytest.raises(GitError, match="relative"):
        gitops.diff(repo, file_path="../outside")


def test_absolute_path_rejected(repo):
    with pytest.raises(GitError):
        gitops.blame(repo, file_path="/etc/passwd")


def test_dashed_ref_rejected(repo):
    with pytest.raises(GitError, match="Invalid git revision"):
        gitops.diff(repo, base="-u")


def test_unknown_ref_rejected(repo):
    with pytest.raises(GitError, match="Unknown git revision"):
        gitops.commit_summary(repo, revision="does-not-exist")


def test_non_repository(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(GitError, match="not a git repository"):
        gitops.status(plain)


def test_timeout_maps_to_git_error(repo, monkeypatch):
    def boom(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="git", timeout=1)

    monkeypatch.setattr(gitops.subprocess, "run", boom)
    with pytest.raises(GitError, match="timed out"):
        gitops.status(repo, timeout=1)


def test_commit_message_staged(repo):
    result = commit_message(repo)
    assert result["type"] == "feat"
    assert result["scope"] is None
    assert result["subject"] == "feat: add d.py"
    assert result["message"] == "feat: add d.py"
    assert result["files"] == [
        {"action": "add", "status": "A", "path": "d.py", "old_path": None}
    ]


def test_commit_message_worktree(repo):
    result = commit_message(repo, staged=False)
    assert result["type"] == "fix"
    assert "update a.py" in result["subject"]
    assert "remove c.py" in result["subject"]
    assert result["files"] == [
        {"action": "update", "status": "M", "path": "a.py", "old_path": None},
        {"action": "remove", "status": "D", "path": "c.py", "old_path": None},
    ]
    assert result["body"] == "- update a.py\n- remove c.py"
    assert result["message"] == result["subject"] + "\n\n" + result["body"]


def test_commit_message_base_revision(repo):
    result = commit_message(repo, staged=False, base="HEAD~1")
    assert result["type"] == "feat"
    assert result["subject"] == "feat: update a.py, remove b.py, and add d.py"
    assert {entry["path"] for entry in result["files"]} == {"a.py", "b.py", "d.py"}


def test_commit_message_empty_staged_raises(repo):
    _run(repo, "reset", "-q", "d.py")
    with pytest.raises(GitError, match="No staged changes"):
        commit_message(repo)


def test_commit_message_staged_and_base_rejected(repo):
    with pytest.raises(GitError, match="mutually exclusive"):
        commit_message(repo, base="HEAD~1")


def test_commit_message_scope_and_limit(repo):
    _run(repo, "reset", "-q", "d.py")
    (repo / "src" / "api").mkdir(parents=True)
    (repo / "src" / "api" / "one.py").write_text("one = 1\n")
    (repo / "src" / "api" / "two.py").write_text("two = 2\n")
    _run(repo, "add", "src")
    result = commit_message(repo, limit=1)
    assert result["type"] == "feat"
    assert result["scope"] == "api"
    assert result["subject"] == "feat(api): add src/api/one.py and add src/api/two.py"
    assert len(result["files"]) == 1


def test_commit_message_docs(repo):
    _run(repo, "reset", "-q", "d.py")
    (repo / "notes.md").write_text("# Notes\n")
    _run(repo, "add", "notes.md")
    result = commit_message(repo)
    assert result["type"] == "docs"
    assert result["subject"] == "docs: add notes.md"


def test_commit_message_test_files(repo):
    _run(repo, "reset", "-q", "d.py")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_one.py").write_text("def test_one():\n    assert 1 == 1\n")
    _run(repo, "add", "tests")
    result = commit_message(repo)
    assert result["type"] == "test"
    assert result["scope"] is None
    assert result["subject"] == "test: add tests/test_one.py"


def test_commit_message_config(repo):
    _run(repo, "reset", "-q", "d.py")
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n')
    _run(repo, "add", "pyproject.toml")
    result = commit_message(repo)
    assert result["type"] == "chore"
    assert result["subject"] == "chore: add pyproject.toml"


def test_commit_message_rename_refactor(repo):
    _run(repo, "reset", "-q")
    (repo / "a.py").write_text("def one():\n    return 2\n")
    (repo / "a.py").rename(repo / "z.py")
    _run(repo, "rm", "--cached", "-q", "a.py")
    _run(repo, "add", "z.py")
    result = commit_message(repo)
    assert result["type"] == "refactor"
    assert result["subject"] == "refactor: rename a.py to z.py"
    assert result["files"] == [
        {"action": "rename", "status": "R", "path": "z.py", "old_path": "a.py"}
    ]


def test_commit_message_docs_dir_code_is_behavioural(repo):
    _run(repo, "reset", "-q", "d.py")
    docs = repo / "docs"
    docs.mkdir()
    (docs / "conf.py").write_text("extensions = []\n")
    _run(repo, "add", "docs")
    _run(repo, "commit", "-q", "-m", "docs scaffold")
    (docs / "conf.py").write_text("extensions = ['myst']\n")
    (docs / "guide.md").write_text("# Guide\n")
    _run(repo, "add", "docs")
    result = commit_message(repo)
    assert result["type"] == "fix"
    assert {entry["path"] for entry in result["files"]} == {
        "docs/conf.py",
        "docs/guide.md",
    }


def test_commit_message_docs_dir_prose_stays_docs(repo):
    _run(repo, "reset", "-q", "d.py")
    (repo / "docs").mkdir()
    (repo / "docs" / "guide.md").write_text("# Guide\n")
    _run(repo, "add", "docs")
    result = commit_message(repo)
    assert result["type"] == "docs"
    assert result["subject"] == "docs: add docs/guide.md"


def test_commit_message_doc_named_module_is_source(repo):
    _run(repo, "reset", "-q", "d.py")
    (repo / "authors.py").write_text("AUTHORS = ()\n")
    _run(repo, "add", "authors.py")
    result = commit_message(repo)
    assert result["type"] == "feat"


def test_commit_message_majority_category_wins(repo):
    _run(repo, "reset", "-q", "d.py")
    workflows = repo / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "lint.yml").write_text("jobs: {}\n")
    (workflows / "test.yml").write_text("jobs: {}\n")
    (repo / "notes.md").write_text("# Notes\n")
    _run(repo, "add", ".github", "notes.md")
    result = commit_message(repo)
    assert result["type"] == "ci"