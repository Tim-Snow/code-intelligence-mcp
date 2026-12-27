"""Discovery and indexing must respect the project's .gitignore rules.

Runs without Qdrant or Ollama. Requires a git binary and a tmp directory
that is not itself inside a git repository (the pytest tmp base is one).
"""

import subprocess
import threading
from types import SimpleNamespace

import pytest

from code_intelligence.discovery import discover_file, discover_files
from code_intelligence.embedding import EmbeddedChunk
from code_intelligence.indexing import index_file
from code_intelligence.reconcile import reconcile_project
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.watcher import ProjectWatcher

PROJECT = "gitignore-project"


def git(root, *args):
    subprocess.run(["git", *args], cwd=str(root), check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "test@example.com")
    git(root, "config", "user.name", "test")
    return root


def discovered(root):
    return {f.relative_path for f in discover_files(root)}


class FakeEmbedder:
    model = "fake"

    def embed_chunks(self, chunks):
        return [EmbeddedChunk(chunk=chunk, vector=[1.0]) for chunk in chunks]


class MemoryVectorStore:
    def __init__(self):
        self.files = {}

    def replace_file(self, _project, path, embedded):
        self.files[path] = [(path, item.chunk.symbol_id, item.chunk.source) for item in embedded]

    def delete_file(self, _project, path):
        self.files.pop(path, None)

    def file_records(self, _project):
        return [row for rows in self.files.values() for row in rows]

    def count(self):
        return len(self.file_records(PROJECT))

    def reset(self):
        self.files.clear()


def reconcile(repo, index_path, vector, lexical):
    return reconcile_project(
        PROJECT,
        repo,
        index_path,
        vector,
        lexical,
        FakeEmbedder(),
        1,
    )


def make_watcher(repo, index_path, vector, lexical):
    runtime = SimpleNamespace(
        root=repo,
        index_path=index_path,
        excluded_dirs=frozenset(),
        vector_store=vector,
        lexical_store=lexical,
        index_lock=threading.RLock(),
        metrics_lock=threading.Lock(),
        indexed_files_total=0,
        indexed_chunks_total=0,
    )
    state = SimpleNamespace(
        projects={PROJECT: runtime},
        embedder=FakeEmbedder(),
        lock=threading.RLock(),
    )
    watcher = ProjectWatcher(state, max_workers=1)
    watcher.watched_projects.add(PROJECT)
    return watcher


def test_discover_files_respects_gitignore(repo):
    (repo / "keep.py").write_text("def keep(): pass\n")
    (repo / "ignored.py").write_text("def ignored(): pass\n")
    (repo / "drop.gen.py").write_text("def drop(): pass\n")
    (repo / "keep.gen.py").write_text("def keepgen(): pass\n")
    (repo / "gen").mkdir()
    (repo / "gen" / "out.py").write_text("def out(): pass\n")
    (repo / ".gitignore").write_text("ignored.py\ngen/\n*.gen.py\n!keep.gen.py\n")

    assert discovered(repo) == {"keep.py", "keep.gen.py"}


def test_nested_gitignore_is_respected(repo):
    (repo / "sub").mkdir()
    (repo / "sub" / "public.md").write_text("doc\n")
    (repo / "sub" / "secret.md").write_text("secret\n")
    (repo / "sub" / ".gitignore").write_text("secret.md\n")

    assert discovered(repo) == {"sub/public.md"}


def test_project_subdirectory_of_a_repo(repo):
    (repo / "anchor.txt").write_text("anchor\n")
    git(repo, "add", "anchor.txt")
    git(repo, "commit", "-q", "-m", "anchor")
    sub = repo / "proj"
    sub.mkdir()
    (sub / "inner.py").write_text("def inner(): pass\n")
    (sub / "skipped.py").write_text("def skipped(): pass\n")
    (sub / ".gitignore").write_text("skipped.py\n")

    assert discovered(sub) == {"inner.py"}


def test_discover_file_respects_gitignore(repo):
    (repo / "ignored.py").write_text("def x(): pass\n")
    (repo / "ok.py").write_text("def x(): pass\n")
    (repo / ".gitignore").write_text("ignored.py\n")

    assert discover_file(repo, repo / "ignored.py") is None
    assert discover_file(repo, repo / "ok.py").relative_path == "ok.py"


def test_tracked_file_matching_pattern_is_still_indexed(repo):
    (repo / "legacy.py").write_text("def legacy(): pass\n")
    git(repo, "add", "legacy.py")
    git(repo, "commit", "-q", "-m", "legacy")
    # The pattern appears after the file was tracked; git keeps tracking it.
    (repo / ".gitignore").write_text("legacy.py\n")

    assert discover_file(repo, repo / "legacy.py").relative_path == "legacy.py"


def test_directory_without_git_falls_back_to_excluded_dirs(tmp_path):
    root = tmp_path / "plain"
    root.mkdir()
    (root / "a.py").write_text("def a(): pass\n")
    (root / "b.py").write_text("def b(): pass\n")
    # Without a repository this file has no effect on discovery.
    (root / ".gitignore").write_text("b.py\n")

    assert discovered(root) == {"a.py", "b.py"}


def test_reconcile_removes_files_that_become_gitignored(repo, tmp_path):
    index_path = tmp_path / "index"
    vector = MemoryVectorStore()
    lexical = LexicalStore(index_path / "lexical.db")
    try:
        (repo / "doc.md").write_text("# doc\n")
        reconcile(repo, index_path, vector, lexical)
        assert "doc.md" in vector.files

        (repo / ".gitignore").write_text("doc.md\n")
        report = reconcile(repo, index_path, vector, lexical)

        assert "doc.md" in report.orphaned
        assert "doc.md" not in vector.files
        assert lexical.file_hash(PROJECT, "doc.md") is None
    finally:
        lexical.close()


def test_watcher_never_indexes_gitignored_files(repo, tmp_path):
    index_path = tmp_path / "index"
    vector = MemoryVectorStore()
    lexical = LexicalStore(index_path / "lexical.db")
    watcher = make_watcher(repo, index_path, vector, lexical)
    try:
        (repo / "gen").mkdir()
        (repo / "gen" / "out.py").write_text("def out(): pass\n")
        (repo / ".gitignore").write_text("gen/\n")

        # A file event for an ignored file is dropped before indexing.
        watcher._process_file(PROJECT, "gen/out.py")
        assert set(watcher.pending) == set()
        assert vector.files == {}

        # A pre-existing index entry is reconciled away via the tree path.
        index_file(
            PROJECT,
            repo / "gen" / "out.py",
            "gen/out.py",
            "python",
            FakeEmbedder(),
            vector,
            lexical,
        )
        assert "gen/out.py" in vector.files
        watcher._process_file(PROJECT, "gen")
        assert set(watcher.pending) == {(PROJECT, "gen/out.py")}
        watcher._process_file(PROJECT, "gen/out.py")
        assert "gen/out.py" not in vector.files
        assert lexical.file_hash(PROJECT, "gen/out.py") is None
    finally:
        lexical.close()
        watcher.executor.shutdown()
