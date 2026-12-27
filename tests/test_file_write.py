"""Tests for the scoped ``write_file`` and ``delete_file`` write tools and
their layer functions.

Covers root-constrained path resolution, overwrite semantics, binary and
directory rejection, index removal on delete, and the handler reindex and
deindex behaviour including the IndexBusy deferral. Runs without
Qdrant/Ollama: the embedder and stores are stubbed.
"""

import asyncio
import fcntl
import json
import threading
from types import SimpleNamespace

import pytest

from code_intelligence import filesystem_tools as fstools
from code_intelligence.filesystem_tools import FilesystemError
from code_intelligence.tools.filesystem import delete_file as server_delete_file
from code_intelligence.tools.filesystem import write_file as server_write_file


@pytest.fixture
def project(tmp_path):
    """A project root with one text file, a directory and a binary file."""
    root = tmp_path / "proj"
    root.mkdir()
    (root / "notes.txt").write_text("# Title\nline two\n")
    (root / "blob.bin").write_bytes(b"\x00\x01\x02")
    (root / "adir").mkdir()
    return root


def test_write_creates_new_file(project):
    result = fstools.write_file(project, "new.py", "x = 1\n")
    assert result["path"] == "new.py"
    assert result["created"] is True
    assert result["bytes_written"] == len(b"x = 1\n")
    assert (project / "new.py").read_text() == "x = 1\n"


def test_write_creates_parent_directories(project):
    fstools.write_file(project, "nested/dir/new.txt", "hello")
    assert (project / "nested" / "dir" / "new.txt").read_text() == "hello"


def test_write_rejects_existing_without_overwrite(project):
    with pytest.raises(FilesystemError, match="File already exists"):
        fstools.write_file(project, "notes.txt", "replacement")
    assert (project / "notes.txt").read_text() == "# Title\nline two\n"


def test_write_overwrites_with_flag(project):
    result = fstools.write_file(project, "notes.txt", "fresh", overwrite=True)
    assert result["created"] is False
    assert (project / "notes.txt").read_text() == "fresh"


def test_write_allows_empty_content_truncates(project):
    result = fstools.write_file(project, "notes.txt", "", overwrite=True)
    assert result["bytes_total"] == 0
    assert (project / "notes.txt").read_text() == ""


def test_write_rejects_directory(project):
    with pytest.raises(FilesystemError, match="Not a file"):
        fstools.write_file(project, "adir", "text", overwrite=True)


def test_write_rejects_binary_target(project):
    with pytest.raises(FilesystemError, match="Binary file"):
        fstools.write_file(project, "blob.bin", "text", overwrite=True)


def test_write_path_escape_rejected(project):
    with pytest.raises(FilesystemError, match="escapes the project root"):
        fstools.write_file(project, "../outside.txt", "text")


def test_delete_removes_file(project):
    result = fstools.delete_file(project, "notes.txt")
    assert result == {"path": "notes.txt", "deleted": True}
    assert not (project / "notes.txt").exists()


def test_delete_missing_file(project):
    with pytest.raises(FilesystemError, match="No such file"):
        fstools.delete_file(project, "missing.txt")


def test_delete_rejects_directory(project):
    with pytest.raises(FilesystemError, match="Not a file"):
        fstools.delete_file(project, "adir")


def test_delete_path_escape_rejected(project):
    with pytest.raises(FilesystemError, match="escapes the project root"):
        fstools.delete_file(project, "../outside.txt")


def _make_state(tmp_path):
    """Build a fake lifespan state with one runtime backed by stub stores."""
    root = tmp_path / "proj"
    root.mkdir()
    (root / "mod.py").write_text("def existing():\n    return 1\n")
    index_path = tmp_path / "idx"
    index_path.mkdir()

    recorded = {"pending": [], "indexed_events": [], "removed": []}
    vector_store = SimpleNamespace(
        replace_file=lambda project, rel, embedded: None,
        delete_file=lambda project, rel: recorded["removed"].append(("vector", rel)),
    )
    lexical_store = SimpleNamespace(
        mark_pending=lambda project, rel: recorded["pending"].append((project, rel)),
        replace_file=lambda project, rel, chunks, content_hash=None: None,
        replace_file_edges=lambda project, rel, edges, imports: None,
        delete_file=lambda project, rel: recorded["removed"].append(("lexical", rel)),
    )
    runtime = SimpleNamespace(
        name="proj",
        root=root,
        index_path=index_path,
        excluded_dirs=frozenset(),
        index_lock=threading.RLock(),
        vector_store=vector_store,
        lexical_store=lexical_store,
        on_indexed=lambda rel, count: recorded["indexed_events"].append((rel, count)),
    )
    state = SimpleNamespace(
        lock=threading.RLock(),
        projects={"proj": runtime},
        embedder=SimpleNamespace(
            embed_chunks=lambda chunks: [(chunk, [0.1] * 4) for chunk in chunks]
        ),
    )
    return state, recorded, root


def _call(handler, state, **kwargs):
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    return json.loads(asyncio.run(handler(ctx, **kwargs)))


def test_handler_write_creates_and_reindexes(tmp_path):
    state, recorded, root = _make_state(tmp_path)
    payload = _call(server_write_file, state, path="added.py", content="def new():\n    return 2\n")
    assert payload["project"] == "proj"
    assert payload["created"] is True
    assert payload["reindexed"] is True
    assert payload["chunks"] > 0
    assert (root / "added.py").exists()
    assert recorded["indexed_events"] == [("added.py", payload["chunks"])]
    assert ("proj", "added.py") in recorded["pending"]


def test_handler_write_existing_is_error(tmp_path):
    state, _, root = _make_state(tmp_path)
    payload = _call(server_write_file, state, path="mod.py", content="x = 0\n")
    assert "error" in payload
    assert "File already exists" in payload["error"]
    assert "def existing()" in (root / "mod.py").read_text()


def test_handler_write_overwrite_reindexes(tmp_path):
    state, recorded, root = _make_state(tmp_path)
    payload = _call(
        server_write_file,
        state,
        path="mod.py",
        content="def other():\n    return 3\n",
        overwrite=True,
    )
    assert payload["created"] is False
    assert payload["reindexed"] is True
    assert "def other():" in (root / "mod.py").read_text()


def test_handler_write_non_indexable_extension(tmp_path):
    state, _, root = _make_state(tmp_path)
    payload = _call(server_write_file, state, path="data.dat", content="raw")
    assert payload["reindexed"] is False
    assert "not indexable" in payload["index_note"]
    assert (root / "data.dat").read_text() == "raw"


def _hold_project_lock(state, *, held: threading.Event, release: threading.Event):
    """Hold the exclusive project lock from a thread until released."""
    lock_path = state.projects["proj"].index_path / "index.lock"

    def hold():
        with lock_path.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held.set()
            release.wait(10)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert held.wait(5), "lock holder thread did not acquire the lock"
    return thread


def test_handler_write_defers_when_project_lock_held(tmp_path):
    state, _, root = _make_state(tmp_path)
    lock_path = state.projects["proj"].index_path / "index.lock"
    with lock_path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        payload = _call(server_write_file, state, path="added.py", content="x = 1\n", wait=False)
    assert payload["reindexed"] is False
    assert "deferred" in payload["index_note"]
    assert (root / "added.py").exists()


def test_handler_write_waits_for_project_lock(tmp_path):
    """A write blocks until a whole-project writer releases and is indexed."""
    state, recorded, root = _make_state(tmp_path)
    held, release = threading.Event(), threading.Event()
    holder = _hold_project_lock(state, held=held, release=release)
    releaser = threading.Timer(0.3, release.set)
    releaser.start()
    try:
        payload = _call(
            server_write_file, state, path="added.py", content="def new():\n    return 2\n"
        )
    finally:
        release.set()
        holder.join(10)
        releaser.join(10)
    assert payload["reindexed"] is True
    assert payload["chunks"] > 0
    assert (root / "added.py").exists()
    assert ("proj", "added.py") in recorded["pending"]


def test_handler_write_wait_timeout_defers(tmp_path):
    """The bounded wait expires and the deferral note reports it."""
    state, _, root = _make_state(tmp_path)
    held, release = threading.Event(), threading.Event()
    holder = _hold_project_lock(state, held=held, release=release)
    try:
        payload = _call(
            server_write_file,
            state,
            path="added.py",
            content="x = 1\n",
            timeout=0.2,
        )
    finally:
        release.set()
        holder.join(10)
    assert payload["reindexed"] is False
    assert "deferred" in payload["index_note"]
    assert "waiting 0.2s" in payload["index_note"]
    assert (root / "added.py").exists()


def test_handler_delete_removes_from_both_indexes(tmp_path):
    state, recorded, root = _make_state(tmp_path)
    payload = _call(server_delete_file, state, path="mod.py")
    assert payload["project"] == "proj"
    assert payload["deleted"] is True
    assert payload["deindexed"] is True
    assert not (root / "mod.py").exists()
    assert ("vector", "mod.py") in recorded["removed"]
    assert ("lexical", "mod.py") in recorded["removed"]
    assert ("proj", "mod.py") in recorded["pending"]


def test_handler_delete_missing_is_error(tmp_path):
    state, recorded, _ = _make_state(tmp_path)
    payload = _call(server_delete_file, state, path="missing.py")
    assert "error" in payload
    assert "No such file" in payload["error"]
    assert recorded["removed"] == []


def test_handler_delete_defers_when_project_lock_held(tmp_path):
    state, recorded, root = _make_state(tmp_path)
    lock_path = state.projects["proj"].index_path / "index.lock"
    with lock_path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        payload = _call(server_delete_file, state, path="mod.py", wait=False)
    assert payload["deindexed"] is False
    assert "deferred" in payload["index_note"]
    assert not (root / "mod.py").exists()


def test_handler_delete_waits_for_project_lock(tmp_path):
    """A delete blocks until a whole-project writer releases and removes."""
    state, recorded, root = _make_state(tmp_path)
    held, release = threading.Event(), threading.Event()
    holder = _hold_project_lock(state, held=held, release=release)
    releaser = threading.Timer(0.3, release.set)
    releaser.start()
    try:
        payload = _call(server_delete_file, state, path="mod.py")
    finally:
        release.set()
        holder.join(10)
        releaser.join(10)
    assert payload["deindexed"] is True
    assert not (root / "mod.py").exists()
    assert ("vector", "mod.py") in recorded["removed"]
    assert ("lexical", "mod.py") in recorded["removed"]


def test_handler_unknown_project(tmp_path):
    state, _, _ = _make_state(tmp_path)
    payload = _call(server_write_file, state, project="nope", path="x.py", content="x")
    assert "Unknown project" in payload["error"]
    assert payload["available_projects"] == ["proj"]
