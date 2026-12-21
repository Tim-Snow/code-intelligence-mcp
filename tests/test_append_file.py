"""Tests for the scoped ``append_file`` write tool and its layer function.

Covers root-constrained path resolution, anchor verification, separator
newline handling, rejection cases, and the handler's reindex behaviour
including the IndexBusy deferral. Runs without Qdrant/Ollama: the embedder
and stores are stubbed.
"""

import asyncio
import fcntl
import json
import threading
from types import SimpleNamespace

import pytest

from code_intelligence import filesystem_tools as fstools
from code_intelligence.filesystem_tools import FilesystemError

from code_intelligence.tools.filesystem import append_file as server_append_file


@pytest.fixture
def project(tmp_path):
    """A project root with one text file, a directory and a binary file."""
    root = tmp_path / "proj"
    root.mkdir()
    (root / "notes.txt").write_text("# Title\nline two\n")
    (root / "untouched.md").write_text("# Doc\n")
    (root / "blob.bin").write_bytes(b"\x00\x01\x02")
    return root


def test_append_basic(project):
    result = fstools.append_file(project, "notes.txt", "extra line\n")
    assert result["path"] == "notes.txt"
    assert result["bytes_appended"] == len(b"extra line\n")
    assert result["separator_added"] is False
    assert (project / "notes.txt").read_text() == "# Title\nline two\nextra line\n"


def test_append_adds_separator_when_missing(project):
    (project / "notes.txt").write_text("# Title\nline two")
    result = fstools.append_file(project, "notes.txt", "extra")
    assert result["separator_added"] is True
    assert (project / "notes.txt").read_text() == "# Title\nline two\nextra"


def test_append_separator_can_be_disabled(project):
    (project / "notes.txt").write_text("abc")
    fstools.append_file(project, "notes.txt", "def", newline=False)
    assert (project / "notes.txt").read_text() == "abcdef"


def test_append_anchor_matches_end(project):
    fstools.append_file(project, "notes.txt", "third\n", anchor="line two")
    assert (project / "notes.txt").read_text() == "# Title\nline two\nthird\n"


def test_append_anchor_ignores_trailing_newlines(project):
    fstools.append_file(project, "notes.txt", "third", anchor="line two\n")
    assert (project / "notes.txt").read_text() == "# Title\nline two\nthird"


def test_append_anchor_mismatch_refuses(project):
    with pytest.raises(FilesystemError, match="Anchor does not match"):
        fstools.append_file(project, "notes.txt", "third", anchor="line one")
    assert (project / "notes.txt").read_text() == "# Title\nline two\n"


def test_append_anchor_rejects_empty_file(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "empty.txt").write_text("")
    with pytest.raises(FilesystemError, match="Anchor does not match"):
        fstools.append_file(root, "empty.txt", "text", anchor="anything")


def test_append_missing_file(project):
    with pytest.raises(FilesystemError, match="No such file"):
        fstools.append_file(project, "missing.txt", "text")


def test_append_directory_rejected(project):
    (project / "adir").mkdir()
    with pytest.raises(FilesystemError, match="Not a file"):
        fstools.append_file(project, "adir", "text")


def test_append_binary_rejected(project):
    with pytest.raises(FilesystemError, match="Binary file"):
        fstools.append_file(project, "blob.bin", "text")


def test_append_empty_content_rejected(project):
    with pytest.raises(FilesystemError, match="Content must not be empty"):
        fstools.append_file(project, "notes.txt", "")


def test_append_path_escape_rejected(project):
    with pytest.raises(FilesystemError, match="escapes the project root"):
        fstools.append_file(project, "../outside.txt", "text")


def _make_state(tmp_path):
    """Build a fake lifespan state with one runtime backed by stub stores."""
    root = tmp_path / "proj"
    root.mkdir()
    (root / "mod.py").write_text("def existing():\n    return 1\n")
    index_path = tmp_path / "idx"
    index_path.mkdir()

    recorded = {"pending": [], "indexed_events": []}
    vector_store = SimpleNamespace(
        replace_file=lambda project, rel, embedded: None,
    )
    lexical_store = SimpleNamespace(
        mark_pending=lambda project, rel: recorded["pending"].append((project, rel)),
        replace_file=lambda project, rel, chunks, content_hash=None: None,
        replace_file_edges=lambda project, rel, edges, imports: None,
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


def _call(state, **kwargs):
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    return json.loads(asyncio.run(server_append_file(ctx, **kwargs)))


def test_handler_appends_and_reindexes(tmp_path):
    state, recorded, root = _make_state(tmp_path)
    payload = _call(state, path="mod.py", content="\n\ndef added():\n    return 2\n")
    assert payload["project"] == "proj"
    assert payload["reindexed"] is True
    assert payload["chunks"] > 0
    assert "def added():" in (root / "mod.py").read_text()
    assert recorded["indexed_events"] == [("mod.py", payload["chunks"])]
    assert ("proj", "mod.py") in recorded["pending"]


def test_handler_anchor_mismatch_is_error(tmp_path):
    state, recorded, root = _make_state(tmp_path)
    payload = _call(state, path="mod.py", content="x", anchor="return 99")
    assert "error" in payload
    assert "Anchor does not match" in payload["error"]
    assert "return 99" not in (root / "mod.py").read_text()
    assert recorded["indexed_events"] == []


def test_handler_non_indexable_extension(tmp_path):
    state, recorded, root = _make_state(tmp_path)
    (root / "data.dat").write_text("first\n")
    payload = _call(state, path="data.dat", content="second\n")
    assert payload["reindexed"] is False
    assert "not indexable" in payload["index_note"]
    assert (root / "data.dat").read_text() == "first\nsecond\n"


def test_handler_defers_when_project_lock_held(tmp_path):
    state, recorded, root = _make_state(tmp_path)
    lock_path = state.projects["proj"].index_path / "index.lock"
    with lock_path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        payload = _call(state, path="mod.py", content="\nx = 3\n", wait=False)
    assert payload["reindexed"] is False
    assert "deferred" in payload["index_note"]
    assert "x = 3" in (root / "mod.py").read_text()


def test_handler_waits_for_project_lock(tmp_path):
    """An append blocks until a whole-project writer releases and indexes."""
    state, recorded, root = _make_state(tmp_path)
    lock_path = state.projects["proj"].index_path / "index.lock"
    held, release = threading.Event(), threading.Event()

    def hold():
        with lock_path.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held.set()
            release.wait(10)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert held.wait(5), "lock holder thread did not acquire the lock"
    releaser = threading.Timer(0.3, release.set)
    releaser.start()
    try:
        payload = _call(state, path="mod.py", content="\nx = 3\n")
    finally:
        release.set()
        holder.join(10)
        releaser.join(10)
    assert payload["reindexed"] is True
    assert payload["chunks"] > 0
    assert ("proj", "mod.py") in recorded["pending"]


def test_handler_unknown_project(tmp_path):
    state, _, _ = _make_state(tmp_path)
    payload = _call(state, project="nope", path="mod.py", content="x")
    assert "Unknown project" in payload["error"]
    assert payload["available_projects"] == ["proj"]