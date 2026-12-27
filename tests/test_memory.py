"""Tests for the per-project agent memory scratchpad: the MemoryStore and
the ``memory_*`` MCP handlers. Runs without Qdrant/Ollama: the handlers
are driven with a SimpleNamespace runtime backed by a real MemoryStore in
a temporary index directory.
"""

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from code_intelligence.storage.memory import (
    MemoryError,
    MemoryStore,
)
from code_intelligence.tools.memory import memory_add as server_memory_add
from code_intelligence.tools.memory import memory_list as server_memory_list
from code_intelligence.tools.memory import memory_remove as server_memory_remove
from code_intelligence.tools.memory import memory_search as server_memory_search
from code_intelligence.tools.memory import memory_update as server_memory_update


@pytest.fixture
def store(tmp_path):
    scratch = MemoryStore(tmp_path / "indexes" / "proj" / "memory.db")
    yield scratch
    scratch.close()


# ─── MemoryStore ─────────────────────────────────────────────────────────────


def test_add_returns_stored_note(store):
    note = store.add("fact", "the deploy script lives in scripts/")
    assert note["id"] == 1
    assert note["kind"] == "fact"
    assert note["content"] == "the deploy script lives in scripts/"
    assert note["created_at"] and note["created_at"] == note["updated_at"]


def test_add_normalizes_kind_and_strips_content(store):
    note = store.add(" PROGRESS ", "  done with step one  ")
    assert note["kind"] == "progress"
    assert note["content"] == "done with step one"


def test_add_rejects_unknown_kind(store):
    with pytest.raises(MemoryError, match="kind must be one of"):
        store.add("todo", "x")


def test_add_rejects_empty_and_oversized_content(tmp_path):
    scratch = MemoryStore(tmp_path / "memory.db", max_content_chars=20)
    try:
        with pytest.raises(MemoryError, match="must not be empty"):
            scratch.add("note", "   ")
        with pytest.raises(MemoryError, match="exceeds 20 characters"):
            scratch.add("note", "x" * 21)
    finally:
        scratch.close()


def test_pruning_keeps_the_newest_notes(tmp_path):
    scratch = MemoryStore(tmp_path / "memory.db", max_notes=3)
    try:
        for i in range(5):
            scratch.add("note", f"note {i}")
        assert scratch.count() == 3
        rows, total = scratch.list_notes(limit=10)
        assert total == 3
        assert [row["content"] for row in rows] == ["note 4", "note 3", "note 2"]
    finally:
        scratch.close()


def test_list_filters_by_kind_and_is_newest_first(store):
    store.add("fact", "a fact")
    store.add("progress", "first progress")
    store.add("progress", "second progress")
    rows, total = store.list_notes(kind="progress", limit=10)
    assert total == 2
    assert [row["content"] for row in rows] == ["second progress", "first progress"]
    rows, total = store.list_notes(limit=1)
    assert total == 3
    assert [row["content"] for row in rows] == ["second progress"]


def test_list_rejects_unknown_kind(store):
    with pytest.raises(MemoryError, match="kind must be one of"):
        store.list_notes(kind="secret", limit=5)


def test_search_is_case_insensitive_and_escapes_wildcards(store):
    store.add("fact", "Qdrant runs standalone")
    store.add("fact", "100% coverage")
    store.add("note", "unrelated")
    rows, total = store.search("qdrant", limit=10)
    assert total == 1
    assert rows[0]["content"] == "Qdrant runs standalone"
    rows, total = store.search("100%", limit=10)
    assert total == 1  # literal %, not a wildcard
    assert rows[0]["content"] == "100% coverage"


def test_search_rejects_empty_query(store):
    with pytest.raises(MemoryError, match="must not be empty"):
        store.search("  ")


def test_remove_reports_existence(store):
    note = store.add("note", "temporary")
    assert store.remove(note["id"]) is True
    assert store.remove(note["id"]) is False


def test_update_replaces_content_in_place_keeping_id_and_order(store):
    first = store.add("fact", "old first fact")
    second = store.add("progress", "in progress")
    updated = store.update(first["id"], "  corrected first fact  ")
    assert updated["id"] == first["id"]
    assert updated["kind"] == "fact"
    assert updated["content"] == "corrected first fact"
    assert updated["created_at"] == first["created_at"]
    assert updated["updated_at"] >= first["updated_at"]
    rows, total = store.list_notes(limit=10)
    assert total == 2  # update did not add or prune
    assert [row["id"] for row in rows] == [second["id"], first["id"]]


def test_update_rejects_unknown_id_and_bad_content(store):
    note = store.add("note", "keep me")
    with pytest.raises(MemoryError, match="no note with id 999"):
        store.update(999, "x")
    with pytest.raises(MemoryError, match="must not be empty"):
        store.update(note["id"], "   ")


def test_update_rejects_oversized_content(tmp_path):
    scratch = MemoryStore(tmp_path / "memory.db", max_content_chars=20)
    try:
        note = scratch.add("note", "short")
        with pytest.raises(MemoryError, match="exceeds 20 characters"):
            scratch.update(note["id"], "x" * 21)
    finally:
        scratch.close()


# ─── Handlers ────────────────────────────────────────────────────────────────


def _make_state(tmp_path):
    """Fake lifespan state with one runtime backed by a real MemoryStore."""
    memory_store = MemoryStore(tmp_path / "idx" / "memory.db")
    runtime = SimpleNamespace(name="proj", memory_store=memory_store)
    state = SimpleNamespace(
        lock=threading.RLock(),
        projects={"proj": runtime},
    )
    return state, memory_store


def _call(handler, state, **kwargs):
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    return json.loads(asyncio.run(handler(ctx, **kwargs)))


def test_handler_add_and_list_roundtrip(tmp_path):
    state, _ = _make_state(tmp_path)
    payload = _call(server_memory_add, state, content="decided to keep FTS5")
    assert payload["project"] == "proj"
    assert payload["note"]["kind"] == "note"
    assert payload["note"]["id"] == 1

    payload = _call(server_memory_list, state)
    assert payload["count"] == 1
    assert payload["total_available"] == 1
    assert payload["truncated"] is False
    assert payload["notes"][0]["content"] == "decided to keep FTS5"


def test_handler_add_rejects_unknown_kind(tmp_path):
    state, _ = _make_state(tmp_path)
    payload = _call(server_memory_add, state, content="x", kind="todo")
    assert "kind must be one of" in payload["error"]


def test_handler_list_kind_filter_and_envelope(tmp_path):
    state, store = _make_state(tmp_path)
    store.add("fact", "f1")
    store.add("progress", "p1")
    store.add("progress", "p2")

    payload = _call(server_memory_list, state, kind="progress", limit=1, offset=0)
    assert payload["count"] == 1
    assert payload["total_available"] == 2
    assert payload["truncated"] is True

    payload = _call(server_memory_list, state, kind="progress", limit=1, offset=1)
    assert payload["count"] == 1
    assert payload["notes"][0]["content"] == "p1"


def test_handler_search_pages_with_exact_total(tmp_path):
    state, store = _make_state(tmp_path)
    for i in range(4):
        store.add("note", f"watcher detail {i}")

    payload = _call(server_memory_search, state, query="watcher", limit=2, offset=0)
    assert payload["count"] == 2
    assert payload["total_available"] == 4
    assert payload["truncated"] is True

    payload = _call(server_memory_search, state, query="watcher", limit=2, offset=2)
    assert payload["count"] == 2
    assert payload["truncated"] is False


def test_handler_search_rejects_empty_query(tmp_path):
    state, _ = _make_state(tmp_path)
    payload = _call(server_memory_search, state, query=" ")
    assert "must not be empty" in payload["error"]


def test_handler_remove(tmp_path):
    state, store = _make_state(tmp_path)
    note = store.add("fact", "gone soon")
    payload = _call(server_memory_remove, state, note_id=note["id"])
    assert payload["deleted"] is True
    payload = _call(server_memory_remove, state, note_id=note["id"])
    assert payload["deleted"] is False


def test_handler_update_keeps_id_and_reports_error(tmp_path):
    state, store = _make_state(tmp_path)
    first = store.add("fact", "wrong port")
    store.add("note", "unrelated")

    payload = _call(server_memory_update, state, note_id=first["id"], content=" port 8080 ")
    assert payload["note"]["id"] == first["id"]
    assert payload["note"]["content"] == "port 8080"

    payload = _call(server_memory_update, state, note_id=first["id"], content="x", project="nope")
    assert "Unknown project" in payload["error"]

    payload = _call(server_memory_update, state, note_id=42, content="x")
    assert "no note with id 42" in payload["error"]
    assert payload["project"] == "proj"


def test_handler_unknown_project(tmp_path):
    state, _ = _make_state(tmp_path)
    payload = _call(server_memory_add, state, content="x", project="nope")
    assert "Unknown project" in payload["error"]
    assert payload["available_projects"] == ["proj"]
