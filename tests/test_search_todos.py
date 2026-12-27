"""Tests for the ``search_todos`` tool over the project lexical store.

Runs against a real ``LexicalStore`` (SQLite) so the LIKE pre-filter,
LIKE-wildcard escaping, absolute line computation and word-boundary
matching are all exercised end to end.
"""

import json
import threading
from types import SimpleNamespace

import pytest

from code_intelligence import server
from code_intelligence.app import AppContext
from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.storage.lexical import LexicalStore

PROJECT = "proj"


def _chunk(file_path, start_line, source, symbol_name="func", project=PROJECT):
    end_line = start_line + source.count("\n")
    return CodeChunk(
        project=project,
        file_path=file_path,
        language="python",
        symbol_name=symbol_name,
        symbol_kind="function",
        parent_context=None,
        start_line=start_line,
        end_line=end_line,
        source=source,
        symbol_id=f"{file_path}:{start_line}:1",
        qualified_name=f"pkg.{symbol_name}",
    )


def _make_ctx(store, projects=(PROJECT,)):
    runtimes = {
        name: SimpleNamespace(
            name=name,
            index_lock=threading.RLock(),
            root="proj",
            retriever=SimpleNamespace(search=lambda **_: []),
            lexical_store=store,
        )
        for name in projects
    }
    state = AppContext(
        projects=runtimes,
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))


@pytest.fixture()
def store(tmp_path):
    lexical = LexicalStore(tmp_path / "lexical.db")
    yield lexical
    lexical.close()


def _payload(handler, *args, **kwargs):
    return json.loads(handler(*args, **kwargs))


def test_search_todos_finds_markers_with_absolute_line_numbers(store):
    store.rebuild(
        [
            _chunk("a.py", 10, "def f():\n    # TODO: fix this\n    return 1\n"),
            _chunk("b.py", 1, "# HACK workaround\nx = 1\n"),
        ]
    )
    payload = _payload(server.search_todos, _make_ctx(store))
    rows = payload["results"]
    assert len(rows) == 2
    # Grouped by file, then line; line is absolute (chunk start + offset).
    assert [(r["file_path"], r["line"], r["match"]) for r in rows] == [
        ("a.py", 11, "TODO"),
        ("b.py", 1, "HACK"),
    ]
    assert rows[0]["symbol_name"] == "func"
    assert rows[0]["symbol_kind"] == "function"
    assert "TODO" in rows[0]["snippet"]
    assert payload["match_counts"] == {"TODO": 1, "HACK": 1}
    for key in ("count", "offset", "total_available", "truncated"):
        assert key in payload, f"missing envelope key {key!r}"
    assert payload["total_available"] == 2
    assert payload["truncated"] is False


def test_search_todos_markers_respect_word_boundaries(store):
    store.rebuild(
        [
            _chunk("a.py", 1, "# TODOS and TODO here\nx = 1\n"),
        ]
    )
    payload = _payload(server.search_todos, _make_ctx(store))
    assert len(payload["results"]) == 1
    assert payload["results"][0]["match"] == "TODO"


def test_search_todos_custom_markers_override_defaults(store):
    store.rebuild(
        [
            _chunk("a.py", 1, "# NOTE: revisit\n# TODO ignored\nx = 1\n"),
        ]
    )
    payload = _payload(server.search_todos, _make_ctx(store), markers="NOTE")
    assert payload["markers"] == ["NOTE"]
    assert [(r["line"], r["match"]) for r in payload["results"]] == [(1, "NOTE")]
    payload = _payload(server.search_todos, _make_ctx(store), markers=", ,")
    assert "non-empty" in payload["error"]


def test_search_todos_regex_pattern_mode(store):
    store.rebuild(
        [
            _chunk("a.py", 5, "# TODO(42) later\n# plain comment\nx = 1\n"),
        ]
    )
    payload = _payload(server.search_todos, _make_ctx(store), pattern=r"TODO\(\d+\)")
    assert payload["pattern"] == r"TODO\(\d+\)"
    assert [(r["line"], r["match"]) for r in payload["results"]] == [(5, "TODO(42)")]
    payload = _payload(server.search_todos, _make_ctx(store), pattern="[unclosed")
    assert "Invalid pattern" in payload["error"]
    assert payload["project"] == PROJECT


def test_search_todos_escapes_like_wildcards_in_markers(store):
    store.rebuild(
        [
            _chunk("a.py", 1, "# 100% done marker\nx = 1\n"),
            _chunk("b.py", 1, "# 100X not a marker\ny = 2\n"),
        ]
    )
    payload = _payload(server.search_todos, _make_ctx(store), markers="100%")
    files = [r["file_path"] for r in payload["results"]]
    assert files == ["a.py"]
    assert payload["results"][0]["match"] == "100%"


def test_search_todos_rejects_absolute_file_path(store):
    store.rebuild([_chunk("a.py", 1, "# TODO\nx = 1\n")])
    ctx = _make_ctx(store)
    payload = _payload(server.search_todos, ctx, file_path="/etc/a.py")
    assert "relative" in payload["error"]
    assert payload["project"] == PROJECT
    payload = _payload(server.search_todos, ctx, file_path="pkg/../a.py")
    assert "relative" in payload["error"]


def test_search_todos_file_path_filter(store):
    store.rebuild(
        [
            _chunk("pkg/a.py", 1, "# TODO one\nx = 1\n"),
            _chunk("pkg/b.py", 1, "# TODO two\ny = 2\n"),
        ]
    )
    payload = _payload(server.search_todos, _make_ctx(store), file_path="pkg/b.py")
    assert [r["file_path"] for r in payload["results"]] == ["pkg/b.py"]


def test_search_todos_all_projects_merges_and_tags(store):
    store.rebuild(
        [
            _chunk("a.py", 1, "# TODO alpha\nx = 1\n", project="alpha"),
            _chunk("b.py", 1, "# FIXME beta\ny = 2\n", project="beta"),
        ]
    )
    payload = _payload(
        server.search_todos,
        _make_ctx(store, ("alpha", "beta")),
        all_projects=True,
    )
    assert payload["all_projects"] is True
    assert payload["total_available"] == 2
    assert {r["project"] for r in payload["results"]} == {"alpha", "beta"}


def test_search_todos_scan_cap_truncates_and_flags(store, monkeypatch):
    from code_intelligence.tools import search as search_tools

    monkeypatch.setattr(search_tools, "_TODO_SCAN_CHUNK_CAP", 1)
    store.rebuild(
        [
            _chunk("a.py", 1, "# TODO one\nx = 1\n"),
            _chunk("b.py", 1, "# TODO two\ny = 2\n"),
        ]
    )
    payload = _payload(server.search_todos, _make_ctx(store))
    # Only the first chunk (by file path) is scanned; the cap overflow is
    # reported so callers know the scan was cut short.
    assert payload["scan_truncated"] is True
    assert [r["file_path"] for r in payload["results"]] == ["a.py"]


def test_search_todos_reports_scan_truncated_false_when_cap_not_hit(store):
    store.rebuild([_chunk("a.py", 1, "# TODO one\nx = 1\n")])
    payload = _payload(server.search_todos, _make_ctx(store))
    assert payload["scan_truncated"] is False


def test_search_todos_pages_results(store):
    source = "\n".join(f"# TODO item {i}" for i in range(5))
    store.rebuild([_chunk("a.py", 1, source)])
    payload = _payload(server.search_todos, _make_ctx(store), limit=2, offset=2)
    assert payload["count"] == 2
    assert payload["offset"] == 2
    assert payload["total_available"] == 5
    assert payload["truncated"] is True
    assert [r["line"] for r in payload["results"]] == [3, 4]
