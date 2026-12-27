"""Tests for the investigate_symbol MCP tool. Runs without Qdrant/Ollama."""

import json
import threading
from types import SimpleNamespace

import pytest

from code_intelligence import server
from code_intelligence.app import AppContext
from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.storage.lexical import LexicalStore

investigate_symbol = server.investigate_symbol

PROJECT = "investigate-project"


class EdgeStub:
    def __init__(self, file, line, name, kind, symbol=None):
        self.src_file = file
        self.src_line = line
        self.dst_name = name
        self.edge_type = kind
        self.src_symbol = symbol


def _chunk(file, name, kind, start, end, source=None):
    if source is None:
        source = f"def {name}():\n    pass"
    return CodeChunk(
        project=PROJECT,
        file_path=file,
        language="python",
        symbol_name=name,
        symbol_kind=kind,
        parent_context=None,
        start_line=start,
        end_line=end,
        source=source,
        symbol_id=f"{file}::{name}",
        qualified_name=name,
    )


@pytest.fixture
def store(tmp_path):
    db = LexicalStore(tmp_path / "lexical.db")
    # core.py defines helper (1-3). app.py defines run (4-8) and calls
    # helper at line 5. A test file calls helper at line 3.
    db.replace_file(PROJECT, "core.py", [_chunk("core.py", "helper", "function", 1, 3)])
    db.replace_file_edges(PROJECT, "app.py", [EdgeStub("app.py", 5, "helper", "call", "run")], [])
    db.replace_file(PROJECT, "app.py", [_chunk("app.py", "run", "function", 4, 8)])
    db.replace_file_edges(
        PROJECT,
        "tests/test_core.py",
        [EdgeStub("tests/test_core.py", 3, "helper", "call", "test_helper")],
        [],
    )
    db.replace_file(
        PROJECT,
        "tests/test_core.py",
        [
            _chunk(
                "tests/test_core.py",
                "test_helper",
                "function",
                1,
                5,
                source="def test_helper():\n    helper()\n",
            )
        ],
    )
    # A two-section ADR record whose first section carries a Status heading.
    db.replace_file(
        PROJECT,
        "docs/adr/0001.md",
        [
            _chunk(
                "docs/adr/0001.md",
                "Use SQLite",
                "adr",
                1,
                6,
                source="## Use SQLite\n\n## Status\n\nAccepted\n",
            ),
            _chunk(
                "docs/adr/0001.md",
                "Consequences",
                "adr",
                7,
                10,
                source="## Consequences\n\nBounded store.\n",
            ),
        ],
    )
    yield db
    db.close()


_ADR_HIT = {
    "file_path": "docs/adr/0001.md",
    "symbol_name": "Use SQLite",
    "symbol_kind": "adr",
    "start_line": 1,
    "end_line": 6,
    "source": "## Use SQLite\n\n## Status\n\nAccepted\n",
    "symbol_id": "docs/adr/0001.md::Use SQLite",
}


def _make_ctx(store, adr_hits=None):
    """Build a fake MCP ctx whose runtime uses the real lexical store.

    Only the retriever is stubbed: it returns the ADR hits for searches over
    all documentation kinds (the handler splits adr/non-adr client-side), so
    the tests and decisions sections exercise the handler's own filtering and
    grouping logic.
    """
    hits = adr_hits if adr_hits is not None else [_ADR_HIT]

    def search(
        query,
        project=None,
        limit=10,
        candidate_limit=40,
        lexical_weight=1.0,
        kinds=None,
        exclude_tests=False,
    ):
        if kinds and "adr" in kinds:
            return hits[:limit]
        return []

    runtime = SimpleNamespace(
        name=PROJECT,
        index_lock=threading.RLock(),
        root="proj",
        lexical_store=store,
        retriever=SimpleNamespace(search=search),
    )
    state = AppContext(
        projects={PROJECT: runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))


def test_full_report_sections(store):  # noqa: F811
    ctx = _make_ctx(store)
    payload = json.loads(investigate_symbol("helper", ctx))

    assert payload["project"] == PROJECT
    assert payload["symbol_name"] == "helper"
    assert payload["ambiguous"] is False

    definitions = payload["definitions"]
    assert len(definitions) == 1
    assert definitions[0]["file_path"] == "core.py"
    assert definitions[0]["symbol_kind"] == "function"

    callers = payload["callers"]
    assert callers["count"] == 2
    assert {site["src_file"] for site in callers["call_sites"]} == {"app.py", "tests/test_core.py"}
    assert callers["truncated"] is False

    impact = payload["impact"]
    assert impact["count"] >= 1
    assert impact["truncated"] is False
    reached = {node["symbol_name"] for node in impact["nodes"]}
    assert "run" in reached

    tests = payload["tests"]
    assert tests["count"] == 1
    assert tests["results"][0]["file_path"] == "tests/test_core.py"

    decisions = payload["decisions"]
    assert decisions["count"] == 1
    record = decisions["records"][0]
    assert record["title"] == "Use SQLite"
    assert record["status"] == "Accepted"
    assert record["sections_in_record"] == 2


def test_include_flags_omit_sections(store):  # noqa: F811
    ctx = _make_ctx(store)
    payload = json.loads(
        investigate_symbol(
            "helper",
            ctx,
            include_callers=False,
            include_impact=False,
            include_tests=False,
            include_decisions=False,
        )
    )
    assert "callers" not in payload
    assert "impact" not in payload
    assert "tests" not in payload
    assert "decisions" not in payload
    assert payload["definitions"]


def test_ambiguous_definitions_flag(store):  # noqa: F811
    db = store
    db.replace_file(PROJECT, "other.py", [_chunk("other.py", "helper", "function", 1, 3)])
    ctx = _make_ctx(db)
    payload = json.loads(investigate_symbol("helper", ctx))
    assert payload["ambiguous"] is True
    assert {d["file_path"] for d in payload["definitions"]} == {"core.py", "other.py"}


def test_unknown_project_error(store):  # noqa: F811
    ctx = _make_ctx(store)
    payload = json.loads(investigate_symbol("helper", ctx, project="nope"))
    assert "error" in payload
    assert payload["available_projects"] == [PROJECT]


def test_unknown_symbol_empty_report(store):  # noqa: F811
    ctx = _make_ctx(store, adr_hits=[])
    payload = json.loads(investigate_symbol("nosuchsymbol", ctx))
    assert payload["definitions"] == []
    assert payload["ambiguous"] is False
    assert payload["callers"]["count"] == 0
    assert payload["decisions"]["count"] == 0
