"""Tests for the ambiguity-aware ``rename_symbol`` MCP tool.

Runs without Qdrant/Ollama: the embedder and vector store are stubbed and
the real lexical store backs definitions and edges.
"""

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.tools.symbols import rename_symbol

PROJECT = "rename-project"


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
def env(tmp_path):
    """A project root with source files plus a real lexical store index."""
    root = tmp_path / "proj"
    root.mkdir()
    (root / "core.py").write_text(
        "def helper():\n    return 1\n", encoding="utf-8"
    )
    (root / "app.py").write_text(
        "from core import helper\n\n\ndef run():\n    return helper()\n",
        encoding="utf-8",
    )
    index_path = tmp_path / "idx"
    index_path.mkdir()

    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file(
        PROJECT, "core.py", [_chunk("core.py", "helper", "function", 1, 2)]
    )
    db.replace_file_edges(
        PROJECT, "app.py", [EdgeStub("app.py", 5, "helper", "call", "run")], []
    )
    db.replace_file(
        PROJECT,
        "app.py",
        [_chunk("app.py", "run", "function", 4, 5,
                source="def run():\n    return helper()\n")],
    )

    recorded = {"pending": [], "indexed_events": []}
    vector_store = SimpleNamespace(
        replace_file=lambda project, rel, embedded: None,
        delete_file=lambda project, rel: None,
    )
    runtime = SimpleNamespace(
        name=PROJECT,
        root=root,
        index_path=index_path,
        excluded_dirs=frozenset(),
        index_lock=threading.RLock(),
        vector_store=vector_store,
        lexical_store=db,
        on_indexed=lambda rel, count: recorded["indexed_events"].append((rel, count)),
    )
    state = SimpleNamespace(
        lock=threading.RLock(),
        projects={PROJECT: runtime},
        embedder=SimpleNamespace(
            embed_chunks=lambda chunks: [(chunk, [0.1] * 4) for chunk in chunks]
        ),
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    yield SimpleNamespace(state=state, ctx=ctx, root=root, db=db, recorded=recorded)
    db.close()


def _call(env, *args, **kwargs):
    return json.loads(asyncio.run(rename_symbol(*args, env.ctx, **kwargs)))


def test_preview_reports_plan_without_touching_disk(env):
    payload = _call(env, "helper", "helper_v2")

    assert payload["apply"] is False
    assert payload["ambiguous"] is False
    assert [d["file_path"] for d in payload["definitions"]] == ["core.py"]
    assert payload["edges"]["counts"]["call"] == 1
    assert payload["edges"]["capped"] is False
    by_file = {f["file_path"]: f["replacements"] for f in payload["files"]}
    assert by_file == {"app.py": 2, "core.py": 1}
    assert payload["total_replacements"] == 3
    assert payload["skipped_files"] == []
    # Preview must not edit anything.
    assert "helper_v2" not in (env.root / "core.py").read_text()
    assert "helper_v2" not in (env.root / "app.py").read_text()
    assert "changed_files" not in payload


def test_apply_renames_and_reindexes(env):
    payload = _call(env, "helper", "helper_v2", apply=True)

    assert payload["apply"] is True
    assert payload["changed_files"] == 2
    assert payload["reindexed"] == 2
    core = (env.root / "core.py").read_text()
    app = (env.root / "app.py").read_text()
    assert core == "def helper_v2():\n    return 1\n"
    assert app == "from core import helper_v2\n\n\ndef run():\n    return helper_v2()\n"
    assert sorted(rel for rel, _ in env.recorded["indexed_events"]) == ["app.py", "core.py"]


def test_reapply_after_rename_finds_nothing(env):
    """After apply the index no longer carries the old name, so a repeat
    call reports that there is nothing left to rename."""
    _call(env, "helper", "helper_v2", apply=True)
    payload = _call(env, "helper", "helper_v2", apply=True)

    assert "error" in payload
    assert "no definitions or edges" in payload["error"]
    assert (env.root / "core.py").read_text() == "def helper_v2():\n    return 1\n"


def test_ambiguous_definitions_flag(env):
    env.db.replace_file(
        PROJECT, "other.py", [_chunk("other.py", "helper", "function", 1, 2)]
    )
    payload = _call(env, "helper", "helper_v2")

    assert payload["ambiguous"] is True
    assert {d["file_path"] for d in payload["definitions"]} == {"core.py", "other.py"}


def test_unknown_symbol_is_an_error(env):
    payload = _call(env, "nosuchsymbol", "other")

    assert "error" in payload
    assert "no definitions or edges" in payload["error"]
    assert payload["project"] == PROJECT


def test_invalid_names_are_errors(env):
    payload = _call(env, "helper", "helper")
    assert "must differ" in payload["error"]

    payload = _call(env, "foo-bar", "baz")
    assert "identifier-like" in payload["error"]

    payload = _call(env, "", "baz")
    assert "must not be empty" in payload["error"]


def test_missing_file_is_skipped(env):
    env.db.replace_file_edges(
        PROJECT, "gone.py", [EdgeStub("gone.py", 1, "helper", "call", "main")], []
    )
    payload = _call(env, "helper", "helper_v2")

    assert {s["file_path"] for s in payload["skipped_files"]} == {"gone.py"}
    assert payload["skipped_files"][0]["reason"] == "missing on disk"
    assert {f["file_path"] for f in payload["files"]} == {"app.py", "core.py"}


def test_unknown_project_error(env):
    payload = _call(env, "helper", "helper_v2", project="nope")

    assert "Unknown project" in payload["error"]
    assert payload["available_projects"] == [PROJECT]