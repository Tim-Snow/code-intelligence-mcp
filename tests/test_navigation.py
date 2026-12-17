"""Unit tests for the eight navigation query functions. Runs without Qdrant/Ollama."""

import pytest

from code_intelligence import navigation as nav
from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.storage.lexical import LexicalStore


PROJECT = "navigation-project"


class EdgeStub:
    def __init__(self, file, line, name, kind):
        self.src_file = file
        self.src_line = line
        self.dst_name = name
        self.edge_type = kind


class ImportStub:
    def __init__(self, file, path, name, lang):
        self.src_file = file
        self.import_path = path
        self.import_name = name
        self.language = lang


@pytest.fixture
def store(tmp_path):
    db = LexicalStore(tmp_path / "lexical.db")
    # Two files:
    #   a.py  -> calls Path (1) and helper (2), references x (3),
    #            imports pathlib.Path
    #   b.py  -> calls helper (5), imports module "a" (bound as main)
    db.replace_file_edges(
        PROJECT,
        "a.py",
        [
            EdgeStub("a.py", 1, "Path", "call"),
            EdgeStub("a.py", 2, "helper", "call"),
            EdgeStub("a.py", 3, "x", "reference"),
        ],
        [ImportStub("a.py", "pathlib", "Path", "python")],
    )
    db.replace_file_edges(
        PROJECT,
        "b.py",
        [EdgeStub("b.py", 5, "helper", "call")],
        [ImportStub("b.py", "a", "main", "python")],
    )
    # Definitions, so enclosing-symbol attribution and explain_module have data.
    # a.main (1-3) encloses a.py's call sites; b.worker (4-6) encloses b.py's.
    db.replace_file(PROJECT, "a.py", [_chunk("a.py", "main", "function", 1, 3)])
    db.replace_file(PROJECT, "b.py", [_chunk("b.py", "worker", "function", 4, 6)])
    yield db
    db.close()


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
def trace_store(tmp_path):
    """A three-level caller chain: top.main -> app.run -> core.helper -> core.base."""
    db = LexicalStore(tmp_path / "lexical.db")
    # core.py: base (1-2); helper (4-8) calls base at line 5.
    db.replace_file_edges(PROJECT, "core.py", [EdgeStub("core.py", 5, "base", "call")], [])
    db.replace_file(PROJECT, "core.py", [
        _chunk("core.py", "base", "function", 1, 2),
        _chunk("core.py", "helper", "function", 4, 8),
    ])
    # app.py: run (1-9) calls helper at line 3.
    db.replace_file_edges(PROJECT, "app.py", [EdgeStub("app.py", 3, "helper", "call")], [])
    db.replace_file(PROJECT, "app.py", [_chunk("app.py", "run", "function", 1, 9)])
    # top.py: main (1-4) calls run at line 2.
    db.replace_file_edges(PROJECT, "top.py", [EdgeStub("top.py", 2, "run", "call")], [])
    db.replace_file(PROJECT, "top.py", [_chunk("top.py", "main", "function", 1, 4)])
    yield db
    db.close()


def test_callers_returns_call_sites(store):
    rows = nav.callers(store, PROJECT, "helper")
    assert len(rows) == 2
    assert all(r["edge_type"] == "call" for r in rows)
    assert {r["src_file"] for r in rows} == {"a.py", "b.py"}
    lines = {r["src_file"]: r["src_line"] for r in rows}
    assert lines["a.py"] == 2
    assert lines["b.py"] == 5


def test_references_in_returns_reference_sites(store):
    rows = nav.references_in(store, PROJECT, "x")
    assert rows == [
        {"edge_type": "reference", "src_file": "a.py", "src_line": 3, "detail": None}
    ]
    # `Path` is a call, not a reference.
    assert nav.references_in(store, PROJECT, "Path") == []


def test_importers_finds_importing_files(store):
    # Match by module name and by file path both resolve to the recorded import.
    assert nav.importers(store, PROJECT, "a")
    by_path = nav.importers(store, PROJECT, "a.py")
    assert len(by_path) == 1
    assert by_path[0]["src_file"] == "b.py"
    assert by_path[0]["import_path"] == "a"
    assert by_path[0]["import_name"] == "main"
    # Nothing imports `pathlib` in this fixture.
    assert nav.importers(store, PROJECT, "os") == []


def test_callees_lists_outgoing_calls(store):
    rows = nav.callees(store, PROJECT, "a.py")
    assert all(r["edge_type"] == "call" for r in rows)
    assert {r["dst_name"] for r in rows} == {"Path", "helper"}
    # b.py's single callee.
    assert nav.callees(store, PROJECT, "b.py") == [
        {"edge_type": "call", "dst_name": "helper", "src_line": 5}
    ]


def test_references_out_lists_outgoing_references(store):
    rows = nav.references_out(store, PROJECT, "a.py")
    assert rows == [
        {"edge_type": "reference", "dst_name": "x", "src_line": 3}
    ]
    # b.py has no reference edges.
    assert nav.references_out(store, PROJECT, "b.py") == []


def test_importees_lists_a_files_imports(store):
    rows = nav.importees(store, PROJECT, "a.py")
    assert rows == [
        {"import_path": "pathlib", "import_name": "Path", "language": "python"}
    ]
    assert nav.importees(store, PROJECT, "b.py") == [
        {"import_path": "a", "import_name": "main", "language": "python"}
    ]


def test_limit_is_respected(store):
    rows = nav.callers(store, PROJECT, "helper", limit=1)
    assert len(rows) == 1


def test_unknown_name_returns_empty(store):
    assert nav.callers(store, PROJECT, "nope") == []
    assert nav.references_in(store, PROJECT, "nope") == []
    assert nav.importers(store, PROJECT, "nope") == []
    assert nav.callees(store, PROJECT, "nope.py") == []
    assert nav.references_out(store, PROJECT, "nope.py") == []
    assert nav.importees(store, PROJECT, "nope.py") == []


def test_trace_symbol_follows_caller_chain(trace_store):
    result = nav.trace_symbol(trace_store, PROJECT, "base", max_depth=3)
    assert result["count"] == 3
    hop0, hop1, hop2 = result["hops"]
    assert hop0["targets"] == ["base"]
    assert hop0["callers"] == [
        {
            "target_symbol": "base",
            "src_file": "core.py",
            "src_line": 5,
            "caller_symbol": "helper",
        }
    ]
    assert hop1["callers"] == [
        {
            "target_symbol": "helper",
            "src_file": "app.py",
            "src_line": 3,
            "caller_symbol": "run",
        }
    ]
    assert hop2["callers"][0]["caller_symbol"] == "main"


def test_trace_symbol_stops_without_callers(trace_store):
    result = nav.trace_symbol(trace_store, PROJECT, "base", max_depth=10)
    assert len(result["hops"]) == 3
    assert result["truncated"] is False


def test_trace_symbol_truncated_at_max_depth(trace_store):
    result = nav.trace_symbol(trace_store, PROJECT, "base", max_depth=2)
    assert len(result["hops"]) == 2
    assert result["truncated"] is True


def test_trace_symbol_unknown_symbol(trace_store):
    result = nav.trace_symbol(trace_store, PROJECT, "nope", max_depth=3)
    assert result["hops"] == []
    assert result["count"] == 0
    assert result["truncated"] is False


def test_trace_symbol_attributes_file_level_callers(trace_store):
    # loose.py has no definitions, so its call site is unattributed.
    trace_store.replace_file_edges(
        PROJECT, "loose.py", [EdgeStub("loose.py", 1, "base", "call")], []
    )
    result = nav.trace_symbol(trace_store, PROJECT, "base", max_depth=1)
    loose = [c for c in result["hops"][0]["callers"] if c["src_file"] == "loose.py"]
    assert loose[0]["caller_symbol"] is None


def test_trace_symbol_cycle_terminates(trace_store):
    db = trace_store
    db.replace_file_edges(
        PROJECT,
        "cyc.py",
        [EdgeStub("cyc.py", 2, "q", "call"), EdgeStub("cyc.py", 6, "p", "call")],
        [],
    )
    db.replace_file(PROJECT, "cyc.py", [
        _chunk("cyc.py", "p", "function", 1, 3),
        _chunk("cyc.py", "q", "function", 5, 7),
    ])
    # p <- q would loop back to p; the seen set must stop it.
    result = nav.trace_symbol(db, PROJECT, "p", max_depth=10)
    assert len(result["hops"]) == 2
    assert result["hops"][0]["callers"][0]["caller_symbol"] == "q"
    assert result["hops"][1]["callers"][0]["caller_symbol"] == "p"
    assert result["truncated"] is False


def test_trace_symbol_limit_bounds_each_hop(trace_store):
    trace_store.replace_file_edges(
        PROJECT, "loose.py", [EdgeStub("loose.py", 1, "base", "call")], []
    )
    result = nav.trace_symbol(trace_store, PROJECT, "base", max_depth=1, limit=1)
    assert len(result["hops"][0]["callers"]) == 1
    assert result["truncated"] is True


def test_explain_module_aggregates(store):
    result = nav.explain_module(store, PROJECT, "a.py")
    assert [s["symbol_name"] for s in result["symbols"]] == ["main"]
    assert result["imports"] == [
        {"import_path": "pathlib", "import_name": "Path", "language": "python"}
    ]
    assert result["importers"][0]["src_file"] == "b.py"
    assert {r["dst_name"] for r in result["callees"]} == {"Path", "helper"}
    assert result["truncated"] is False


def test_explain_module_unknown_file(store):
    result = nav.explain_module(store, PROJECT, "nope.py")
    assert result["symbols"] == []
    assert result["imports"] == []
    assert result["importers"] == []
    assert result["callees"] == []
    assert result["truncated"] is False