"""Unit tests for the eight navigation query functions. Runs without Qdrant/Ollama."""

import pytest

from code_intelligence import navigation as nav
from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.storage.lexical import LexicalStore

PROJECT = "navigation-project"


class EdgeStub:
    def __init__(self, file, line, name, kind, symbol=None, receiver=None):
        self.src_file = file
        self.src_line = line
        self.dst_name = name
        self.edge_type = kind
        self.src_symbol = symbol
        self.receiver = receiver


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
    db.replace_file(
        PROJECT,
        "core.py",
        [
            _chunk("core.py", "base", "function", 1, 2),
            _chunk("core.py", "helper", "function", 4, 8),
        ],
    )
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
        {
            "edge_type": "reference",
            "src_file": "a.py",
            "src_line": 3,
            "src_symbol": None,
            "detail": None,
        }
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
    assert rows == [{"edge_type": "reference", "dst_name": "x", "src_line": 3}]
    # b.py has no reference edges.
    assert nav.references_out(store, PROJECT, "b.py") == []


def test_importees_lists_a_files_imports(store):
    rows = nav.importees(store, PROJECT, "a.py")
    assert rows == [{"import_path": "pathlib", "import_name": "Path", "language": "python"}]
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
            "src_lines": [5],
            "caller_symbol": "helper",
        }
    ]
    assert hop1["callers"] == [
        {
            "target_symbol": "helper",
            "src_file": "app.py",
            "src_lines": [3],
            "caller_symbol": "run",
        }
    ]
    assert hop2["callers"][0]["caller_symbol"] == "main"


def test_trace_symbol_collapses_repeated_call_sites(trace_store):
    # Several call sites of one caller produce a single entry listing every
    # distinct line, instead of flooding the hop with duplicate rows.
    trace_store.replace_file_edges(
        PROJECT,
        "more.py",
        [
            EdgeStub("more.py", 2, "helper", "call"),
            EdgeStub("more.py", 7, "helper", "call"),
        ],
        [],
    )
    result = nav.trace_symbol(trace_store, PROJECT, "helper", max_depth=1)
    more = [c for c in result["hops"][0]["callers"] if c["src_file"] == "more.py"]
    assert len(more) == 1
    assert more[0]["src_lines"] == [2, 7]
    assert more[0]["caller_symbol"] is None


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
    db.replace_file(
        PROJECT,
        "cyc.py",
        [
            _chunk("cyc.py", "p", "function", 1, 3),
            _chunk("cyc.py", "q", "function", 5, 7),
        ],
    )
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


@pytest.fixture
def graph_store(tmp_path):
    """Symbol-attributed call graph.

    main -> worker -> run -> {helper, base};  helper -> base
    cyc1 <-> cyc2 (mutual cycle);  rec -> rec (self-cycle)
    """
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file_edges(
        PROJECT, "util.py", [EdgeStub("util.py", 2, "base", "call", "helper")], []
    )
    db.replace_file(
        PROJECT,
        "util.py",
        [
            _chunk("util.py", "helper", "function", 1, 3),
            _chunk("util.py", "base", "function", 5, 7),
        ],
    )
    db.replace_file_edges(
        PROJECT,
        "app.py",
        [
            EdgeStub("app.py", 2, "helper", "call", "run"),
            EdgeStub("app.py", 3, "base", "call", "run"),
            EdgeStub("app.py", 8, "run", "call", "worker"),
        ],
        [],
    )
    db.replace_file(
        PROJECT,
        "app.py",
        [
            _chunk("app.py", "run", "function", 1, 5),
            _chunk("app.py", "worker", "function", 7, 9),
        ],
    )
    db.replace_file_edges(
        PROJECT, "main.py", [EdgeStub("main.py", 1, "worker", "call", "main")], []
    )
    db.replace_file(PROJECT, "main.py", [_chunk("main.py", "main", "function", 1, 2)])
    db.replace_file_edges(
        PROJECT,
        "cyc.py",
        [
            EdgeStub("cyc.py", 2, "cyc2", "call", "cyc1"),
            EdgeStub("cyc.py", 6, "cyc1", "call", "cyc2"),
            EdgeStub("cyc.py", 9, "rec", "call", "rec"),
        ],
        [],
    )
    db.replace_file(
        PROJECT,
        "cyc.py",
        [
            _chunk("cyc.py", "cyc1", "function", 1, 3),
            _chunk("cyc.py", "cyc2", "function", 5, 7),
            _chunk("cyc.py", "rec", "function", 9, 11),
        ],
    )
    yield db
    db.close()


def test_impact_follows_dependents(graph_store):
    result = nav.impact(graph_store, PROJECT, "base", max_depth=2)
    nodes = {n["symbol_name"]: n for n in result["nodes"]}
    assert nodes["helper"]["depth"] == 1
    assert nodes["run"]["depth"] == 1
    assert nodes["worker"]["depth"] == 2
    # `main` is 3 hops away; max_depth=2 must stop before it.
    assert "main" not in nodes
    assert result["count"] == 3
    assert result["truncated"] is False
    # Files where each reached symbol is defined.
    assert nodes["helper"]["files"] == ["util.py"]
    assert nodes["run"]["files"] == ["app.py"]


def test_impact_full_depth_and_unknown_symbol(graph_store):
    result = nav.impact(graph_store, PROJECT, "base", max_depth=10)
    assert {n["symbol_name"] for n in result["nodes"]} == {"helper", "run", "worker", "main"}
    assert result["nodes"][3]["symbol_name"] == "main"
    assert result["nodes"][3]["depth"] == 3
    assert result["nodes"][3]["files"] == ["main.py"]
    assert nav.impact(graph_store, PROJECT, "nope")["nodes"] == []


def test_entry_points_lists_unreferenced_symbols(graph_store):
    result = nav.entry_points(graph_store, PROJECT)
    assert result["granularity"] == "symbol"
    assert [e["symbol_name"] for e in result["entries"]] == ["main"]


def test_entry_points_excludes_closures_and_private_helpers(tmp_path):
    # Anonymous closures and underscore-prefixed helpers are heuristic noise:
    # their incoming edges are often invisible to name-based attribution.
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file_edges(PROJECT, "cli.py", [EdgeStub("cli.py", 2, "worker", "call")], [])
    db.replace_file(
        PROJECT,
        "cli.py",
        [
            _chunk("cli.py", "main", "function", 1, 3),
            _chunk("cli.py", "_helper", "function", 4, 6),
            _chunk("cli.py", "<anonymous-closure>", "function", 7, 9),
        ],
    )
    result = nav.entry_points(db, PROJECT)
    assert result["granularity"] == "symbol"
    assert [e["symbol_name"] for e in result["entries"]] == ["main"]
    db.close()


def test_entry_points_excludes_documentation_chunks(tmp_path):
    # Doc sections never have incoming call edges, so without the kind filter
    # they pollute the entry-point list alongside real code entries.
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file_edges(PROJECT, "cli.py", [EdgeStub("cli.py", 2, "worker", "call")], [])
    db.replace_file(PROJECT, "cli.py", [_chunk("cli.py", "main", "function", 1, 3)])
    docs = [
        CodeChunk(
            project=PROJECT,
            file_path="docs/notes.md",
            language="markdown",
            symbol_name=name,
            symbol_kind=kind,
            parent_context=None,
            start_line=1 + i * 6,
            end_line=5 + i * 6,
            source="section",
            symbol_id=f"docs/notes.md:{1 + i * 6}:{5 + i * 6}::{name}",
            qualified_name=name,
        )
        for i, (kind, name) in enumerate(
            (("note", "Overview"), ("readme", "Code Intelligence"), ("adr", "ADR-0001"))
        )
    ]
    db.replace_file(PROJECT, "docs/notes.md", docs)
    result = nav.entry_points(db, PROJECT)
    assert result["granularity"] == "symbol"
    assert [e["symbol_name"] for e in result["entries"]] == ["main"]
    assert all(
        e["symbol_kind"] not in {"note", "readme", "adr", "guide", "api-spec"}
        for e in result["entries"]
    )
    db.close()


def test_dead_code_flags_unreferenced_definitions(tmp_path):
    # runner.py calls entry and nothing else; entry.py's entry calls used.
    # unused and _priv (dead.py) have no incoming edges; runner itself is
    # unreferenced too. main and __init__ are excluded by their entry-point
    # role; entry and used are called, so they are not candidates.
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file_edges(
        PROJECT,
        "runner.py",
        [EdgeStub("runner.py", 1, "entry", "call", "runner")],
        [],
    )
    db.replace_file(PROJECT, "runner.py", [_chunk("runner.py", "runner", "function", 1, 3)])
    db.replace_file_edges(
        PROJECT,
        "entry.py",
        [
            EdgeStub("entry.py", 2, "used", "call", "entry"),
        ],
        [],
    )
    db.replace_file(
        PROJECT,
        "entry.py",
        [
            _chunk("entry.py", "entry", "function", 1, 3),
            _chunk("entry.py", "main", "function", 4, 6),
            _chunk("entry.py", "__init__", "function", 7, 9),
        ],
    )
    db.replace_file_edges(PROJECT, "dead.py", [], [])
    db.replace_file(
        PROJECT,
        "dead.py",
        [
            _chunk("dead.py", "unused", "function", 1, 3),
            _chunk("dead.py", "_priv", "function", 4, 6),
            _chunk("dead.py", "used", "function", 7, 9),
        ],
    )
    result = nav.dead_code(db, PROJECT)
    assert result["granularity"] == "symbol"
    assert [(d["file_path"], d["symbol_name"]) for d in result["dead_code"]] == [
        ("dead.py", "_priv"),
        ("dead.py", "unused"),
        ("runner.py", "runner"),
    ]
    assert all(d["symbol_kind"] == "function" for d in result["dead_code"])
    db.close()


def test_dead_code_counts_reference_edges_and_import_bindings(tmp_path):
    # touched has an incoming reference edge, imported is bound by a
    # from-import; both are used. orphan has nothing pointing at it.
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file_edges(
        PROJECT,
        "runner.py",
        [
            EdgeStub("runner.py", 1, "run", "call", "runner"),
            EdgeStub("runner.py", 2, "consume", "call", "runner"),
        ],
        [],
    )
    db.replace_file(PROJECT, "runner.py", [_chunk("runner.py", "runner", "function", 1, 3)])
    db.replace_file_edges(
        PROJECT, "entry.py", [EdgeStub("entry.py", 2, "run", "call", "drive")], []
    )
    db.replace_file(
        PROJECT,
        "entry.py",
        [
            _chunk("entry.py", "drive", "function", 1, 3),
            _chunk("entry.py", "run", "function", 4, 6),
        ],
    )
    db.replace_file_edges(
        PROJECT,
        "consumer.py",
        [EdgeStub("consumer.py", 2, "touched", "reference", "consume")],
        [ImportStub("consumer.py", "defs", "imported", "python")],
    )
    db.replace_file(PROJECT, "consumer.py", [_chunk("consumer.py", "consume", "function", 1, 3)])
    db.replace_file(
        PROJECT,
        "defs.py",
        [
            _chunk("defs.py", "touched", "function", 1, 3),
            _chunk("defs.py", "imported", "function", 4, 6),
            _chunk("defs.py", "orphan", "function", 7, 9),
        ],
    )
    result = nav.dead_code(db, PROJECT)
    names = {d["symbol_name"] for d in result["dead_code"]}
    assert "orphan" in names
    # Referenced by an edge or bound by an import: not candidates.
    assert "touched" not in names
    assert "imported" not in names
    db.close()


def test_dead_code_excludes_test_files_and_doc_chunks(tmp_path):
    # The test runner collects test-file definitions and doc sections are
    # never call targets, so neither belongs in the dead-code list. Only the
    # never-called run (src/app.py) is flagged.
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file_edges(
        PROJECT,
        "src/app.py",
        [EdgeStub("src/app.py", 1, "worker", "call", "run")],
        [],
    )
    db.replace_file(PROJECT, "src/app.py", [_chunk("src/app.py", "run", "function", 1, 3)])
    db.replace_file_edges(PROJECT, "tests/test_app.py", [], [])
    db.replace_file(
        PROJECT,
        "tests/test_app.py",
        [
            _chunk("tests/test_app.py", "test_worker", "function", 1, 3),
            _chunk("tests/test_app.py", "helper", "function", 4, 6),
        ],
    )
    docs = [
        CodeChunk(
            project=PROJECT,
            file_path="docs/notes.md",
            language="markdown",
            symbol_name="Overview",
            symbol_kind="note",
            parent_context=None,
            start_line=1,
            end_line=5,
            source="section",
            symbol_id="docs/notes.md:1:5::Overview",
            qualified_name="Overview",
        )
    ]
    db.replace_file(PROJECT, "docs/notes.md", docs)
    result = nav.dead_code(db, PROJECT)
    assert [d["symbol_name"] for d in result["dead_code"]] == ["run"]
    db.close()


def test_hotspots_ranks_by_incoming_calls(graph_store):
    result = nav.hotspots(graph_store, PROJECT)
    assert result["granularity"] == "symbol"
    assert result["hotspots"][0]["symbol_name"] == "base"
    assert result["hotspots"][0]["incoming_calls"] == 2
    assert result["count"] == 7  # every defined symbol has at least one incoming edge


def test_hotspots_excludes_builtins_and_undefined_targets(graph_store):
    # util.py gains call/reference edges to names that are never defined in
    # the project (builtins and library targets). They must not be ranked.
    graph_store.replace_file_edges(
        PROJECT,
        "util.py",
        [
            EdgeStub("util.py", 2, "base", "call", "helper"),
            EdgeStub("util.py", 3, "len", "call", "helper"),
            EdgeStub("util.py", 4, "print", "call", "helper"),
            EdgeStub("util.py", 5, "get", "reference", "helper"),
        ],
        [],
    )
    result = nav.hotspots(graph_store, PROJECT, limit=100)
    names = {h["symbol_name"] for h in result["hotspots"]}
    assert {"len", "print", "get"}.isdisjoint(names)
    assert "base" in names and "helper" in names
    assert result["count"] == 7


def test_call_cycles_finds_strongly_connected_sets(graph_store):
    result = nav.call_cycles(graph_store, PROJECT)
    assert result["granularity"] == "symbol"
    assert result["cycles"] == [["rec"], ["cyc1", "cyc2"]]


def test_call_cycles_ignores_name_collisions(tmp_path):
    # Two files each define `validate` and `format`; a.validate calls
    # format and b.format calls validate. Merged by bare name this looks
    # like a validate <-> format cycle, but the edges cross the collision
    # between two distinct sets of definitions and must be dropped.
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file_edges(
        PROJECT,
        "a.py",
        [EdgeStub("a.py", 2, "format", "call", symbol="validate")],
        [],
    )
    db.replace_file(
        PROJECT,
        "a.py",
        [
            _chunk("a.py", "validate", "function", 1, 3),
            _chunk("a.py", "format", "function", 5, 7),
        ],
    )
    db.replace_file_edges(
        PROJECT,
        "b.py",
        [EdgeStub("b.py", 2, "validate", "call", symbol="format")],
        [],
    )
    db.replace_file(
        PROJECT,
        "b.py",
        [
            _chunk("b.py", "validate", "function", 1, 3),
            _chunk("b.py", "format", "function", 5, 7),
        ],
    )
    result = nav.call_cycles(db, PROJECT)
    assert result["granularity"] == "symbol"
    assert result["cycles"] == []
    db.close()


def test_call_cycles_ignores_same_name_delegation(tmp_path):
    # tools.py defines `handler` and delegates to `handler` in core.py, and
    # core.py defines its own `handler`. The bare-name self pair is
    # cross-module delegation, not recursion (the MCP-tool false-cycle case).
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file_edges(
        PROJECT,
        "tools.py",
        [EdgeStub("tools.py", 2, "handler", "call", symbol="handler")],
        [],
    )
    db.replace_file(PROJECT, "tools.py", [_chunk("tools.py", "handler", "function", 1, 3)])
    db.replace_file_edges(
        PROJECT,
        "core.py",
        [EdgeStub("core.py", 2, "worker", "call", symbol="handler")],
        [],
    )
    db.replace_file(
        PROJECT,
        "core.py",
        [
            _chunk("core.py", "handler", "function", 1, 3),
            _chunk("core.py", "worker", "function", 5, 7),
        ],
    )
    result = nav.call_cycles(db, PROJECT)
    assert result["granularity"] == "symbol"
    assert result["cycles"] == []
    db.close()


def test_call_cycles_drops_external_receiver_self_calls(tmp_path):
    # `fetchall` in m.py calls `cursor.fetchall()` on an external receiver:
    # a same-named library method, not recursion, so the one-element cycle
    # is dropped.
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file_edges(
        PROJECT,
        "m.py",
        [EdgeStub("m.py", 2, "fetchall", "call", symbol="fetchall", receiver="cursor")],
        [],
    )
    db.replace_file(PROJECT, "m.py", [_chunk("m.py", "fetchall", "method", 1, 3)])
    result = nav.call_cycles(db, PROJECT)
    assert result["granularity"] == "symbol"
    assert result["cycles"] == []
    db.close()


def test_call_cycles_keeps_self_and_bare_recursion(tmp_path):
    # `recur` calling `self.recur()` is true recursion and is kept; a bare
    # self-named call in a second method of the same name is kept too.
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file_edges(
        PROJECT,
        "m.py",
        [EdgeStub("m.py", 2, "recur", "call", symbol="recur", receiver="self")],
        [],
    )
    db.replace_file(PROJECT, "m.py", [_chunk("m.py", "recur", "method", 1, 3)])
    result = nav.call_cycles(db, PROJECT)
    assert result["cycles"] == [["recur"]]
    db.close()


def test_call_cycles_keeps_unresolved_receiver_recursion(tmp_path):
    # A legacy row with an unresolved (NULL) receiver cannot be told from a
    # bare call, so the one-element cycle is kept conservatively; the
    # reconciliation backfill resolves it on the next run.
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file_edges(
        PROJECT,
        "m.py",
        [EdgeStub("m.py", 2, "recur", "call", symbol="recur")],
        [],
    )
    db.replace_file(PROJECT, "m.py", [_chunk("m.py", "recur", "method", 1, 3)])
    result = nav.call_cycles(db, PROJECT)
    assert result["cycles"] == [["recur"]]
    db.close()


def test_graph_queries_fall_back_to_file_level(tmp_path):
    db = LexicalStore(tmp_path / "lexical.db")
    # Edges without symbol attribution, no definitions at all.
    db.replace_file_edges(PROJECT, "x.py", [EdgeStub("x.py", 1, "helper", "call")], [])
    # A file-level cycle for the call_cycles fallback.
    db.replace_file_edges(PROJECT, "f1.py", [EdgeStub("f1.py", 1, "f2.py", "call")], [])
    db.replace_file_edges(PROJECT, "f2.py", [EdgeStub("f2.py", 1, "f1.py", "call")], [])

    entries = nav.entry_points(db, PROJECT)
    assert entries["granularity"] == "file"
    assert [e["file_path"] for e in entries["entries"]] == ["x.py"]

    hot = nav.hotspots(db, PROJECT)
    assert hot["granularity"] == "file"
    assert hot["hotspots"][0]["file_path"] in ("f1.py", "f2.py")

    cycles = nav.call_cycles(db, PROJECT)
    assert cycles["granularity"] == "file"
    assert cycles["cycles"] == [["f1.py", "f2.py"]]
    db.close()


def test_graph_queries_empty_project(tmp_path):
    db = LexicalStore(tmp_path / "lexical.db")
    assert nav.impact(db, PROJECT, "nope")["nodes"] == []
    assert nav.entry_points(db, PROJECT)["entries"] == []
    assert nav.hotspots(db, PROJECT)["hotspots"] == []
    result = nav.call_cycles(db, PROJECT)
    assert result["cycles"] == []
    assert result["truncated"] is False
    db.close()


@pytest.fixture
def subgraph_store(tmp_path):
    """Attributed call chain: main -> run -> helper -> base, worker -> helper."""
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file(
        PROJECT,
        "core.py",
        [
            _chunk("core.py", "base", "function", 1, 2),
            _chunk("core.py", "helper", "function", 3, 6),
        ],
    )
    db.replace_file(
        PROJECT,
        "app.py",
        [
            _chunk("app.py", "run", "function", 1, 3),
            _chunk("app.py", "main", "function", 4, 6),
        ],
    )
    db.replace_file(PROJECT, "worker.py", [_chunk("worker.py", "worker", "function", 1, 3)])
    db.replace_file_edges(
        PROJECT,
        "core.py",
        [EdgeStub("core.py", 5, "base", "call", symbol="helper")],
        [],
    )
    db.replace_file_edges(
        PROJECT,
        "app.py",
        [
            EdgeStub("app.py", 2, "helper", "call", symbol="run"),
            EdgeStub("app.py", 5, "run", "call", symbol="main"),
        ],
        [],
    )
    db.replace_file_edges(
        PROJECT,
        "worker.py",
        [EdgeStub("worker.py", 2, "helper", "call", symbol="worker")],
        [],
    )
    yield db
    db.close()


def test_graph_summary_bidirectional(subgraph_store):
    result = nav.graph_summary(subgraph_store, PROJECT, "helper", max_depth=4)
    names = {n["name"] for n in result["nodes"]}
    assert names == {"helper", "base", "run", "worker", "main"}
    pairs = {(e["src"], e["dst"]) for e in result["edges"]}
    assert {
        ("helper", "base"),
        ("run", "helper"),
        ("main", "run"),
        ("worker", "helper"),
    } <= pairs
    # The graph was fully explored before the hop bound, so nothing cut off.
    assert result["truncated"] is False
    helper = next(n for n in result["nodes"] if n["name"] == "helper")
    assert helper["files"] == ["core.py"]
    assert helper["kind"] == "function"
    assert result["nodes"][0]["name"] == "helper"
    # Every node is locally defined in this subgraph.
    assert all(n["defined"] is True for n in result["nodes"])


def test_graph_summary_marks_undefined_names(edge_type_store):
    # ``config`` is referenced but never defined in the fixture: builtins and
    # library targets are flagged so consumers can filter the noise.
    result = nav.graph_summary(edge_type_store, PROJECT, "center", max_depth=3)
    by_name = {n["name"]: n for n in result["nodes"]}
    assert by_name["config"]["defined"] is False
    assert by_name["center"]["defined"] is True
    assert by_name["leaf"]["defined"] is True


def test_graph_summary_depth_cutoff_is_truncated(subgraph_store):
    result = nav.graph_summary(subgraph_store, PROJECT, "helper", max_depth=2)
    # ``main`` is one hop beyond the bound: the walk was still growing.
    assert result["truncated"] is True
    assert "main" in {n["name"] for n in result["nodes"]}


def test_graph_summary_node_limit(subgraph_store):
    result = nav.graph_summary(subgraph_store, PROJECT, "helper", max_depth=3, limit=2)
    names = {n["name"] for n in result["nodes"]}
    assert "helper" in names
    assert len(names) == 2
    assert result["truncated"] is True


def test_graph_summary_unknown_symbol(subgraph_store):
    result = nav.graph_summary(subgraph_store, PROJECT, "ghost", max_depth=3)
    assert [n["name"] for n in result["nodes"]] == ["ghost"]
    assert result["edges"] == []
    assert result["truncated"] is False


@pytest.fixture
def edge_type_store(tmp_path):
    """center <- call+reference from run; run also references config; center -> call leaf."""
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file(PROJECT, "app.py", [_chunk("app.py", "run", "function", 1, 5)])
    db.replace_file(
        PROJECT,
        "hub.py",
        [_chunk("hub.py", "center", "function", 1, 5), _chunk("hub.py", "leaf", "function", 7, 9)],
    )
    db.replace_file_edges(
        PROJECT,
        "app.py",
        [
            EdgeStub("app.py", 2, "center", "call", symbol="run"),
            EdgeStub("app.py", 3, "center", "reference", symbol="run"),
            EdgeStub("app.py", 4, "config", "reference", symbol="run"),
        ],
        [],
    )
    db.replace_file_edges(
        PROJECT, "hub.py", [EdgeStub("hub.py", 3, "leaf", "call", symbol="center")], []
    )
    yield db
    db.close()


def test_graph_summary_edge_type_call_filter(edge_type_store):
    result = nav.graph_summary(edge_type_store, PROJECT, "center", max_depth=3, edge_type="call")
    assert {e["edge_type"] for e in result["edges"]} == {"call"}
    assert {e["dst"] for e in result["edges"]} == {"center", "leaf"}
    assert result["edges_truncated"] is False


def test_graph_summary_edge_type_reference_filter(edge_type_store):
    result = nav.graph_summary(
        edge_type_store, PROJECT, "center", max_depth=3, edge_type="reference"
    )
    assert {e["edge_type"] for e in result["edges"]} == {"reference"}
    names = {n["name"] for n in result["nodes"]}
    assert "config" in names
    assert "leaf" not in names


def test_graph_summary_invalid_edge_type(edge_type_store):
    with pytest.raises(ValueError):
        nav.graph_summary(edge_type_store, PROJECT, "center", edge_type="import")


def test_graph_summary_edge_limit_is_capped(edge_type_store):
    result = nav.graph_summary(edge_type_store, PROJECT, "center", max_depth=3, edge_limit=2)
    assert len(result["edges"]) == 2
    assert result["edge_count"] == 2
    assert result["truncated"] is True
    assert result["edges_truncated"] is True


def test_graph_summary_edges_sorted_deterministically(edge_type_store):
    result = nav.graph_summary(edge_type_store, PROJECT, "center", max_depth=3)
    keys = [(e["src"], e["dst"], e["edge_type"]) for e in result["edges"]]
    assert keys == sorted(keys)


@pytest.fixture
def package_store(tmp_path):
    """Package-style imports of src/pkg/mod.py.

    app.py imports ``pkg.mod`` (bound as run); other.py imports the parent
    package ``pkg`` itself (side-effect import); third.py binds the module
    via ``from pkg import mod``. src/pkg/mod.py defines run (1-3).
    """
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file_edges(
        PROJECT,
        "app.py",
        [EdgeStub("app.py", 2, "run", "call")],
        [ImportStub("app.py", "pkg.mod", "run", "python")],
    )
    db.replace_file_edges(
        PROJECT,
        "other.py",
        [],
        [ImportStub("other.py", "pkg", "pkg", "python")],
    )
    db.replace_file_edges(
        PROJECT,
        "third.py",
        [],
        [ImportStub("third.py", "pkg", "mod", "python")],
    )
    db.replace_file(PROJECT, "src/pkg/mod.py", [_chunk("src/pkg/mod.py", "run", "function", 1, 3)])
    yield db
    db.close()


def test_importers_no_parent_prefix_overmatch(package_store):
    # A dotted target matches its exact path, its final segment, and
    # ``from pkg import mod`` bindings; a bare ``import pkg`` is not reported.
    rows = nav.importers(package_store, PROJECT, "pkg.mod")
    assert [r["src_file"] for r in rows] == ["app.py", "third.py"]
    # A bare ``pkg`` target also collects the ``from pkg import mod`` row:
    # that statement loads the parent package too.
    assert [r["src_file"] for r in nav.importers(package_store, PROJECT, "pkg")] == [
        "other.py",
        "third.py",
    ]


def test_importers_finds_dotted_imports_of_file(package_store):
    # The file's dotted module form resolves the recorded `pkg.mod` import,
    # so explain_module no longer reports an empty importer list.
    by_path = nav.importers(package_store, PROJECT, "src/pkg/mod.py")
    assert [r["src_file"] for r in by_path] == ["app.py", "third.py"]
    result = nav.explain_module(package_store, PROJECT, "src/pkg/mod.py")
    assert [r["src_file"] for r in result["importers"]] == ["app.py", "third.py"]
    assert result["truncated"] is False


@pytest.fixture
def ambiguous_main_store(tmp_path):
    """Two files each define `main`; caller.py's run calls `main`."""
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file(PROJECT, "one.py", [_chunk("one.py", "main", "function", 1, 3)])
    db.replace_file(PROJECT, "two.py", [_chunk("two.py", "main", "function", 1, 3)])
    db.replace_file_edges(
        PROJECT, "caller.py", [EdgeStub("caller.py", 2, "main", "call", symbol="run")], []
    )
    db.replace_file(PROJECT, "caller.py", [_chunk("caller.py", "run", "function", 1, 4)])
    yield db
    db.close()


def test_impact_name_collision_is_ambiguous(ambiguous_main_store):
    result = nav.impact(ambiguous_main_store, PROJECT, "main")
    assert result["ambiguous"] is True
    assert {n["symbol_name"] for n in result["nodes"]} == {"run"}


def test_impact_symbol_id_anchors_definition(ambiguous_main_store):
    result = nav.impact(ambiguous_main_store, PROJECT, "main", symbol_id="one.py::main")
    assert result["symbol_id"] == "one.py::main"
    assert result["file_path"] == "one.py"
    # The walk is still name-based: both `main` definitions' callers merge.
    assert result["ambiguous"] is True
    assert {n["symbol_name"] for n in result["nodes"]} == {"run"}


def test_impact_unknown_symbol_id(ambiguous_main_store):
    result = nav.impact(ambiguous_main_store, PROJECT, "main", symbol_id="ghost::main")
    assert result["error"]
    assert result["symbol_id"] == "ghost::main"
    assert "nodes" not in result


def test_impact_unique_name_not_ambiguous(graph_store):
    result = nav.impact(graph_store, PROJECT, "base", max_depth=1)
    assert result["ambiguous"] is False
