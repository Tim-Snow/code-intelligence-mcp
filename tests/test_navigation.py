"""Unit tests for the six navigation query functions. Runs without Qdrant/Ollama."""

import pytest

from code_intelligence import navigation as nav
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