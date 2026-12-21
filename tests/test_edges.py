"""Unit tests for symbol-edge extraction and storage. Runs without Qdrant/Ollama."""

import pytest

from code_intelligence.chunking.edges import extract_edges
from code_intelligence.indexing import index_file, remove_file
from code_intelligence.storage.lexical import LexicalStore


PROJECT = "edges-project"

PY_SRC = b"""import os
from pathlib import Path
from helper import helper as h

def helper(x):
    return x * 2

def main():
    o = Path(os.getcwd())
    return o / Path(helper(1))
"""

TS_SRC = b"""import { readFile, join as j } from "fs";
import def, * as ns from "util";

function add(a: number, b: number) { return a + b; }
const y = add(1, ns.parse);
const z = readFile("/tmp").length;
"""


def calls_and_refs(src, lang):
    edges, _ = extract_edges(src, lang, "file")
    calls = sorted(e.dst_name for e in edges if e.edge_type == "call")
    refs = sorted(e.dst_name for e in edges if e.edge_type == "reference")
    return calls, refs


def import_pairs(src, lang):
    _, imports = extract_edges(src, lang, "file")
    return sorted((i.import_path, i.import_name) for i in imports)


def test_python_calls_include_dotted_callee_last_segment():
    calls, _ = calls_and_refs(PY_SRC, "python")
    assert "Path" in calls
    assert "getcwd" in calls
    assert "helper" in calls
    # The receiver segment of a dotted call is not itself reported as a call.
    assert "os" not in calls


def test_python_imports_include_aliased_name():
    pairs = import_pairs(PY_SRC, "python")
    assert ("os", "os") in pairs
    assert ("pathlib", "Path") in pairs
    assert ("helper", "helper") in pairs


def test_python_references_exclude_callers_and_import_targets():
    _, refs = calls_and_refs(PY_SRC, "python")
    # `Path` is called, so it must not also surface as a plain reference.
    assert "Path" not in refs


def test_python_aliased_from_import_extracts_original_symbol():
    pairs = import_pairs(b"from helper import helper as h\n", "python")
    assert ("helper", "helper") in pairs


def test_python_trailing_comments_are_not_import_names():
    # ``# noqa`` comments are named children of import statements in the
    # Python grammar; they must not surface as import bindings.
    pairs = import_pairs(b"import os  # noqa\nfrom x import y  # noqa\n", "python")
    assert pairs == [("os", "os"), ("x", "y")]


def test_python_calls_are_attributed_to_enclosing_function():
    edges, _ = extract_edges(PY_SRC, "python", "file")
    by_callee = {e.dst_name: e for e in edges if e.edge_type == "call"}
    assert by_callee["getcwd"].src_symbol == "main"
    assert by_callee["Path"].src_symbol == "main"
    assert by_callee["helper"].src_symbol == "main"


def test_self_named_calls_record_receiver():
    src = (
        b"class A:\n"
        b"    def fetchall(self):\n"
        b"        return self.fetchall()\n"
        b"\n"
        b"    def recurse(self):\n"
        b"        return recurse()\n"
        b"\n"
        b"    def run(self, cursor):\n"
        b"        return cursor.fetchall()\n"
    )
    edges, _ = extract_edges(src, "python", "file")
    calls = {
        e.dst_name: e
        for e in edges
        if e.edge_type == "call" and e.src_symbol == e.dst_name
    }
    # `self.fetchall()` inside `fetchall`: receiver recorded.
    assert calls["fetchall"].receiver == "self"
    # Bare `recurse()` inside `recurse`: no receiver.
    assert calls["recurse"].receiver is None
    # `cursor.fetchall()` inside `run` is not self-named: no receiver stored,
    # and the edge is attributed to `run`.
    cursor_call = [
        e for e in edges
        if e.edge_type == "call" and e.dst_name == "fetchall"
        and e.src_symbol == "run"
    ]
    assert cursor_call and cursor_call[0].receiver is None


def test_symbol_edges_receiver_column_migration(tmp_path):
    import sqlite3

    db_path = tmp_path / "legacy.db"
    legacy = sqlite3.connect(db_path)
    legacy.execute(
        """
        CREATE TABLE symbol_edges (
            project TEXT NOT NULL,
            src_file TEXT NOT NULL,
            src_line INTEGER NOT NULL,
            dst_name TEXT NOT NULL,
            edge_type TEXT NOT NULL,
            src_symbol TEXT,
            PRIMARY KEY (project, src_file, src_line, dst_name, edge_type)
        )
        """
    )
    legacy.execute(
        "INSERT INTO symbol_edges VALUES (?, ?, ?, ?, ?, ?)",
        ("p", "a.py", 2, "fetchall", "call", "fetchall"),
    )
    legacy.commit()
    legacy.close()

    store = LexicalStore(db_path)
    try:
        # Legacy rows read as an unresolved (NULL) receiver; new writes populate it.
        assert store.self_call_receivers("p", "fetchall") == [None]
        store.replace_file_edges(
            "p", "a.py",
            [EdgeStub("a.py", 2, "fetchall", "call", symbol="fetchall", receiver="cursor")],
            [],
        )
        assert store.self_call_receivers("p", "fetchall") == ["cursor"]
    finally:
        store.close()


def test_same_line_duplicate_keys_collapse_without_constraint_error(tmp_path):
    # `self.foo(y.foo())` on one line yields two call edges sharing the
    # table key (file, line, name, type) but with different receivers; the
    # write must collapse them to one row instead of raising a UNIQUE
    # constraint failure.
    edges, _ = extract_edges(
        b"class C:\n    def foo(self, y):\n        return self.foo(y.foo())\n",
        "python",
        "a.py",
    )
    self_named = [e for e in edges if e.dst_name == "foo"]
    assert {e.receiver for e in self_named} == {"self", "y"}

    store = LexicalStore(tmp_path / "lexical.db")
    try:
        store.replace_file_edges("p", "a.py", edges, [])
        rows = store.fetchall(
            "SELECT receiver FROM symbol_edges "
            "WHERE project = 'p' AND dst_name = 'foo'",
            (),
        )
        assert len(rows) == 1
    finally:
        store.close()


def test_python_calls_at_module_level_have_no_symbol():
    edges, _ = extract_edges(
        b"def f():\n"
        b"    return inner()\n"
        b"\n"
        b"outer()\n",
        "python",
        "file",
    )
    attributed = [e for e in edges if e.dst_name == "inner"]
    unattributed = [e for e in edges if e.dst_name == "outer"]
    assert attributed and all(e.src_symbol == "f" for e in attributed)
    assert unattributed and all(e.src_symbol is None for e in unattributed)


def test_typescript_named_imports_extracted():
    pairs = import_pairs(TS_SRC, "typescript")
    assert ("fs", "readFile") in pairs
    assert ("fs", "join") in pairs
    # Aliased specifier reports the original name, not the local alias.
    assert ("fs", "j") not in pairs


def test_typescript_default_and_namespace_imports():
    pairs = import_pairs(TS_SRC, "typescript")
    assert ("util", "def") in pairs
    assert ("util", "*") in pairs


def test_typescript_calls_and_method_references():
    calls, refs = calls_and_refs(TS_SRC, "typescript")
    assert "add" in calls
    assert "readFile" in calls
    assert "length" in refs
    # Argument `a`/`b` must not leak into callee names.
    assert "a" not in calls
    assert "b" not in calls


RS_SRC = b"""use std::collections::HashMap;

fn helper(x: i32) -> i32 {
    let m = HashMap::new();
    m.len()
}
"""

GO_SRC = b"""package app

import users "mypkg/users"
import "fmt"

func helper(n int) string {
    v := users.Name(n)
    return v
}
"""

JAVA_SRC = b"""import com.example.User;

class App {
    void run(User u) {
        String s = u.getName();
        Object o = new User();
    }
}
"""

KT_SRC = b"""import com.example.User

fun helper(u: User): Int {
    val s = u.name
    val unused = 1
    u.save()
    return s.length
}
"""


def test_rust_calls_references_and_imports():
    calls, refs = calls_and_refs(RS_SRC, "rust")
    assert "new" in calls
    assert "len" in calls
    # `HashMap` is the receiver of `HashMap::new`, captured as a reference.
    assert "HashMap" in refs
    assert "m" in refs
    # Function name and unused parameter are declarations, not references.
    assert "helper" not in refs
    assert "x" not in refs
    pairs = import_pairs(RS_SRC, "rust")
    assert ("std::collections", "HashMap") in pairs


def test_go_calls_references_and_imports():
    calls, refs = calls_and_refs(GO_SRC, "go")
    assert "Name" in calls
    assert "users" in refs
    assert "n" in refs
    # `v` is used in `return v`, so it is a reference at its use site.
    assert "v" in refs
    # Function name is a declaration, not a reference.
    assert "helper" not in refs
    pairs = import_pairs(GO_SRC, "go")
    assert ("mypkg/users", "users") in pairs
    assert ("fmt", "") in pairs


def test_java_calls_references_and_imports():
    calls, refs = calls_and_refs(JAVA_SRC, "java")
    assert "getName" in calls
    assert "User" in calls
    assert "u" in refs
    assert "String" in refs
    # Class name and unused local bindings are declarations, not references.
    assert "App" not in refs
    assert "s" not in refs
    assert "o" not in refs
    pairs = import_pairs(JAVA_SRC, "java")
    assert ("com.example", "User") in pairs


def test_kotlin_calls_references_and_imports():
    calls, refs = calls_and_refs(KT_SRC, "kotlin")
    assert "save" in calls
    assert "name" in refs
    assert "s" in refs
    assert "length" in refs
    # Function name and unused binding are declarations, not references.
    assert "helper" not in refs
    assert "unused" not in refs
    pairs = import_pairs(KT_SRC, "kotlin")
    assert ("com.example", "User") in pairs


def test_unsupported_language_yields_no_edges():
    edges, imports = extract_edges(b"def f(): pass\n", "cobol", "file")
    assert edges == []
    assert imports == []


def test_malformed_source_yields_no_edges(monkeypatch):
    from code_intelligence.chunking import edges as edge_mod

    def boom(language):
        raise RuntimeError("no grammar")

    monkeypatch.setattr(edge_mod, "get_language_parser", boom)
    assert extract_edges(PY_SRC, "python", "file") == ([], [])


@pytest.fixture
def store(tmp_path):
    db = LexicalStore(tmp_path / "lexical.db")
    yield db
    db.close()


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


def test_replace_file_edges_is_idempotent_per_file(store):
    store.replace_file_edges(PROJECT, "a.py", [EdgeStub("a.py", 1, "foo", "call")], [])
    store.replace_file_edges(
        PROJECT, "a.py", [EdgeStub("a.py", 9, "bar", "reference")], []
    )
    assert store.edge_count(PROJECT) == 1
    assert store.edges_for_name(PROJECT, "bar")
    assert store.edges_for_name(PROJECT, "foo") == []


def test_replace_file_edges_stores_imports(store):
    store.replace_file_edges(
        PROJECT, "a.py", [], [ImportStub("a.py", "pathlib", "Path", "python")]
    )
    rows = store.edges_for_name(PROJECT, "Path", edge_type="import")
    assert len(rows) == 1
    assert rows[0]["edge_type"] == "import"
    assert rows[0]["detail"] == "pathlib"
    # Imports carry no line attribution; the null key is not emitted.
    assert "src_line" not in rows[0]


def test_replace_file_edges_persists_src_symbol(store):
    store.replace_file_edges(
        PROJECT,
        "a.py",
        [EdgeStub("a.py", 3, "foo", "call", symbol="run")],
        [],
    )
    rows = store.edges_for_name(PROJECT, "foo")
    assert len(rows) == 1
    assert rows[0]["src_symbol"] == "run"
    # Edges without attribution store NULL, not the empty string.
    store.replace_file_edges(PROJECT, "b.py", [EdgeStub("b.py", 1, "bar", "call")], [])
    rows = store.edges_for_name(PROJECT, "bar")
    assert rows[0]["src_symbol"] is None


def test_replace_file_edges_collapses_extraction_duplicates(store):
    # ``self.add(self)`` yields the same (line, name, type) twice, as does
    # ``x + x``; a repeated import repeats the (path, name) pair. These used to
    # trip the symbol_edges / symbol_imports primary key on insert.
    edges, imports = extract_edges(
        b"import os\n"
        b"import os\n"
        b"\n"
        b"class C:\n"
        b"    def add(self, x):\n"
        b"        self.add(self)\n"
        b"        return x + x\n",
        "python",
        "a.py",
    )

    store.replace_file_edges(PROJECT, "a.py", edges, imports)

    assert (
        len(
            [
                r
                for r in store.edges_for_name(PROJECT, "self")
                if r["edge_type"] == "reference"
            ]
        )
        == 1
    )
    assert (
        len(
            [
                r
                for r in store.edges_for_name(PROJECT, "x")
                if r["edge_type"] == "reference"
            ]
        )
        == 1
    )
    assert len(store.edges_for_name(PROJECT, "os", edge_type="import")) == 1


def test_edges_for_name_filters_by_type(store):
    store.replace_file_edges(
        PROJECT,
        "a.py",
        [
            EdgeStub("a.py", 2, "helper", "call"),
            EdgeStub("a.py", 5, "helper", "reference"),
        ],
        [],
    )
    assert {r["edge_type"] for r in store.edges_for_name(PROJECT, "helper")} == {
        "call",
        "reference",
    }
    assert all(
        r["edge_type"] == "call" for r in store.edges_for_name(PROJECT, "helper", "call")
    )
    assert all(
        r["edge_type"] == "reference"
        for r in store.edges_for_name(PROJECT, "helper", "reference")
    )


def test_edges_for_name_limit(store):
    edges = [EdgeStub("a.py", i, "n", "call") for i in range(10)]
    store.replace_file_edges(PROJECT, "a.py", edges, [])
    assert len(store.edges_for_name(PROJECT, "n", "call", limit=3)) == 3


def test_edges_for_name_src_file_filter(store):
    store.replace_file_edges(
        PROJECT,
        "a.py",
        [EdgeStub("a.py", 2, "helper", "call")],
        [ImportStub("a.py", "helper", "helper", "python")],
    )
    store.replace_file_edges(
        PROJECT,
        "b.py",
        [EdgeStub("b.py", 4, "helper", "call")],
        [],
    )
    rows = store.edges_for_name(PROJECT, "helper", src_file="a.py")
    assert {r["src_file"] for r in rows} == {"a.py"}
    assert {r["edge_type"] for r in rows} == {"call", "import"}
    # Without the filter, both files are reported.
    assert {r["src_file"] for r in store.edges_for_name(PROJECT, "helper")} == {
        "a.py",
        "b.py",
    }


def test_definitions_for_name_lists_code_definitions(store):
    from code_intelligence.chunking.ast import CodeChunk

    def chunk(file, name, kind, start, end, symbol_id):
        return CodeChunk(
            project=PROJECT,
            file_path=file,
            language="python",
            symbol_name=name,
            symbol_kind=kind,
            parent_context=None,
            start_line=start,
            end_line=end,
            source=f"def {name}(): ...",
            symbol_id=symbol_id,
            qualified_name=f"mod.{name}",
        )

    store.replace_file(
        PROJECT,
        "a.py",
        [
            chunk("a.py", "helper", "function", 1, 2, "a.py:1:0"),
            chunk("a.py", "main", "function", 4, 5, "a.py:4:0"),
        ],
    )
    store.replace_file(
        PROJECT,
        "README.md",
        [chunk("README.md", "helper", "note", 1, 3, "README.md:1:0")],
    )

    rows = store.definitions_for_name(PROJECT, "helper")
    # Documentation kinds are excluded: only the code definition remains.
    assert [r["file_path"] for r in rows] == ["a.py"]
    assert rows[0]["symbol_kind"] == "function"
    assert rows[0]["symbol_id"] == "a.py:1:0"
    assert store.definitions_for_name(PROJECT, "main")
    # Exact name only: no partial matching.
    assert store.definitions_for_name(PROJECT, "help") == []


def test_remove_file_edges_deletes_both_tables(store):
    store.replace_file_edges(
        PROJECT,
        "a.py",
        [EdgeStub("a.py", 1, "x", "call")],
        [ImportStub("a.py", "os", "os", "python")],
    )
    store.remove_file_edges(PROJECT, "a.py")
    assert store.edge_count(PROJECT) == 0
    assert store.edges_for_name(PROJECT, "os") == []


from types import SimpleNamespace  # noqa: E402


class MemoryVectorStore:
    def __init__(self):
        self.files = {}

    def replace_file(self, _project, path, embedded):
        self.files[path] = [
            (path, item.chunk.symbol_id, item.chunk.source) for item in embedded
        ]

    def delete_file(self, _project, path):
        self.files.pop(path, None)

    def file_records(self, _project):
        return [row for rows in self.files.values() for row in rows]

    def count(self):
        return len(self.file_records(PROJECT))


class FakeEmbedder:
    model = "fake"

    def __init__(self):
        self.files = []

    def embed_chunks(self, chunks):
        self.files.extend({chunk.file_path for chunk in chunks})
        from code_intelligence.embedding import EmbeddedChunk

        return [EmbeddedChunk(chunk=chunk, vector=[1.0]) for chunk in chunks]


@pytest.fixture
def env(tmp_path, store):
    root = tmp_path / "src"
    root.mkdir()
    (root / "a.py").write_bytes(PY_SRC)
    return SimpleNamespace(
        root=root, store=store, embedder=FakeEmbedder(), vector=MemoryVectorStore()
    )


def test_index_file_persists_edges(env):
    index_file(
        PROJECT,
        env.root / "a.py",
        "a.py",
        "python",
        env.embedder,
        env.vector,
        env.store,
    )
    assert env.store.edge_count(PROJECT) > 0
    assert env.store.edges_for_name(PROJECT, "Path", "call")


def test_remove_file_clears_edges(env):
    index_file(
        PROJECT,
        env.root / "a.py",
        "a.py",
        "python",
        env.embedder,
        env.vector,
        env.store,
    )
    assert env.store.edge_count(PROJECT) > 0
    remove_file(PROJECT, "a.py", env.vector, env.store)
    assert env.store.edge_count(PROJECT) == 0
