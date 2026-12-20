"""Regression tests for the human-readable chunk ``symbol_id`` scheme.

``symbol_id`` is a per-file, 1-based source locator — readable and greppable,
not a 64-hex digest:

* code chunks:  ``<relative_path>:<line>:<column>``       (``ast.make_symbol_id``)
* doc/config:   ``<relative_path>:<start_line>:<end_line>`` (``docs``)

Both must stay unique within a file, including the cases that used to collide
under a name-only id: several symbols on one line, and repeated headings.
"""

from pathlib import Path

from code_intelligence.chunking.ast import extract_chunks
from code_intelligence.chunking.docs import extract_doc_chunks

PROJECT = "demo"


def _code(relative_path: str, source: str, language: str):
    return extract_chunks(
        Path(relative_path), relative_path, language, source.encode("utf-8"),
        PROJECT,
    )


def _doc(relative_path: str, text: str, language: str):
    return extract_doc_chunks(
        Path(relative_path), relative_path, language, text.encode("utf-8"),
        PROJECT,
    )


def _assert_readable(relative_path: str, symbol_id: str) -> None:
    # Unpacking two colons enforces the ``<rel>:<n>:<n>`` shape; a 64-hex
    # digest (no colons) would raise here.
    rel_part, first, second = symbol_id.split(":", 2)
    assert rel_part == relative_path
    assert first.isdigit() and int(first) >= 1
    assert second.isdigit() and int(second) >= 1


def test_code_symbol_id_is_position_based_and_readable():
    chunks = _code(
        "clause.ts", "const a = () => 1;\nexport const c = () => 3;\n", "typescript"
    )
    assert chunks
    for chunk in chunks:
        _assert_readable("clause.ts", chunk.symbol_id)


def test_code_symbol_ids_unique_for_symbols_on_one_line():
    # Two arrow functions on the SAME line need distinct ids; only the column
    # can separate them, which is exactly why the id carries a column.
    chunks = _code("pair.ts", "const a = () => 1, b = () => 2;\n", "typescript")
    same_line = [c for c in chunks if c.start_line == 1]
    assert len(same_line) >= 2
    ids = [c.symbol_id for c in same_line]
    assert len(set(ids)) == len(ids), ids
    assert len({c.symbol_id for c in same_line}) > 1
    assert all(i.startswith("pair.ts:1:") for i in ids)


def test_code_symbol_ids_unique_within_a_file():
    source = (
        "class Shape:\n"
        "    def area(self):\n"
        "        return 4.0\n"
        "    def perimeter(self):\n"
        "        return 2.0\n"
        "\n"
        "def describe(shape):\n"
        "    return f'{shape.area()} / {shape.perimeter()}'\n"
    )
    chunks = _code("shapes.py", source, "python")
    assert chunks
    ids = [c.symbol_id for c in chunks]
    assert len(set(ids)) == len(ids), ids
    for chunk in chunks:
        _assert_readable("shapes.py", chunk.symbol_id)


def test_doc_symbol_ids_are_span_based_and_unique():
    # Repeated headings used to collide on ``file:start_line``; the span
    # (start_line..end_line) must disambiguate them.
    text = (
        "# Overview\nintro\n"
        "## Setup\nsteps\n"
        "## Setup\nmore steps\n"
        "# Overview\nagain\n"
    )
    chunks = _doc("dup.md", text, "markdown")
    assert [c.symbol_name for c in chunks].count("Setup") >= 2
    ids = [c.symbol_id for c in chunks]
    assert len(set(ids)) == len(ids), ids
    for chunk in chunks:
        assert chunk.symbol_id == f"dup.md:{chunk.start_line}:{chunk.end_line}"
        _assert_readable("dup.md", chunk.symbol_id)


def test_doc_config_symbol_ids_are_unique():
    # Each top-level key/section is its own chunk with a distinct span.
    for rel, text, language in [
        ("cfg.yaml", "alpha:\n  k: v\n\nbeta:\n  k: w\ngamma: z\n", "yaml"),
        ("c.json", '{"a": 1, "b": 2, "c": 3}\n', "json"),
    ]:
        chunks = _doc(rel, text, language)
        assert chunks
        ids = [c.symbol_id for c in chunks]
        assert len(set(ids)) == len(ids), ids
        for chunk in chunks:
            assert chunk.symbol_id == f"{rel}:{chunk.start_line}:{chunk.end_line}"


def test_derived_ids_are_prefix_scoped_to_their_file():
    # The get_file_structure -> data_flow/get_symbol workflow and the
    # reconciliation migration both rely on the derivation invariant: every
    # id produced by the current scheme starts with ``<file_path>:``. Legacy
    # 64-hex digests fail this prefix check and get re-indexed.
    code = _code("src/app.py", "def run():\n    return 1\n", "python")
    docs = _doc("README.md", "# Title\nbody text\n", "markdown")
    assert code and docs
    for chunk in code + docs:
        assert chunk.symbol_id.startswith(chunk.file_path + ":"), chunk.symbol_id
        _assert_readable(chunk.file_path, chunk.symbol_id)