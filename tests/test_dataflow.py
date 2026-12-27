"""Unit tests for cross-function data-flow tracing (dataflow). Runs without Qdrant/Ollama."""

import pytest

from code_intelligence import dataflow
from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.storage.lexical import LexicalStore

PROJECT = "dataflow-project"


def _chunk(file, name, start, end):
    return CodeChunk(
        project=PROJECT,
        file_path=file,
        language="python",
        symbol_name=name,
        symbol_kind="function",
        parent_context=None,
        start_line=start,
        end_line=end,
        source=f"def {name}():\n    pass",
        symbol_id=f"{file}::{name}",
        qualified_name=name,
    )


@pytest.fixture
def workspace(tmp_path):
    """Small multi-file Python project on disk plus a seeded lexical index.

    Layout:
      a.py: double(x, extra=0) at 1-2; main(a, b) at 5-8 calling double.
      b.py: a same-named double(x, extra=0) at 1-2 (ambiguity).
      c.py: use_extern (unresolved callee), f/g (mutual recursion),
            single(x) / call_single (keyword unmappable to a param).
      d.py: w -> v -> u -> return (three-hop chain).
      e.py: compose(v, w) at 1-2; chain(n) at 5-7 with an alias copy and
            a composite (``copy + 1``) argument.
    """
    (tmp_path / "a.py").write_text(
        "def double(x, extra=0):\n"
        "    return x * 2 + extra\n"
        "\n"
        "\n"
        "def main(a, b):\n"
        "    total = a + b\n"
        "    doubled = double(total, extra=b)\n"
        "    return doubled + total\n"
    )
    (tmp_path / "b.py").write_text("def double(x, extra=0):\n    return x * 3 + extra\n")
    (tmp_path / "c.py").write_text(
        "def use_extern(x):\n"
        "    return mystery(x) + x\n"
        "\n"
        "\n"
        "def f(x):\n"
        "    return g(x) + x\n"
        "\n"
        "\n"
        "def g(x):\n"
        "    return f(x)\n"
        "\n"
        "\n"
        "def single(x):\n"
        "    return x + 1\n"
        "\n"
        "\n"
        "def call_single(a, b):\n"
        "    return single(a, extra=b)\n"
    )
    (tmp_path / "d.py").write_text(
        "def w(x):\n"
        "    return v(x) + x\n"
        "\n"
        "\n"
        "def v(x):\n"
        "    return u(x)\n"
        "\n"
        "\n"
        "def u(x):\n"
        "    return x\n"
    )
    (tmp_path / "e.py").write_text(
        "def compose(v, w):\n"
        "    return v + w\n"
        "\n"
        "\n"
        "def chain(n):\n"
        "    copy = n\n"
        "    return compose(copy + 1, 2)\n"
    )
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file(
        PROJECT,
        "a.py",
        [
            _chunk("a.py", "double", 1, 2),
            _chunk("a.py", "main", 5, 8),
        ],
    )
    db.replace_file(PROJECT, "b.py", [_chunk("b.py", "double", 1, 2)])
    db.replace_file(
        PROJECT,
        "c.py",
        [
            _chunk("c.py", "use_extern", 1, 2),
            _chunk("c.py", "f", 5, 6),
            _chunk("c.py", "g", 9, 10),
            _chunk("c.py", "single", 13, 14),
            _chunk("c.py", "call_single", 17, 18),
        ],
    )
    db.replace_file(
        PROJECT,
        "d.py",
        [
            _chunk("d.py", "w", 1, 2),
            _chunk("d.py", "v", 5, 6),
            _chunk("d.py", "u", 9, 10),
        ],
    )
    db.replace_file(
        PROJECT,
        "e.py",
        [
            _chunk("e.py", "compose", 1, 2),
            _chunk("e.py", "chain", 5, 7),
        ],
    )
    yield db, tmp_path
    db.close()


def test_result_start_metadata(workspace):
    db, root = workspace
    result = dataflow.trace_data_flow(db, PROJECT, root, "a.py::main", "a")
    assert result["symbol_id"] == "a.py::main"
    assert result["symbol_name"] == "main"
    assert result["file_path"] == "a.py"
    assert result["language"] == "python"
    assert result["start_line"] == 5
    assert result["end_line"] == 8
    assert result["variable"] == "a"
    assert result["max_depth"] == 3
    assert result["count"] == 1
    assert result["truncated"] is False
    step = result["steps"][0]
    assert step["depth"] == 1
    assert step["variable"] == "a"
    assert step["action"] == "use"
    assert step["sink"] == "use"
    assert step["line"] == 6
    assert step["dst_symbol_id"] is None
    assert step["ambiguous"] == []


def test_trace_keyword_mapping(workspace):
    db, root = workspace
    result = dataflow.trace_data_flow(db, PROJECT, root, "a.py::main", "b")
    assert result["count"] == 3
    assert result["truncated"] is False
    call = next(s for s in result["steps"] if s["action"] == "call-argument")
    assert call["callee"] == "double"
    assert call["keyword"] == "extra"
    assert call["mapping"] == "keyword"
    assert call["dst_symbol_id"] == "a.py::double"
    assert call["dst_variable"] == "extra"
    callee = next(s for s in result["steps"] if s["symbol_id"] == "a.py::double")
    assert callee["depth"] == 2
    assert callee["variable"] == "extra"
    assert callee["sink"] == "return"


def test_trace_positional_and_ambiguity(workspace):
    db, root = workspace
    result = dataflow.trace_data_flow(db, PROJECT, root, "a.py::main", "total")
    assert result["count"] == 3
    call = result["steps"][0]
    assert call["action"] == "call-argument"
    assert call["callee"] == "double"
    assert call["argument_position"] == 0
    assert call["keyword"] is None
    assert call["mapping"] == "positional"
    assert call["dst_symbol_id"] == "a.py::double"
    assert call["dst_variable"] == "x"
    # Same-file double preferred; the b.py double reported as alternate.
    assert [c["file_path"] for c in call["ambiguous"]] == ["b.py"]
    assert result["steps"][1]["sink"] == "return"
    assert result["steps"][2]["symbol_id"] == "a.py::double"
    assert result["steps"][2]["sink"] == "return"


def test_trace_positional_into_simple_callee(workspace):
    db, root = workspace
    result = dataflow.trace_data_flow(db, PROJECT, root, "c.py::call_single", "a")
    assert result["count"] == 2
    call = result["steps"][0]
    assert call["callee"] == "single"
    assert call["argument_position"] == 0
    assert call["mapping"] == "positional"
    assert call["dst_variable"] == "x"
    assert result["steps"][1]["symbol_id"] == "c.py::single"
    assert result["steps"][1]["sink"] == "return"


def test_trace_through_alias_and_composite(workspace):
    db, root = workspace
    result = dataflow.trace_data_flow(db, PROJECT, root, "e.py::chain", "n")
    assert result["truncated"] is False
    copy_line = result["steps"][0]
    assert copy_line["action"] == "use"
    assert copy_line["alias"] is None
    call = result["steps"][1]
    assert call["action"] == "call-argument"
    assert call["callee"] == "compose"
    assert call["alias"] == "copy"
    assert call["composite_operator"] == "+"
    assert call["mapping"] == "positional"
    assert call["dst_variable"] == "v"
    assert result["steps"][-1]["symbol_id"] == "e.py::compose"
    assert result["steps"][-1]["sink"] == "return"


def test_dynamic_scope_variable_traced_across_calls(workspace):
    db, root = workspace
    result = dataflow.trace_data_flow(db, PROJECT, root, "e.py::compose", "n")
    # ``n`` is not defined in ``compose``: traced as a dynamic-scope read,
    # with no occurrences, so the trace is empty rather than an error.
    assert result["count"] == 0
    assert result["truncated"] is False


def test_unresolved_callee(workspace):
    db, root = workspace
    result = dataflow.trace_data_flow(db, PROJECT, root, "c.py::use_extern", "x")
    assert result["count"] == 2
    call = next(s for s in result["steps"] if s["action"] == "call-argument")
    assert call["callee"] == "mystery"
    assert call["sink"] == "unresolved"
    assert call["ambiguous"] == []
    assert call["dst_symbol_id"] is None
    assert any(s["sink"] == "return" for s in result["steps"])


def test_unmapped_keyword_argument(workspace):
    db, root = workspace
    result = dataflow.trace_data_flow(db, PROJECT, root, "c.py::call_single", "b")
    assert result["count"] == 1
    step = result["steps"][0]
    assert step["callee"] == "single"
    assert step["keyword"] == "extra"
    assert step["mapping"] == "unmapped"
    assert step["sink"] == "unmapped"
    assert step["dst_symbol_id"] == "c.py::single"
    assert step["dst_variable"] is None


def test_cycle_guard(workspace):
    db, root = workspace
    result = dataflow.trace_data_flow(db, PROJECT, root, "c.py::f", "x", max_depth=10)
    # f -> g -> f; the already-seen (f, x) state is not revisited.
    assert [s["symbol_id"] for s in result["steps"]] == [
        "c.py::f",
        "c.py::f",
        "c.py::g",
    ]
    assert result["truncated"] is False


def test_call_depth_limit(workspace):
    db, root = workspace
    shallow = dataflow.trace_data_flow(db, PROJECT, root, "d.py::w", "x", max_depth=2)
    assert [s["symbol_id"] for s in shallow["steps"]] == ["d.py::w", "d.py::w", "d.py::v"]
    assert shallow["truncated"] is True
    full = dataflow.trace_data_flow(db, PROJECT, root, "d.py::w", "x")
    assert [s["symbol_id"] for s in full["steps"]] == [
        "d.py::w",
        "d.py::w",
        "d.py::v",
        "d.py::u",
    ]
    assert full["truncated"] is False
    assert full["steps"][-1]["sink"] == "return"


def test_truncation_by_limit(workspace):
    db, root = workspace
    result = dataflow.trace_data_flow(db, PROJECT, root, "a.py::main", "total", limit=2)
    assert result["count"] == 2
    assert result["truncated"] is True


def test_bounds_clamped(workspace):
    db, root = workspace
    result = dataflow.trace_data_flow(db, PROJECT, root, "a.py::main", "b", max_depth=0, limit=1)
    assert result["max_depth"] == 1
    assert result["count"] == 1
    assert result["truncated"] is True


def test_unknown_symbol_raises(workspace):
    db, root = workspace
    with pytest.raises(ValueError):
        dataflow.trace_data_flow(db, PROJECT, root, "nope::nope")


def test_missing_source_raises(workspace):
    db, root = workspace
    db.replace_file(PROJECT, "gone.py", [_chunk("gone.py", "ghost", 1, 2)])
    with pytest.raises(ValueError):
        dataflow.trace_data_flow(db, PROJECT, root, "gone.py::ghost")


def test_unsupported_language_raises(workspace):
    db, root = workspace
    (root / "e.c").write_text("int add(int a) { return a; }\n")
    db.replace_file(
        PROJECT,
        "e.c",
        [
            CodeChunk(
                project=PROJECT,
                file_path="e.c",
                language="c",
                symbol_name="add",
                symbol_kind="function",
                parent_context=None,
                start_line=1,
                end_line=1,
                source="int add(int a) { return a; }",
                symbol_id="e.c::add",
                qualified_name="add",
            )
        ],
    )
    with pytest.raises(ValueError):
        dataflow.trace_data_flow(db, PROJECT, root, "e.c::add", "a")
