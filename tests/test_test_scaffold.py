"""Tests for the generate_test_scaffold MCP tool. Runs without Qdrant/Ollama.

The fixture builds a real lexical store plus a project root on disk with a
pytest-style test file, so the convention-learning pass reads real files.
"""

import json
import threading
from types import SimpleNamespace

import pytest

from code_intelligence import server
from code_intelligence.app import AppContext
from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.storage.lexical import LexicalStore

generate_test_scaffold = server.generate_test_scaffold

PROJECT = "scaffold-project"

PYTEST_SAMPLE = '''"""Tests for `core.helper`."""

from core import helper


def test_helper():
    assert helper() is not None
'''

UNITTEST_SAMPLE = """import unittest

from core import helper


class TestHelper(unittest.TestCase):
    def test_helper(self):
        self.assertIsNotNone(helper())
"""


class EdgeStub:
    def __init__(self, file, line, name, kind, symbol=None):
        self.src_file = file
        self.src_line = line
        self.dst_name = name
        self.edge_type = kind
        self.src_symbol = symbol


def _chunk(file, name, kind, start, end, source=None):
    if source is None:
        source = f"def {name}():\n    pass\n"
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
    db = LexicalStore(tmp_path / "lexical.db")
    # core.py defines helper; other.py defines format_value (untested);
    # tests/test_core.py already covers helper via a call edge.
    db.replace_file(PROJECT, "core.py", [_chunk("core.py", "helper", "function", 1, 3)])
    db.replace_file(
        PROJECT,
        "other.py",
        [
            _chunk(
                "other.py",
                "format_value",
                "function",
                1,
                3,
                source="def format_value(value):\n    return value\n",
            )
        ],
    )
    db.replace_file_edges(
        PROJECT,
        "tests/test_core.py",
        [EdgeStub("tests/test_core.py", 3, "helper", "call", "test_helper")],
        [],
    )
    db.replace_file(
        PROJECT,
        "tests/test_core.py",
        [_chunk("tests/test_core.py", "test_helper", "function", 1, 5, source=PYTEST_SAMPLE)],
    )

    (tmp_path / "core.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
    (tmp_path / "other.py").write_text(
        "def format_value(value):\n    return value\n", encoding="utf-8"
    )
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_core.py").write_text(PYTEST_SAMPLE, encoding="utf-8")

    runtime = SimpleNamespace(
        name=PROJECT,
        index_lock=threading.RLock(),
        root=tmp_path,
        lexical_store=db,
    )
    state = AppContext(
        projects={PROJECT: runtime},
        embedder=object(),
        lock=threading.RLock(),
        configured_projects={},
    )
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    yield ctx, db, tmp_path
    db.close()


def test_scaffold_extends_covering_test_file(env):
    ctx, _db, _root = env
    payload = json.loads(generate_test_scaffold("helper", ctx))

    assert payload["project"] == PROJECT
    assert payload["ambiguous"] is False
    assert payload["mode"] == "extend"
    assert payload["target_path"] == "tests/test_core.py"

    existing = payload["existing_tests"]
    assert existing[0]["file_path"] == "tests/test_core.py"
    assert "test_helper" in existing[0]["test_symbols"]

    conventions = payload["conventions"]
    assert conventions["framework"] == "pytest"
    assert conventions["style"] == "function"
    assert conventions["sample_files"] == ["tests/test_core.py"]

    assert "def test_helper" in payload["scaffold"]
    assert "from core import helper" in payload["scaffold"]


def test_scaffold_creates_new_test_file_for_untested_symbol(env):
    ctx, _db, _root = env
    payload = json.loads(generate_test_scaffold("format_value", ctx))

    assert payload["existing_tests"] == []
    assert payload["mode"] == "create"
    # The tests/ directory and file naming come from the sampled convention.
    assert payload["target_path"] == "tests/test_other.py"
    assert "from other import format_value" in payload["scaffold"]
    assert "def test_format_value" in payload["scaffold"]


def test_unittest_style_is_learned_from_samples(env):
    ctx, _db, root = env
    (root / "tests" / "test_core.py").write_text(UNITTEST_SAMPLE, encoding="utf-8")

    payload = json.loads(generate_test_scaffold("format_value", ctx))

    conventions = payload["conventions"]
    assert conventions["framework"] == "unittest"
    assert conventions["style"] == "class"
    assert "unittest.TestCase" in payload["scaffold"]
    assert "class TestFormatValue" in payload["scaffold"]


def test_unreadable_sample_is_reported(env):
    ctx, _db, root = env
    (root / "tests" / "test_core.py").unlink()

    payload = json.loads(generate_test_scaffold("format_value", ctx))

    assert payload["conventions"]["sample_files"] == []
    # Defaults kick in and the unreadable sample is flagged in notes.
    assert payload["conventions"]["framework"] == "pytest"
    assert payload["target_path"] == "tests/test_other.py"
    assert any("not readable" in note for note in payload["notes"])


def test_ambiguous_definitions_flag(env):
    ctx, db, _root = env
    db.replace_file(
        PROJECT,
        "other.py",
        [
            _chunk("other.py", "helper", "function", 1, 3),
            _chunk("other.py", "format_value", "function", 5, 7),
        ],
    )
    payload = json.loads(generate_test_scaffold("helper", ctx))

    assert payload["ambiguous"] is True
    assert {d["file_path"] for d in payload["definitions"]} == {"core.py", "other.py"}
    # The scaffold targets the first definition by file order and says so.
    assert "from core import helper" in payload["scaffold"]
    assert any("multiple files" in note for note in payload["notes"])


def test_unknown_symbol_error(env):
    ctx, _db, _root = env
    payload = json.loads(generate_test_scaffold("nosuchsymbol", ctx))
    assert "no indexed definitions" in payload["error"]


def test_unknown_project_error(env):
    ctx, _db, _root = env
    payload = json.loads(generate_test_scaffold("helper", ctx, project="nope"))
    assert "error" in payload
    assert payload["available_projects"] == [PROJECT]
