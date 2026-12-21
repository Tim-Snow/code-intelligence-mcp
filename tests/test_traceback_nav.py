"""Unit tests for stack-trace navigation (traceback_nav.py).

Runs without Qdrant/Ollama: the lexical store is a real SQLite store on
tmp_path with hand-written chunks and edges.
"""

import pytest

from code_intelligence import traceback_nav as tnav
from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.storage.lexical import LexicalStore

PROJECT = "traceback-project"


class EdgeStub:
    def __init__(self, file, line, name, kind="call", symbol=None):
        self.src_file = file
        self.src_line = line
        self.dst_name = name
        self.edge_type = kind
        self.src_symbol = symbol
        self.receiver = None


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
def store(tmp_path):
    """app.py: main (1-5) calls helper at line 3; core.py: helper (7-12)."""
    db = LexicalStore(tmp_path / "lexical.db")
    db.replace_file_edges(
        PROJECT, "app.py", [EdgeStub("app.py", 3, "helper", symbol="main")], []
    )
    db.replace_file(PROJECT, "app.py", [_chunk("app.py", "main", "function", 1, 5)])
    db.replace_file_edges(PROJECT, "core.py", [], [])
    db.replace_file(PROJECT, "core.py", [_chunk("core.py", "helper", "function", 7, 12)])
    yield db
    db.close()


TRACEBACK = """Traceback (most recent call last):
  File "{root}/app.py", line 3, in main
    run()
  File "{root}/core.py", line 9, in helper
    return parse(value)
ValueError: bad input
"""

PYTEST_TRACEBACK = """
app.py:3: in main
    run()
core.py:9: in helper
    return parse(value)
E   ValueError: bad input
"""


def _traceback(root):
    return TRACEBACK.format(root=root)


def test_parse_traceback_extracts_frames_and_exception():
    parsed = tnav.parse_traceback(_traceback("/proj"))
    assert parsed["exception"] == "ValueError: bad input"
    assert parsed["truncated"] is False
    assert parsed["frames"] == [
        {"file": "/proj/app.py", "line": 3, "function": "main"},
        {"file": "/proj/core.py", "line": 9, "function": "helper"},
    ]


def test_parse_traceback_falls_back_to_pytest_short_form():
    parsed = tnav.parse_traceback(PYTEST_TRACEBACK)
    assert parsed["exception"] == "ValueError: bad input"
    assert [(f["file"], f["line"], f["function"]) for f in parsed["frames"]] == [
        ("app.py", 3, "main"),
        ("core.py", 9, "helper"),
    ]


def test_parse_traceback_without_frames():
    parsed = tnav.parse_traceback("nothing recognizable here")
    assert parsed["frames"] == []
    assert parsed["exception"] is None


def test_parse_traceback_caps_frames():
    text = "\n".join(f'  File "f.py", line {i}, in fn' for i in range(tnav.MAX_FRAMES + 25))
    parsed = tnav.parse_traceback(text)
    assert len(parsed["frames"]) == tnav.MAX_FRAMES
    assert parsed["truncated"] is True


def test_navigate_maps_frames_to_symbols_and_call_chain(store, tmp_path):
    result = tnav.navigate(store, PROJECT, _traceback(tmp_path), root=tmp_path)
    assert result["frame_count"] == 2
    assert result["call_chain"] == ["main", "helper"]
    first, second = result["frames"]
    assert first["file"] == "app.py"
    assert first["indexed"] is True
    assert first["symbol"]["symbol_name"] == "main"
    assert first["symbol"]["symbol_id"] == "app.py::main"
    assert second["symbol"]["symbol_name"] == "helper"
    # helper is called by main: the static caller trace finds it.
    hops = second["callers"]["hops"]
    assert hops[0]["callers"][0]["caller_symbol"] == "main"


def test_navigate_relativises_paths_outside_root(store, tmp_path):
    text = _traceback(str(tmp_path / "nested"))
    result = tnav.navigate(store, PROJECT, text, root=tmp_path)
    # Path is not under the root: kept as written, reported unindexed.
    frame = result["frames"][0]
    assert frame["indexed"] is False
    assert frame["symbol"] is None
    assert frame["file"].endswith("app.py")


def test_navigate_reports_unindexed_file(store, tmp_path):
    text = 'Traceback:\n  File "ghost.py", line 4, in gone\nRuntimeError: nope\n'
    result = tnav.navigate(store, PROJECT, text, root=tmp_path)
    assert result["frame_count"] == 1
    assert result["call_chain"] == []
    frame = result["frames"][0]
    assert frame["indexed"] is False
    assert frame["symbol"] is None
    assert frame["file"] == "ghost.py"


def test_navigate_line_outside_every_definition_has_no_symbol(store, tmp_path):
    text = 'Traceback:\n  File "core.py", line 2, in module\nRuntimeError: nope\n'
    result = tnav.navigate(store, PROJECT, text, root=tmp_path)
    frame = result["frames"][0]
    assert frame["indexed"] is True
    assert frame["symbol"] is None