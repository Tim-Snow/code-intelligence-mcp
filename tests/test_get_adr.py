"""Unit tests for the ``get_adr`` MCP tool handler: full-record reads of
Markdown ADR files (sections, line ranges, MADR lint fields).

Runs without Qdrant/Ollama: the handler reads from disk like ``lint_adr``,
so tests stub the runtime with a bare project root.
"""

import asyncio
import json
import threading
from types import SimpleNamespace

from code_intelligence.tools.adr import get_adr as server_get_adr


VALID_ADR = (
    "# 0007 - Use MADR for decision records\n\n"
    "## Status\n\nAccepted\n\n"
    "## Context\n\nWe need durable records.\n\n"
    "## Decision\n\nAdopt MADR.\n\n"
    "## Consequences\n\nSlightly more work per change.\n"
)


def _make_state(tmp_path, files):
    root = tmp_path / "proj"
    root.mkdir()
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    runtime = SimpleNamespace(name="proj", root=root)
    state = SimpleNamespace(lock=threading.RLock(), projects={"proj": runtime})
    return state


def _call(handler, state, **kwargs):
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    return json.loads(asyncio.run(handler(ctx=ctx, **kwargs)))


def test_full_record_returns_all_sections(tmp_path):
    state = _make_state(tmp_path, {"docs/adr/0007-use-madr.md": VALID_ADR})
    payload = _call(server_get_adr, state, file_path="docs/adr/0007-use-madr.md")
    assert payload["is_adr"] is True
    assert payload["title"] == "0007 - Use MADR for decision records"
    assert payload["status"] == "Accepted"
    assert payload["valid"] is True
    assert payload["issues"] == []
    assert payload["section_count"] == 5
    headings = [section["heading"] for section in payload["sections"]]
    assert headings == [
        "0007 - Use MADR for decision records",
        "Status",
        "Context",
        "Decision",
        "Consequences",
    ]


def test_sections_carry_line_ranges_and_content(tmp_path):
    state = _make_state(tmp_path, {"docs/adr/0007-use-madr.md": VALID_ADR})
    payload = _call(server_get_adr, state, file_path="docs/adr/0007-use-madr.md")
    status_section = payload["sections"][1]
    assert status_section["start_line"] == 3
    assert status_section["end_line"] == 5
    assert status_section["content"].startswith("## Status")
    assert "Accepted" in status_section["content"]
    # Line ranges are contiguous with the record layout (1-based).
    first, last = payload["sections"][0], payload["sections"][-1]
    assert first["start_line"] == 1
    assert last["end_line"] == len(VALID_ADR.splitlines())


def test_invalid_record_still_returns_sections(tmp_path):
    text = "# 0008 - Draft\n\n## Status\n\nProposed\n"
    state = _make_state(tmp_path, {"docs/adr/0008-draft.md": text})
    payload = _call(server_get_adr, state, file_path="docs/adr/0008-draft.md")
    assert payload["valid"] is False
    assert "missing required section: context" in payload["issues"]
    assert payload["section_count"] == 2
    assert payload["sections"][0]["heading"] == "0008 - Draft"


def test_works_without_index(tmp_path):
    # No store stubs: the read path touches only the filesystem.
    state = _make_state(tmp_path, {"docs/adr/0007-use-madr.md": VALID_ADR})
    payload = _call(server_get_adr, state, file_path="docs/adr/0007-use-madr.md")
    assert payload["section_count"] == 5


def test_rejects_non_markdown(tmp_path):
    state = _make_state(tmp_path, {"notes.txt": "hello"})
    payload = _call(server_get_adr, state, file_path="notes.txt")
    assert "Markdown" in payload["error"]


def test_rejects_missing_file(tmp_path):
    state = _make_state(tmp_path, {"docs/adr/0007-use-madr.md": VALID_ADR})
    payload = _call(server_get_adr, state, file_path="docs/adr/0009-missing.md")
    assert "Not a file" in payload["error"]


def test_rejects_path_escape(tmp_path):
    state = _make_state(tmp_path, {"docs/adr/0007-use-madr.md": VALID_ADR})
    payload = _call(server_get_adr, state, file_path="../outside.md")
    assert "escapes the project root" in payload["error"]


def test_unknown_project(tmp_path):
    state = _make_state(tmp_path, {"docs/adr/0007-use-madr.md": VALID_ADR})
    payload = _call(
        server_get_adr, state, project="nope", file_path="docs/adr/0007-use-madr.md"
    )
    assert "Unknown project" in payload["error"]
    assert payload["available_projects"] == ["proj"]