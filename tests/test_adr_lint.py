"""Unit tests for MADR ADR linting: the core validation in
code_intelligence.chunking.docs, the pre-index lint hook in the shared
indexing pipeline and the ``lint_adr`` MCP tool handler.

Runs without Qdrant/Ollama: tool tests stub the runtime like the
write-tool tests.
"""

import asyncio
import json
import threading
from types import SimpleNamespace

from code_intelligence.chunking.docs import (
    is_adr_document,
    lint_adr,
    lint_adr_document,
)
from code_intelligence.tools.adr import lint_adr as server_lint_adr
from code_intelligence.tools.filesystem import write_file as server_write_file


VALID_ADR = (
    "# 0007 - Use MADR for decision records\n\n"
    "## Status\n\nAccepted\n\n"
    "## Context\n\nWe need durable records.\n\n"
    "## Decision\n\nAdopt MADR.\n\n"
    "## Consequences\n\nSlightly more work per change.\n"
)


def test_valid_record_has_no_issues():
    result = lint_adr(VALID_ADR)
    assert result["valid"] is True
    assert result["issues"] == []
    assert result["title"] == "0007 - Use MADR for decision records"
    assert result["status"] == "Accepted"


def test_missing_required_sections_are_reported():
    text = "# 0008 - Draft\n\n## Status\n\nProposed\n"
    result = lint_adr(text)
    assert result["valid"] is False
    assert result["missing_sections"] == ["context", "decision", "consequences"]
    assert "missing required section: context" in result["issues"]


def test_empty_required_section_is_reported():
    text = VALID_ADR.replace("We need durable records.", "")
    result = lint_adr(text)
    assert result["empty_sections"] == ["context"]
    assert "empty section: context" in result["issues"]
    assert result["valid"] is False


def test_unrecognized_status_value_is_reported():
    text = VALID_ADR.replace("Accepted", "Mostly fine")
    result = lint_adr(text)
    assert result["status"] == "Mostly fine"
    assert any("Status" in issue for issue in result["issues"])
    assert result["valid"] is False


def test_superseded_status_value_is_accepted():
    text = VALID_ADR.replace("Accepted", "Superseded by ADR-0008")
    result = lint_adr(text)
    assert result["valid"] is True


def test_inline_status_value_is_recognized():
    text = VALID_ADR.replace("## Status\n\nAccepted\n", "## Status: Accepted\n")
    result = lint_adr(text)
    assert result["status"] == "Accepted"
    assert result["valid"] is True


def test_missing_title_is_reported():
    text = VALID_ADR.replace("# 0007 - Use MADR for decision records\n\n", "")
    result = lint_adr(text)
    assert result["title"] is None
    assert "missing title heading" in result["issues"]
    assert result["valid"] is False


def test_lint_gate_skips_non_adr_documents():
    # A README is never linted, even with MADR-style sections present.
    text = "# Project README\n\n## Status\n\nDraft\n"
    assert lint_adr_document("README.md", "markdown", text) == []


def test_lint_gate_reports_issues_for_adr_records():
    text = "# 0008 - Draft\n\n## Status\n\nProposed\n"
    issues = lint_adr_document("docs/adr/0008-draft.md", "markdown", text)
    assert "missing required section: context" in issues


def test_content_based_adr_detection_lints():
    assert is_adr_document("docs/notes/record.md", "markdown", VALID_ADR)
    issues = lint_adr_document(
        "docs/notes/record.md", "markdown",
        "## Status\n\nProposed\n\n## Context\n\nWe need records.\n",
    )
    assert "missing title heading" in issues


def _make_lint_state(tmp_path, files):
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
    return json.loads(handler(ctx=ctx, **kwargs))


def _call_async(handler, state, **kwargs):
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    return json.loads(asyncio.run(handler(ctx=ctx, **kwargs)))


def test_tool_lints_valid_record(tmp_path):
    state = _make_lint_state(tmp_path, {"docs/adr/0007-use-madr.md": VALID_ADR})
    payload = _call(server_lint_adr, state, file_path="docs/adr/0007-use-madr.md")
    assert payload["valid"] is True
    assert payload["is_adr"] is True
    assert payload["issues"] == []
    assert payload["status"] == "Accepted"


def test_tool_reports_missing_sections(tmp_path):
    state = _make_lint_state(
        tmp_path, {"docs/adr/0008-draft.md": "# 0008 - Draft\n\n## Status\n\nProposed\n"}
    )
    payload = _call(server_lint_adr, state, file_path="docs/adr/0008-draft.md")
    assert payload["valid"] is False
    assert payload["missing_sections"] == ["context", "decision", "consequences"]
    assert "missing required section: context" in payload["issues"]


def test_tool_marks_non_adr_paths(tmp_path):
    state = _make_lint_state(tmp_path, {"README.md": VALID_ADR})
    payload = _call(server_lint_adr, state, file_path="README.md")
    assert payload["is_adr"] is False
    assert payload["valid"] is True


def test_tool_rejects_non_markdown(tmp_path):
    state = _make_lint_state(tmp_path, {"notes.txt": "hello"})
    payload = _call(server_lint_adr, state, file_path="notes.txt")
    assert "Markdown" in payload["error"]


def test_tool_rejects_path_escape(tmp_path):
    state = _make_lint_state(tmp_path, {"docs/adr/0007.md": VALID_ADR})
    payload = _call(server_lint_adr, state, file_path="../outside.md")
    assert "escapes the project root" in payload["error"]


def test_tool_unknown_project(tmp_path):
    state = _make_lint_state(tmp_path, {"docs/adr/0007.md": VALID_ADR})
    payload = _call(server_lint_adr, state, project="nope", file_path="docs/adr/0007.md")
    assert "Unknown project" in payload["error"]
    assert payload["available_projects"] == ["proj"]


def _make_write_state(tmp_path):
    """State with stub stores for the write_file reindex path."""
    root = tmp_path / "proj"
    root.mkdir()
    runtime = SimpleNamespace(
        name="proj",
        root=root,
        index_path=tmp_path / "idx",
        excluded_dirs=frozenset(),
        index_lock=threading.RLock(),
        vector_store=SimpleNamespace(
            replace_file=lambda project, rel, embedded: None,
        ),
        lexical_store=SimpleNamespace(
            mark_pending=lambda project, rel: None,
            replace_file=lambda project, rel, chunks, content_hash=None: None,
            replace_file_edges=lambda project, rel, edges, imports: None,
        ),
    )
    state = SimpleNamespace(
        lock=threading.RLock(),
        projects={"proj": runtime},
        embedder=SimpleNamespace(
            embed_chunks=lambda chunks: [(chunk, [0.1] * 4) for chunk in chunks]
        ),
    )
    return state


def test_write_reports_adr_warnings(tmp_path):
    state = _make_write_state(tmp_path)
    text = "# 0008 - Draft\n\n## Status\n\nProposed\n"
    payload = _call_async(
        server_write_file, state, path="docs/adr/0008-draft.md", content=text
    )
    assert payload["reindexed"] is True
    assert "missing required section: context" in payload["adr_warnings"]


def test_write_omits_warnings_for_valid_adr(tmp_path):
    state = _make_write_state(tmp_path)
    payload = _call_async(
        server_write_file,
        state,
        path="docs/adr/0007-use-madr.md",
        content=VALID_ADR,
    )
    assert payload["reindexed"] is True
    assert "adr_warnings" not in payload


def test_write_omits_warnings_for_non_adr(tmp_path):
    state = _make_write_state(tmp_path)
    payload = _call_async(
        server_write_file, state, path="README.md", content="# Title\n\n## Status\n"
    )
    assert payload["reindexed"] is True
    assert "adr_warnings" not in payload