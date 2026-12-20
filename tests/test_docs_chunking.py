"""Unit tests for the structural documentation/config chunker.

Regression focus: dense content (digits, symbols, very long lines) must
never produce a single chunk that exceeds the character budget, or the
local embedding model rejects the input (400, context overflow).
"""

from pathlib import Path

import pytest

from code_intelligence.chunking.docs import (
    MAX_DOC_CHUNK_CHARS,
    MAX_DOC_CHUNK_LINES,
    extract_doc_chunks,
    kind_for_file,
)

PROJECT = "demo"


def _extract(relative_path: str, text: str, language: str):
    return extract_doc_chunks(
        Path(relative_path), relative_path, language, text.encode("utf-8"),
        PROJECT,
    )


def _assert_within_budget(chunks):
    assert chunks
    for chunk in chunks:
        assert len(chunk.source) <= MAX_DOC_CHUNK_CHARS


def test_text_dense_file_stays_within_char_budget():
    # Mirrors the advent-of-code res/2022/14.txt failure: 164 lines of
    # dense coordinate arrows, ~27k characters total.
    text = "\n".join(
        " -> ".join(f"{500 + i},{100 + i * 3}" for i in range(28))
        for _ in range(164)
    )

    chunks = _extract("res/2022/14.txt", text, "text")

    _assert_within_budget(chunks)
    # No content lost: rejoining the chunks reproduces the input.
    assert "".join(chunk.source for chunk in chunks).replace("\n", "") == \
        text.replace("\n", "")


def test_text_single_huge_line_is_hard_split():
    line = " ".join(str(i) for i in range(4000))  # ~20k characters, no newlines

    chunks = _extract("input.txt", line + "\n", "text")

    _assert_within_budget(chunks)
    assert len(chunks) > 1
    assert "".join(chunk.source for chunk in chunks) == line


def test_text_short_file_is_one_chunk():
    text = "first paragraph\n\nsecond paragraph"

    chunks = _extract("notes.txt", text, "text")

    _assert_within_budget(chunks)
    assert len(chunks) == 1
    assert chunks[0].symbol_name == "document"


def test_markdown_sections_by_heading_and_budget():
    dense = "\n".join("9 8 7 6 5 4 3 2 1 " * 20 for _ in range(80))  # > budget
    text = "# Overview\n\nintro text\n\n# Data\n\n" + dense + "\n\n# Tail\n\ndone\n"

    chunks = _extract("README.md", text, "markdown")

    _assert_within_budget(chunks)
    names = [chunk.symbol_name for chunk in chunks]
    assert names[0] == "Overview"
    assert names[-1] == "Tail"
    # The over-budget Data section was split into at least two chunks.
    assert names.count("Data") >= 2


def test_markdown_no_headings_single_overview():
    chunks = _extract("README.md", "just text, no headings\n", "markdown")

    _assert_within_budget(chunks)
    assert [chunk.symbol_name for chunk in chunks] == ["overview"]


def test_yaml_one_chunk_per_top_level_key():
    long_value = "\n".join(f"  item-{i}: " + "x" * 300 for i in range(60))
    text = "alpha:\n  key: value\n\nbeta:\n" + long_value + "\n\ngamma: plain\n"

    chunks = _extract("config/openapi.yaml", text, "yaml")

    _assert_within_budget(chunks)
    assert [chunk.symbol_name for chunk in chunks] == ["alpha", "beta", "gamma"]
    assert "… [truncated]" in [c.source for c in chunks if c.symbol_name == "beta"][0]


def test_yaml_invalid_falls_back_to_text_split():
    text = "not: [valid: yaml :::" + "\n".join(
        "514,127 -> 518,127 -> 490,148" for _ in range(300)
    )

    chunks = _extract("data.yaml", text, "yaml")

    _assert_within_budget(chunks)
    assert all(chunk.symbol_name == "document" for chunk in chunks)


def test_json_non_object_falls_back_to_text_split():
    text = "[" + ",".join(f"\"entry-{i}\"" + "x" * 100 for i in range(400)) + "]"

    chunks = _extract("data.json", text, "json")

    _assert_within_budget(chunks)
    assert all(chunk.symbol_name == "document" for chunk in chunks)


def test_json_object_one_chunk_per_key_within_budget():
    text = '{"small": 1, "big": {"pad": "' + "x" * 12000 + '"}}'

    chunks = _extract("data.json", text, "json")

    _assert_within_budget(chunks)
    assert [chunk.symbol_name for chunk in chunks] == ["small", "big"]


def test_line_budget_still_enforced():
    text = "\n".join(f"line {i}" for i in range(500))

    chunks = _extract("long.txt", text, "text")

    for chunk in chunks:
        assert chunk.end_line - chunk.start_line + 1 <= MAX_DOC_CHUNK_LINES


@pytest.mark.parametrize(
    ("relative_path", "language", "expected"),
    [
        ("README.md", "markdown", "readme"),
        ("docs/api-spec.md", "markdown", "api-spec"),
        ("openapi.yaml", "yaml", "api-spec"),
        ("docs/adr/0001-use-mcp.md", "markdown", "adr"),
        ("docs/decisions/0007-adopt-qdrant.md", "markdown", "adr"),
        ("docs/decision-records/2024-05-qdrant.md", "markdown", "adr"),
        ("docs/architecture-decision.md", "markdown", "adr"),
        ("ADR-0003-hybrid-retrieval.md", "markdown", "adr"),
        ("docs/guide/getting-started.md", "markdown", "guide"),
        ("notes.txt", "text", "note"),
        ("settings.json", "json", "note"),
        ("docs/adr-review/checklist.md", "markdown", "note"),
    ],
)
def test_kind_classification(relative_path, language, expected):
    assert kind_for_file(relative_path, language) == expected


def test_markdown_adr_title_detected_by_content():
    text = (
        "# Architecture Decision 0007: adopt Qdrant\n\n"
        "The team chose a standalone Qdrant server.\n"
    )

    chunks = _extract("docs/notes/record.md", text, "markdown")

    assert chunks
    assert all(chunk.symbol_kind == "adr" for chunk in chunks)


def test_markdown_madr_sections_detected_by_content():
    text = (
        "# Use MADR for decision records\n\n"
        "## Status\n\nAccepted\n\n## Context\n\nWe need durable records.\n\n"
        "## Decision\n\nAdopt MADR.\n"
    )

    chunks = _extract("docs/design/adr-format.md", text, "markdown")

    assert chunks
    assert all(chunk.symbol_kind == "adr" for chunk in chunks)


def test_markdown_non_adr_stays_note():
    text = "# Weekly sync\n\n## Status\n\nNothing decided yet.\n"

    chunks = _extract("docs/notes/sync.md", text, "markdown")

    assert chunks
    assert all(chunk.symbol_kind == "note" for chunk in chunks)


def test_unsupported_language_raises():
    with pytest.raises(ValueError, match="Unsupported documentation language"):
        _extract("main.py", "def f(): pass", "python")
