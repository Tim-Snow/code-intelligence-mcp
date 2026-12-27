import json
import re
from pathlib import Path

import yaml

from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.discovery import DOC_LANGUAGE_SET

# Maximum characters per documentation chunk. Dense content (digits and
# symbols tokenize at roughly one token per character) must stay under the
# local embedding model's context window (8192 tokens) with headroom.
MAX_DOC_CHUNK_CHARS = 6_000

# Maximum lines a chunk may span (mirrors the code chunker's guard).
MAX_DOC_CHUNK_LINES = 400

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")

# Directory names that identify an ADR collection regardless of file names.
_ADR_DIRECTORIES = frozenset({"adr", "adrs", "decisions", "decision-records"})

# Standard MADR section headings, used to detect ADR-shaped content.
_ADR_SECTION_NAMES = frozenset(
    {
        "status",
        "context",
        "decision",
        "consequences",
        "alternatives",
        "considered options",
        "positive consequences",
        "negative consequences",
    }
)

_ADR_TITLE_RE = re.compile(r"architecture decision|\badrs?\b", re.IGNORECASE)

# MADR sections a record must have to follow docs/adr/template.md;
# Alternatives ("Considered Options") is optional.
ADR_REQUIRED_SECTIONS = ("status", "context", "decision", "consequences")

# Recognized Status values, matched case-insensitively by prefix so
# "Superseded by ADR-NNNN" is accepted.
ADR_STATUS_VALUES = ("proposed", "accepted", "rejected", "superseded")

# File names that map directly to a chunk kind regardless of content.
_KNOWN_KINDS = {
    "readme.md": "readme",
    "readme.mdx": "readme",
    "readme.txt": "readme",
    "api.md": "api-spec",
    "api-spec.md": "api-spec",
    "openapi.yaml": "api-spec",
    "openapi.yml": "api-spec",
}

# Every chunk kind produced by documentation indexing.
DOC_CHUNK_KINDS = frozenset({"readme", "api-spec", "adr", "guide", "note"})


def kind_for_file(relative_path: str, language: str) -> str:
    """Classify a documentation or configuration file into a chunk kind."""
    name = relative_path.rsplit("/", 1)[-1].lower()
    if name in _KNOWN_KINDS:
        return _KNOWN_KINDS[name]

    stem = name.rsplit(".", 1)[0]
    parts = [part.lower() for part in relative_path.split("/") if part]

    if language in ("yaml", "json") and ("openapi" in stem or "swagger" in stem):
        return "api-spec"

    if "adr" in stem or "architecture-decision" in stem:
        return "adr"

    if any(part in _ADR_DIRECTORIES for part in parts[:-1]):
        return "adr"

    if "guide" in stem or "guide" in parts[:-1]:
        return "guide"

    return "note"


def looks_like_adr(text: str) -> bool:
    """Heuristic content check for ADR-shaped Markdown documents.

    Recognizes records whose first heading names them as an ADR (for example
    "ADR-0007" or "Architecture Decision: ...") and MADR-style records built
    from at least two standard sections (Status, Context, Decision, ...).
    """
    headings = []
    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            headings.append(match.group(2).strip())

    if headings and _ADR_TITLE_RE.search(headings[0]):
        return True

    standard_sections = sum(1 for heading in headings if heading.lower() in _ADR_SECTION_NAMES)
    return standard_sections >= 2


def is_adr_document(relative_path: str, language: str, text: str) -> bool:
    """True when the indexer classifies this document with the ``adr`` kind.

    Single source of truth for the ADR gate shared by ``extract_doc_chunks``,
    the pre-index lint and the ``lint_adr`` tool.
    """
    kind = kind_for_file(relative_path, language)
    if kind == "adr":
        return True
    return kind == "note" and language in ("markdown", "mdx") and looks_like_adr(text)


def lint_adr(text: str) -> dict:
    """Validate Markdown text against the MADR template structure.

    Checks the record title (first H1 heading), the required sections
    (Status, Context, Decision, Consequences), that they are not empty, and
    that the Status value is one of the template's choices (inline
    ``Status: value`` headings are recognized). Returns ``title``,
    ``status``, ``missing_sections``, ``empty_sections``, ``issues`` and
    ``valid``; ``issues`` is empty for a compliant record.
    """
    sections: dict[str, list[str]] = {}
    title = None
    current = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current, current_lines
        if current is not None:
            sections.setdefault(current, []).extend(current_lines)
        current = None
        current_lines = []

    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            flush()
            heading = match.group(2).strip()
            if title is None and len(match.group(1)) == 1:
                title = heading
            name_part, _, inline_value = heading.partition(":")
            normalized = name_part.lower().strip()
            if normalized in _ADR_SECTION_NAMES:
                current = normalized
                if inline_value.strip():
                    current_lines = [inline_value.strip()]
            continue
        if current is not None:
            current_lines.append(line)
    flush()

    issues: list[str] = []
    if title is None:
        issues.append("missing title heading")

    missing = [name for name in ADR_REQUIRED_SECTIONS if name not in sections]
    empty = [
        name
        for name in ADR_REQUIRED_SECTIONS
        if name in sections and not any(line.strip() for line in sections[name])
    ]
    issues.extend(f"missing required section: {name}" for name in missing)
    issues.extend(f"empty section: {name}" for name in empty)

    status = None
    if "status" in sections:
        status = next((line.strip() for line in sections["status"] if line.strip()), None)
        if status and not status.lower().startswith(ADR_STATUS_VALUES):
            issues.append(
                f"unrecognized Status value {status!r} "
                "(expected Proposed, Accepted, Rejected or Superseded by ADR-NNNN)"
            )

    return {
        "title": title,
        "status": status,
        "missing_sections": missing,
        "empty_sections": empty,
        "issues": issues,
        "valid": not issues,
    }


def lint_adr_document(relative_path: str, language: str, text: str) -> list[str]:
    """MADR lint issues for documents the indexer classifies as ADRs.

    Returns an empty list when the file is not indexed with the ``adr``
    chunk kind or is a compliant record; the issues are otherwise the
    :func:`lint_adr` report for that document.
    """
    if not is_adr_document(relative_path, language, text):
        return []
    return lint_adr(text)["issues"]


def _stable_symbol_id(file_path: str, start_line: int, end_line: int) -> str:
    """Build a short, human-readable, per-file-unique doc chunk identifier.

    Encodes the chunk's span as ``file:start_line:end_line`` (1-based). For
    documentation the chunk name is not unique (repeated headings, and coarse
    JSON key line estimation can leave two chunks at the same start line), so
    the span is used as the stable key.
    """
    return f"{file_path}:{start_line}:{end_line}"


def _make_chunk(
    project: str,
    file_path: str,
    language: str,
    kind: str,
    name: str,
    source: str,
    start_line: int,
    end_line: int,
    parent_context: str,
) -> CodeChunk:
    return CodeChunk(
        symbol_id=_stable_symbol_id(file_path, start_line, end_line),
        symbol_name=name,
        qualified_name=name,
        symbol_kind=kind,
        parent_context=parent_context,
        project=project,
        file_path=file_path,
        language=language,
        start_line=start_line,
        end_line=end_line,
        is_anonymous=False,
        source=source,
    )


_TRUNCATION_NOTE = "\n… [truncated]"


def _trim_to_budget(rendered: str) -> str:
    if len(rendered) <= MAX_DOC_CHUNK_CHARS:
        return rendered
    limit = MAX_DOC_CHUNK_CHARS - len(_TRUNCATION_NOTE)
    return rendered[:limit].rstrip() + _TRUNCATION_NOTE


def _hard_split_line(line: str, limit: int) -> list[str]:
    return [line[offset : offset + limit] for offset in range(0, len(line), limit)]


def _split_long_lines(lines: list[str]) -> list[list[str]]:
    """Split a line list into chunks bounded by both limits.

    Prefers blank-line (paragraph) boundaries, cuts when either the line or
    the character budget is reached, and hard-splits a single line that
    alone exceeds the character budget.
    """
    chunks: list[list[str]] = []
    current: list[str] = []
    current_chars = 0

    def flush() -> None:
        nonlocal current, current_chars
        if current:
            chunks.append(current)
            current = []
            current_chars = 0

    for line in lines:
        line_chars = len(line) + 1  # account for the joining newline

        if line_chars > MAX_DOC_CHUNK_CHARS:
            flush()
            for part in _hard_split_line(line, MAX_DOC_CHUNK_CHARS):
                chunks.append([part])
            continue

        if current and (
            len(current) >= MAX_DOC_CHUNK_LINES or current_chars + line_chars > MAX_DOC_CHUNK_CHARS
        ):
            flush()

        current.append(line)
        current_chars += line_chars

        if not line.strip() and len(current) >= 40:
            flush()

    flush()

    return chunks


def _join(lines: list[str], offset: int) -> tuple[str, int, int]:
    """Join lines, trimming only trailing blank lines.

    Returns (source, start_offset, end_offset) relative to the input.
    """
    while lines and not lines[0].strip():
        lines = lines[1:]
        offset += 1
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    if not lines:
        return "", offset, offset - 1
    return "\n".join(lines), offset, offset + len(lines) - 1


def _markdown_chunks(
    text: str,
    project: str,
    file_path: str,
    language: str,
    kind: str,
) -> list[CodeChunk]:
    """Split on ATX headings; one chunk per section."""
    lines = text.splitlines()
    chunks: list[CodeChunk] = []

    # Sections as (name, start_offset, lines).
    sections: list[tuple[str, int, list[str]]] = []
    current_name = "overview"
    current_start = 0
    current_lines: list[str] = []

    for offset, line in enumerate(lines):
        match = _HEADING_RE.match(line)
        if match:
            if current_lines:
                sections.append((current_name, current_start, current_lines))
            current_name = match.group(2).strip()
            current_start = offset
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_name, current_start, current_lines))

    for name, start, section_lines in sections:
        if not any(line.strip() for line in section_lines):
            continue
        for part in _split_long_lines(section_lines):
            source, rel_start, rel_end = _join(part, 0)
            if not source.strip():
                continue
            chunks.append(
                _make_chunk(
                    project,
                    file_path,
                    language,
                    kind,
                    name,
                    source,
                    start + rel_start + 1,
                    start + rel_end + 1,
                    "",
                )
            )

    return chunks


def _find_yaml_key_start(lines: list[str], key: str) -> int | None:
    pattern = re.compile(rf"^{re.escape(key)}:(\s|$)")
    for offset, line in enumerate(lines):
        if pattern.match(line):
            return offset
    return None


def _yaml_chunks(
    text: str,
    project: str,
    file_path: str,
    language: str,
    kind: str,
) -> list[CodeChunk]:
    try:
        root = yaml.safe_load(text)
    except yaml.YAMLError:
        return _text_chunks(text, project, file_path, language, kind)

    lines = text.splitlines()

    if isinstance(root, dict) and root:
        # One chunk per top-level key: the key line through the line before
        # the next top-level key (or end of file).
        chunks = []
        boundaries = sorted(
            offset for key in root if (offset := _find_yaml_key_start(lines, str(key))) is not None
        )

        for index, key in enumerate(root):
            start = _find_yaml_key_start(lines, str(key))
            if start is None:
                continue
            end = boundaries[index + 1] if index + 1 < len(boundaries) else len(lines)
            rendered = _trim_to_budget("\n".join(lines[start:end]))
            chunks.append(
                _make_chunk(
                    project,
                    file_path,
                    language,
                    kind,
                    str(key),
                    rendered,
                    start + 1,
                    end,
                    "",
                )
            )
        return chunks

    # Non-mapping YAML (list or scalar): split like plain text.
    return _text_chunks(text, project, file_path, language, kind)


def _json_chunks(
    text: str,
    project: str,
    file_path: str,
    language: str,
    kind: str,
) -> list[CodeChunk]:
    try:
        root = json.loads(text)
    except json.JSONDecodeError:
        return _text_chunks(text, project, file_path, language, kind)

    if isinstance(root, dict) and root:
        # One chunk per top-level key; each rendered as a two-entry object
        # so the key and its value stay together.
        chunks = []
        total_lines = max(1, len(text.splitlines()))
        estimated = max(1, total_lines // len(root))

        for order, (key, value) in enumerate(root.items()):
            rendered = _trim_to_budget(json.dumps({key: value}, indent=2, ensure_ascii=False))
            start = order * estimated + 1
            end = min(start + rendered.count("\n"), total_lines)
            chunks.append(
                _make_chunk(
                    project,
                    file_path,
                    language,
                    kind,
                    str(key),
                    rendered,
                    start,
                    end,
                    "",
                )
            )
        return chunks

    # Non-object JSON (array or scalar): split like plain text.
    return _text_chunks(text, project, file_path, language, kind)


def _text_chunks(
    text: str,
    project: str,
    file_path: str,
    language: str,
    kind: str,
) -> list[CodeChunk]:
    """Plain text: one chunk per paragraph (blank-line separated)."""
    chunks = []

    for part in _split_long_lines(text.splitlines()):
        source, start, end = _join(part, 0)
        if not source.strip():
            continue
        chunks.append(
            _make_chunk(
                project,
                file_path,
                language,
                kind,
                "document",
                source,
                start + 1,
                end + 1,
                "",
            )
        )

    if not chunks and text.strip():
        chunks.append(
            _make_chunk(
                project,
                file_path,
                language,
                kind,
                "document",
                text,
                1,
                max(1, len(text.splitlines())),
                "",
            )
        )

    return chunks


def extract_doc_chunks(
    path: Path,
    relative_path: str,
    language: str,
    source: bytes,
    project: str,
) -> list[CodeChunk]:
    """Extract structured chunks from documentation and configuration files.

    Markdown/MDX splits on headings, YAML and JSON on top-level keys, and
    plain text on paragraphs. Over-long sections are split on paragraph
    boundaries so a single point never becomes oversized.
    """
    if language not in DOC_LANGUAGE_SET:
        raise ValueError(f"Unsupported documentation language: {language}")

    text = source.decode("utf-8", errors="replace")
    kind = kind_for_file(relative_path, language)
    if is_adr_document(relative_path, language, text):
        kind = "adr"

    if language in ("markdown", "mdx"):
        return _markdown_chunks(text, project, relative_path, language, kind)
    if language == "yaml":
        return _yaml_chunks(text, project, relative_path, language, kind)
    if language == "json":
        return _json_chunks(text, project, relative_path, language, kind)
    return _text_chunks(text, project, relative_path, language, kind)
