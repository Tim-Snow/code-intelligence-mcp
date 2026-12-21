"""Architecture Decision Record (ADR) MCP tool handlers.

Search and inspection tools over the indexed ADR chunks, plus the
record-grouping helper shared with ``investigate_symbol``.
"""
from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import Context

from code_intelligence import filesystem_tools as fstools
from code_intelligence.app import (
    AppContext,
    ProjectRuntime,
    _project_error_payload,
    json_result,
    resolve_project,
)
from code_intelligence.chunking.docs import (
    DOC_CHUNK_KINDS,
    is_adr_document,
    lint_adr as lint_adr_record,
)
from code_intelligence.discovery import DOC_LANGUAGES
from code_intelligence.pagination import clamp, envelope, paginate
from code_intelligence.tools._shared import register

@register
def search_adrs(
    query: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 10,
    offset: int = 0,
    verbose: bool = False,
) -> str:
    """Search indexed Architecture Decision Records (ADRs).

    Each result returns the useful location fields: ``symbol_name``,
    ``file_path``, ``start_line``, ``end_line`` and ``preview``. Pass
    ``verbose=True`` to also include ``symbol_id``.

    ``results`` is paged with ``limit``/``offset`` and the response carries
    ``count``, ``offset``, ``total_available`` and ``truncated``.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 30)
    fetch_count = offset + limit

    try:
        runtime = resolve_project(state, project)
    except ValueError as exc:
        return json_result(_project_error_payload(exc))

    # Retrieval runs outside ``state.lock``: the hybrid retriever performs
    # network I/O (embedding + Qdrant) and other tools must not stall behind
    # the app lock. ``runtime.index_lock`` guards store consistency.
    with runtime.index_lock:
        results = runtime.retriever.search(
            query=query,
            project=runtime.name,
            limit=fetch_count,
            candidate_limit=max(40, fetch_count * 4),
            lexical_weight=state.lexical_weight,
            kinds={"adr"},
        )

    output = []

    for result in results:
        source = result.get("source", "")

        row = {
            "symbol_name": result.get("symbol_name"),
            "file_path": result.get("file_path"),
            "start_line": result.get("start_line"),
            "end_line": result.get("end_line"),
            "preview": source[:1200],
        }

        if verbose:
            row["symbol_id"] = result.get("symbol_id")

        output.append(row)

    page = paginate(output, offset, limit)
    total_available = len(output) if len(output) < fetch_count else None

    return json_result({
        "query": query,
        "project": runtime.name,
        **envelope(page, total_available, results=list(page.items)),
    })


@register
def lint_adr(
    file_path: str,
    ctx: Context[AppContext],
    project: str | None = None,
) -> str:
    """Validate a Markdown file against the MADR ADR template.

    Reports template compliance without indexing the file: ``issues`` flags
    a missing title heading, missing required sections (Status, Context,
    Decision, Consequences), empty required sections and unrecognized Status
    values; ``valid`` is true when ``issues`` is empty. ``is_adr`` reports
    whether the indexer would classify the file with the ``adr`` chunk kind
    (path- or content-based detection). Markdown (``.md``/``.mdx``) files
    only; paths are resolved inside the project root.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    try:
        resolved = fstools.resolve_within_root(runtime.root, file_path)
        relative_path = resolved.relative_to(runtime.root.resolve()).as_posix()
    except fstools.FilesystemError as exc:
        return json_result({"error": str(exc), "project": runtime.name})

    if not resolved.is_file():
        return json_result(
            {"error": f"Not a file: {relative_path}", "project": runtime.name}
        )

    language = DOC_LANGUAGES.get(resolved.suffix.lower())
    if language not in ("markdown", "mdx"):
        return json_result({
            "error": "Only Markdown ADR records (.md or .mdx) can be linted.",
            "project": runtime.name,
        })

    text = resolved.read_bytes().decode("utf-8", errors="replace")
    result = lint_adr_record(text)

    return json_result({
        "project": runtime.name,
        "file_path": relative_path,
        "is_adr": is_adr_document(relative_path, language, text),
        "valid": result["valid"],
        "title": result["title"],
        "status": result["status"],
        "missing_sections": result["missing_sections"],
        "empty_sections": result["empty_sections"],
        "issues": result["issues"],
    })


def _adr_status(source: str) -> str | None:
    """Extract the value of a MADR-style Status section, if present.

    Recognizes a ``Status`` heading (with optional inline value) and
    returns the first non-empty line of its content, bounded to 300 chars.
    """
    lines = source.splitlines()
    for index, line in enumerate(lines):
        heading = line.strip().lstrip("#").strip()
        if not (heading.lower() == "status" or heading.lower().startswith("status:")):
            continue
        if ":" in heading:
            inline = heading.split(":", 1)[1].strip()
            if inline:
                return inline[:300]
        for follow in lines[index + 1:]:
            value = follow.strip()
            if value:
                return value[:300]
        return None
    return None


def adr_record_rows(
    runtime: ProjectRuntime,
    adr_results: list[dict],
    verbose: bool = False,
) -> list[dict]:
    """Group hybrid-search ADR hits by record file into bounded rows.

    Shared by :func:`find_related_decisions` and :func:`investigate_symbol`.
    Each row carries the record ``title`` (its first section heading), the
    best-matching section ``preview`` (bounded), the record's section count
    and, when the record has a MADR-style Status section, its ``status``.
    ``verbose`` adds the first hit's ``symbol_id``. The lexical sibling read
    is performed under ``runtime.index_lock``.
    """

    rows: list[dict[str, Any]] = []
    seen_files: set = set()

    for result in adr_results:
        file_path = result.get("file_path")
        if file_path in seen_files:
            continue
        seen_files.add(file_path)

        with runtime.index_lock:
            siblings = runtime.lexical_store.fetchall(
                """
                SELECT
                    symbol_name,
                    source
                FROM code_chunks_fts
                WHERE project = ? AND file_path = ? AND symbol_kind = 'adr'
                ORDER BY start_line ASC
                """,
                (runtime.name, file_path),
            )

        status = None
        title = None
        for sibling in siblings:
            if title is None:
                # The record's first section heading is its title.
                title = str(sibling["symbol_name"])
            if status is None:
                status = _adr_status(str(sibling["source"]))

        row = {
            "title": title or result.get("symbol_name"),
            "file_path": file_path,
            "start_line": result.get("start_line"),
            "end_line": result.get("end_line"),
            "sections_in_record": len(siblings),
            "status": status,
            "preview": result.get("source", "")[:1200],
        }

        if verbose:
            row["symbol_id"] = result.get("symbol_id")

        rows.append(row)

    return rows


@register
def find_related_decisions(
    query: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 10,
    offset: int = 0,
    verbose: bool = False,
) -> str:
    """Find Architecture Decision Records related to a topic or component.

    Hybrid-searches indexed ADR chunks for ``query`` and groups hits by
    record file: each ``decisions`` row carries the record ``title`` (its
    first section heading), the best-matching section ``preview``, the
    record's section count and, when the record has a MADR-style Status
    section, its ``status``. ``related_docs`` adds the top non-ADR
    documentation sections matching the same query (guides, notes, README,
    API specs). Pass ``verbose=True`` to include ``symbol_id``.

    ``decisions`` is paged with ``limit``/``offset`` and the response carries
    ``count``, ``offset``, ``total_available`` and ``truncated``.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 30)
    fetch_count = offset + limit

    try:
        runtime = resolve_project(state, project)
    except ValueError as exc:
        return json_result(_project_error_payload(exc))

    # Retrieval runs outside ``state.lock``: the hybrid retriever performs
    # network I/O (embedding + Qdrant) and other tools must not stall behind
    # the app lock. ``runtime.index_lock`` guards store consistency.
    with runtime.index_lock:
        adr_results = runtime.retriever.search(
            query=query,
            project=runtime.name,
            limit=fetch_count,
            candidate_limit=max(40, fetch_count * 4),
            lexical_weight=state.lexical_weight,
            kinds={"adr"},
        )
        other_results = runtime.retriever.search(
            query=query,
            project=runtime.name,
            limit=5,
            candidate_limit=20,
            lexical_weight=state.lexical_weight,
            kinds=set(DOC_CHUNK_KINDS) - {"adr"},
        )

    decisions = adr_record_rows(runtime, adr_results, verbose=verbose)

    related_docs = []

    for result in other_results:
        row = {
            "symbol_name": result.get("symbol_name"),
            "symbol_kind": result.get("symbol_kind"),
            "file_path": result.get("file_path"),
            "start_line": result.get("start_line"),
            "end_line": result.get("end_line"),
            "preview": result.get("source", "")[:1200],
        }

        if verbose:
            row["symbol_id"] = result.get("symbol_id")

        related_docs.append(row)

    page = paginate(decisions, offset, limit)
    total_available = len(decisions) if len(decisions) < fetch_count else None

    return json_result({
        "query": query,
        "project": runtime.name,
        **envelope(
            page,
            total_available,
            decisions=list(page.items),
            related_docs=related_docs,
        ),
    })
