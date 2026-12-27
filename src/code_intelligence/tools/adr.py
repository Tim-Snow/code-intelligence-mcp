"""Architecture Decision Record (ADR) MCP tool handlers.

Search and inspection tools over the indexed ADR chunks, plus the
record-grouping helper shared with ``investigate_symbol``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import Context

from code_intelligence import filesystem_tools as fstools
from code_intelligence.app import (
    AppContext,
    ProjectRuntime,
    _project_error_payload,
    _selected_runtimes,
    json_result,
    resolve_project,
)
from code_intelligence.chunking.docs import (
    DOC_CHUNK_KINDS,
    extract_doc_chunks,
    is_adr_document,
)
from code_intelligence.chunking.docs import lint_adr as lint_adr_record
from code_intelligence.discovery import DOC_LANGUAGES
from code_intelligence.pagination import clamp, envelope, paginate
from code_intelligence.tools._shared import register

# ``find_related_decisions`` returns a small set of non-ADR documentation
# sections alongside the ADR records; both come from ONE hybrid search over
# all documentation kinds (one embedding round-trip), split client-side.
_RELATED_DOCS_LIMIT = 5


def search_doc_kinds(
    runtime: ProjectRuntime,
    lexical_weight: float,
    query: str,
    limit: int,
    candidate_limit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One hybrid search over all documentation kinds, split client-side.

    Returns ``(adr_results, other_results)`` in fused rank order. Sharing a
    single search — and its embedding round-trip — between the ADR and the
    non-ADR documentation parts halves the network cost versus two
    kind-restricted searches (roadmap P2 #6).
    """
    results = runtime.retriever.search(
        query=query,
        project=runtime.name,
        limit=limit,
        candidate_limit=candidate_limit,
        lexical_weight=lexical_weight,
        kinds=set(DOC_CHUNK_KINDS),
    )
    adr_results = [item for item in results if item.get("symbol_kind") == "adr"]
    other_results = [item for item in results if item.get("symbol_kind") != "adr"]
    return adr_results, other_results


def _read_document(resolved: Path) -> str:
    """Read a document off the event loop (blocking file I/O)."""
    return resolved.read_bytes().decode("utf-8", errors="replace")


def _read_adr_record(
    resolved: Path, relative_path: str, language: str, project: str
) -> tuple[bytes, str, list]:
    """Read and section-split an ADR record in a worker thread.

    Uses the indexer's own chunker (``extract_doc_chunks``): one section per
    heading, bounded by the documentation chunk budget, so line numbers
    match the indexed chunks.
    """
    source = resolved.read_bytes()
    text = source.decode("utf-8", errors="replace")
    chunks = extract_doc_chunks(resolved, relative_path, language, source, project)
    return source, text, chunks


@register
def search_adrs(
    query: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 10,
    offset: int = 0,
    verbose: bool = False,
    all_projects: bool = False,
) -> str:
    """Search indexed Architecture Decision Records (ADRs).

    Each result returns the useful location fields: ``symbol_name``,
    ``file_path``, ``start_line``, ``end_line`` and ``preview``. Pass
    ``verbose=True`` to also include ``symbol_id``.

    When ``all_projects=True`` the search runs against every loaded project
    and ``results`` is the merged list: projects are interleaved round-robin
    (each keeps its own ranked order) so no single project dominates the page
    and each row carries a ``project`` field.

    ``results`` is paged with ``limit``/``offset`` and the response carries
    ``count``, ``offset``, ``total_available`` and ``truncated``.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 30)
    fetch_count = offset + limit

    per_project: list[list[dict[str, Any]]] = []
    first_runtime: ProjectRuntime | None = None
    capped = False

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # Retrieval runs outside ``state.lock``: the hybrid retriever performs
    # network I/O (embedding + Qdrant) and other tools must not stall behind
    # the app lock. ``runtime.index_lock`` guards store consistency.
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime
        with runtime.index_lock:
            results = runtime.retriever.search(
                query=query,
                project=runtime.name,
                limit=fetch_count,
                candidate_limit=max(40, fetch_count * 4),
                lexical_weight=state.lexical_weight,
                kinds={"adr"},
            )

        # A project whose results fill the fetch window can hide further
        # matches, so the merged total is no longer exact (same guard as
        # search_code).
        if len(results) >= fetch_count:
            capped = True

        rows: list[dict[str, Any]] = []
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

            if all_projects:
                row["project"] = runtime.name

            rows.append(row)
        per_project.append(rows)

    if all_projects:
        # Round-robin across projects so one project cannot dominate the
        # merged page; each project keeps its own ranked order.
        output: list[dict[str, Any]] = []
        depth = 0
        while any(depth < len(rows) for rows in per_project):
            for rows in per_project:
                if depth < len(rows):
                    output.append(rows[depth])
            depth += 1
    else:
        output = [row for rows in per_project for row in rows]

    page = paginate(output, offset, limit)
    total_available = None if capped else len(output)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "query": query,
                **envelope(page, total_available, results=list(page.items)),
            }
        )

    return json_result(
        {
            "query": query,
            "project": first_runtime.name,
            **envelope(page, total_available, results=list(page.items)),
        }
    )


@register
async def lint_adr(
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
        return json_result({"error": f"Not a file: {relative_path}", "project": runtime.name})

    language = DOC_LANGUAGES.get(resolved.suffix.lower())
    if language not in ("markdown", "mdx"):
        return json_result(
            {
                "error": "Only Markdown ADR records (.md or .mdx) can be linted.",
                "project": runtime.name,
            }
        )

    # The file read runs in a worker thread so disk I/O does not stall the
    # event loop; linting is in-memory over the small record text.
    text = await asyncio.to_thread(_read_document, resolved)
    result = lint_adr_record(text)

    return json_result(
        {
            "project": runtime.name,
            "file_path": relative_path,
            "is_adr": is_adr_document(relative_path, language, text),
            "valid": result["valid"],
            "title": result["title"],
            "status": result["status"],
            "missing_sections": result["missing_sections"],
            "empty_sections": result["empty_sections"],
            "issues": result["issues"],
        }
    )


@register
async def get_adr(
    file_path: str,
    ctx: Context[AppContext],
    project: str | None = None,
) -> str:
    """Read one ADR record in full, split into its sections.

    Reads the file from disk (no index required) and returns the MADR
    ``title`` and ``status``, the ``lint_adr`` compliance report
    (``valid``, ``issues``) and ``sections``: every heading-delimited
    section of the record with its ``heading``, ``start_line``,
    ``end_line`` and ``content``. Section splitting matches the indexer
    (one chunk per heading, bounded by the documentation chunk budget),
    so line numbers correspond to the indexed chunks once the file is
    indexed. ``is_adr`` reports whether the indexer would classify the
    file with the ``adr`` chunk kind. Markdown (``.md``/``.mdx``) files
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
        return json_result({"error": f"Not a file: {relative_path}", "project": runtime.name})

    language = DOC_LANGUAGES.get(resolved.suffix.lower())
    if language not in ("markdown", "mdx"):
        return json_result(
            {
                "error": "Only Markdown ADR records (.md or .mdx) can be read.",
                "project": runtime.name,
            }
        )

    # The read and section split run in a worker thread: file I/O and the
    # chunker must not stall the event loop.
    source, text, chunks = await asyncio.to_thread(
        _read_adr_record, resolved, relative_path, language, runtime.name
    )
    lint = lint_adr_record(text)

    sections = [
        {
            "heading": chunk.symbol_name,
            "start_line": chunk.start_line,
            "end_line": chunk.end_line,
            "content": chunk.source,
        }
        for chunk in chunks
    ]

    return json_result(
        {
            "project": runtime.name,
            "file_path": relative_path,
            "is_adr": is_adr_document(relative_path, language, text),
            "title": lint["title"],
            "status": lint["status"],
            "valid": lint["valid"],
            "issues": lint["issues"],
            "section_count": len(sections),
            "sections": sections,
        }
    )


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
        for follow in lines[index + 1 :]:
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
                FROM code_chunks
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
    all_projects: bool = False,
) -> str:
    """Find Architecture Decision Records related to a topic or component.

    Hybrid-searches indexed ADR chunks for ``query`` and groups hits by
    record file: each ``decisions`` row carries the record ``title`` (its
    first section heading), the best-matching section ``preview``, the
    record's section count and, when the record has a MADR-style Status
    section, its ``status``. ``related_docs`` adds the top non-ADR
    documentation sections matching the same query (guides, notes, README,
    API specs). Pass ``verbose=True`` to include ``symbol_id``.

    When ``all_projects=True`` the search runs against every loaded project:
    ``decisions`` is interleaved round-robin across projects (each keeps its
    own ranked order) and ``related_docs`` is the merged list; every row
    carries a ``project`` field.

    ``decisions`` is paged with ``limit``/``offset`` and the response carries
    ``count``, ``offset``, ``total_available`` and ``truncated``.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 30)
    fetch_count = offset + limit

    per_project: list[list[dict[str, Any]]] = []
    related_docs: list[dict[str, Any]] = []
    first_runtime: ProjectRuntime | None = None
    capped = False

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # Retrieval runs outside ``state.lock``: the hybrid retriever performs
    # network I/O (embedding + Qdrant) and other tools must not stall behind
    # the app lock. ``runtime.index_lock`` guards store consistency. One
    # search over all documentation kinds serves both the ADR records and
    # the non-ADR sections (single embedding round-trip).
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime
        fetch_window = fetch_count + _RELATED_DOCS_LIMIT
        with runtime.index_lock:
            adr_results, other_results = search_doc_kinds(
                runtime,
                state.lexical_weight,
                query,
                limit=fetch_window,
                candidate_limit=max(80, fetch_window * 4),
            )

        # A project whose ADR results fill the fetch window can hide further
        # matches, so the merged total is no longer exact (same guard as
        # search_code).
        if len(adr_results) >= fetch_count:
            capped = True

        decisions = adr_record_rows(runtime, adr_results, verbose=verbose)
        if all_projects:
            for row in decisions:
                row["project"] = runtime.name
        per_project.append(decisions)

        for result in other_results[:_RELATED_DOCS_LIMIT]:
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

            if all_projects:
                row["project"] = runtime.name

            related_docs.append(row)

    if all_projects:
        # Round-robin across projects so one project cannot dominate the
        # merged page; each project keeps its own ranked order.
        output: list[dict[str, Any]] = []
        depth = 0
        while any(depth < len(rows) for rows in per_project):
            for rows in per_project:
                if depth < len(rows):
                    output.append(rows[depth])
            depth += 1
    else:
        output = [row for rows in per_project for row in rows]

    page = paginate(output, offset, limit)
    total_available = None if capped else len(output)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "query": query,
                **envelope(
                    page,
                    total_available,
                    decisions=list(page.items),
                    related_docs=related_docs,
                ),
            }
        )

    return json_result(
        {
            "query": query,
            "project": first_runtime.name,
            **envelope(
                page,
                total_available,
                decisions=list(page.items),
                related_docs=related_docs,
            ),
        }
    )
