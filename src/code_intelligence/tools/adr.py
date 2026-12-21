"""Architecture Decision Record (ADR) MCP tool handlers.

Search and inspection tools over the indexed ADR chunks, plus the
record-grouping helper shared with ``investigate_symbol``.
"""
from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import Context

from code_intelligence.app import (
    AppContext,
    ProjectRuntime,
    _project_error_payload,
    json_result,
    resolve_project,
)
from code_intelligence.chunking.docs import DOC_CHUNK_KINDS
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

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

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

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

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
