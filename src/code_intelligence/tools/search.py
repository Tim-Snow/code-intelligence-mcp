"""Hybrid code-search MCP tool handlers."""
from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import Context

from code_intelligence.app import (
    AppContext,
    ProjectRuntime,
    _parse_kinds,
    _project_error_payload,
    _selected_runtimes,
    json_result,
)
from code_intelligence.pagination import clamp, envelope, paginate
from code_intelligence.tools._shared import register


@register
def search_code(
    query: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 10,
    offset: int = 0,
    kinds: str | None = None,
    verbose: bool = False,
    all_projects: bool = False,
    exclude_tests: bool = False,
) -> str:
    """Search indexed source code using hybrid semantic and lexical retrieval.

    Optionally restrict results to chunk kinds with ``kinds`` — a
    comma-separated list such as "readme,adr,api-spec" (documentation)
    or "function,class" (code symbols).

    Test chunks are ranked below implementations for the same query. Pass
    ``exclude_tests=True`` to drop test files and test-named symbols from
    the results entirely, e.g. for "how does X work" questions about the
    implementation.

    Each result returns the useful location fields: ``symbol_name``,
    ``qualified_name``, ``symbol_kind``, ``language``, ``file_path``,
    ``start_line``, ``end_line``, ``parent_context`` and ``preview``.
    Pass ``verbose=True`` to also include the retrieval diagnostics
    ``symbol_id``, ``rrf_score``, ``semantic_rank`` and ``lexical_rank``.

    When ``all_projects=True`` the search runs against every loaded project
    and ``results`` is the merged list: projects are interleaved round-robin
    (each keeps its own ranked order) so no single project dominates the page
    and each row carries a ``project`` field. Omitting ``project`` with
    several projects loaded returns an ``error`` plus an ``available_projects``
    hint.

    ``results`` is paged with ``limit``/``offset`` and the response carries
    ``count``, ``offset``, ``total_available`` and ``truncated``.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 30)
    kind_set = _parse_kinds(kinds)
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
    # network I/O (embedding + Qdrant) and other tools across unrelated
    # projects must not stall behind the app lock. ``runtime.index_lock``
    # still serializes each search against that project's indexing.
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
                kinds=kind_set,
                exclude_tests=exclude_tests,
            )

        # A project whose results fill the fetch window can hide further
        # matches, so the merged total is no longer exact (same guard as
        # find_symbol). Per-project capping cannot be inferred from the
        # merged length: one capped project still leaves len(output) below
        # fetch_count when fewer rows survive fusion in other projects.
        if len(results) >= fetch_count:
            capped = True

        rows: list[dict[str, Any]] = []
        for result in results:
            source = result.get("source", "")

            row = {
                "symbol_name": result.get("symbol_name"),
                "qualified_name": result.get("qualified_name"),
                "symbol_kind": result.get("symbol_kind"),
                "language": result.get("language"),
                "file_path": result.get("file_path"),
                "start_line": result.get("start_line"),
                "end_line": result.get("end_line"),
                "parent_context": result.get("parent_context"),
                "preview": source[:1200],
            }

            if verbose:
                row["symbol_id"] = result.get("symbol_id")
                row["rrf_score"] = result.get("rrf_score")
                row["semantic_rank"] = result.get("semantic_rank")
                row["lexical_rank"] = result.get("lexical_rank")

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
        return json_result({
            "all_projects": True,
            "query": query,
            **envelope(page, total_available, results=list(page.items)),
        })

    return json_result({
        "query": query,
        "project": first_runtime.name,
        **envelope(page, total_available, results=list(page.items)),
    })
