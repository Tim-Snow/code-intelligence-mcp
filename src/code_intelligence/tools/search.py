"""Hybrid code-search MCP tool handlers."""

from __future__ import annotations

import re
from collections import Counter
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
from code_intelligence.paths import relative_posix_path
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


def _marker_pattern(markers: list[str]) -> re.Pattern:
    """Word-boundary alternation over literal markers, longest first.

    A marker beginning/ending with a word character gets a matching
    boundary so ``TODO`` does not fire inside ``TODOS``; markers made of
    non-word characters are matched literally.
    """
    alternatives = []
    for marker in sorted(markers, key=len, reverse=True):
        prefix = r"(?<!\w)" if re.match(r"\w", marker[0]) else ""
        suffix = r"(?!\w)" if re.match(r"\w", marker[-1]) else ""
        alternatives.append(prefix + re.escape(marker) + suffix)
    return re.compile("|".join(alternatives))


# Per-project chunk cap for the ``search_todos`` scan: bounds the sources
# loaded into memory on large indexes (regex mode loads every chunk), in the
# spirit of ``filesystem.max_scan_files``. When the cap is reached the
# response carries ``scan_truncated: true`` and only the first ``cap`` chunks
# (by file path, then start line) are scanned.
_TODO_SCAN_CHUNK_CAP = 20_000


@register
def search_todos(
    ctx: Context[AppContext],
    project: str | None = None,
    markers: str = "TODO,FIXME,HACK",
    pattern: str | None = None,
    file_path: str | None = None,
    limit: int = 100,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """Scan indexed chunk sources for TODO/FIXME/HACK markers.

    Cheap tech-debt triage over the project's lexical store: every match
    is reported with its ``file_path`` and absolute ``line`` (computed from
    the chunk's ``start_line``), the matched text, the enclosing symbol
    fields and a trimmed ``snippet``. Results are grouped by file and line.
    ``markers`` is a comma-separated list of literal markers (default
    ``TODO,FIXME,HACK``); pass ``pattern`` to scan a custom Python regex
    instead of the literal markers. ``file_path`` restricts the scan to one
    file (a relative path). ``match_counts`` summarises matched texts
    across the full result set.

    Only text inside indexed chunks is scanned; comment lines outside any
    indexed symbol are not covered. At most ``_TODO_SCAN_CHUNK_CAP`` chunks
    per project are scanned; when the cap cut the scan short the response
    carries ``scan_truncated: true``.

    ``results`` is paged with ``limit``/``offset`` and the response carries
    ``count``, ``offset``, ``total_available`` and ``truncated``.
    When ``all_projects=True`` the scan runs against every loaded project
    and each row carries a ``project`` field.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 200)

    matches: list[dict[str, Any]] = []
    first_runtime: ProjectRuntime | None = None
    scan_truncated = False

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        # Validation errors carry ``project`` like every other failure; in
        # aggregated mode the error is not tied to one runtime, so it is None.
        error_project = None if all_projects else selected[0].name

        marker_list = [m.strip() for m in markers.split(",") if m.strip()]
        if pattern is None and not marker_list:
            return json_result(
                {
                    "error": "markers must be a non-empty comma-separated list.",
                    "project": error_project,
                }
            )

        try:
            if pattern is not None:
                match_re = re.compile(pattern)
            else:
                match_re = _marker_pattern(marker_list)
        except re.error as exc:
            return json_result(
                {
                    "error": f"Invalid pattern: {exc}",
                    "pattern": pattern,
                    "project": error_project,
                }
            )

        source_file = None
        if file_path is not None:
            try:
                source_file = relative_posix_path(file_path)
            except ValueError:
                return json_result(
                    {
                        "error": "File path must be relative to the project root.",
                        "project": error_project,
                    }
                )

    # The chunk scan runs outside ``state.lock``: regex matching over every
    # chunk is heavy on large indexes, and unrelated tools must not stall
    # behind the app lock. ``runtime.index_lock`` still serializes each scan
    # against that project's indexing (same convention as ``search_code``).
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime

        with runtime.index_lock:
            sql = """
                SELECT
                    file_path,
                    symbol_name,
                    qualified_name,
                    symbol_kind,
                    start_line,
                    source
                FROM code_chunks
                WHERE project = ?
            """
            params: list[Any] = [runtime.name]

            if source_file is not None:
                sql += " AND file_path = ?"
                params.append(source_file)

            # Literal-marker mode pre-filters with LIKE (a superset of the
            # word-boundary match, case-insensitive) so chunks that cannot
            # contain any marker are never loaded. LIKE wildcards are
            # escaped so marker text matches literally.
            if pattern is None:
                like_clauses = []
                for marker in marker_list:
                    escaped = marker.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                    like_clauses.append("source LIKE ? ESCAPE '\\'")
                    params.append(f"%{escaped}%")
                sql += " AND (" + " OR ".join(like_clauses) + ")"

            sql += " ORDER BY file_path, start_line LIMIT ?"
            # Fetch one row beyond the cap so overflow is detectable; only
            # the first ``cap`` chunks are scanned.
            params.append(_TODO_SCAN_CHUNK_CAP + 1)

            rows = list(runtime.lexical_store.fetchall(sql, params))
            if len(rows) > _TODO_SCAN_CHUNK_CAP:
                scan_truncated = True
                rows = rows[:_TODO_SCAN_CHUNK_CAP]

            for row in rows:
                for line_index, line in enumerate(row["source"].split("\n")):
                    found = match_re.search(line)
                    if found is None:
                        continue
                    record = {
                        "file_path": row["file_path"],
                        "line": row["start_line"] + line_index,
                        "match": found.group(0),
                        "symbol_name": row["symbol_name"],
                        "qualified_name": row["qualified_name"],
                        "symbol_kind": row["symbol_kind"],
                        "snippet": line.strip()[:200],
                    }
                    if all_projects:
                        record["project"] = runtime.name
                    matches.append(record)

    matches.sort(key=lambda r: (r["file_path"], r["line"]))
    page = paginate(matches, offset, limit)

    match_counts = dict(Counter(m["match"] for m in matches).most_common(100))

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "pattern": pattern,
                "markers": None if pattern is not None else marker_list,
                "scan_truncated": scan_truncated,
                "match_counts": match_counts,
                **envelope(page, len(matches), results=list(page.items)),
            }
        )

    return json_result(
        {
            "project": first_runtime.name,
            "pattern": pattern,
            "markers": None if pattern is not None else marker_list,
            "scan_truncated": scan_truncated,
            "match_counts": match_counts,
            **envelope(page, len(matches), results=list(page.items)),
        }
    )
