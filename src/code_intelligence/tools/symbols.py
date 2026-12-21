"""Symbol inspection MCP tool handlers.

Symbol lookup and file-structure tools over the chunk index: find symbols
by name, query their edges, list a file's symbols and fetch a symbol's
complete source.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server.mcpserver import Context

from code_intelligence.app import (
    AppContext,
    ProjectRuntime,
    _project_error_payload,
    _selected_runtimes,
    json_result,
    resolve_project,
)
from code_intelligence.pagination import clamp, envelope, paginate
from code_intelligence.storage.lexical import normalize_identifiers
from code_intelligence.tools._shared import register


@register
def find_symbol(
    name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    exact: bool = False,
    limit: int = 20,
    offset: int = 0,
    verbose: bool = False,
    all_projects: bool = False,
) -> str:
    """Find indexed symbols by exact or partial symbol name.

    Each result returns the useful location fields: ``symbol_name``,
    ``qualified_name``, ``symbol_kind``, ``language``, ``file_path``,
    ``start_line`` and ``end_line``. Pass ``verbose=True`` to also
    include the ``symbol_id``.

    ``results`` is paged with ``limit``/``offset`` and the response carries
    ``count``, ``offset``, ``total_available`` and ``truncated``.

    When ``all_projects=True`` the lookup runs against every loaded project
    and ``results`` is the merged list (each row carries a ``project``
    field).
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 100)
    fetch_count = offset + limit

    normalized = normalize_identifiers(name)
    pattern = f"%{name}%"

    # Build the WHERE clause (shared between main query and count query)
    where = "WHERE project = ?"

    where_params: list[Any] = []

    if exact:
        where += """
            AND (
                normalized_symbol = ?
                OR normalized_qualified = ?
            )
        """
        where_params.extend([normalized, normalized])
    else:
        where += """
            AND (
                normalized_symbol LIKE ?
                OR normalized_qualified LIKE ?
                OR symbol_name LIKE ?
                OR qualified_name LIKE ?
            )
        """
        where_params.extend([
            f"%{normalized}%",
            f"%{normalized}%",
            pattern,
            pattern,
        ])

    count_sql = f"SELECT COUNT(*) AS total FROM code_chunks_fts {where}"

    sql = f"""
        SELECT
            symbol_id,
            symbol_name,
            qualified_name,
            symbol_kind,
            language,
            file_path,
            start_line,
            end_line
        FROM code_chunks_fts
        {where}
        ORDER BY
            CASE
                WHEN normalized_symbol = ? THEN 0
                WHEN normalized_qualified = ? THEN 1
                ELSE 2
            END,
            start_line
        LIMIT ?
        OFFSET ?
    """

    query_params: list[Any] = where_params + [
        normalized,
        normalized,
        fetch_count,
        offset,
    ]

    results: list[dict[str, Any]] = []
    first_runtime: ProjectRuntime | None = None
    total_available: int | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        total_sum = 0
        count_reached_cap = False

        for runtime in selected:
            if first_runtime is None:
                first_runtime = runtime

            # Count query: [project, *where_params]
            count_params = [runtime.name] + where_params
            row = runtime.lexical_store.fetchone(count_sql, count_params)
            project_total = row["total"] if row else 0
            total_sum += project_total
            if project_total >= fetch_count:
                count_reached_cap = True

            # Main query: [project, *where_params, normalized, normalized, fetch_count, offset]
            main_params = [runtime.name] + query_params
            rows = runtime.lexical_store.fetchall(sql, main_params)

            for row in rows:
                record = {
                    "symbol_name": row["symbol_name"],
                    "qualified_name": row["qualified_name"],
                    "symbol_kind": row["symbol_kind"],
                    "language": row["language"],
                    "file_path": row["file_path"],
                    "start_line": row["start_line"],
                    "end_line": row["end_line"],
                }

                if verbose:
                    record["symbol_id"] = row["symbol_id"]

                if all_projects:
                    record["project"] = runtime.name

                results.append(record)

    # Exact total if we saw all rows; None if capped
    if not count_reached_cap:
        total_available = total_sum

    page = paginate(results, offset, limit)

    if all_projects:
        return json_result({
            "all_projects": True,
            "query": name,
            **envelope(page, total_available, results=list(page.items)),
        })

    return json_result({
        "project": first_runtime.name,
        "query": name,
        **envelope(page, total_available, results=list(page.items)),
    })


@register
def query_symbol_edges(
    symbol_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    edge_type: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """Find call, reference and import edges that point at a symbol name.

    Answers "where is this symbol used": call sites, identifier references
    and imports across the project. ``edge_type`` optionally filters to
    ``call``, ``reference`` or ``import``. ``results`` is paged with
    ``limit``/``offset``; ``total_available`` is ``None`` when the fetch cap
    cut the edge list short.
    """
    state = ctx.request_context.lifespan_context

    if edge_type is not None and edge_type not in ("call", "reference", "import"):
        return json_result({
            "error": "edge_type must be 'call', 'reference' or 'import'"
        })

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        rows = runtime.lexical_store.edges_for_name(
            runtime.name,
            symbol_name,
            edge_type=edge_type,
            limit=fetch_count,
        )

    page = paginate(rows, offset, limit)
    total_available = len(rows) if len(rows) < fetch_count else None

    return json_result({
        "project": runtime.name,
        "symbol_name": symbol_name,
        "edge_type": edge_type,
        **envelope(page, total_available, results=list(page.items)),
    })


@register
def get_file_structure(
    file_path: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """List indexed symbols and their line ranges in a source file.

    ``symbols`` is paged with ``limit``/``offset``; ``total_available`` is the
    exact symbol count for the file, or ``None`` when the fetch cap cut the
    listing short.

    When ``all_projects=True`` the lookup runs against every loaded project
    and ``symbols`` is the merged list (each symbol carries a ``project``
    field).
    """

    state = ctx.request_context.lifespan_context

    relative = Path(file_path.replace("\\", "/"))

    if relative.is_absolute() or ".." in relative.parts:
        return json_result({
            "error": "File path must be relative to the project root."
        })

    relative_path = relative.as_posix()
    limit, offset = clamp(limit, offset, 200)
    fetch_count = offset + limit

    symbols: list[dict[str, Any]] = []
    first_runtime: ProjectRuntime | None = None
    total_available: int | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        total_sum = 0
        count_reached_cap = False

        for runtime in selected:
            if first_runtime is None:
                first_runtime = runtime

            # Count query
            count_row = runtime.lexical_store.fetchone(
                """
                SELECT COUNT(*) AS total
                FROM code_chunks_fts
                WHERE project = ? AND file_path = ?
                """,
                (runtime.name, relative_path),
            )
            project_total = count_row["total"] if count_row else 0
            total_sum += project_total
            if project_total >= fetch_count:
                count_reached_cap = True

            # Main query
            rows = runtime.lexical_store.fetchall(
                """
                SELECT
                    symbol_id,
                    symbol_name,
                    qualified_name,
                    symbol_kind,
                    language,
                    start_line,
                    end_line
                FROM code_chunks_fts
                WHERE project = ? AND file_path = ?
                ORDER BY start_line ASC, end_line DESC
                LIMIT ?
                OFFSET ?
                """,
                (runtime.name, relative_path, fetch_count, offset),
            )

            for row in rows:
                if all_projects:
                    symbols.append({**dict(row), "project": runtime.name})
                else:
                    symbols.append(dict(row))

    if not count_reached_cap:
        total_available = total_sum

    page = paginate(symbols, offset, limit)

    if all_projects:
        return json_result({
            "all_projects": True,
            "file_path": relative_path,
            **envelope(page, total_available, symbols=list(page.items)),
        })

    return json_result({
        "project": first_runtime.name,
        "file_path": relative_path,
        **envelope(page, total_available, symbols=list(page.items)),
    })


@register
def get_symbol(
    symbol_id: str,
    ctx: Context[AppContext],
    project: str | None = None,
) -> str:
    """Retrieve the complete source code for an indexed symbol ID.

    Obtain the ``symbol_id`` from ``find_symbol(verbose=True)`` or
    ``search_code(verbose=True)``.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        row = runtime.lexical_store.fetchone(
            """
            SELECT
                symbol_id,
                symbol_name,
                qualified_name,
                symbol_kind,
                language,
                file_path,
                start_line,
                end_line,
                source
            FROM code_chunks_fts
            WHERE project = ? AND symbol_id = ?
            LIMIT 1
            """,
            (runtime.name, symbol_id),
        )

    if row is None:
        return json_result({
            "error": "Symbol not found.",
            "symbol_id": symbol_id,
            "project": runtime.name,
        })

    return json_result(dict(row))
