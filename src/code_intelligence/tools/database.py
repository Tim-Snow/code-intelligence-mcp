"""database MCP tool handlers.

Read-only SQLite intelligence over the databases discovered inside a
project root: schema inspection, foreign-key relationships, migration
scripts, SQL statement search, read-only query execution and query plans.
"""

from __future__ import annotations

import asyncio

from mcp.server.mcpserver import Context

from code_intelligence import database as databaseops
from code_intelligence.app import (
    AppContext,
    _project_error_payload,
    json_result,
    resolve_project,
)
from code_intelligence.database import DatabaseError
from code_intelligence.pagination import clamp, envelope, paginate
from code_intelligence.tools._shared import register


def _db_error(exc: DatabaseError, project: str | None = None) -> str:
    payload: dict = {"error": str(exc)}
    if project:
        payload["project"] = project
    return json_result(payload)


@register
async def db_list_databases(
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> str:
    """List SQLite database files discovered under the project root.

    ``databases`` is paged with ``limit``/``offset``; ``total_available`` is
    the number of discovered databases, or ``None`` when discovery hit its
    result cap. Files without a SQLite header and files under excluded
    directories or the project index directory are skipped.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # Discovery walks the project tree in a worker thread; it runs outside
    # ``state.lock`` so unrelated tools across other projects do not stall
    # behind the app lock (same convention as the search/graph handlers).
    try:
        result = await asyncio.to_thread(
            databaseops.discover_databases,
            runtime.root,
            runtime.excluded_dirs,
            runtime.index_path,
        )
    except DatabaseError as exc:
        return _db_error(exc, runtime.name)

    databases = result["databases"]
    # Discovery is capped: when the cap was hit the true total is unknown,
    # so report None instead of the capped list length.
    total_available = None if result["truncated"] else len(databases)
    page = paginate(databases, offset, limit)
    return json_result(
        {
            "project": runtime.name,
            **envelope(page, total_available, databases=list(page.items)),
        }
    )


@register
async def db_inspect_schema(
    ctx: Context[AppContext],
    database: str | None = None,
    project: str | None = None,
) -> str:
    """Inspect tables (columns, indexes) and views of one project database.

    ``database`` is a project-relative path; when omitted the single
    discovered database is used and ambiguity is reported with the
    available candidates. Results are capped (tables, views) with a
    ``truncated`` flag.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # The schema walk runs outside ``state.lock`` so unrelated tools across
    # other projects do not stall behind the app lock.
    try:
        result = await asyncio.to_thread(
            databaseops.inspect_schema,
            runtime.root,
            database,
            runtime.excluded_dirs,
            runtime.index_path,
        )
    except DatabaseError as exc:
        return _db_error(exc, runtime.name)

    return json_result({"project": runtime.name, **result})


@register
async def db_relationships(
    ctx: Context[AppContext],
    database: str | None = None,
    project: str | None = None,
) -> str:
    """List foreign-key relationships declared between tables of one database.

    Each edge names the referencing table/column and the referenced
    table/column with their ON UPDATE/ON DELETE actions. Bounded with a
    ``truncated`` flag.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # The relationship walk runs outside ``state.lock`` so unrelated tools
    # across other projects do not stall behind the app lock.
    try:
        result = await asyncio.to_thread(
            databaseops.relationships,
            runtime.root,
            database,
            runtime.excluded_dirs,
            runtime.index_path,
        )
    except DatabaseError as exc:
        return _db_error(exc, runtime.name)

    return json_result({"project": runtime.name, **result})


@register
async def db_migrations(
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """List migration scripts found by directory and naming conventions.

    Recognises ``migrations``/``migration``/``alembic`` directories, Flyway
    ``V<n>__*.sql``, numbered ``NNN_name.sql`` and ``*.up.sql``/``*.down.sql``
    pairs, labelling each with a best-effort ``framework``. ``migrations`` is
    paged with ``limit``/``offset``.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # The migration scan runs outside ``state.lock`` so unrelated tools
    # across other projects do not stall behind the app lock.
    try:
        result = await asyncio.to_thread(
            databaseops.find_migrations,
            runtime.root,
            runtime.excluded_dirs,
            runtime.index_path,
        )
    except DatabaseError as exc:
        return _db_error(exc, runtime.name)

    migrations = result["migrations"]
    total_available = None if result["truncated"] else len(migrations)
    page = paginate(migrations, offset, limit)
    return json_result(
        {
            "project": runtime.name,
            **envelope(page, total_available, migrations=list(page.items)),
        }
    )


@register
async def db_search_sql(
    ctx: Context[AppContext],
    query: str,
    regex: bool = False,
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """Search SQL statements in the project's .sql files and migration scripts.

    Statements are split on ``;`` with comments stripped and matched against
    ``query``: a case-insensitive literal substring, or a regular expression
    when ``regex=True``. At most the configured ``database.max_scan_files``
    candidate files are scanned. Each match carries file, line range,
    statement kind and the (capped) statement text. ``matches`` is paged with
    ``limit``/``offset``; ``total_available`` is ``None`` when the scan hit
    its result cap.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # The SQL scan runs outside ``state.lock`` so unrelated tools across
    # other projects do not stall behind the app lock.
    try:
        result = await asyncio.to_thread(
            databaseops.search_sql,
            runtime.root,
            query,
            regex,
            runtime.excluded_dirs,
            runtime.index_path,
            fetch_count,
            state.db_max_scan_files,
        )
    except DatabaseError as exc:
        return _db_error(exc, runtime.name)

    matches = result["matches"]
    total_available = None if result["truncated"] else len(matches)
    page = paginate(matches, offset, limit)
    return json_result(
        {
            "project": runtime.name,
            **envelope(page, total_available, matches=list(page.items)),
        }
    )


@register
async def db_query(
    ctx: Context[AppContext],
    sql: str,
    database: str | None = None,
    max_rows: int | None = None,
    project: str | None = None,
) -> str:
    """Run one read-only SQL statement against a project database.

    The statement must be a single SELECT/WITH/PRAGMA/EXPLAIN statement; the
    connection itself is read-only (``mode=ro``), so writes are refused by
    SQLite as well. ``max_rows`` must be at least 1 and defaults to the
    configured ``database.max_query_rows`` (capped at 1000); ``truncated`` is
    true when more rows existed. Runs under the ``database.timeout`` deadline.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    if max_rows is not None and max_rows < 1:
        return json_result(
            {
                "error": "max_rows must be at least 1.",
                "project": runtime.name,
            }
        )
    rows_cap = min(max(1, state.db_max_query_rows if max_rows is None else max_rows), 1000)

    # The query runs outside ``state.lock`` so unrelated tools across other
    # projects do not stall behind the app lock.
    try:
        result = await asyncio.to_thread(
            databaseops.run_query,
            runtime.root,
            sql,
            database,
            rows_cap,
            runtime.excluded_dirs,
            runtime.index_path,
            state.db_timeout,
        )
    except DatabaseError as exc:
        return _db_error(exc, runtime.name)

    return json_result({"project": runtime.name, **result})


@register
async def db_explain(
    ctx: Context[AppContext],
    sql: str,
    database: str | None = None,
    project: str | None = None,
) -> str:
    """Return the EXPLAIN QUERY PLAN rows for one read-only statement.

    Same read-only validation as ``db_query``; the plan is bounded with a
    ``truncated`` flag.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # The plan runs outside ``state.lock`` so unrelated tools across other
    # projects do not stall behind the app lock.
    try:
        result = await asyncio.to_thread(
            databaseops.explain_query,
            runtime.root,
            sql,
            database,
            runtime.excluded_dirs,
            runtime.index_path,
            state.db_timeout,
        )
    except DatabaseError as exc:
        return _db_error(exc, runtime.name)

    return json_result({"project": runtime.name, **result})
