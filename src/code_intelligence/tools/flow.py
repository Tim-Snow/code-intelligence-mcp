"""Data-flow MCP tool handlers (``data_flow``, ``dataflow_trace``)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from mcp.server.mcpserver import Context

from code_intelligence import dataflow
from code_intelligence.app import (
    AppContext,
    _project_error_payload,
    json_result,
    resolve_project,
)
from code_intelligence.chunking.flow import function_flows
from code_intelligence.pagination import clamp, envelope, paginate
from code_intelligence.tools._shared import register


def _analyze_flows(row, file_abs: Path, variable: str | None, fetch_count: int):
    """Read the symbol's source and compute its flows in a worker thread."""
    lines = file_abs.read_text(encoding="utf-8", errors="replace").splitlines()
    start = int(row["start_line"]) - 1
    end = int(row["end_line"])
    source = "\n".join(lines[start:end])
    return function_flows(row["language"], source, variable, max(1, min(fetch_count, 500)))


@register
async def data_flow(
    symbol_id: str,
    ctx: Context[AppContext],
    project: str | None = None,
    variable: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> str:
    """Parameter and local-variable data flow within one function.

    Parses the indexed symbol's source and reports, as an ordered edge list,
    where each parameter and local assignment is used: plain ``use``,
    passed as a ``call-argument`` (``dst`` is the callee name) or ``return``ed.
    ``variable`` restricts the result to one variable; plain copies (``b = a``)
    of it are then followed as aliases, and a name not defined in the function
    is traced as a best-effort dynamic-scope read. Occurrences inside composite
    arguments carry the combining ``composite_operator``. Line numbers are
    absolute (relative to the file start). The symbol must come from
    :func:`get_file_structure` or :func:`find_symbol`.

    ``flows`` is paged with ``limit``/``offset`` and the response carries
    ``count``, ``offset``, ``total_available`` and ``truncated``.
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 500)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        row = runtime.lexical_store.fetchone(
            """
            SELECT symbol_id, symbol_name, file_path, language, start_line, end_line
            FROM code_chunks
            WHERE project = ? AND symbol_id = ?
            LIMIT 1
            """,
            (runtime.name, symbol_id),
        )

    if row is None:
        return json_result(
            {
                "error": "Symbol not found.",
                "symbol_id": symbol_id,
                "project": runtime.name,
            }
        )

    file_rel = Path(row["file_path"].replace("\\", "/"))
    if file_rel.is_absolute() or ".." in file_rel.parts:
        return json_result(
            {
                "error": "Indexed file path is not relative to the project root.",
                "symbol_id": symbol_id,
                "file_path": row["file_path"],
            }
        )

    file_abs = runtime.root / file_rel
    if not file_abs.is_file():
        return json_result(
            {
                "error": "Source file is missing; re-index to pick it up.",
                "symbol_id": symbol_id,
                "file_path": file_rel.as_posix(),
            }
        )

    # The file read and tree-sitter parse run in a worker thread: they must
    # not stall the event loop or every other tool behind it.
    try:
        flows, truncated = await asyncio.to_thread(
            _analyze_flows, row, file_abs, variable, fetch_count
        )
    except OSError as exc:
        return json_result(
            {
                "error": f"Cannot read source file: {exc}",
                "symbol_id": symbol_id,
                "file_path": file_rel.as_posix(),
            }
        )
    except KeyError:
        return json_result(
            {
                "error": f"Data flow is not supported for language: {row['language']}",
                "symbol_id": symbol_id,
            }
        )
    except Exception as exc:  # pragma: no cover - parser/grammar failures
        return json_result(
            {
                "error": f"Failed to parse the function source: {exc}",
                "symbol_id": symbol_id,
            }
        )

    line_offset = int(row["start_line"]) - 1
    for flow in flows:
        flow["line"] += line_offset

    page = paginate(flows, offset, limit)
    total_available = None if truncated else len(flows)
    return json_result(
        {
            "project": runtime.name,
            "symbol_id": symbol_id,
            "symbol_name": row["symbol_name"],
            "file_path": file_rel.as_posix(),
            "start_line": int(row["start_line"]),
            "end_line": int(row["end_line"]),
            "language": row["language"],
            "variable": variable,
            **envelope(page, total_available, flows=list(page.items)),
        }
    )


@register
async def dataflow_trace(
    symbol_id: str,
    ctx: Context[AppContext],
    variable: str | None = None,
    max_depth: int = 3,
    limit: int = 100,
    offset: int = 0,
    project: str | None = None,
) -> str:
    """Trace a parameter or local variable forward through call boundaries.

    Follows the variable where it is passed as a call argument, maps it onto
    the callee's parameter (positionally or by keyword) and continues inside
    the callee until the value is used, returned, or the callee cannot be
    resolved or mapped.

    ``symbol_id`` is a symbol ID from search or symbol tools (project-scoped
    when a project is given); ``variable`` is the parameter or local name to
    follow. ``max_depth`` bounds how many call hops to follow (1-10, default
    3); ``limit`` bounds the number of trace steps (default 100, cap 500).
    ``project`` is required only when multiple projects are registered.

    Read-only and best-effort: callee resolution is name-based (same-file
    definitions preferred, alternates flagged ``ambiguous``); variables inside
    composite argument expressions map to their argument by position or
    keyword and the step reports the combining ``composite_operator``; plain
    copies (``b = a``) are followed as aliases of the traced variable, and a
    name not defined in a function body is traced as a best-effort
    dynamic-scope read. The result carries a ``truncated`` flag when a bound
    cut off the trace; ``steps`` is paged with ``limit``/``offset`` and the
    response carries ``count``, ``offset``, ``total_available`` and
    ``truncated``.
    """
    state = ctx.request_context.lifespan_context
    limit, offset = clamp(limit, offset, 500)
    fetch_count = offset + limit
    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # The trace runs in a worker thread that acquires ``runtime.index_lock``
    # itself: its lexical lookups, file reads and tree-sitter parses per hop
    # must not stall the event loop, and the lock must never be held on the
    # loop thread across the ``await`` — other coroutines needing the same
    # lock would block the whole loop until the worker finishes.
    def _trace() -> dict:
        with runtime.index_lock:
            return dataflow.trace_data_flow(
                runtime.lexical_store,
                runtime.name,
                runtime.root,
                symbol_id,
                variable,
                max_depth,
                fetch_count,
            )

    try:
        result = await asyncio.to_thread(_trace)
    except ValueError as exc:
        return json_result(
            {
                "project": runtime.name,
                "symbol_id": symbol_id,
                "variable": variable,
                "error": str(exc),
            }
        )

    steps = result["steps"]
    page = paginate(steps, offset, limit)
    total_available = None if result["truncated"] else len(steps)
    return json_result(
        {
            "project": runtime.name,
            "symbol_id": result["symbol_id"],
            "symbol_name": result["symbol_name"],
            "file_path": result["file_path"],
            "language": result["language"],
            "start_line": result["start_line"],
            "end_line": result["end_line"],
            "variable": result["variable"],
            "max_depth": result["max_depth"],
            **envelope(page, total_available, steps=list(page.items)),
        }
    )
