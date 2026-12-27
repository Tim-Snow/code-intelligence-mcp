"""Shared dispatch helpers for the tool handlers in the ``tools`` package.

Resolve the requested project and run an execution or filesystem operation
in a worker thread, converting resolution and operation errors into the
uniform JSON payloads the handlers return.
"""

from __future__ import annotations

import asyncio

from code_intelligence import filesystem_tools as fstools
from code_intelligence.app import (
    AppContext,
    _project_error_payload,
    json_result,
    resolve_project,
)
from code_intelligence.execution import ExecutionError
from code_intelligence.pagination import clamp, envelope, paginate


async def _execution_call(state: AppContext, project: str | None, fn, **kwargs) -> str:
    """Resolve the project and run a test/build command in a worker thread."""
    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
        root = runtime.root

    try:
        result = await asyncio.to_thread(
            fn,
            root,
            timeout=state.execution_timeout,
            **kwargs,
        )
    except ExecutionError as exc:
        return json_result({"error": str(exc), "project": name})

    return json_result({"project": name, **result})


async def _execution_call_paged(
    state: AppContext,
    project: str | None,
    fn,
    list_key: str,
    limit: int,
    offset: int,
    total_key: str | None = None,
    **kwargs,
) -> str:
    """Resolve the project, run a test/build tool and page its result list.

    Unlike ``_execution_call`` (which returns the tool's full payload),
    this extracts the tool's flat result list (``list_key``), pages it with the
    shared ``clamp``/``paginate``/``envelope`` helpers and returns the uniform
    pagination envelope alongside the tool's other fields. ``total_key`` names
    a result field holding the true item count (e.g. ``failure_count``); when
    omitted, the returned list length is used as ``total_available``.
    """
    limit, offset = clamp(limit, offset)
    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
    try:
        result = await asyncio.to_thread(
            fn,
            runtime.root,
            timeout=state.execution_timeout,
            **kwargs,
        )
    except ExecutionError as exc:
        return json_result({"error": str(exc), "project": name})

    items = result[list_key]
    total_available = result[total_key] if total_key else len(items)
    extras = {
        key: value for key, value in result.items() if key not in (list_key, "count", "truncated")
    }
    page = paginate(items, offset, limit)
    return json_result(
        {
            "project": name,
            **extras,
            **envelope(page, total_available, **{list_key: list(page.items)}),
        }
    )


async def _filesystem_call(state: AppContext, project: str | None, fn, **kwargs) -> str:
    """Resolve the project, run a read-only filesystem tool in a worker thread."""
    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        root = runtime.root
        name = runtime.name

    try:
        result = await asyncio.to_thread(fn, root, **kwargs)
    except fstools.FilesystemError as exc:
        return json_result({"error": str(exc), "project": name})

    return json_result({"project": name, **result})


async def _filesystem_call_paged(
    state: AppContext,
    project: str | None,
    fn,
    list_key: str,
    limit: int,
    offset: int,
    total_key: str | None = None,
    **layer_kwargs,
) -> str:
    """Resolve the project, run a paged read-only filesystem tool.

    Fetches up to ``offset + limit`` items from the backing tool (bounded by
    the tool's own cap), pages the returned list (``list_key``) with the shared
    ``clamp``/``paginate``/``envelope`` helpers and returns the uniform
    pagination envelope alongside the tool's other fields.

    ``total_key`` names a result field holding the exact item count (e.g.
    ``total``); when it is omitted or absent from the result,
    ``total_available`` falls back to the fetched list length only if the op
    reports no truncation, otherwise it is ``None`` (and ``truncated`` is
    derived from the page being full). Never ``len()`` of a truncated list.
    """
    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit
    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
        root = runtime.root

    try:
        result = await asyncio.to_thread(fn, root, limit=fetch_count, **layer_kwargs)
    except fstools.FilesystemError as exc:
        return json_result({"error": str(exc), "project": name})

    items = result[list_key]
    if total_key is not None and total_key in result:
        total_available = result[total_key]
    else:
        total_available = len(items) if not result.get("truncated") else None
    extras = {
        key: value for key, value in result.items() if key not in (list_key, "count", "truncated")
    }
    page = paginate(items, offset, limit)
    return json_result(
        {
            "project": name,
            **extras,
            **envelope(page, total_available, **{list_key: list(page.items)}),
        }
    )
