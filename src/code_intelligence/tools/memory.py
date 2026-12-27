"""Agent memory MCP tool handlers: a per-project scratchpad of facts and
progress notes (``storage.memory.MemoryStore``), so multi-session work can
resume state through the server itself. Notes are stored in the project's
index directory (``memory.db``), never parsed, embedded or reconciled with
the code index, and writes do not take ``project_lock``.
"""

from __future__ import annotations

import asyncio

from mcp.server.mcpserver import Context

from code_intelligence.app import (
    AppContext,
    _project_error_payload,
    json_result,
    resolve_project,
)
from code_intelligence.pagination import clamp, envelope, paginate
from code_intelligence.storage.memory import MemoryError
from code_intelligence.tools._shared import local_annotations, register


@register(annotations=local_annotations(destructive=False, idempotent=False))
async def memory_add(
    ctx: Context[AppContext],
    content: str,
    kind: str = "note",
    project: str | None = None,
) -> str:
    """Record one note in the project's agent memory scratchpad.

    ``kind`` must be one of: fact, progress, decision, note (default note).
    Content is stored verbatim (bounded); the oldest notes are pruned when
    the scratchpad exceeds its cap, so record durable facts and decisions
    compactly. Returns the stored note with its ``id`` and timestamps.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # The store write runs outside ``state.lock`` so unrelated tools across
    # other projects do not stall behind the app lock.
    try:
        note = await asyncio.to_thread(runtime.memory_store.add, kind, content)
    except MemoryError as exc:
        return json_result({"error": str(exc), "project": runtime.name})

    return json_result({"project": runtime.name, "note": note})


@register(annotations=local_annotations(destructive=True, idempotent=True))
async def memory_update(
    ctx: Context[AppContext],
    note_id: int,
    content: str,
    project: str | None = None,
) -> str:
    """Replace one agent memory note's ``content`` in place (see ``memory_list``).

    The note keeps its ``id`` and position; correcting a note this way avoids
    the add+remove round-trip. Content is bounded and non-empty, like
    ``memory_add``. Errors when no note carries ``note_id``. Returns the
    updated note with refreshed ``updated_at``.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # The store write runs outside ``state.lock`` so unrelated tools across
    # other projects do not stall behind the app lock.
    try:
        note = await asyncio.to_thread(runtime.memory_store.update, note_id, content)
    except MemoryError as exc:
        return json_result({"error": str(exc), "project": runtime.name})

    return json_result({"project": runtime.name, "note": note})


@register(annotations=local_annotations(read_only=True, destructive=False, idempotent=True))
async def memory_list(
    ctx: Context[AppContext],
    kind: str | None = None,
    limit: int = 50,
    offset: int = 0,
    project: str | None = None,
) -> str:
    """List the project's agent memory notes, newest first, paged.

    An optional ``kind`` (fact, progress, decision, note) filters the list.
    ``total_available`` is the exact number of matching notes.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # The store read runs outside ``state.lock`` so unrelated tools across
    # other projects do not stall behind the app lock.
    try:
        notes, total = await asyncio.to_thread(
            runtime.memory_store.list_notes,
            kind=kind,
            offset=0,
            limit=fetch_count,
        )
    except MemoryError as exc:
        return json_result({"error": str(exc), "project": runtime.name})

    page = paginate(notes, offset, limit)
    return json_result(
        {
            "project": runtime.name,
            **envelope(page, total, notes=list(page.items)),
        }
    )


@register(annotations=local_annotations(read_only=True, destructive=False, idempotent=True))
async def memory_search(
    ctx: Context[AppContext],
    query: str,
    limit: int = 50,
    offset: int = 0,
    project: str | None = None,
) -> str:
    """Search the project's agent memory notes for a literal substring.

    Case-insensitive, newest matches first, paged with ``limit``/``offset``.
    ``total_available`` is the exact number of matching notes.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # The store read runs outside ``state.lock`` so unrelated tools across
    # other projects do not stall behind the app lock.
    try:
        notes, total = await asyncio.to_thread(
            runtime.memory_store.search,
            query,
            0,
            fetch_count,
        )
    except MemoryError as exc:
        return json_result({"error": str(exc), "project": runtime.name})

    page = paginate(notes, offset, limit)
    return json_result(
        {
            "project": runtime.name,
            "query": query,
            **envelope(page, total, notes=list(page.items)),
        }
    )


@register(annotations=local_annotations(destructive=True, idempotent=True))
async def memory_remove(
    ctx: Context[AppContext],
    note_id: int,
    project: str | None = None,
) -> str:
    """Delete one agent memory note by ``id`` (see ``memory_list``).

    Reports ``deleted: false`` when no note carries that id.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # The store delete runs outside ``state.lock`` so unrelated tools across
    # other projects do not stall behind the app lock.
    deleted = await asyncio.to_thread(runtime.memory_store.remove, note_id)

    return json_result({"project": runtime.name, "note_id": note_id, "deleted": deleted})
