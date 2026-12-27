"""graph MCP tool handlers."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import Context

from code_intelligence import execution as execops
from code_intelligence import navigation as nav
from code_intelligence import traceback_nav as tnav
from code_intelligence.app import (
    AppContext,
    ProjectRuntime,
    _project_error_payload,
    _selected_runtimes,
    json_result,
    resolve_project,
)
from code_intelligence.execution import ExecutionError
from code_intelligence.pagination import clamp, envelope, paginate
from code_intelligence.tools._shared import register

_EDGE_TYPES = ("all", "call", "reference")


def _walk_arguments_error(max_depth: int, edge_type: str | None = None) -> str | None:
    """Validate the shared graph-walk arguments; return an error message.

    ``max_depth`` must be at least 1 at the handler level (navigation still
    clamps values above 10 internally). ``edge_type`` must name a supported
    walk edge type when the handler accepts one. Returns ``None`` when both
    arguments are acceptable so every handler rejects bad values identically.
    """
    if max_depth < 1:
        return "max_depth must be at least 1."
    if edge_type is not None and edge_type not in _EDGE_TYPES:
        return "edge_type must be 'all', 'call' or 'reference'."
    return None


@register
def graph_summary(
    symbol_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    max_depth: int = 2,
    limit: int = 100,
    offset: int = 0,
    edge_type: str = "all",
    edge_limit: int = 50,
    nodes_only: bool = False,
) -> str:
    """Export a bounded call/reference subgraph centered on a symbol.

    Walks attributed call and reference edges in both directions -- what
    calls the symbol and what it calls -- for up to ``max_depth`` hops
    (1 to 10) and returns the reached symbol names plus the directed edges
    between them. ``edge_type`` restricts the walk to ``call`` or
    ``reference`` edges (default ``all``: call + reference). ``limit`` caps
    the total node count (bounded by 1000); ``edge_limit`` caps the returned
    edge count during the walk (bounded by 2000, default 50 to keep the
    default payload small) and ``edges_truncated`` is true when that cap was
    the bound that cut the walk short. Nodes include their definition files
    and kind when indexed, plus a ``defined`` flag: names with
    ``defined=False`` are builtin or library targets with no local
    definition and can be filtered out to reduce noise.

    ``nodes_only`` omits the ``edges`` list from the response (the walk and
    the ``edge_count`` are unchanged), for callers that only need the
    reached symbol names.

    ``nodes`` is paged with ``limit``/``offset`` and the response carries
    ``count``, ``offset``, ``total_available`` and ``truncated``.
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        error = _walk_arguments_error(max_depth, edge_type)
        if error is not None:
            return json_result(
                {
                    "error": error,
                    "project": runtime.name,
                    "symbol_name": symbol_name,
                }
            )

    # Graph analysis runs outside ``state.lock``: the edge walk is
    # per-runtime work guarded by ``runtime.index_lock``; unrelated tools
    # must not stall behind the app lock.
    with runtime.index_lock:
        result = nav.graph_summary(
            runtime.lexical_store,
            runtime.name,
            symbol_name,
            max_depth,
            fetch_count,
            edge_type=edge_type,
            edge_limit=edge_limit,
        )

    nodes = result["nodes"]
    page = paginate(nodes, offset, limit)
    total_available = None if result["truncated"] else len(nodes)
    payload = {
        "project": runtime.name,
        "symbol_name": symbol_name,
        "max_depth": result["max_depth"],
        "edge_type": result["edge_type"],
        "node_count": result["node_count"],
        "edge_count": result["edge_count"],
        "edges_truncated": result["edges_truncated"],
    }
    if not nodes_only:
        payload["edges"] = result["edges"]
    payload.update(envelope(page, total_available, nodes=list(page.items)))
    return json_result(payload)


@register
def explain_module(
    file_path: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    all_projects: bool = False,
) -> str:
    """Summarize a module (source file) for quick understanding.

    Returns the symbols defined in ``file_path``, the modules it imports, the
    files that import it, and the symbols it calls. ``file_path`` must be
    relative to the project root. All sections are bounded by ``limit``.

    When ``all_projects=True`` the summary runs against every loaded project
    and ``modules`` lists one summary per project (each entry carries a
    ``project`` field); a file absent from a project yields an empty summary.
    """
    state = ctx.request_context.lifespan_context

    relative = Path(file_path.replace("\\", "/"))
    relative_path = relative.as_posix()

    modules: list[dict[str, Any]] = []
    first_runtime: ProjectRuntime | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        # Validation errors carry ``project`` like every other failure; in
        # aggregated mode the error is not tied to one runtime, so it is None.
        error_project = None if all_projects else selected[0].name

        if relative.is_absolute() or ".." in relative.parts:
            return json_result(
                {
                    "error": "File path must be relative to the project root.",
                    "project": error_project,
                }
            )

    # The edge walk runs outside ``state.lock`` under ``runtime.index_lock``
    # (same convention as entry_points/dead_code): unrelated tools must not
    # stall behind the app lock.
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime
        with runtime.index_lock:
            result = nav.explain_module(runtime.lexical_store, runtime.name, relative_path, limit)
        if all_projects:
            modules.append({"project": runtime.name, **result})

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "file_path": relative_path,
                "modules": modules,
            }
        )

    return json_result(
        {
            "project": first_runtime.name,
            "file_path": relative_path,
            "symbols": result["symbols"],
            "imports": result["imports"],
            "importers": result["importers"],
            "callees": result["callees"],
            "truncated": result["truncated"],
        }
    )


@register
def entry_points(
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """List the entry points of the project's call graph.

    Code symbols (or files) that have outgoing call edges but no incoming
    ones: code only reachable from outside the index, such as CLI entry
    points, ``main``-style functions and test modules. Documentation sections
    (readme, api-spec, adr, guide, note), anonymous closures and
    underscore-prefixed private helpers are excluded.

    ``entries`` is paged with ``limit``/``offset`` and the response carries
    ``count``, ``offset``, ``total_available`` and ``truncated``.

    When ``all_projects=True`` the list is merged across every loaded project
    and each entry carries a ``project`` field.
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    entries: list[dict[str, Any]] = []
    truncated = False
    granularity: str | None = None
    first_runtime: ProjectRuntime | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # Graph analysis runs outside ``state.lock``: the edge walks are
    # per-runtime work guarded by ``runtime.index_lock``; unrelated tools
    # must not stall behind the app lock.
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime
        with runtime.index_lock:
            result = nav.entry_points(runtime.lexical_store, runtime.name, fetch_count)
            truncated = truncated or result["truncated"]
            if granularity is None:
                granularity = result["granularity"]
            for entry in result["entries"]:
                if all_projects:
                    entry = {**entry, "project": runtime.name}
                entries.append(entry)

    page = paginate(entries, offset, limit)
    total_available = None if truncated else len(entries)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                **envelope(page, total_available, entries=list(page.items)),
            }
        )

    return json_result(
        {
            "project": first_runtime.name,
            "granularity": granularity,
            **envelope(page, total_available, entries=list(page.items)),
        }
    )


@register
def dead_code(
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 20,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """List dead-code cleanup candidates in the project.

    Defined code symbols that nothing in the project uses: no incoming call
    or reference edges and no import binding that names them. Symbols with an
    implicit role name-based edges cannot see are excluded -- dunder methods,
    ``main``, definitions in test files, documentation sections and anonymous
    closures. Underscore-prefixed private helpers are included on purpose, but
    attribution is name-based: dispatch tables and dynamic access can hide
    incoming edges, so results are candidates to verify, not proof of death.

    ``dead_code`` is paged with ``limit``/``offset`` and the response carries
    ``count``, ``offset``, ``total_available`` and ``truncated``.

    When ``all_projects=True`` the list is merged across every loaded project
    and each entry carries a ``project`` field.
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    entries: list[dict[str, Any]] = []
    truncated = False
    first_runtime: ProjectRuntime | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # Graph analysis runs outside ``state.lock``: the edge walks are
    # per-runtime work guarded by ``runtime.index_lock``; unrelated tools
    # must not stall behind the app lock.
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime
        with runtime.index_lock:
            result = nav.dead_code(runtime.lexical_store, runtime.name, fetch_count)
            truncated = truncated or result["truncated"]
            for entry in result["dead_code"]:
                if all_projects:
                    entry = {**entry, "project": runtime.name}
                entries.append(entry)

    page = paginate(entries, offset, limit)
    total_available = None if truncated else len(entries)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                **envelope(page, total_available, dead_code=list(page.items)),
            }
        )

    return json_result(
        {
            "project": first_runtime.name,
            "granularity": "symbol",
            **envelope(page, total_available, dead_code=list(page.items)),
        }
    )


@register
def hotspots(
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 20,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """List the most-referenced symbols in the project.

    Ranks project-defined symbols by their incoming call and reference edges:
    the names the codebase leans on most. Builtins and library targets with no
    local definition are excluded. Falls back to file-level edge involvement
    when the index carries no symbol attribution.

    ``hotspots`` is paged with ``limit``/``offset``; ``total_available`` is
    ``None`` when a fetch cap cut the ranking short.

    When ``all_projects=True`` the ranking runs against every loaded project
    and ``hotspots`` is the merged list (each entry carries a ``project``
    field).
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    entries: list[dict[str, Any]] = []
    capped = False
    granularity: str | None = None
    first_runtime: ProjectRuntime | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # Graph analysis runs outside ``state.lock``: the edge walks are
    # per-runtime work guarded by ``runtime.index_lock``; unrelated tools
    # must not stall behind the app lock.
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime
        with runtime.index_lock:
            result = nav.hotspots(runtime.lexical_store, runtime.name, fetch_count)
            if granularity is None:
                granularity = result["granularity"]
            # A project whose ranking fills the fetch window can hide further
            # entries, so the merged total is no longer exact.
            if len(result["hotspots"]) >= fetch_count:
                capped = True
            for entry in result["hotspots"]:
                if all_projects:
                    entry = {**entry, "project": runtime.name}
                entries.append(entry)

    page = paginate(entries, offset, limit)
    total_available = None if capped else len(entries)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "granularity": granularity,
                **envelope(page, total_available, hotspots=list(page.items)),
            }
        )

    return json_result(
        {
            "project": first_runtime.name,
            "granularity": granularity,
            **envelope(page, total_available, hotspots=list(page.items)),
        }
    )


@register
def call_cycles(
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 20,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """Find call cycles: sets of symbols that (transitively) call each other.

    Mutual recursion and circular dependencies show up as strongly connected
    sets of two or more symbols; a symbol calling itself is a one-element
    cycle. Call edges are attributed by name: an edge is only counted when
    the callee name resolves to a single definition, so same-named symbols in
    different files (name collisions) and same-name cross-module delegation
    do not fabricate cycles. One-element cycles are additionally checked
    against call-site receivers: a self-named call through an external
    receiver (``cursor.fetchall()`` inside ``fetchall``) is treated as a
    library-method collision and dropped, while bare calls and self/this/cls
    receivers count as recursion. Falls back to file-level cycles when the
    index carries no symbol attribution.

    ``cycles`` is paged with ``limit``/``offset`` and the response carries
    ``count``, ``offset``, ``total_available`` and ``truncated``.

    When ``all_projects=True`` the search runs against every loaded project
    and ``cycles`` is the merged list; each entry carries ``members`` (the
    sorted symbol names of the cycle) and a ``project`` field.
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    cycles: list[Any] = []
    truncated = False
    granularity: str | None = None
    first_runtime: ProjectRuntime | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # Graph analysis runs outside ``state.lock``: the edge walks are
    # per-runtime work guarded by ``runtime.index_lock``; unrelated tools
    # must not stall behind the app lock.
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime
        with runtime.index_lock:
            result = nav.call_cycles(runtime.lexical_store, runtime.name, fetch_count)
            truncated = truncated or result["truncated"]
            if granularity is None:
                granularity = result["granularity"]
            for cycle in result["cycles"]:
                if all_projects:
                    # A cycle is a bare list of names; the aggregated list
                    # needs a dict to carry the project field.
                    cycle = {"members": cycle, "project": runtime.name}
                cycles.append(cycle)

    page = paginate(cycles, offset, limit)
    total_available = None if truncated else len(cycles)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "granularity": granularity,
                **envelope(page, total_available, cycles=list(page.items)),
            }
        )

    return json_result(
        {
            "project": first_runtime.name,
            "granularity": granularity,
            **envelope(page, total_available, cycles=list(page.items)),
        }
    )


@register
def impact(
    symbol_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    max_depth: int = 3,
    limit: int = 200,
    offset: int = 0,
    all_projects: bool = False,
    symbol_id: str | None = None,
) -> str:
    """Find the symbols whose behavior could change if ``symbol_name`` changes.

    Follows the precomputed call edges away from ``symbol_name`` for up to
    ``max_depth`` hops (1 to 10) and returns every symbol reached, with the
    depth of first visit and the files where it is defined. The opposite
    direction of :func:`trace_symbol`: "who uses this, transitively".

    Call edges are attributed by name, so a name defined in several files
    merges its same-named symbols; ``ambiguous`` is true when more than one
    code definition shares the name. Pass ``symbol_id`` (from
    :func:`find_symbol` or :func:`search_code`) to anchor the query to one
    indexed definition: the name is resolved from the id and the result
    carries ``symbol_id`` and the definition's ``file_path``.

    ``nodes`` is paged with ``limit``/``offset`` and the response carries
    ``count``, ``offset``, ``total_available`` and ``truncated``.

    When ``all_projects=True`` the trace runs against every loaded project
    and ``nodes`` is the merged list (each node carries a ``project`` field).
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    nodes: list[dict[str, Any]] = []
    truncated = False
    ambiguous = False
    resolution: dict[str, Any] = {}
    first_runtime: ProjectRuntime | None = None
    resolution_errors: list[dict[str, Any]] = []

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        depth_error = _walk_arguments_error(max_depth)
        if depth_error is not None:
            return json_result(
                {
                    "error": depth_error,
                    "project": None if all_projects else selected[0].name,
                }
            )

    # Graph analysis runs outside ``state.lock``: the edge walks are
    # per-runtime work guarded by ``runtime.index_lock``; unrelated tools
    # must not stall behind the app lock.
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime
        with runtime.index_lock:
            result = nav.impact(
                runtime.lexical_store,
                runtime.name,
                symbol_name,
                max_depth=max_depth,
                limit=fetch_count,
                symbol_id=symbol_id,
            )
        if "error" in result:
            # Keep every project's resolution failure; a success on one
            # project must not hide another project's error.
            resolution_errors.append(
                {
                    **result,
                    **({"project": runtime.name} if all_projects else {}),
                }
            )
            continue
        truncated = truncated or result["truncated"]
        ambiguous = ambiguous or result["ambiguous"]
        if symbol_id and not resolution:
            resolution = {
                "symbol_id": result["symbol_id"],
                "file_path": result["file_path"],
            }
        for node in result["nodes"]:
            if all_projects:
                node = {**node, "project": runtime.name}
            nodes.append(node)

    if resolution_errors and not nodes:
        if len(resolution_errors) == 1:
            return json_result(
                {
                    "project": first_runtime.name if not all_projects else None,
                    "symbol_name": symbol_name,
                    **resolution_errors[0],
                }
            )
        return json_result(
            {
                "symbol_name": symbol_name,
                "errors": resolution_errors,
            }
        )

    page = paginate(nodes, offset, limit)
    total_available = None if truncated else len(nodes)

    payload = {
        "symbol_name": symbol_name,
        "ambiguous": ambiguous,
        **resolution,
    }
    if resolution_errors:
        # Some projects resolved but others failed and produced no nodes;
        # surface the failures alongside the merged result.
        payload["errors"] = resolution_errors
    if all_projects:
        return json_result(
            {
                "all_projects": True,
                **payload,
                **envelope(page, total_available, nodes=list(page.items)),
            }
        )

    return json_result(
        {
            "project": first_runtime.name,
            **payload,
            **envelope(page, total_available, nodes=list(page.items)),
        }
    )


@register
def trace_symbol(
    symbol_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    max_depth: int = 3,
    limit: int = 50,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """Trace who calls ``symbol_name``, and who calls those callers.

    Follows the precomputed call edges for up to ``max_depth`` hops (1 to 10).
    Each hop lists callers collapsed per calling file and enclosing symbol,
    with every distinct call line in ``src_lines`` (repeated calls do not
    produce duplicate rows). The trace stops early on cycles or when a symbol
    has no callers, so a non-truncated result is the complete caller chain up
    to ``max_depth``.

    ``hops`` is paged with ``limit``/``offset`` and the response carries
    ``count``, ``offset``, ``total_available`` and ``truncated``.

    When ``all_projects=True`` the trace runs against every loaded project
    and ``hops`` is the merged list (each hop carries a ``project`` field).
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    hops: list[dict[str, Any]] = []
    truncated = False
    first_runtime: ProjectRuntime | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        # Validation errors carry ``project`` like every other failure; in
        # aggregated mode the error is not tied to one runtime, so it is None.
        depth_error = _walk_arguments_error(max_depth)
        if depth_error is not None:
            return json_result(
                {
                    "error": depth_error,
                    "project": None if all_projects else selected[0].name,
                }
            )

    # Graph analysis runs outside ``state.lock``: the edge walks are
    # per-runtime work guarded by ``runtime.index_lock``; unrelated tools
    # must not stall behind the app lock.
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime
        with runtime.index_lock:
            result = nav.trace_symbol(
                runtime.lexical_store,
                runtime.name,
                symbol_name,
                max_depth=max_depth,
                limit=fetch_count,
            )
        truncated = truncated or result["truncated"]
        for hop in result["hops"]:
            if all_projects:
                hop = {**hop, "project": runtime.name}
            hops.append(hop)

    page = paginate(hops, offset, limit)
    total_available = None if truncated else len(hops)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "symbol_name": symbol_name,
                **envelope(page, total_available, hops=list(page.items)),
            }
        )

    return json_result(
        {
            "project": first_runtime.name,
            "symbol_name": symbol_name,
            **envelope(page, total_available, hops=list(page.items)),
        }
    )


@register
def callers(
    symbol_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """Find the files and lines that *call* the symbol ``symbol_name``.

    A focused "who calls this" query over the precomputed call edge index.
    Each result row carries the calling file, line and callee name.

    ``results`` is paged with ``limit``/``offset``; ``total_available`` is
    ``None`` when a fetch cap cut the edge list short.

    When ``all_projects=True`` the lookup runs against every loaded project
    and ``results`` is the merged list (each row carries a ``project``
    field).
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    rows: list[dict[str, Any]] = []
    capped = False
    first_runtime: ProjectRuntime | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # Edge lookups run outside ``state.lock``: they are per-runtime work
    # guarded by ``runtime.index_lock``; unrelated tools must not stall
    # behind the app lock.
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime
        with runtime.index_lock:
            edge_rows = nav.callers(runtime.lexical_store, runtime.name, symbol_name, fetch_count)
            if len(edge_rows) >= fetch_count:
                capped = True
            for row in edge_rows:
                if all_projects:
                    row = {**row, "project": runtime.name}
                rows.append(row)

    page = paginate(rows, offset, limit)
    total_available = None if capped else len(rows)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "symbol_name": symbol_name,
                "edge_type": "call",
                **envelope(page, total_available, results=list(page.items)),
            }
        )

    return json_result(
        {
            "project": first_runtime.name,
            "symbol_name": symbol_name,
            "edge_type": "call",
            **envelope(page, total_available, results=list(page.items)),
        }
    )


@register
def callees(
    file_path: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """List the symbols that the file ``file_path`` *calls*, in source order.

    ``file_path`` must be relative to the project root. Each result row
    carries the callee name and the line in the file where it is called.

    ``results`` is paged with ``limit``/``offset``; ``total_available`` is
    ``None`` when the fetch cap cut the edge list short.

    When ``all_projects=True`` the lookup runs against every loaded project
    and ``results`` is the merged list (each row carries a ``project``
    field).
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    relative = Path(file_path.replace("\\", "/"))
    relative_path = relative.as_posix()

    rows: list[dict[str, Any]] = []
    capped = False
    first_runtime: ProjectRuntime | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        # Validation errors carry ``project`` like every other failure; in
        # aggregated mode the error is not tied to one runtime, so it is None.
        error_project = None if all_projects else selected[0].name

        if relative.is_absolute() or ".." in relative.parts:
            return json_result(
                {
                    "error": "File path must be relative to the project root.",
                    "project": error_project,
                }
            )

    # Edge lookups run outside ``state.lock``: they are per-runtime work
    # guarded by ``runtime.index_lock``; unrelated tools must not stall
    # behind the app lock.
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime
        with runtime.index_lock:
            edge_rows = nav.callees(runtime.lexical_store, runtime.name, relative_path, fetch_count)
            if len(edge_rows) >= fetch_count:
                capped = True
            for row in edge_rows:
                if all_projects:
                    row = {**row, "project": runtime.name}
                rows.append(row)

    page = paginate(rows, offset, limit)
    total_available = None if capped else len(rows)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "file_path": relative_path,
                "edge_type": "call",
                **envelope(page, total_available, results=list(page.items)),
            }
        )

    return json_result(
        {
            "project": first_runtime.name,
            "file_path": relative_path,
            "edge_type": "call",
            **envelope(page, total_available, results=list(page.items)),
        }
    )


@register
def references_in(
    symbol_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """Find the files and lines that *reference* the symbol ``symbol_name``.

    A focused "where is this symbol used" query over the reference edge index.
    Each result row carries the referencing file, line and symbol name.

    ``results`` is paged with ``limit``/``offset``; ``total_available`` is
    ``None`` when a fetch cap cut the edge list short.

    When ``all_projects=True`` the lookup runs against every loaded project
    and ``results`` is the merged list (each row carries a ``project``
    field).
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    rows: list[dict[str, Any]] = []
    capped = False
    first_runtime: ProjectRuntime | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # Edge lookups run outside ``state.lock``: they are per-runtime work
    # guarded by ``runtime.index_lock``; unrelated tools must not stall
    # behind the app lock.
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime
        with runtime.index_lock:
            edge_rows = nav.references_in(
                runtime.lexical_store, runtime.name, symbol_name, fetch_count
            )
            if len(edge_rows) >= fetch_count:
                capped = True
            for row in edge_rows:
                if all_projects:
                    row = {**row, "project": runtime.name}
                rows.append(row)

    page = paginate(rows, offset, limit)
    total_available = None if capped else len(rows)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "symbol_name": symbol_name,
                "edge_type": "reference",
                **envelope(page, total_available, results=list(page.items)),
            }
        )

    return json_result(
        {
            "project": first_runtime.name,
            "symbol_name": symbol_name,
            "edge_type": "reference",
            **envelope(page, total_available, results=list(page.items)),
        }
    )


@register
def references_out(
    file_path: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """List the symbols that the file ``file_path`` *references*, in source order.

    ``file_path`` must be relative to the project root. Each result row
    carries the referenced symbol name and the line in the file.

    ``results`` is paged with ``limit``/``offset``; ``total_available`` is
    ``None`` when the fetch cap cut the edge list short.

    When ``all_projects=True`` the lookup runs against every loaded project
    and ``results`` is the merged list (each row carries a ``project``
    field).
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    relative = Path(file_path.replace("\\", "/"))
    relative_path = relative.as_posix()

    rows: list[dict[str, Any]] = []
    capped = False
    first_runtime: ProjectRuntime | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        # Validation errors carry ``project`` like every other failure; in
        # aggregated mode the error is not tied to one runtime, so it is None.
        error_project = None if all_projects else selected[0].name

        if relative.is_absolute() or ".." in relative.parts:
            return json_result(
                {
                    "error": "File path must be relative to the project root.",
                    "project": error_project,
                }
            )

    # Edge lookups run outside ``state.lock``: they are per-runtime work
    # guarded by ``runtime.index_lock``; unrelated tools must not stall
    # behind the app lock.
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime
        with runtime.index_lock:
            edge_rows = nav.references_out(
                runtime.lexical_store, runtime.name, relative_path, fetch_count
            )
            if len(edge_rows) >= fetch_count:
                capped = True
            for row in edge_rows:
                if all_projects:
                    row = {**row, "project": runtime.name}
                rows.append(row)

    page = paginate(rows, offset, limit)
    total_available = None if capped else len(rows)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "file_path": relative_path,
                "edge_type": "reference",
                **envelope(page, total_available, results=list(page.items)),
            }
        )

    return json_result(
        {
            "project": first_runtime.name,
            "file_path": relative_path,
            "edge_type": "reference",
            **envelope(page, total_available, results=list(page.items)),
        }
    )


@register
def importees(
    file_path: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """List the modules that the file ``file_path`` *imports*.

    ``file_path`` must be relative to the project root. Each result row
    carries the imported module path, imported name and source language.

    ``results`` is paged with ``limit``/``offset``; ``total_available`` is
    ``None`` when the fetch cap cut the edge list short.

    When ``all_projects=True`` the lookup runs against every loaded project
    and ``results`` is the merged list (each row carries a ``project``
    field).
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    relative = Path(file_path.replace("\\", "/"))
    relative_path = relative.as_posix()

    rows: list[dict[str, Any]] = []
    capped = False
    first_runtime: ProjectRuntime | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        # Validation errors carry ``project`` like every other failure; in
        # aggregated mode the error is not tied to one runtime, so it is None.
        error_project = None if all_projects else selected[0].name

        if relative.is_absolute() or ".." in relative.parts:
            return json_result(
                {
                    "error": "File path must be relative to the project root.",
                    "project": error_project,
                }
            )

    # Edge lookups run outside ``state.lock``: they are per-runtime work
    # guarded by ``runtime.index_lock``; unrelated tools must not stall
    # behind the app lock.
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime
        with runtime.index_lock:
            edge_rows = nav.importees(
                runtime.lexical_store, runtime.name, relative_path, fetch_count
            )
            if len(edge_rows) >= fetch_count:
                capped = True
            for row in edge_rows:
                if all_projects:
                    row = {**row, "project": runtime.name}
                rows.append(row)

    page = paginate(rows, offset, limit)
    total_available = None if capped else len(rows)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "file_path": relative_path,
                **envelope(page, total_available, results=list(page.items)),
            }
        )

    return json_result(
        {
            "project": first_runtime.name,
            "file_path": relative_path,
            **envelope(page, total_available, results=list(page.items)),
        }
    )


@register
def importers(
    target: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """Find the files that *import* the module ``target``.

    ``target`` may be a relative file path (``src/pkg/app.py``), a dotted
    module path (``pkg.app``) or a bare module name (``app``). Dotted targets
    match their exact path, their final segment and ``from <parent> import
    <name>`` bindings that bind the module's own name, so importers of a
    parent package are not over-reported. Each result row carries the
    importing file plus the import path and name as recorded.

    ``results`` is paged with ``limit``/``offset``; ``total_available`` is
    ``None`` when the fetch cap cut the edge list short.

    When ``all_projects=True`` the lookup runs against every loaded project
    and ``results`` is the merged list (each row carries a ``project``
    field).
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    rows: list[dict[str, Any]] = []
    capped = False
    first_runtime: ProjectRuntime | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # Edge lookups run outside ``state.lock``: they are per-runtime work
    # guarded by ``runtime.index_lock``; unrelated tools must not stall
    # behind the app lock.
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime
        with runtime.index_lock:
            edge_rows = nav.importers(runtime.lexical_store, runtime.name, target, fetch_count)
            if len(edge_rows) >= fetch_count:
                capped = True
            for row in edge_rows:
                if all_projects:
                    row = {**row, "project": runtime.name}
                rows.append(row)

    page = paginate(rows, offset, limit)
    total_available = None if capped else len(rows)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "target": target,
                **envelope(page, total_available, results=list(page.items)),
            }
        )

    return json_result(
        {
            "project": first_runtime.name,
            "target": target,
            **envelope(page, total_available, results=list(page.items)),
        }
    )


@register
async def navigate_traceback(
    ctx: Context[AppContext],
    traceback: str | None = None,
    test_file: str | None = None,
    project: str | None = None,
    max_depth: int = 2,
    limit: int = 20,
    offset: int = 0,
) -> str:
    """Map exception traceback frames onto indexed symbols and their callers.

    Provide ``traceback`` (Python traceback text, interpreter- or
    pytest-formatted) to navigate one trace: each frame's file and line are
    resolved onto the smallest indexed code definition containing the line
    (with ``symbol_id`` for :func:`get_symbol`), every resolved symbol gets
    a bounded static caller trace (``callers``) and ``call_chain`` lists the
    resolved symbols in traceback order. Frame paths inside the project root
    are relativised to match the index.

    Alternatively provide ``test_file`` (relative to the project root) to
    chain with :func:`get_test_failures`: the tests are run, the traceback
    text of each failing test (up to 10) is parsed and navigated, and
    ``results`` carries one entry per failure (``test`` plus the navigation
    fields); ``total_available`` is the exact failure count, plus the explicit
    traceback entry when both inputs are provided. ``max_depth``
    bounds the caller-trace hops (1-10); ``results`` is paged with
    ``limit``/``offset``.
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        if not traceback and not test_file:
            return json_result(
                {
                    "error": "Provide traceback text or test_file to run the tests and navigate their failures.",
                    "project": runtime.name,
                }
            )
        depth_error = _walk_arguments_error(max_depth)
        if depth_error is not None:
            return json_result(
                {
                    "error": depth_error,
                    "project": runtime.name,
                }
            )

    tests: list[str | None] = []
    texts: list[str] = []
    total_available: int | None = None

    if traceback:
        tests = [None]
        texts = [traceback]
        total_available = 1

    if test_file:
        relative = Path(test_file.replace("\\", "/"))
        if relative.is_absolute() or ".." in relative.parts:
            return json_result(
                {
                    "error": "File path must be relative to the project root.",
                    "project": runtime.name,
                }
            )
        try:
            run = await asyncio.to_thread(
                execops.get_test_failures,
                runtime.root,
                file_path=relative.as_posix(),
                timeout=state.execution_timeout,
            )
        except ExecutionError as exc:
            return json_result({"error": str(exc), "project": runtime.name})

        failures = run["failures"][: tnav.MAX_FAILURES_TO_NAVIGATE]
        # ``tests`` already carries the explicit traceback entry when both
        # inputs are provided; include it in the exact total so ``truncated``
        # and offset paging stay aligned with the full result set.
        total_available = run["failure_count"] + len(tests)
        tests.extend(failure.get("test") for failure in failures)
        texts.extend(failure.get("details") or failure.get("message") or "" for failure in failures)

    entries: list[dict[str, Any]] = []

    # Frame resolution and caller traces run in a worker thread that acquires
    # ``runtime.index_lock`` itself: the lock is never held on the event-loop
    # thread across the ``await``, so other coroutines are not blocked, and
    # ``state.lock`` is not held across the walk either (same convention as
    # entry_points/dead_code).
    def _navigate() -> list[dict[str, Any]]:
        walked: list[dict[str, Any]] = []
        with runtime.index_lock:
            for test_name, text in zip(tests, texts):
                result = tnav.navigate(
                    runtime.lexical_store,
                    runtime.name,
                    text,
                    root=runtime.root,
                    max_depth=max_depth,
                    limit=limit,
                )
                entry = {"test": test_name, **result}
                if not result["frames"]:
                    entry["error"] = (
                        "No traceback frames parsed from the text; the failure "
                        "output carries no recognized frame lines."
                    )
                walked.append(entry)
        return walked

    entries = await asyncio.to_thread(_navigate)

    page = paginate(entries, offset, limit)
    return json_result(
        {
            "project": runtime.name,
            **envelope(page, total_available, results=list(page.items)),
        }
    )
