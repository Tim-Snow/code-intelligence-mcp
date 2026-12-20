"""graph MCP tool handlers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server.mcpserver import Context

from code_intelligence import dataflow
from code_intelligence import navigation as nav
from code_intelligence.app import (
    AppContext,
    ProjectRuntime,
    _project_error_payload,
    _selected_runtimes,
    json_result,
    resolve_project,
)
from code_intelligence.chunking.docs import DOC_CHUNK_KINDS
from code_intelligence.chunking.flow import function_flows
from code_intelligence.pagination import clamp, envelope, paginate
from code_intelligence.retrieval.hybrid import is_test_chunk
from code_intelligence.tools._shared import register
from code_intelligence.tools.docs import adr_record_rows
@register
def data_flow(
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
    ``variable`` restricts the result to one variable. Line numbers are
    absolute (relative to the file start). The symbol must come from
    :func:`get_file_structure` or :func:`find_symbol`.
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

    file_rel = Path(row["file_path"].replace("\\", "/"))
    if file_rel.is_absolute() or ".." in file_rel.parts:
        return json_result({
            "error": "Indexed file path is not relative to the project root.",
            "symbol_id": symbol_id,
            "file_path": row["file_path"],
        })

    file_abs = runtime.root / file_rel
    if not file_abs.is_file():
        return json_result({
            "error": "Source file is missing; re-index to pick it up.",
            "symbol_id": symbol_id,
            "file_path": file_rel.as_posix(),
        })

    try:
        lines = file_abs.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return json_result({
            "error": f"Cannot read source file: {exc}",
            "symbol_id": symbol_id,
            "file_path": file_rel.as_posix(),
        })

    start = int(row["start_line"]) - 1
    end = int(row["end_line"])
    source = "\n".join(lines[start:end])

    try:
        flows, truncated = function_flows(
            row["language"], source, variable, max(1, min(fetch_count, 500))
        )
    except KeyError:
        return json_result({
            "error": f"Data flow is not supported for language: {row['language']}",
            "symbol_id": symbol_id,
        })
    except Exception as exc:  # pragma: no cover - parser/grammar failures
        return json_result({
            "error": f"Failed to parse the function source: {exc}",
            "symbol_id": symbol_id,
        })

    line_offset = int(row["start_line"]) - 1
    for flow in flows:
        flow["line"] += line_offset

    page = paginate(flows, offset, limit)
    total_available = None if truncated else len(flows)
    return json_result({
        "project": runtime.name,
        "symbol_id": symbol_id,
        "symbol_name": row["symbol_name"],
        "file_path": file_rel.as_posix(),
        "start_line": int(row["start_line"]),
        "end_line": int(row["end_line"]),
        "language": row["language"],
        "variable": variable,
        **envelope(page, total_available, flows=list(page.items)),
    })


@register
def dataflow_trace(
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
    definitions preferred, alternates flagged ``ambiguous``) and variables in
    composite expressions are reported ``unmapped``. The result carries a
    ``truncated`` flag when a bound cut off the trace.
    """
    state = ctx.request_context.lifespan_context
    limit, offset = clamp(limit, offset, 500)
    fetch_count = offset + limit
    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        try:
            result = dataflow.trace_data_flow(
                runtime.lexical_store,
                runtime.name,
                runtime.root,
                symbol_id,
                variable,
                max_depth,
                fetch_count,
            )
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
    return json_result({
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
    })


@register
def graph_summary(
    symbol_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    max_depth: int = 2,
    limit: int = 100,
    offset: int = 0,
    edge_type: str = "all",
    edge_limit: int = 200,
) -> str:
    """Export a bounded call/reference subgraph centered on a symbol.

    Walks attributed call and reference edges in both directions -- what
    calls the symbol and what it calls -- for up to ``max_depth`` hops
    (1 to 10) and returns the reached symbol names plus the directed edges
    between them. ``edge_type`` restricts the walk to ``call`` or
    ``reference`` edges (default ``all``: call + reference). ``limit`` caps
    the total node count (bounded by 1000); ``edge_limit`` caps the returned
    edge count during the walk (bounded by 2000) and ``edges_truncated`` is
    true when that cap was the bound that cut the walk short. Nodes include
    their definition files and kind when indexed, plus a ``defined`` flag:
    names with ``defined=False`` are builtin or library targets with no local
    definition and can be filtered out to reduce noise.
    """
    state = ctx.request_context.lifespan_context

    if edge_type not in ("all", "call", "reference"):
        return json_result({
            "error": "edge_type must be 'all', 'call' or 'reference'.",
            "symbol_name": symbol_name,
        })

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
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
    return json_result({
        "project": runtime.name,
        "symbol_name": symbol_name,
        "max_depth": result["max_depth"],
        "edge_type": result["edge_type"],
        "node_count": result["node_count"],
        "edge_count": result["edge_count"],
        "edges_truncated": result["edges_truncated"],
        "edges": result["edges"],
        **envelope(page, total_available, nodes=list(page.items)),
    })


@register
def explain_module(
    file_path: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
) -> str:
    """Summarize a module (source file) for quick understanding.

    Returns the symbols defined in ``file_path``, the modules it imports, the
    files that import it, and the symbols it calls. ``file_path`` must be
    relative to the project root. All sections are bounded by ``limit``.
    """
    state = ctx.request_context.lifespan_context

    relative = Path(file_path.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        return json_result({
            "error": "File path must be relative to the project root."
        })
    relative_path = relative.as_posix()

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        result = nav.explain_module(
            runtime.lexical_store, runtime.name, relative_path, limit
        )

    return json_result({
        "project": runtime.name,
        "file_path": relative_path,
        "symbols": result["symbols"],
        "imports": result["imports"],
        "importers": result["importers"],
        "callees": result["callees"],
        "truncated": result["truncated"],
    })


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

        for runtime in selected:
            if first_runtime is None:
                first_runtime = runtime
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
        return json_result({
            "all_projects": True,
            **envelope(page, total_available, entries=list(page.items)),
        })

    return json_result({
        "project": first_runtime.name,
        "granularity": granularity,
        **envelope(page, total_available, entries=list(page.items)),
    })


@register
def hotspots(
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> str:
    """List the most-referenced symbols in the project.

    Ranks project-defined symbols by their incoming call and reference edges:
    the names the codebase leans on most. Builtins and library targets with no
    local definition are excluded. Falls back to file-level edge involvement
    when the index carries no symbol attribution.
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        result = nav.hotspots(runtime.lexical_store, runtime.name, fetch_count)

    hotspots = result["hotspots"]
    page = paginate(hotspots, offset, limit)
    total_available = len(hotspots) if len(hotspots) < fetch_count else None
    return json_result({
        "project": runtime.name,
        "granularity": result["granularity"],
        **envelope(page, total_available, hotspots=list(page.items)),
    })


@register
def call_cycles(
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 20,
    offset: int = 0,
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
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        result = nav.call_cycles(runtime.lexical_store, runtime.name, fetch_count)

    cycles = result["cycles"]
    page = paginate(cycles, offset, limit)
    total_available = None if result["truncated"] else len(cycles)
    return json_result({
        "project": runtime.name,
        "granularity": result["granularity"],
        **envelope(page, total_available, cycles=list(page.items)),
    })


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

    When ``all_projects=True`` the trace runs against every loaded project
    and ``nodes`` is the merged list (each node carries a ``project`` field).
    """
    state = ctx.request_context.lifespan_context

    if max_depth < 1:
        return json_result({"error": "max_depth must be at least 1."})

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    nodes: list[dict[str, Any]] = []
    truncated = False
    ambiguous = False
    resolution: dict[str, Any] = {}
    first_runtime: ProjectRuntime | None = None
    resolution_error: dict[str, Any] | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        for runtime in selected:
            if first_runtime is None:
                first_runtime = runtime
            result = nav.impact(
                runtime.lexical_store,
                runtime.name,
                symbol_name,
                max_depth=max_depth,
                limit=fetch_count,
                symbol_id=symbol_id,
            )
            if "error" in result:
                resolution_error = result
                continue
            resolution_error = None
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

    if resolution_error is not None and not nodes:
        return json_result({
            "project": first_runtime.name if not all_projects else None,
            "symbol_name": symbol_name,
            **resolution_error,
        })

    page = paginate(nodes, offset, limit)
    total_available = None if truncated else len(nodes)

    payload = {
        "symbol_name": symbol_name,
        "ambiguous": ambiguous,
        **resolution,
    }
    if all_projects:
        return json_result({
            "all_projects": True,
            **payload,
            **envelope(page, total_available, nodes=list(page.items)),
        })

    return json_result({
        "project": first_runtime.name,
        **payload,
        **envelope(page, total_available, nodes=list(page.items)),
    })


@register
def trace_symbol(
    symbol_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    max_depth: int = 3,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """Trace who calls ``symbol_name``, and who calls those callers.

    Follows the precomputed call edges for up to ``max_depth`` hops (1 to 10).
    Each hop lists callers collapsed per calling file and enclosing symbol,
    with every distinct call line in ``src_lines`` (repeated calls do not
    produce duplicate rows). The trace stops early on cycles or when a symbol
    has no callers, so a non-truncated result is the complete caller chain up
    to ``max_depth``.
    """
    state = ctx.request_context.lifespan_context

    if max_depth < 1:
        return json_result({"error": "max_depth must be at least 1."})

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        result = nav.trace_symbol(
            runtime.lexical_store,
            runtime.name,
            symbol_name,
            max_depth=max_depth,
            limit=fetch_count,
        )

    hops = result["hops"]
    page = paginate(hops, offset, limit)
    total_available = None if result["truncated"] else len(hops)
    return json_result({
        "project": runtime.name,
        "symbol_name": symbol_name,
        **envelope(page, total_available, hops=list(page.items)),
    })


@register
def callers(
    symbol_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """Find the files and lines that *call* the symbol ``symbol_name``.

    A focused "who calls this" query over the precomputed call edge index.
    Each result row carries the calling file, line and callee name.
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        rows = nav.callers(runtime.lexical_store, runtime.name, symbol_name, fetch_count)

    page = paginate(rows, offset, limit)
    total_available = len(rows) if len(rows) < fetch_count else None

    return json_result({
        "project": runtime.name,
        "symbol_name": symbol_name,
        "edge_type": "call",
        **envelope(page, total_available, results=list(page.items)),
    })


@register
def callees(
    file_path: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """List the symbols that the file ``file_path`` *calls*, in source order.

    ``file_path`` must be relative to the project root. Each result row
    carries the callee name and the line in the file where it is called.
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    relative = Path(file_path.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        return json_result({
            "error": "File path must be relative to the project root."
        })
    relative_path = relative.as_posix()

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        rows = nav.callees(
            runtime.lexical_store, runtime.name, relative_path, fetch_count
        )

    page = paginate(rows, offset, limit)
    total_available = len(rows) if len(rows) < fetch_count else None

    return json_result({
        "project": runtime.name,
        "file_path": relative_path,
        "edge_type": "call",
        **envelope(page, total_available, results=list(page.items)),
    })


@register
def references_in(
    symbol_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """Find the files and lines that *reference* the symbol ``symbol_name``.

    A focused "where is this symbol used" query over the reference edge index.
    Each result row carries the referencing file, line and symbol name.
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        rows = nav.references_in(
            runtime.lexical_store, runtime.name, symbol_name, fetch_count
        )

    page = paginate(rows, offset, limit)
    total_available = len(rows) if len(rows) < fetch_count else None

    return json_result({
        "project": runtime.name,
        "symbol_name": symbol_name,
        "edge_type": "reference",
        **envelope(page, total_available, results=list(page.items)),
    })


@register
def references_out(
    file_path: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """List the symbols that the file ``file_path`` *references*, in source order.

    ``file_path`` must be relative to the project root. Each result row
    carries the referenced symbol name and the line in the file.
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    relative = Path(file_path.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        return json_result({
            "error": "File path must be relative to the project root."
        })
    relative_path = relative.as_posix()

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        rows = nav.references_out(
            runtime.lexical_store, runtime.name, relative_path, fetch_count
        )

    page = paginate(rows, offset, limit)
    total_available = len(rows) if len(rows) < fetch_count else None

    return json_result({
        "project": runtime.name,
        "file_path": relative_path,
        "edge_type": "reference",
        **envelope(page, total_available, results=list(page.items)),
    })


@register
def importees(
    file_path: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """List the modules that the file ``file_path`` *imports*.

    ``file_path`` must be relative to the project root. Each result row
    carries the imported module path, imported name and source language.
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    relative = Path(file_path.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        return json_result({
            "error": "File path must be relative to the project root."
        })
    relative_path = relative.as_posix()

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        rows = nav.importees(
            runtime.lexical_store, runtime.name, relative_path, fetch_count
        )

    page = paginate(rows, offset, limit)
    total_available = len(rows) if len(rows) < fetch_count else None

    return json_result({
        "project": runtime.name,
        "file_path": relative_path,
        **envelope(page, total_available, results=list(page.items)),
    })


@register
def importers(
    target: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """Find the files that *import* the module ``target``.

    ``target`` may be a relative file path (``src/pkg/app.py``), a dotted
    module path (``pkg.app``) or a bare module name (``app``). Dotted targets
    match their exact path, their final segment and ``from <parent> import
    <name>`` bindings that bind the module's own name, so importers of a
    parent package are not over-reported. Each result row carries the
    importing file plus the import path and name as recorded.
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        rows = nav.importers(runtime.lexical_store, runtime.name, target, fetch_count)

    page = paginate(rows, offset, limit)
    total_available = len(rows) if len(rows) < fetch_count else None

    return json_result({
        "project": runtime.name,
        "target": target,
        **envelope(page, total_available, results=list(page.items)),
    })


# Section bounds for the investigate_symbol report. Kept small enough that
# one call returns a complete bounded overview; the dedicated tools (callers,
# impact, find_related_decisions) remain available for deeper, paged queries.
_INVESTIGATE_DEFINITION_LIMIT = 20
_INVESTIGATE_CALLER_LIMIT = 50
_INVESTIGATE_IMPACT_DEPTH = 2
_INVESTIGATE_IMPACT_LIMIT = 50
_INVESTIGATE_TEST_LIMIT = 20
_INVESTIGATE_DECISION_LIMIT = 5


@register
def investigate_symbol(
    symbol_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    include_callers: bool = True,
    include_impact: bool = True,
    include_tests: bool = True,
    include_decisions: bool = True,
) -> str:
    """Bounded, one-call investigation report for ``symbol_name``.

    Composes the symbol's indexed definitions, its direct call sites, its
    transitive dependents, test chunks that match the symbol name and related
    Architecture Decision Records into a single structured report. Every
    section is bounded and carries its own ``truncated`` flag; the
    ``include_*`` flags omit a section entirely. Call edges are attributed by
    name, so a name defined in several files merges its same-named symbols;
    ``ambiguous`` is true when more than one code definition shares the name.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        report: dict[str, Any] = {
            "project": runtime.name,
            "symbol_name": symbol_name,
        }

        placeholders = ", ".join("?" for _ in DOC_CHUNK_KINDS)
        definition_rows = runtime.lexical_store.fetchall(
            "SELECT symbol_id, symbol_kind, language, file_path, start_line, end_line "
            "FROM code_chunks_fts "
            "WHERE project = ? AND symbol_name = ? "
            f"AND symbol_kind NOT IN ({placeholders}) "
            "ORDER BY file_path, start_line "
            "LIMIT ?",
            (runtime.name, symbol_name, *sorted(DOC_CHUNK_KINDS), _INVESTIGATE_DEFINITION_LIMIT),
        )
        report["definitions"] = [
            {
                "symbol_id": row["symbol_id"],
                "symbol_kind": row["symbol_kind"],
                "language": row["language"],
                "file_path": row["file_path"],
                "start_line": row["start_line"],
                "end_line": row["end_line"],
            }
            for row in definition_rows
        ]
        report["ambiguous"] = len({row["file_path"] for row in definition_rows}) > 1

        if include_callers:
            call_rows = nav.callers(
                runtime.lexical_store,
                runtime.name,
                symbol_name,
                limit=_INVESTIGATE_CALLER_LIMIT,
            )
            report["callers"] = {
                "count": len(call_rows),
                "truncated": len(call_rows) >= _INVESTIGATE_CALLER_LIMIT,
                "call_sites": call_rows,
            }

        if include_impact:
            impact_result = nav.impact(
                runtime.lexical_store,
                runtime.name,
                symbol_name,
                max_depth=_INVESTIGATE_IMPACT_DEPTH,
                limit=_INVESTIGATE_IMPACT_LIMIT,
            )
            report["impact"] = {
                "count": impact_result["count"],
                "truncated": impact_result["truncated"],
                "ambiguous": impact_result["ambiguous"],
                "nodes": impact_result["nodes"],
            }

        with runtime.index_lock:
            if include_tests:
                candidate_rows = runtime.lexical_store.search(
                    query=symbol_name,
                    project=runtime.name,
                    limit=_INVESTIGATE_TEST_LIMIT * 4,
                )
                test_rows = [
                    row
                    for row in candidate_rows
                    if is_test_chunk(row["file_path"], row["symbol_name"])
                ]
                report["tests"] = {
                    "count": min(len(test_rows), _INVESTIGATE_TEST_LIMIT),
                    "truncated": len(test_rows) > _INVESTIGATE_TEST_LIMIT,
                    "results": [
                        {
                            "symbol_name": row["symbol_name"],
                            "symbol_kind": row["symbol_kind"],
                            "language": row["language"],
                            "file_path": row["file_path"],
                            "start_line": row["start_line"],
                            "end_line": row["end_line"],
                        }
                        for row in test_rows[:_INVESTIGATE_TEST_LIMIT]
                    ],
                }

            if include_decisions:
                adr_results = runtime.retriever.search(
                    query=symbol_name,
                    project=runtime.name,
                    limit=_INVESTIGATE_DECISION_LIMIT,
                    candidate_limit=max(20, _INVESTIGATE_DECISION_LIMIT * 4),
                    lexical_weight=state.lexical_weight,
                    kinds={"adr"},
                )
                decision_rows = adr_record_rows(runtime, adr_results)
                report["decisions"] = {
                    "count": len(decision_rows),
                    "records": decision_rows,
                }

    return json_result(report)
