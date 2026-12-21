"""Read-only navigation queries over the precomputed symbol-edge index.

This is a thin query layer on top of :class:`~code_intelligence.storage.lexical.LexicalStore`.
It answers fourteen navigation questions using the edge and import records
that indexing writes (see :mod:`code_intelligence.chunking.edges`):

* :func:`callers` -- which files and lines call a symbol (by name).
* :func:`references_in` -- which files and lines reference a symbol (by name).
* :func:`importers` -- which files import a module (by path or name).
* :func:`callees` -- which symbols a given file calls.
* :func:`references_out` -- which symbols a given file references.
* :func:`importees` -- which modules a given file imports.
* :func:`trace_symbol` -- the multi-hop caller chain above a symbol.
* :func:`explain_module` -- a bounded summary of one module.
* :func:`impact` -- the transitive dependents below a symbol (change impact).
* :func:`entry_points` -- call-graph entry points (nothing calls them).
* :func:`dead_code` -- defined symbols nothing calls, references or imports.
* :func:`hotspots` -- the most-referenced symbols or files.
* :func:`call_cycles` -- strongly connected symbol sets (mutual recursion).
* :func:`graph_summary` -- a bounded call/reference subgraph around a symbol.

Every function takes the lexical store and project name explicitly so it is
independent of the MCP server and easy to test against an in-memory store.
Each returns a plain ``list[dict]`` that callers can serialize or assert on
directly. All of these are read-only; they never mutate the index.
"""

from __future__ import annotations

from code_intelligence.chunking.docs import DOC_CHUNK_KINDS
from code_intelligence.storage.lexical import LexicalStore

#: Default ceiling on returned rows. Kept high enough for large symbols but
#: bounded so a single MCP tool call cannot dump an unbounded result set.
DEFAULT_LIMIT = 200


def callers(
    store: LexicalStore,
    project: str,
    symbol_name: str,
    limit: int = DEFAULT_LIMIT,
) -> list[dict]:
    """Files and lines that *call* the symbol ``symbol_name``.

    Each row: ``{"edge_type": "call", "src_file", "src_line", "src_symbol",
    "detail"}``; ``src_symbol`` attributes the call site to its enclosing
    symbol when known. Results are bounded by ``limit`` and ordered by
    source file and line.
    """
    return store.edges_for_name(
        project, symbol_name, edge_type="call", limit=limit
    )


def references_in(
    store: LexicalStore,
    project: str,
    symbol_name: str,
    limit: int = DEFAULT_LIMIT,
) -> list[dict]:
    """Files and lines that *reference* the symbol ``symbol_name``.

    Each row: ``{"edge_type": "reference", "src_file", "src_line",
    "src_symbol", "detail"}``.
    """
    return store.edges_for_name(
        project, symbol_name, edge_type="reference", limit=limit
    )


def importers(
    store: LexicalStore,
    project: str,
    target: str,
    limit: int = DEFAULT_LIMIT,
) -> list[dict]:
    """Files whose import records point at the module ``target``.

    ``target`` may be a relative file path (``src/pkg/app.py``), a dotted
    module path (``pkg.app``) or a bare module name (``app``). Dotted targets
    match their exact path, their final segment and ``from <parent> import
    <name>`` bindings that bind the module's own name; a parent-package
    import that does not bind it is not reported. Each row:
    ``{"src_file", "import_path", "import_name"}``.
    """
    return store.files_importing(project, target, limit=limit)


def callees(
    store: LexicalStore,
    project: str,
    file_path: str,
    limit: int = DEFAULT_LIMIT,
) -> list[dict]:
    """Symbols that the file ``file_path`` *calls*, in source order.

    Each row: ``{"edge_type": "call", "dst_name", "src_line"}``.
    """
    return store.outgoing_edges(
        project, file_path, edge_type="call", limit=limit
    )


def references_out(
    store: LexicalStore,
    project: str,
    file_path: str,
    limit: int = DEFAULT_LIMIT,
) -> list[dict]:
    """Symbols that the file ``file_path`` *references*, in source order.

    Each row: ``{"edge_type": "reference", "dst_name", "src_line"}``.
    """
    return store.outgoing_edges(
        project, file_path, edge_type="reference", limit=limit
    )


def importees(
    store: LexicalStore,
    project: str,
    file_path: str,
    limit: int = DEFAULT_LIMIT,
) -> list[dict]:
    """Modules that the file ``file_path`` *imports*.

    Each row: ``{"import_path", "import_name", "language"}``.
    """
    return store.imports_for_file(project, file_path, limit=limit)


def _enclosing_definitions(store: LexicalStore, project: str, file_path: str):
    """(name, start_line, end_line) of every definition in one file."""

    definitions = []
    for row in store.symbols_in_file(project, file_path):
        if row["start_line"] is None or row["end_line"] is None:
            continue
        definitions.append((row["symbol_name"], int(row["start_line"]), int(row["end_line"])))
    return definitions


def _enclosing_symbol(definitions, line: int | None):
    """Name of the smallest definition containing ``line``, or None."""

    if line is None:
        return None
    best = None
    best_span = None
    for name, start, end in definitions:
        if start <= line <= end:
            span = end - start
            if best_span is None or span < best_span:
                best, best_span = name, span
    return best


def trace_symbol(
    store: LexicalStore,
    project: str,
    symbol_name: str,
    max_depth: int = 3,
    limit: int = DEFAULT_LIMIT,
) -> dict:
    """Multi-hop caller trace for ``symbol_name``.

    Hop N lists the call edges pointing at the symbols traced at hop N-1,
    each attributed to the enclosing symbol when the call site lies inside a
    definition in that file. Repeated call sites of one caller are collapsed
    into a single entry whose ``src_lines`` lists every distinct line. Tracing
    stops early when a hop has no callers or no new caller symbols remain
    (cycles); it also stops after ``max_depth`` hops. Returns
    ``{"max_depth", "count", "truncated", "hops"}``; ``truncated`` means a
    bound was hit, so the graph may continue.
    """

    max_depth = max(1, min(int(max_depth), 10))
    limit = max(1, min(limit, 1000))

    definition_cache: dict[str, list] = {}

    def definitions_for(file_path: str):
        if file_path not in definition_cache:
            definition_cache[file_path] = _enclosing_definitions(store, project, file_path)
        return definition_cache[file_path]

    hops: list[dict] = []
    truncated = False
    targets = {symbol_name}
    seen = {symbol_name}

    for depth in range(max_depth):
        callers: list[dict] = []
        seen_rows: dict[tuple, dict] = {}
        next_targets: set[str] = set()
        for target in sorted(targets):
            rows = store.edges_for_name(project, target, edge_type="call", limit=limit)
            if len(rows) >= limit:
                truncated = True
            for row in rows:
                caller_name = _enclosing_symbol(
                    definitions_for(row["src_file"]), row["src_line"]
                )
                # Collapse every call site of one caller into a single entry
                # so repeated calls (e.g. several assertions in one test) do
                # not flood the trace.
                key = (target, row["src_file"], caller_name)
                entry = seen_rows.get(key)
                if entry is None:
                    entry = {
                        "target_symbol": target,
                        "src_file": row["src_file"],
                        "src_lines": [],
                        "caller_symbol": caller_name,
                    }
                    seen_rows[key] = entry
                    callers.append(entry)
                line = row["src_line"]
                if line is not None and line not in entry["src_lines"]:
                    entry["src_lines"].append(line)
                if caller_name is not None:
                    next_targets.add(caller_name)
        for entry in callers:
            entry["src_lines"].sort()

        if not callers:
            break
        hops.append({"depth": depth, "targets": sorted(targets), "callers": callers})

        fresh = next_targets - seen
        if not fresh:
            break
        # Bound the frontier so a dense codebase cannot explode the trace.
        targets = set(sorted(fresh)[:limit])
        truncated = truncated or len(fresh) > limit
        seen |= fresh
    else:
        # Exhausted max_depth with callers still found at the last hop.
        truncated = True

    return {
        "max_depth": max_depth,
        "count": sum(len(hop["callers"]) for hop in hops),
        "truncated": truncated,
        "hops": hops,
    }


def explain_module(
    store: LexicalStore,
    project: str,
    file_path: str,
    limit: int = DEFAULT_LIMIT,
) -> dict:
    """Summarize one module: its symbols, imports, importers and outgoing calls.

    ``symbols`` lists every definition in the file; the other sections are
    bounded by ``limit``. ``truncated`` is true when any bounded section
    reached its limit.
    """

    limit = max(1, min(limit, 1000))
    symbols = store.symbols_in_file(project, file_path)
    imports = store.imports_for_file(project, file_path, limit=limit)
    importers = store.files_importing(project, file_path, limit=limit)
    callees = store.outgoing_edges(project, file_path, edge_type="call", limit=limit)
    return {
        "symbols": symbols,
        "imports": imports,
        "importers": importers,
        "callees": callees,
        "truncated": (
            len(imports) >= limit or len(importers) >= limit or len(callees) >= limit
        ),
    }


def impact(
    store: LexicalStore,
    project: str,
    symbol_name: str,
    max_depth: int = 3,
    limit: int = DEFAULT_LIMIT,
    symbol_id: str | None = None,
) -> dict:
    """Follow incoming call edges to ``symbol_name``: its transitive dependents.

    Answers "if I change this symbol, what else could break". Walks up to
    ``max_depth`` hops (1 to 10) over attributed call edges, one hop per
    level of caller, and returns every symbol reached, with the depth of
    first visit and the files where it is defined. Stops early on cycles or
    when no new caller symbols are reachable.

    Call edges are attributed by name, so a name defined in several files
    merges all its same-named symbols; the result carries ``ambiguous`` (true
    when more than one code definition shares the name). ``symbol_id`` anchors
    the query to one indexed definition: the name is resolved from the id and
    the result carries ``symbol_id`` and the definition's ``file_path``. The
    walk itself remains name-based, so ``ambiguous`` can still be true.
    Returns ``{"symbol_name", "max_depth", "count", "truncated",
    "ambiguous", "nodes"}``, or ``{"error", "symbol_id"}`` when the id is
    unknown.
    """

    max_depth = max(1, min(int(max_depth), 10))
    limit = max(1, min(limit, 1000))

    seed_file = None
    if symbol_id:
        row = store.fetchone(
            "SELECT symbol_name, file_path FROM code_chunks_fts "
            "WHERE project = ? AND symbol_id = ? LIMIT 1",
            (project, symbol_id),
        )
        if row is None:
            return {"error": f"Symbol not found: {symbol_id}", "symbol_id": symbol_id}
        symbol_name = row["symbol_name"]
        seed_file = row["file_path"]

    placeholders = ", ".join("?" for _ in DOC_CHUNK_KINDS)
    definition_files = [
        row[0]
        for row in store.fetchall(
            "SELECT DISTINCT file_path FROM code_chunks_fts "
            "WHERE project = ? AND symbol_name = ? "
            f"AND symbol_kind NOT IN ({placeholders})",
            (project, symbol_name, *sorted(DOC_CHUNK_KINDS)),
        )
    ]
    ambiguous = len(definition_files) > 1

    nodes: list[dict] = []
    seen = {symbol_name}
    frontier = {symbol_name}
    truncated = False

    for depth in range(1, max_depth + 1):
        if not frontier:
            break
        placeholders = ", ".join("?" for _ in frontier)
        rows = store.fetchall(
            "SELECT DISTINCT src_symbol FROM symbol_edges "
            "WHERE project = ? AND edge_type = 'call' AND src_symbol IS NOT NULL "
            f"AND dst_name IN ({placeholders})",
            (project, *sorted(frontier)),
        )
        next_frontier = {row[0] for row in rows} - seen
        if not next_frontier:
            break

        for name in sorted(next_frontier):
            if len(nodes) >= limit:
                truncated = True
                break
            rows = store.fetchall(
                "SELECT DISTINCT file_path FROM code_chunks_fts "
                "WHERE project = ? AND symbol_name = ?",
                (project, name),
            )
            nodes.append(
                {
                    "symbol_name": name,
                    "depth": depth,
                    "files": sorted(row[0] for row in rows),
                }
            )

        seen |= next_frontier
        frontier = next_frontier
        if truncated:
            break

    result = {
        "symbol_name": symbol_name,
        "max_depth": max_depth,
        "count": len(nodes),
        "truncated": truncated,
        "ambiguous": ambiguous,
        "nodes": nodes,
    }
    if symbol_id:
        result["symbol_id"] = symbol_id
        result["file_path"] = seed_file
    return result


def entry_points(store: LexicalStore, project: str, limit: int = 50) -> dict:
    """Code symbols (or files) that are entry points of the call graph.

    Entry points are code only reachable from outside the index: CLI entry,
    ``main``-style functions, tests. Documentation sections (readme, api-spec,
    adr, guide, note) are excluded. Symbol-level where the index carries
    definitions and attributed edges; file-level otherwise. Returns
    ``{"granularity", "count", "truncated", "entries"}``.
    """

    limit = max(1, min(limit, 1000))
    symbols = store.entry_point_symbols(project, limit=limit)
    if symbols:
        return {
            "granularity": "symbol",
            "count": len(symbols),
            "truncated": len(symbols) >= limit,
            "entries": symbols,
        }

    # File-level fallback: files that make calls but are never the target.
    out_files = {
        row[0]
        for row in store.fetchall(
            "SELECT DISTINCT src_file FROM symbol_edges "
            "WHERE project = ? AND edge_type = 'call'",
            (project,),
        )
    }
    in_files = {
        row[0]
        for row in store.fetchall(
            "SELECT DISTINCT dst_name FROM symbol_edges "
            "WHERE project = ? AND edge_type = 'call' AND src_file != dst_name",
            (project,),
        )
    }
    files = sorted(out_files - in_files)
    return {
        "granularity": "file",
        "count": min(len(files), limit),
        "truncated": len(files) > limit,
        "entries": [{"file_path": path} for path in files[:limit]],
    }


def dead_code(store: LexicalStore, project: str, limit: int = 50) -> dict:
    """Defined code symbols that nothing in the project uses.

    Dead-code cleanup candidates: code symbols with no incoming call or
    reference edges and no import binding that names them. Symbols with an
    implicit role name-based edges cannot see are excluded -- dunder methods,
    ``main``, documentation sections, anonymous closures and definitions in
    test files. Underscore-prefixed private helpers are included on purpose:
    they are the prime cleanup suspects. Attribution is name-based, so
    dispatch tables and dynamic access can hide incoming edges; the result is
    a candidate list to verify, not proof of death. Symbol-level only:
    without definitions there is nothing to flag. Returns
    ``{"granularity", "count", "truncated", "dead_code"}``.
    """

    limit = max(1, min(limit, 1000))
    symbols = store.dead_code_symbols(project, limit=limit)
    return {
        "granularity": "symbol",
        "count": len(symbols),
        "truncated": len(symbols) >= limit,
        "dead_code": symbols,
    }


def hotspots(store: LexicalStore, project: str, limit: int = 20) -> dict:
    """Most-referenced symbols, by incoming call and reference edges.

    Answers "where does the code lean on": the project-defined names most of
    the project's edges point at. Builtins and library targets (names with no
    local definition) are excluded. Symbol-level where the index carries
    definitions; file-level otherwise. Returns ``{"granularity", "count", "hotspots"}``.
    """

    limit = max(1, min(limit, 1000))
    has_definitions = bool(
        store.fetchall(
            "SELECT 1 FROM code_chunks_fts WHERE project = ? LIMIT 1", (project,)
        )
    )
    if has_definitions:
        symbols = store.symbol_fan_in(project, limit=limit)
        return {
            "granularity": "symbol",
            "count": len(symbols),
            "hotspots": symbols,
        }

    files = store.file_edge_totals(project, limit=limit)
    return {"granularity": "file", "count": len(files), "hotspots": files}


def _strongly_connected_components(nodes, adj) -> list[list[str]]:
    """Iterative Tarjan: all strongly connected components of ``adj``."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []
    counter = 0

    for root in sorted(nodes):
        if root in index:
            continue
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        work = [(root, iter(sorted(adj.get(root, ()))))]

        while work:
            node, neighbours = work[-1]
            advanced = False
            for neighbour in neighbours:
                if neighbour not in index:
                    index[neighbour] = low[neighbour] = counter
                    counter += 1
                    stack.append(neighbour)
                    on_stack.add(neighbour)
                    work.append((neighbour, iter(sorted(adj.get(neighbour, ())))))
                    advanced = True
                    break
                if neighbour in on_stack:
                    low[node] = min(low[node], index[neighbour])

            if advanced:
                continue

            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])

            if low[node] == index[node]:
                component = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(component)

    return components


def call_cycles(store: LexicalStore, project: str, limit: int = 20) -> dict:
    """Call cycles: strongly connected sets of symbols that call each other.

    Call edges are attributed by name. To avoid false cycles from name
    collisions, an edge is kept only when its callee name resolves to a
    single definition in the project: edges to names defined in several files
    (e.g. two same-named classes) cannot be attributed to one of them and are
    dropped, and a same-name edge is treated as self-recursion only when the
    name is not defined elsewhere (a same-named symbol in another module --
    e.g. an MCP tool delegating to the query of the same name -- is not
    recursion). One-element cycles are additionally checked against call-site
    receivers: a self-named call through an external receiver (e.g.
    ``cursor.fetchall()`` inside ``fetchall``) is treated as a library-method
    collision and dropped, while bare calls and ``self``/``this``/``cls``
    receivers count as recursion. Legacy edge rows written before the
    receiver column keep NULL receivers until reconciliation re-extracts
    them edge-only; until then an unresolved receiver cannot be told from a
    bare call, so such one-element cycles are kept conservatively. Edges to
    names with no local definition (builtins, library targets) are sinks and
    cannot close a cycle.
    Multi-member components are reported with their members sorted; a symbol
    calling itself is a one-element cycle. Falls back to file-level
    cycles when the index carries no attributed edges. Returns
    ``{"granularity", "count", "truncated", "cycles"}``.
    """

    limit = max(1, min(limit, 1000))

    pairs = store.symbol_call_pairs(project)
    if pairs:
        granularity = "symbol"
        definitions: dict[str, set[str]] = {}
        for name, file_path in store.symbol_definition_files(project):
            definitions.setdefault(name, set()).add(file_path)

        resolved: list[tuple[str, str]] = []
        for src, dst, src_file in pairs:
            files = definitions.get(dst)
            if not files or len(files) > 1:
                # Builtin/library target (sink) or an ambiguous name
                # collision: the call cannot be attributed to one definition.
                continue
            if src == dst and src_file not in files:
                # Same-name delegation to another module, not recursion.
                continue
            resolved.append((src, dst))
        pairs = resolved
    else:
        # File-level fallback: file -> target-file call edges.
        rows = store.fetchall(
            "SELECT DISTINCT src_file, dst_name FROM symbol_edges "
            "WHERE project = ? AND edge_type = 'call'",
            (project,),
        )
        pairs = [(row[0], row[1]) for row in rows]
        granularity = "file"

    if not pairs:
        return {
            "granularity": granularity,
            "count": 0,
            "truncated": False,
            "cycles": [],
        }

    nodes: set[str] = set()
    adj: dict[str, set[str]] = {}
    for src, dst in pairs:
        adj.setdefault(src, set()).add(dst)
        nodes.add(src)
        nodes.add(dst)

    cycles = [
        sorted(component)
        for component in _strongly_connected_components(nodes, adj)
        if len(component) > 1
        or (len(component) == 1 and component[0] in adj.get(component[0], ()))
    ]

    # One-element cycles are the common case for same-named library-method
    # collisions (``cursor.fetchall()`` inside ``fetchall``). Drop them when
    # every self-named call site goes through an external receiver; bare
    # calls and self/this/cls receivers count as true recursion.
    if granularity == "symbol":
        self_receivers = {"self", "this", "cls"}
        kept = []
        for cycle in cycles:
            if len(cycle) == 1:
                receivers = store.self_call_receivers(project, cycle[0])
                if receivers and all(
                    r is not None and r not in self_receivers for r in receivers
                ):
                    continue
            kept.append(cycle)
        cycles = kept

    cycles.sort(key=lambda c: (len(c), c[0]))

    return {
        "granularity": granularity,
        "count": min(len(cycles), limit),
        "truncated": len(cycles) > limit,
        "cycles": cycles[:limit],
    }


def graph_summary(
    store: LexicalStore,
    project: str,
    symbol_name: str,
    max_depth: int = 2,
    limit: int = 100,
    edge_type: str = "all",
    edge_limit: int = 200,
) -> dict:
    """Export a bounded call/reference subgraph centered on ``symbol_name``.

    Walks attributed call and reference edges in both directions (what calls
    the symbol and what it calls) for up to ``max_depth`` hops (1 to 10) and
    returns the reached symbol names plus the directed edges between them.
    ``edge_type`` restricts the walk to one edge kind (``all`` (default,
    call + reference), ``call`` or ``reference``; import edges carry no
    source-symbol attribution and cannot join a symbol BFS). Node growth is
    capped at ``limit`` (bounded by 1000) and edge growth at ``edge_limit``
    (bounded by 2000), both enforced during the walk; ``truncated`` is true
    when a bound cut the walk short and ``edges_truncated`` when the edge cap
    was the cut. Edges are returned sorted by ``(src, dst, edge_type)``.

    Returns ``{"symbol_name", "max_depth", "edge_type", "node_count",
    "edge_count", "truncated", "edges_truncated", "nodes", "edges"}`` where
    each node is ``{"name", "files", "kind"}`` (definitions, when indexed)
    and each edge is ``{"src", "dst", "edge_type"}``.
    """

    max_depth = max(1, min(int(max_depth), 10))
    limit = max(1, min(limit, 1000))
    edge_limit = max(1, min(int(edge_limit), 2000))
    allowed_edge_types = {"all": "call', 'reference", "call": "call", "reference": "reference"}
    if edge_type not in allowed_edge_types:
        raise ValueError("edge_type must be 'all', 'call' or 'reference'.")
    edge_type_filter = allowed_edge_types[edge_type]

    nodes: set[str] = {symbol_name}
    seen = {symbol_name}
    frontier = {symbol_name}
    edges: dict[tuple[str, str, str], dict] = {}
    truncated = False
    edges_truncated = False

    for depth in range(max_depth):
        if not frontier:
            break
        is_last_hop = depth == max_depth - 1
        placeholders = ", ".join("?" for _ in frontier)
        outbound = store.fetchall(
            "SELECT DISTINCT src_symbol, dst_name, edge_type FROM symbol_edges "
            "WHERE project = ? AND src_symbol IS NOT NULL "
            f"AND src_symbol IN ({placeholders}) "
            f"AND edge_type IN ('{edge_type_filter}')",
            (project, *sorted(frontier)),
        )
        inbound = store.fetchall(
            "SELECT DISTINCT src_symbol, dst_name, edge_type FROM symbol_edges "
            "WHERE project = ? AND src_symbol IS NOT NULL "
            f"AND dst_name IN ({placeholders}) "
            f"AND edge_type IN ('{edge_type_filter}')",
            (project, *sorted(frontier)),
        )

        fresh: set[str] = set()
        edge_cap_hit = False
        for src, dst, edge_kind in [*outbound, *inbound]:
            key = (src, dst, edge_kind)
            if key in edges:
                continue
            if len(edges) >= edge_limit:
                # The edge cap was the bound that cut the walk short.
                truncated = True
                edges_truncated = True
                edge_cap_hit = True
                break
            edges[key] = {"src": src, "dst": dst, "edge_type": edge_kind}
            fresh.update((src, dst))
        if edge_cap_hit:
            break

        fresh -= seen
        if fresh:
            room = limit - len(nodes)
            if room <= 0:
                truncated = True
                break
            admit = set(sorted(fresh)[:room])
            if len(fresh) > room:
                truncated = True
            if is_last_hop and admit:
                # New nodes appeared on the final hop, so further symbols
                # are reachable beyond the bound.
                truncated = True
            nodes |= admit
            seen |= admit
            frontier = admit
        else:
            frontier = set()

    node_rows = store.fetchall(
        "SELECT DISTINCT symbol_name, file_path, symbol_kind FROM code_chunks_fts "
        "WHERE project = ? AND symbol_name IN ({})".format(
            ", ".join("?" for _ in nodes)
        ),
        (project, *sorted(nodes)),
    )
    definitions: dict[str, dict] = {}
    for name, file_path, kind in node_rows:
        entry = definitions.setdefault(
            name, {"name": name, "files": set(), "kind": kind}
        )
        entry["files"].add(file_path)
        if not entry["kind"]:
            entry["kind"] = kind

    node_list = []
    defined_names = set(definitions)
    for name in sorted(nodes, key=lambda n: (n != symbol_name, n)):
        entry = definitions.get(name, {"name": name, "files": set(), "kind": None})
        node_list.append(
            {
                "name": name,
                "files": sorted(entry["files"]),
                "kind": entry["kind"],
                # Names without a local definition are builtin or library
                # targets; ``defined`` lets consumers filter that noise.
                "defined": name in defined_names,
            }
        )

    return {
        "symbol_name": symbol_name,
        "max_depth": max_depth,
        "edge_type": edge_type,
        "node_count": len(node_list),
        "edge_count": len(edges),
        "truncated": truncated,
        "edges_truncated": edges_truncated,
        "nodes": node_list,
        "edges": sorted(
            edges.values(), key=lambda e: (e["src"], e["dst"], e["edge_type"])
        ),
    }