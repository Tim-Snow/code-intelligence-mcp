"""Read-only navigation queries over the precomputed symbol-edge index.

This is a thin query layer on top of :class:`~code_intelligence.storage.lexical.LexicalStore`.
It answers eight navigation questions using the edge and import records that
indexing writes (see :mod:`code_intelligence.chunking.edges`):

* :func:`callers` -- which files and lines call a symbol (by name).
* :func:`references_in` -- which files and lines reference a symbol (by name).
* :func:`importers` -- which files import a module (by path or name).
* :func:`callees` -- which symbols a given file calls.
* :func:`references_out` -- which symbols a given file references.
* :func:`importees` -- which modules a given file imports.
* :func:`trace_symbol` -- the multi-hop caller chain above a symbol.
* :func:`explain_module` -- a bounded summary of one module.

Every function takes the lexical store and project name explicitly so it is
independent of the MCP server and easy to test against an in-memory store.
Each returns a plain ``list[dict]`` that callers can serialize or assert on
directly. All of these are read-only; they never mutate the index.
"""

from __future__ import annotations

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

    Each row: ``{"edge_type": "call", "src_file", "src_line", "detail"}``
    where ``detail`` is the callee name. Results are bounded by ``limit`` and
    ordered by source file and line.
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

    Each row: ``{"edge_type": "reference", "src_file", "src_line", "detail"}``.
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

    ``target`` may be a relative file path (``src/app.py``) or a bare module
    name (``app``). Each row:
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
    definition in that file. Tracing stops early when a hop has no callers or
    no new caller symbols remain (cycles); it also stops after ``max_depth``
    hops. Returns ``{"max_depth", "count", "truncated", "hops"}``;
    ``truncated`` means a bound was hit, so the graph may continue.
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
        seen_rows: set[tuple] = set()
        next_targets: set[str] = set()
        for target in sorted(targets):
            rows = store.edges_for_name(project, target, edge_type="call", limit=limit)
            if len(rows) >= limit:
                truncated = True
            for row in rows:
                caller = {
                    "target_symbol": target,
                    "src_file": row["src_file"],
                    "src_line": row["src_line"],
                    "caller_symbol": _enclosing_symbol(
                        definitions_for(row["src_file"]), row["src_line"]
                    ),
                }
                key = (
                    caller["target_symbol"],
                    caller["src_file"],
                    caller["src_line"],
                    caller["caller_symbol"],
                )
                if key in seen_rows:
                    continue
                seen_rows.add(key)
                callers.append(caller)
                if caller["caller_symbol"] is not None:
                    next_targets.add(caller["caller_symbol"])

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