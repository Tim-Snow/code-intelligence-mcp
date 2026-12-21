"""Cross-function data-flow tracing.

Follows a parameter or local variable forward through call boundaries:
when the variable is passed as a call argument, it is mapped onto the
callee's parameter (by argument position or keyword) and the trace
continues inside the callee until the variable is used, returned, or
reaches a callee that cannot be resolved or mapped.

Read-only, bounded and best-effort:

- Callee resolution uses the lexical index definitions of the callee
  name: the same file as the call site wins, then file path and line
  order. Unchosen candidates are reported as ``ambiguous`` candidates.
- Variables embedded in composite arguments map to their argument (by
  position, or by keyword when labeled); the step reports the operator that
  combines them (``composite_operator``), though the exact value depends on
  the operator, so downstream steps remain best-effort.
- Plain copies (``b = a``) inside a traced function are followed as aliases
  of the traced variable, and a requested name that is not defined in a
  function body is traced there as a best-effort dynamic-scope read.
- ``max_depth`` is bounded to 1..10, ``limit`` caps the number of steps
  (bounded to 500), and a cycle guard on ``(symbol_id, variable)``
  prevents infinite mutual recursion. The result carries a
  ``truncated`` flag when a bound cut off the trace.

Nothing here is stored in the index; the function re-parses source with
Tree-sitter on demand (see ``chunking.flow``).
"""

from __future__ import annotations

from pathlib import Path

from code_intelligence.chunking.flow import (
    function_flows,
    function_parameters,
)
from code_intelligence.storage.lexical import LexicalStore


DEFAULT_MAX_DEPTH = 3
DEFAULT_LIMIT = 100
MAX_DEPTH_CAP = 10
MAX_LIMIT = 500


def _symbol_by_id(
    store: LexicalStore, project: str, symbol_id: str
) -> dict | None:
    row = store.fetchone(
        "SELECT symbol_id, symbol_name, file_path, language, start_line, end_line "
        "FROM code_chunks_fts WHERE project = ? AND symbol_id = ? LIMIT 1",
        (project, symbol_id),
    )
    return dict(row) if row is not None else None


def _function_source(
    root: Path, file_path: str, start_line: int, end_line: int
) -> str:
    relative = Path(file_path.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(
            f"Indexed file path is not relative to the project root: {file_path}"
        )
    path = root / relative
    if not path.is_file():
        raise ValueError(f"Source file is missing from the project root: {file_path}")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[max(0, int(start_line) - 1):int(end_line)])


def _candidate_row(row: dict) -> dict:
    return {
        "symbol_id": row["symbol_id"],
        "symbol": row["symbol_name"],
        "file_path": row["file_path"],
        "start_line": row["start_line"],
    }


def trace_data_flow(
    store: LexicalStore,
    project: str,
    root: Path,
    symbol_id: str,
    variable: str | None = None,
    max_depth: int = DEFAULT_MAX_DEPTH,
    limit: int = DEFAULT_LIMIT,
) -> dict:
    """Trace ``variable`` forward from ``symbol_id`` through call boundaries.

    Returns a result dict with the starting symbol metadata, the trace
    ``steps`` (ordered), ``count`` and a ``truncated`` flag. Each step
    records the source symbol/file/line, the action (``use``, ``return``
    or ``call-argument``), the callee and argument binding, the mapped
    destination symbol and parameter, and the terminal ``sink``
    (``use``, ``return``, ``unresolved`` or ``unmapped``).

    Raises ``ValueError`` when the symbol or its source cannot be located.
    """
    max_depth = max(1, min(int(max_depth), MAX_DEPTH_CAP))
    limit = max(1, min(int(limit), MAX_LIMIT))

    start = _symbol_by_id(store, project, symbol_id)
    if start is None:
        raise ValueError(f"Symbol not found in project '{project}': {symbol_id}")

    cache: dict[str, dict | None] = {}

    def analyze(symbol_id: str) -> dict | None:
        """Load, slice and parameterize one indexed symbol (cached)."""
        if symbol_id in cache:
            return cache[symbol_id]
        row = _symbol_by_id(store, project, symbol_id)
        if row is None:
            cache[symbol_id] = None
            return None
        try:
            source = _function_source(
                root, row["file_path"], row["start_line"], row["end_line"]
            )
        except ValueError:
            cache[symbol_id] = None
            return None
        try:
            params = function_parameters(row["language"], source)
        except KeyError:
            params = None  # language without a flow spec
        info = {"row": row, "source": source, "params": params}
        cache[symbol_id] = info
        return info

    start_info = analyze(start["symbol_id"])
    if start_info is None:
        raise ValueError(
            "Source for symbol "
            f"'{symbol_id}' could not be read from the project root"
        )
    start_language = start_info["row"]["language"]
    try:
        function_flows(start_language, start_info["source"], variable, limit)
    except KeyError:
        raise ValueError(
            f"Data flow is not supported for language '{start_language}'"
        )

    def resolve_callee(callee_name: str, caller_file: str) -> tuple[dict | None, list[dict]]:
        rows = store.fetchall(
            "SELECT symbol_id, symbol_name, file_path, language, start_line, end_line "
            "FROM code_chunks_fts WHERE project = ? AND symbol_name = ?",
            (project, callee_name),
        )
        if not rows:
            return None, []
        candidates = sorted(
            (dict(row) for row in rows),
            key=lambda r: (
                r["file_path"] != caller_file,
                r["file_path"],
                int(r["start_line"]),
                r["symbol_id"],
            ),
        )
        chosen = None
        alternates: list[dict] = []
        for row in candidates:
            if chosen is None:
                info = analyze(row["symbol_id"])
                if info is not None and info["params"] is not None:
                    chosen = info
                    continue
            alternates.append(_candidate_row(row))
        return chosen, alternates

    steps: list[dict] = []
    truncated = False
    seen: set[tuple[str, str]] = {(start["symbol_id"], variable)}
    frontier: set[tuple[str, str]] = {(start["symbol_id"], variable)}

    for depth in range(1, max_depth + 1):
        next_frontier: set[tuple[str, str]] = set()
        for symbol_id, var in sorted(frontier):
            info = cache[symbol_id]
            row = info["row"]
            offset = int(row["start_line"]) - 1
            flows, flows_truncated = function_flows(
                row["language"], info["source"], var, limit
            )
            if flows_truncated:
                truncated = True

            for edge in flows:
                if len(steps) >= limit:
                    truncated = True
                    break

                step = {
                    "depth": depth,
                    "symbol_id": row["symbol_id"],
                    "symbol": row["symbol_name"],
                    "file_path": row["file_path"],
                    "variable": edge["src"],
                    "line": int(edge["line"]) + offset,
                    "action": edge["dst_kind"],
                    "callee": edge["dst"] if edge["dst_kind"] == "call-argument" else None,
                    "argument_position": edge["argument_position"],
                    "keyword": edge["keyword"],
                    "composite_operator": edge.get("composite_operator"),
                    "alias": edge.get("alias"),
                    "dst_symbol_id": None,
                    "dst_symbol": None,
                    "dst_file": None,
                    "dst_variable": None,
                    "mapping": None,
                    "sink": None,
                    "ambiguous": [],
                }

                if edge["dst_kind"] == "call-argument":
                    chosen, alternates = resolve_callee(
                        edge["dst"], row["file_path"]
                    )
                    step["ambiguous"] = alternates
                    if chosen is None:
                        step["sink"] = "unresolved"
                    else:
                        chosen_row = chosen["row"]
                        step["dst_symbol_id"] = chosen_row["symbol_id"]
                        step["dst_symbol"] = chosen_row["symbol_name"]
                        step["dst_file"] = chosen_row["file_path"]
                        params = chosen["params"] or []
                        if (
                            edge["keyword"] is not None
                            and edge["keyword"] in params
                        ):
                            step["mapping"] = "keyword"
                            step["dst_variable"] = edge["keyword"]
                        elif (
                            edge["argument_position"] is not None
                            and edge["argument_position"] < len(params)
                        ):
                            step["mapping"] = "positional"
                            step["dst_variable"] = params[
                                edge["argument_position"]
                            ]
                        else:
                            step["mapping"] = "unmapped"
                            step["sink"] = "unmapped"
                        if step["dst_variable"] is not None:
                            state = (step["dst_symbol_id"], step["dst_variable"])
                            if state not in seen:
                                next_frontier.add(state)
                elif edge["dst_kind"] == "return":
                    step["sink"] = "return"
                else:
                    step["sink"] = "use"

                steps.append(step)

            if len(steps) >= limit:
                break
        if len(steps) >= limit:
            truncated = True
            break
        fresh = next_frontier - seen
        if not fresh:
            break
        seen |= fresh
        frontier = fresh
    else:
        # Exhausted max_depth while the trace still had live states.
        truncated = True

    start_row = start_info["row"]
    return {
        "symbol_id": start_row["symbol_id"],
        "symbol_name": start_row["symbol_name"],
        "file_path": start_row["file_path"],
        "language": start_row["language"],
        "start_line": start_row["start_line"],
        "end_line": start_row["end_line"],
        "variable": variable,
        "max_depth": max_depth,
        "count": len(steps),
        "truncated": truncated,
        "steps": steps,
    }

