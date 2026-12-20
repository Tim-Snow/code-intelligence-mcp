"""Composite MCP report tools (``investigate_symbol``)."""
from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import Context

from code_intelligence import navigation as nav
from code_intelligence.app import (
    AppContext,
    _project_error_payload,
    json_result,
    resolve_project,
)
from code_intelligence.chunking.docs import DOC_CHUNK_KINDS
from code_intelligence.retrieval.hybrid import is_test_chunk
from code_intelligence.tools._shared import register
from code_intelligence.tools.docs import adr_record_rows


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