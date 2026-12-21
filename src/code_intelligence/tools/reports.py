"""Composite MCP report tools (``investigate_symbol``, ``review_changes``, ``affected_tests``)."""
from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from mcp.server.mcpserver import Context

from code_intelligence import change_review
from code_intelligence import execution as execops
from code_intelligence import navigation as nav
from code_intelligence import test_scaffold
from code_intelligence.app import (
    AppContext,
    _project_error_payload,
    json_result,
    resolve_project,
)
from code_intelligence.chunking.docs import DOC_CHUNK_KINDS
from code_intelligence.execution import ExecutionError
from code_intelligence.git import GitError
from code_intelligence.retrieval.hybrid import is_test_chunk
from code_intelligence.tools._shared import register
from code_intelligence.tools.adr import adr_record_rows, search_doc_kinds


# Section bounds for the investigate_symbol report. Kept small enough that
# one call returns a complete bounded overview; the dedicated tools (callers,
# impact, find_related_decisions) remain available for deeper, paged queries.
_INVESTIGATE_DEFINITION_LIMIT = 20
_INVESTIGATE_CALLER_LIMIT = 50
_INVESTIGATE_IMPACT_DEPTH = 2
_INVESTIGATE_IMPACT_LIMIT = 50
_INVESTIGATE_TEST_LIMIT = 20
_INVESTIGATE_DECISION_LIMIT = 5

# Argument bounds for the review_changes report.
_REVIEW_SYMBOL_CAP = 100
_REVIEW_MAX_DEPTH_CAP = 10

# Argument bound for the affected_tests run phase: how many affected test
# files one call runs.
_AFFECTED_RUNS_CAP = 50

# Bounds for the affected_tests run phase (roadmap P2 #7): files run
# concurrently (at most ``_AFFECTED_RUN_WORKERS`` at a time) and the whole
# run phase is capped by an overall wall-time budget so it cannot take up
# to ``max_runs`` times ``execution_timeout``.
_AFFECTED_RUN_WORKERS = 4
_AFFECTED_RUN_BUDGET_S = 1800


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

    try:
        runtime = resolve_project(state, project)
    except ValueError as exc:
        return json_result(_project_error_payload(exc))

    # Store reads and retrieval run outside ``state.lock``: the hybrid
    # retriever performs network I/O (embedding + Qdrant) and other tools
    # must not stall behind the app lock. ``runtime.index_lock`` guards
    # store consistency against this project's indexing.
    report: dict[str, Any] = {
        "project": runtime.name,
        "symbol_name": symbol_name,
    }
    with runtime.index_lock:
        placeholders = ", ".join("?" for _ in DOC_CHUNK_KINDS)
        definition_rows = runtime.lexical_store.fetchall(
            "SELECT symbol_id, symbol_kind, language, file_path, start_line, end_line "
            "FROM code_chunks "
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
            # One hybrid search over all documentation kinds, split
            # client-side; only the ADR records feed this section.
            adr_results, _ = search_doc_kinds(
                runtime,
                state.lexical_weight,
                symbol_name,
                limit=_INVESTIGATE_DECISION_LIMIT * 4,
                candidate_limit=max(20, _INVESTIGATE_DECISION_LIMIT * 4),
            )
            decision_rows = adr_record_rows(
                runtime, adr_results[:_INVESTIGATE_DECISION_LIMIT]
            )
            report["decisions"] = {
                "count": len(decision_rows),
                "records": decision_rows,
            }

    return json_result(report)


@register
async def review_changes(
    base: str,
    ctx: Context[AppContext],
    head: str | None = None,
    max_symbols: int = 20,
    max_depth: int = 2,
    project: str | None = None,
) -> str:
    """Per-changed-symbol review digest for a changeset: scopes a review.

    Lists the files changed between ``base`` and ``head`` (or the worktree
    when ``head`` is omitted), then matches each changed file's new-side diff
    line ranges against the indexed code definitions of that file. Every
    definition a changed line touches is digested with its transitive
    dependents (the same name-based, ambiguous-aware walk as ``impact``) and
    its direct call sites collapsed to the calling files, so the report says
    which symbols an edit actually put in play. Deleted files and files with
    no indexed definitions are listed but carry no digest.

    Bounded, not paged: ``max_symbols`` (1 to 100, default 20) caps the
    digested definitions and ``truncated`` is true when more candidates
    existed; ``max_depth`` (1 to 10) bounds the impact walk; the file
    listing is capped at 200 entries with ``files_truncated``. Call edges
    are attributed by name, so a name defined in several files merges its
    same-named symbols and ``ambiguous`` is flagged per symbol.
    """
    state = ctx.request_context.lifespan_context

    max_symbols = max(1, min(int(max_symbols), _REVIEW_SYMBOL_CAP))
    max_depth = max(1, min(int(max_depth), _REVIEW_MAX_DEPTH_CAP))

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
        root = runtime.root
        lexical_store = runtime.lexical_store

    # Like affected_tests, the git and lexical work runs in a worker thread:
    # the diff and graph walk can block and must not stall the event loop or
    # every other tool behind the app lock.
    try:
        report = await asyncio.to_thread(
            change_review.review,
            lexical_store,
            name,
            root,
            base=base,
            head=head,
            max_symbols=max_symbols,
            max_depth=max_depth,
            timeout=state.git_timeout,
        )
    except GitError as exc:
        return json_result({"error": str(exc), "project": name})

    return json_result({"project": name, **report})


def _run_affected_tests(root, test_files: list[dict], max_runs: int, timeout: int, budget_s: int):
    """Run affected test files through the detected runner in bounded batches.

    Files that are gone from disk are skipped (reason ``missing``); files
    beyond ``max_runs`` are skipped with reason ``max_runs``; files that
    cannot start before ``budget_s`` of wall time elapse are skipped with
    reason ``budget``. Files run concurrently (at most
    ``_AFFECTED_RUN_WORKERS`` at a time) and each batch is bounded by the
    budget remaining after the batches before it, so the whole run phase
    cannot exceed ``budget_s`` of wall time. Returns ``(runs, skipped,
    runs_truncated)``; each run carries the per-file result of
    ``execution.run_tests`` (stdout/stderr bounded like the standalone tool).
    """
    runs: list[dict] = []
    skipped: list[dict] = []
    runs_truncated = False
    runnable: list[str] = []
    for entry in test_files:
        path = entry["file_path"]
        if not entry["exists"]:
            skipped.append({"file_path": path, "reason": "missing"})
            continue
        if len(runnable) >= max_runs:
            runs_truncated = True
            skipped.append({"file_path": path, "reason": "max_runs"})
            continue
        runnable.append(path)

    started = time.monotonic()
    for start in range(0, len(runnable), _AFFECTED_RUN_WORKERS):
        batch = runnable[start:start + _AFFECTED_RUN_WORKERS]
        remaining = budget_s - (time.monotonic() - started)
        if remaining <= 0:
            for path in batch:
                skipped.append({"file_path": path, "reason": "budget"})
            continue
        per_file_timeout = min(timeout, max(1, int(remaining)))
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            futures = [
                (path, pool.submit(
                    execops.run_tests, root, file_path=path, timeout=per_file_timeout
                ))
                for path in batch
            ]
            for path, future in futures:
                result = future.result()
                runs.append({
                    "file_path": path,
                    "runner": result["runner"],
                    "success": result["success"],
                    "exit_code": result["exit_code"],
                    "duration_s": result["duration_s"],
                    "stdout": result["stdout"],
                    "stderr": result["stderr"],
                    "truncated": result["truncated"],
                })
    return runs, skipped, runs_truncated


@register
async def affected_tests(
    base: str,
    ctx: Context[AppContext],
    head: str | None = None,
    max_symbols: int = 20,
    max_depth: int = 2,
    run: bool = False,
    max_runs: int = 10,
    budget_s: int | None = None,
    project: str | None = None,
) -> str:
    """Map a changeset to the test files that exercise it, optionally running them.

    Uses the same changed-definition matching as ``review_changes``, then for
    every touched changed symbol (``max_symbols`` caps the seeds) follows
    incoming call edges transitively (the name-based, ambiguous-aware walk of
    ``impact``, bounded by ``max_depth``) plus its direct call and reference
    sites, and keeps the reached files that match the test-file convention.
    Changed test files are always included; each entry reports ``changed``,
    ``exists`` (present on disk, so deleted files are not runnable) and the
    changed ``symbols`` reaching it. With ``run=true`` the affected test
    files are run through the detected runner like ``run_tests``: files run
    concurrently (bounded pool) under an overall wall-time budget
    (``budget_s``, default 1800) so the run phase cannot take up to
    ``max_runs`` times the per-file timeout. ``max_runs`` (1 to 50, default
    10) caps the runs with ``runs_truncated``; files missing from disk are
    skipped and listed under ``runs_skipped`` (reasons ``missing``,
    ``max_runs`` or ``budget``), and ``all_tests_passed`` aggregates the
    runs. Complements ``review_changes``: the mapping closes the
    Understand-Verify loop and is cheap without running anything.
    Name-based coupling only: import-only reach is not traced.
    """
    state = ctx.request_context.lifespan_context

    max_symbols = max(1, min(int(max_symbols), _REVIEW_SYMBOL_CAP))
    max_depth = max(1, min(int(max_depth), _REVIEW_MAX_DEPTH_CAP))
    max_runs = max(1, min(int(max_runs), _AFFECTED_RUNS_CAP))
    budget = (
        _AFFECTED_RUN_BUDGET_S if budget_s is None else max(1, int(budget_s))
    )

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        # Unlike review_changes, the git and lexical work runs in a worker
        # thread: the run phase can block for minutes and must not stall the
        # event loop or every other tool behind the app lock.
        try:
            report = await asyncio.to_thread(
                change_review.affected_tests,
                runtime.lexical_store,
                runtime.name,
                runtime.root,
                base=base,
                head=head,
                max_symbols=max_symbols,
                max_depth=max_depth,
                timeout=state.git_timeout,
            )
        except GitError as exc:
            return json_result({"error": str(exc), "project": runtime.name})

    if run:
        try:
            runs, skipped, runs_truncated = await asyncio.to_thread(
                _run_affected_tests,
                runtime.root,
                report["test_files"],
                max_runs,
                state.execution_timeout,
                budget,
            )
        except ExecutionError as exc:
            return json_result({"error": str(exc), "project": runtime.name})
        report["test_runs"] = runs
        report["runs_skipped"] = skipped
        report["runs_truncated"] = runs_truncated
        report["run_budget_s"] = budget
        report["all_tests_passed"] = (
            all(entry["success"] for entry in runs) if runs else None
        )

    return json_result({"project": runtime.name, **report})


@register
def generate_test_scaffold(
    symbol_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
) -> str:
    """Synthesize a test scaffold for ``symbol_name`` using project conventions.

    Resolves the symbol's indexed definitions, lists the test files that
    already reference it, learns the test conventions from up to three
    readable test files of the same project (framework, class-vs-function
    style, directory and naming pattern) and returns a ready-to-edit scaffold
    for the nearest uncovered test file. The report carries the target
    ``target_path``, a ``mode`` (``extend`` when a test file for the module
    already exists, ``create`` otherwise), the scaffold ``text`` and any
    ``notes`` (unreadable samples, ambiguous same-name definitions). Python
    scaffolds follow the learned pytest/unittest style; go, rust,
    typescript/tsx, java and kotlin get a language-appropriate skeleton.
    Read-only: nothing is written; pair with ``write_file`` to place it.
    """
    state = ctx.request_context.lifespan_context

    try:
        runtime = resolve_project(state, project)
    except ValueError as exc:
        return json_result(_project_error_payload(exc))

    # Store reads and the sample-file reads run outside ``state.lock`` so
    # other tools do not stall behind the app lock; ``runtime.index_lock``
    # guards store consistency against this project's indexing.
    with runtime.index_lock:
        report = test_scaffold.scaffold_for_symbol(
            runtime.lexical_store,
            runtime.name,
            runtime.root,
            symbol_name,
        )

    return json_result({"project": runtime.name, **report})
