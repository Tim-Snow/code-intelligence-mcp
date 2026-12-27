"""diagnostics MCP tool handlers."""

from __future__ import annotations

import asyncio
import os
import platform
import time
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from typing import Any

from mcp.server.mcpserver import Context

from code_intelligence import diagnostics as diagops
from code_intelligence import execution as execops
from code_intelligence.app import (
    AppContext,
    _project_error_payload,
    json_result,
    resolve_project,
)
from code_intelligence.diagnostics import DiagnosticsError
from code_intelligence.dispatch import _execution_call, _execution_call_paged
from code_intelligence.locking import IndexBusy, project_lock
from code_intelligence.pagination import clamp, envelope, paginate
from code_intelligence.reconcile import MANIFEST_FILENAME
from code_intelligence.storage.metadata import load_index_metadata
from code_intelligence.tools._shared import local_annotations, register


def _repair_hints(
    *,
    vector_count: int,
    lexical_count: int,
    metadata: dict | None,
    metadata_matches: bool,
    unsynced_files: int,
    recorded_files: int,
    manifest_present: bool,
    indexing_state: str,
    last_error: str | None,
) -> dict[str, Any]:
    """Report which store diverges and the minimal repair action.

    ``action`` is ``none`` when the stores agree, ``full`` when the recorded
    state was cleared while store records remain (an interrupted full
    rebuild: reconciliation would trust the empty state and skip files),
    and ``reconcile`` otherwise — hash-based ``reindex_project`` repairs
    cross-store divergence at the cost of one hash comparison per file.
    Watcher retry queues self-heal via requeue and do not require repair.
    """
    diverged: list[str] = []
    reasons: list[str] = []

    if vector_count != lexical_count:
        diverged.extend(["vector", "lexical"])
        reasons.append(
            f"vector store holds {vector_count} chunks, lexical store holds {lexical_count}"
        )
    if not metadata_matches:
        diverged.append("metadata")
        reasons.append(
            f"metadata chunk_count {metadata.get('chunk_count') if metadata else None} "
            f"disagrees with the vector count {vector_count}"
        )
    if unsynced_files:
        reasons.append(f"{unsynced_files} file(s) have a pending cross-store update")
    if last_error is not None or indexing_state == "error":
        reasons.append(f"last indexing error: {last_error}")

    if not reasons:
        return {
            "needed": False,
            "diverged_stores": [],
            "action": "none",
            "reason": None,
        }

    interrupted_rebuild = (
        not manifest_present and not recorded_files and (vector_count or lexical_count) > 0
    )
    return {
        "needed": True,
        "diverged_stores": diverged,
        "action": "full" if interrupted_rebuild else "reconcile",
        "reason": "; ".join(reasons),
    }


@register
def index_status(
    ctx: Context[AppContext],
    project: str | None = None,
) -> str:
    """Report enabled projects, vector counts, lexical counts and index metadata.

    Per project: ``vector_count``/``lexical_count``/``edge_count``, whether
    the stores agree with each other and with the persisted metadata
    ``chunk_count`` (``counts_match``/``metadata_matches``), files whose
    cross-store update is still pending (``unsynced_files``), a ``health``
    verdict (``healthy``/``degraded``), ``repair`` hints naming the diverged
    store(s) and the minimal repair action (``reconcile`` vs ``full`` via
    ``reindex_project``), indexing metrics and watcher queue state.
    Omit ``project`` to report every loaded project.
    """

    state = ctx.request_context.lifespan_context

    output = []

    with state.lock:
        if project:
            try:
                selected = [resolve_project(state, project)]
            except ValueError as exc:
                return json_result(_project_error_payload(exc))
        else:
            selected = list(state.projects.values())

    # Per-project counts, file-state reads and metadata loads run outside
    # ``state.lock``: this is per-runtime work guarded by
    # ``runtime.index_lock``/``runtime.metrics_lock``; unrelated tools must
    # not stall behind the app lock.
    for runtime in selected:
        with runtime.index_lock:
            metadata = load_index_metadata(runtime.index_path)
            vector_count = runtime.vector_store.count()
            lexical_count = runtime.lexical_store.count(runtime.name)
            edge_count = runtime.lexical_store.edge_count(runtime.name)
            states = runtime.lexical_store.file_states(runtime.name)
            unsynced_files = sum(1 for digest in states.values() if not digest)
            recorded_files = sum(1 for digest in states.values() if digest)
        with runtime.metrics_lock:
            metrics = {
                "last_indexed_at": runtime.last_indexed_at,
                "last_error": runtime.last_error,
                "indexed_files_total": runtime.indexed_files_total,
                "indexed_chunks_total": runtime.indexed_chunks_total,
                "failed_files_total": runtime.failed_files_total,
                "state": runtime.index_state,
                "done": runtime.index_done,
                "total": runtime.index_total,
                "error": runtime.index_error,
            }
        watcher_status = state.watcher.status(runtime.name) if state.watcher else None
        metadata_chunk_count = metadata.get("chunk_count") if metadata else None
        metadata_matches = metadata_chunk_count is None or metadata_chunk_count == vector_count
        counts_match = vector_count == lexical_count and metadata_matches
        degraded = (
            not counts_match
            or unsynced_files > 0
            or metrics["state"] == "error"
            or metrics["last_error"] is not None
            or bool(watcher_status and watcher_status["retrying_files"])
        )
        repair = _repair_hints(
            vector_count=vector_count,
            lexical_count=lexical_count,
            metadata=metadata,
            metadata_matches=metadata_matches,
            unsynced_files=unsynced_files,
            recorded_files=recorded_files,
            manifest_present=(runtime.index_path / MANIFEST_FILENAME).exists(),
            indexing_state=metrics["state"],
            last_error=metrics["last_error"],
        )

        output.append(
            {
                "project": runtime.name,
                "root": str(runtime.root),
                "index_path": str(runtime.index_path),
                "vector_count": vector_count,
                "lexical_count": lexical_count,
                "edge_count": edge_count,
                "counts_match": counts_match,
                "metadata_matches": metadata_matches,
                "unsynced_files": unsynced_files,
                "health": "degraded" if degraded else "healthy",
                "repair": repair,
                "metadata": metadata,
                "indexing": metrics,
                "watcher": watcher_status,
            }
        )

    return json_result(
        {
            "project_count": len(output),
            "watcher": state.watcher.status() if state.watcher else None,
            "projects": output,
        }
    )


@register(annotations=local_annotations(destructive=False, idempotent=True))
async def reindex_project(
    ctx: Context[AppContext],
    project: str | None = None,
    full: bool = False,
    wait: bool = True,
    timeout: float = 600.0,
) -> str:
    """Queue whole-project reconciliation (or a full rebuild) on the background indexer.

    Reconciliation is hash-based: unchanged files cost only a comparison, so
    this is also the cross-store repair path. ``full=True`` forgets the
    recorded state first (manifest, lexical rows, vector collection contents)
    so every source file is re-embedded. ``wait=True`` (default) blocks until
    the job finishes or ``timeout`` seconds elapse; when ``wait`` is false, or
    the wait times out, the job keeps running and ``index_status`` reports its
    progress. A job already queued or running for the project is reused. For
    ``full=True`` the state reset also waits up to ``timeout`` seconds for the
    exclusive project lock; if another writer still holds it, nothing is
    submitted and ``queued`` is false.
    """

    state = ctx.request_context.lifespan_context
    indexer = state.indexer
    if indexer is None:
        return json_result({"error": "Background indexer is not available."})

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name

    if full:
        # Forget recorded state under the exclusive lock so an interrupted
        # rebuild cannot be mistaken for a complete index (same semantics as
        # `index_project --full`). Runs in a worker thread: the bounded lock
        # wait, the lexical rebuild and the vector reset are blocking and must
        # not stall the event loop.
        def _forget_state() -> None:
            with project_lock(runtime.index_path, exclusive=True, timeout=timeout):
                (runtime.index_path / MANIFEST_FILENAME).unlink(missing_ok=True)
                runtime.lexical_store.rebuild([])
                runtime.vector_store.reset()

        try:
            await asyncio.to_thread(_forget_state)
        except IndexBusy:
            return json_result(
                {
                    "project": name,
                    "requested": "full",
                    "queued": False,
                    "error": (
                        "Another writer holds the project lock; the full rebuild "
                        f"was not queued (still locked after waiting {timeout:g}s)."
                    ),
                }
            )

    runtime.index_state = "indexing"
    runtime.index_error = None
    indexer.submit(name, runtime, state.embedder)

    requested = "full" if full else "reconcile"
    if not wait:
        return json_result({"project": name, "requested": requested, "queued": True})

    finished = await asyncio.to_thread(indexer.wait_project, name, timeout)

    with runtime.index_lock:
        vector_count = runtime.vector_store.count()
        lexical_count = runtime.lexical_store.count(name)
    with runtime.metrics_lock:
        indexing = {
            "state": runtime.index_state,
            "done": runtime.index_done,
            "total": runtime.index_total,
            "error": runtime.index_error,
            "last_indexed_at": runtime.last_indexed_at,
            "last_error": runtime.last_error,
        }

    return json_result(
        {
            "project": name,
            "requested": requested,
            "queued": True,
            "finished": finished,
            "timed_out": not finished,
            "vector_count": vector_count,
            "lexical_count": lexical_count,
            "counts_match": vector_count == lexical_count,
            "indexing": indexing,
        }
    )


@register
def get_service_status(
    ctx: Context[AppContext],
    include_dependencies: bool = True,
) -> str:
    """Report service identity and uptime, per-project index state, and reachability of Ollama and Qdrant.

    ``include_dependencies`` (default true) adds bounded HTTP probes of the
    configured Ollama and Qdrant endpoints under ``dependencies``. Takes no
    ``project`` argument: it reports the whole service.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        projects = []
        for name, runtime in state.projects.items():
            with runtime.metrics_lock:
                info = {
                    "name": name,
                    "index_state": runtime.index_state,
                    "index_done": runtime.index_done,
                    "index_total": runtime.index_total,
                    "last_indexed_at": runtime.last_indexed_at,
                    "last_error": runtime.last_error,
                    "failed_files_total": runtime.failed_files_total,
                }
            info["watcher"] = state.watcher.status(name) if state.watcher else None
            projects.append(info)

    try:
        version = package_version("code-intelligence")
    except PackageNotFoundError:
        version = "unknown"

    result: dict[str, Any] = {
        "service": {
            "name": "local-code-intelligence",
            "version": version,
            "python_version": platform.python_version(),
            "pid": os.getpid(),
            "started_at": state.service_started_at or None,
            "uptime_seconds": (
                round(time.time() - state.service_started_wall, 1)
                if state.service_started_wall
                else None
            ),
        },
        "project_count": len(projects),
        "projects": projects,
    }
    if include_dependencies:
        result["dependencies"] = diagops.dependency_status(
            state.embedder.base_url, state.qdrant_url
        )
    return json_result(result)


@register
def get_recent_logs(
    ctx: Context[AppContext],
    limit: int = 100,
    offset: int = 0,
    level: str | None = None,
    logger: str | None = None,
    since_minutes: float | None = None,
) -> str:
    """Return captured server log entries (oldest to newest), paged.

    ``offset``/``limit`` page from the start of the filtered list;
    ``total_available`` is the exact number of matched entries.
    """

    state = ctx.request_context.lifespan_context
    buffer = state.log_buffer
    if buffer is None:
        return json_result({"error": "Log buffer is not initialised."})
    limit, offset = clamp(limit, offset)
    try:
        matched = diagops.filter_entries(
            buffer.entries(),
            level=level,
            logger=logger,
            since_minutes=since_minutes,
        )
    except DiagnosticsError as exc:
        return json_result({"error": str(exc)})
    page = paginate(matched, offset, limit)
    return json_result(
        {
            **envelope(
                page,
                len(matched),
                entries=[diagops.entry_to_dict(entry) for entry in page.items],
            ),
        }
    )


@register
def search_logs(
    ctx: Context[AppContext],
    query: str,
    regex: bool = False,
    case_sensitive: bool = False,
    level: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> str:
    """Search captured server log messages, paged from the start of the matches.

    ``query`` is a substring (case-insensitive unless ``case_sensitive=True``)
    or, with ``regex=True``, a validated regular expression. ``level`` and
    ``limit``/``offset`` filter and page as in ``get_recent_logs``;
    ``total_available`` is the exact number of matched entries.
    """

    state = ctx.request_context.lifespan_context
    buffer = state.log_buffer
    if buffer is None:
        return json_result({"error": "Log buffer is not initialised."})
    limit, offset = clamp(limit, offset)
    try:
        matched = diagops.filter_entries(
            buffer.entries(),
            level=level,
            query=str(query),
            regex=regex,
            case_sensitive=case_sensitive,
        )
    except DiagnosticsError as exc:
        return json_result({"error": str(exc)})
    page = paginate(matched, offset, limit)
    return json_result(
        {
            **envelope(
                page,
                len(matched),
                entries=[diagops.entry_to_dict(entry) for entry in page.items],
            ),
        }
    )


@register
def get_application_errors(
    ctx: Context[AppContext],
    limit: int = 50,
    offset: int = 0,
    include_warnings: bool = False,
    since_minutes: float | None = None,
) -> str:
    """Return ERROR-level log entries (optionally WARNING+), grouped and paged.

    Duplicate messages are grouped and counted; ``errors`` is the paged list
    (newest first) and ``total_available`` is the exact number of matches.
    """

    state = ctx.request_context.lifespan_context
    buffer = state.log_buffer
    if buffer is None:
        return json_result({"error": "Log buffer is not initialised."})
    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit
    try:
        result = diagops.application_errors(
            buffer.entries(),
            include_warnings=include_warnings,
            since_minutes=since_minutes,
            limit=fetch_count,
        )
    except DiagnosticsError as exc:
        return json_result({"error": str(exc)})
    errors = result["errors"]
    page = paginate(errors, offset, limit)
    return json_result(
        {
            "include_warnings": include_warnings,
            "groups": result["groups"],
            **envelope(page, result["count"], errors=list(page.items)),
        }
    )


@register
def inspect_process(ctx: Context[AppContext]) -> str:
    """Return process statistics for the server process: memory, threads, open file descriptors and CPU time."""

    try:
        return json_result(diagops.process_info())
    except DiagnosticsError as exc:
        return json_result({"error": str(exc)})


@register
def get_system_resources(ctx: Context[AppContext]) -> str:
    """Return system memory, load and CPU statistics, and disk usage for each project's index directory."""

    state = ctx.request_context.lifespan_context
    with state.lock:
        index_dirs = [str(runtime.index_path) for runtime in state.projects.values()]
    try:
        return json_result(diagops.system_resources(index_dirs=index_dirs))
    except DiagnosticsError as exc:
        return json_result({"error": str(exc)})


@register
async def run_tests(
    ctx: Context[AppContext],
    file_path: str | None = None,
    test_name: str | None = None,
    package_dir: str | None = None,
    project: str | None = None,
) -> str:
    """Run the project's test suite, optionally scoped to one file or test name.

    Detects the runner from the project root (Cargo.toml, go.mod, Python
    project files, package.json, pom.xml or build.gradle) and returns the
    exit code, pass/fail status, duration and stdout/stderr, each bounded to
    ``execution.MAX_OUTPUT_CHARS`` with ``truncated`` set when the cap cut
    the output. The command runs in the package working directory and is
    killed on timeout. ``test_name`` is a name-substring filter (pytest
    ``-k``, cargo filter, go ``-run``, jest ``-t``; wildcard for
    maven/gradle), selecting tests without naming a test file; it can
    combine with ``file_path``. For monorepos: when the root carries no
    manifest, a single subdirectory package is used; ``package_dir`` (a
    directory relative to the project root carrying a manifest) runs the
    suite inside a specific package, and is required when several
    subdirectories carry manifests.
    """

    state = ctx.request_context.lifespan_context
    return await _execution_call(
        state,
        project,
        execops.run_tests,
        file_path=file_path,
        test_name=test_name,
        package_dir=package_dir,
    )


@register
async def run_test_for_file(
    ctx: Context[AppContext],
    file_path: str,
    package_dir: str | None = None,
    project: str | None = None,
) -> str:
    """Run only the tests for one test file (path relative to the project root).

    Same detection, runner commands and output as ``run_tests``, scoped to a
    single test file; the file must exist in the project. ``package_dir``
    runs inside a specific package directory of a monorepo.
    """

    state = ctx.request_context.lifespan_context
    return await _execution_call(
        state,
        project,
        execops.run_tests,
        file_path=file_path,
        package_dir=package_dir,
    )


@register
async def run_build(
    ctx: Context[AppContext],
    package_dir: str | None = None,
    project: str | None = None,
) -> str:
    """Compile/build the project without running its tests.

    Uses the detected runner (cargo check, go build, compileall, npm run
    build, mvn compile or gradle assemble) and reports exit status plus
    full compiler output. For monorepos: when the root carries no manifest,
    a single subdirectory package is used; ``package_dir`` (a directory
    relative to the project root carrying a manifest) builds a specific
    package, and is required when several subdirectories carry manifests.
    """

    state = ctx.request_context.lifespan_context
    return await _execution_call(state, project, execops.run_build, package_dir=package_dir)


@register
async def run_check(
    ctx: Context[AppContext],
    mode: str = "all",
    package_dir: str | None = None,
    project: str | None = None,
) -> str:
    """Run the project's lint and format checks without modifying files.

    Uses fixed per-runner command templates (Python: ruff check and ruff
    format --check, requires ruff in the project environment; Rust: cargo
    clippy, skipped when clippy is not installed, and cargo fmt --check; Go:
    go vet and gofmt -l, unformatted files failing the format check; npm: the
    package's lint and typecheck scripts when defined, plus the local
    prettier binary) selected by ``mode``
    (lint, format or all, default). Each check runs as a separate bounded
    subprocess in the package working directory under the configured
    execution timeout; ``checks`` reports per-check exit code, success and
    bounded output, and the aggregate ``success`` is the conjunction of all
    non-skipped checks. ``package_dir`` checks a specific package directory
    of a monorepo. Maven and gradle projects have no defined checks yet.
    """

    state = ctx.request_context.lifespan_context
    return await _execution_call(
        state, project, execops.run_check, mode=mode, package_dir=package_dir
    )


@register
async def get_test_failures(
    ctx: Context[AppContext],
    file_path: str | None = None,
    package_dir: str | None = None,
    limit: int = 100,
    offset: int = 0,
    project: str | None = None,
) -> str:
    """Run the tests and return failing tests as structured entries.

    ``failures`` is paged with ``limit``/``offset``; ``total_available`` is the
    total number of failures the runner reported (``failure_count``). Each
    failure carries the test name, source file and line where available, the
    failure type and a bounded message/details. pytest failures come from JUnit
    XML, go from ``go test -json``; cargo, jest, maven and gradle are parsed
    from text output. ``package_dir`` scopes the run to one package directory
    of a monorepo.
    """

    state = ctx.request_context.lifespan_context
    return await _execution_call_paged(
        state,
        project,
        execops.get_test_failures,
        list_key="failures",
        limit=limit,
        offset=offset,
        total_key="failure_count",
        file_path=file_path,
        package_dir=package_dir,
    )


@register
async def get_coverage(
    ctx: Context[AppContext],
    file_path: str | None = None,
    package_dir: str | None = None,
    limit: int = 100,
    offset: int = 0,
    project: str | None = None,
) -> str:
    """Run the Python test suite under coverage and report per-file coverage.

    Python (pytest) projects only; requires the ``coverage`` package in the
    project's Python environment. ``file_path`` optionally scopes the run
    and the reported per-file coverage to one file (a relative source or
    test path; the report includes only that file's entry). ``package_dir``
    scopes the run to one package directory of a monorepo. ``files`` is
    paged with ``limit``/``offset``; the aggregate ``total`` and per-file
    line percentages plus uncovered line ranges are preserved.
    """

    state = ctx.request_context.lifespan_context
    return await _execution_call_paged(
        state,
        project,
        execops.get_coverage,
        list_key="files",
        limit=limit,
        offset=offset,
        total_key="total_files",
        file_path=file_path,
        package_dir=package_dir,
    )
