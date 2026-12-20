from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import sys
import threading
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version as package_version
from typing import Any, AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from mcp.server.transport_security import TransportSecuritySettings

import yaml

from mcp.server import MCPServer
from mcp.server.mcpserver import Context

from code_intelligence.embedding import OllamaEmbedder
from code_intelligence.pagination import clamp, envelope, paginate
from code_intelligence.retrieval.hybrid import HybridRetriever
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.storage.metadata import load_index_metadata
from code_intelligence.storage.qdrant import (
    CodeVectorStore,
    collection_name_for,
)
from code_intelligence.storage.lexical import normalize_identifiers
from code_intelligence.watcher import ProjectWatcher
from code_intelligence.locking import project_lock
from code_intelligence import navigation as nav
from code_intelligence.chunking.flow import function_flows
from code_intelligence.chunking.docs import DOC_CHUNK_KINDS
from code_intelligence import dataflow
from code_intelligence import git as gitops
from code_intelligence.git import GitError
from code_intelligence import commit_message as commitmsg
from code_intelligence import filesystem_tools as fstools
from code_intelligence import execution as execops
from code_intelligence.execution import ExecutionError
from code_intelligence.discovery import validate_excluded_dirs
from code_intelligence.question_maintainer import QuestionMaintainer
from code_intelligence.background_indexing import BackgroundIndexer
from code_intelligence import diagnostics as diagops
from code_intelligence.diagnostics import DiagnosticsError
from code_intelligence.tool_logging import ToolDispatchLogger


BASE_DIR = Path(__file__).resolve().parents[2]
PROJECTS_CONFIG = BASE_DIR / "config" / "projects.yaml"
INDEXING_CONFIG = BASE_DIR / "config" / "indexing.yaml"

logger = logging.getLogger("code-intelligence")


@dataclass
class ProjectRuntime:
    name: str
    root: Path
    index_path: Path
    vector_store: CodeVectorStore
    lexical_store: LexicalStore
    retriever: HybridRetriever
    metrics_lock: threading.Lock = field(default_factory=threading.Lock)
    last_indexed_at: str | None = None
    last_error: str | None = None
    indexed_files_total: int = 0
    indexed_chunks_total: int = 0
    failed_files_total: int = 0
    excluded_dirs: frozenset[str] = frozenset()
    index_lock: threading.RLock = field(default_factory=threading.RLock)
    # Whole-project indexing runs in the background; these track it.
    dimensions: int = 0
    on_indexed: Callable[[str, int], None] | None = None
    index_state: str = "indexing"  # "indexing" | "ready" | "error"
    index_done: int = 0
    index_total: int = 0
    index_error: str | None = None

def initialize_project_index(
    name: str,
    config: dict,
    embedder: OllamaEmbedder,
    dimensions: int,
    qdrant_url: str,
    qdrant_timeout: int,
) -> ProjectRuntime:
    root = Path(config["path"]).resolve()
    index_path = Path(config["index_path"]).resolve()
    excluded_dirs = validate_excluded_dirs(config.get("excluded_dirs"))
    if excluded_dirs:
        logger.info(
            "Project '%s' excludes directory(ies): %s",
            name,
            ", ".join(sorted(excluded_dirs)),
        )

    if not root.is_dir():
        raise ValueError(f"Project directory does not exist: {root}")

    index_path.mkdir(parents=True, exist_ok=True)

    metadata = load_index_metadata(index_path)

    if metadata:
        if metadata.get("project") != name:
            raise ValueError(
                f"Index at {index_path} belongs to another project"
            )
        if metadata.get("embedding_model") != embedder.model:
            raise ValueError(
                f"Embedding model mismatch for project '{name}'"
            )
        if metadata.get("embedding_dimensions") != dimensions:
            raise ValueError(
                f"Embedding dimensions mismatch for project '{name}'"
            )

    vector_store = CodeVectorStore(
        url=qdrant_url,
        collection_name=collection_name_for(name),
        dimensions=dimensions,
        timeout=qdrant_timeout,
        index_path=index_path,
    )

    try:
        lexical_store = LexicalStore(index_path / "lexical.db")
    except Exception:
        vector_store.close()
        raise

    runtime = ProjectRuntime(
        name=name,
        root=root,
        index_path=index_path,
        vector_store=vector_store,
        lexical_store=lexical_store,
        excluded_dirs=excluded_dirs,
        dimensions=dimensions,
        retriever=HybridRetriever(
            embedder=embedder,
            vector_store=vector_store,
            lexical_store=lexical_store,
        ),
    )

    def on_indexed(relative_path: str, count: int):
        with runtime.metrics_lock:
            runtime.indexed_files_total += 1
            runtime.indexed_chunks_total += count
        runtime.last_indexed_at = datetime.now(timezone.utc).isoformat()
        logger.info("Indexed %s:%s (%d chunks)", name, relative_path, count)

    runtime.on_indexed = on_indexed

    # Reconciliation (embedding-heavy) runs in the background indexer so the
    # server accepts connections as soon as the stores are open.
    return runtime


@dataclass
class AppContext:
    projects: dict[str, ProjectRuntime]
    embedder: OllamaEmbedder
    lock: threading.RLock
    configured_projects: dict[str, dict] = field(default_factory=dict)
    watcher: ProjectWatcher | None = None
    lexical_weight: float = 1.0
    git_timeout: int = gitops.DEFAULT_TIMEOUT
    execution_timeout: int = execops.DEFAULT_TIMEOUT
    execution_max_output_bytes: int = execops.DEFAULT_MAX_OUTPUT_BYTES
    commit_message_model: str | None = None
    commit_message_base_url: str = "http://localhost:11434"
    commit_message_timeout: float = 60
    commit_message_max_diff_chars: int = 8000
    # Runtime diagnostics
    log_buffer: "diagops.RingBufferLogHandler | None" = None
    service_started_at: str = ""
    service_started_wall: float = 0.0
    qdrant_url: str = "http://localhost:6333"
    diagnostics_max_log_entries: int = diagops.DEFAULT_MAX_LOG_ENTRIES
    diagnostics_max_log_message_chars: int = diagops.DEFAULT_MAX_LOG_MESSAGE_CHARS
    diagnostics_capture_level: str = "DEBUG"


def json_result(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, default=str, separators=(",", ":"))


class ProjectResolutionError(ValueError):
    """A ``project`` argument could not be mapped to exactly one runtime.

    Carries ``available_projects`` so handlers can surface a machine-readable
    hint instead of a bare error string.
    """

    def __init__(self, message: str, available_projects: list[str] | None = None) -> None:
        super().__init__(message)
        self.available_projects = list(available_projects) if available_projects else []


def _project_error_payload(exc: Exception) -> dict[str, Any]:
    """Build the JSON error payload for a project-resolution failure.

    Always carries ``error``; when the failure is a
    :class:`ProjectResolutionError` it also carries ``available_projects`` so
    callers can act on the hint programmatically.
    """
    payload: dict[str, Any] = {"error": str(exc)}
    available = getattr(exc, "available_projects", None)
    if available:
        payload["available_projects"] = list(available)
    return payload


def _selected_runtimes(
    state: AppContext, project: str | None, all_projects: bool
) -> list[ProjectRuntime]:
    """Return the runtimes a tool should operate on.

    When ``all_projects`` is true every loaded project is returned (aggregated
    mode); otherwise :func:`resolve_project` is used and a single-element list
    is returned. Must be called while holding ``state.lock``.
    """
    if all_projects:
        return list(state.projects.values())
    return [resolve_project(state, project)]


def resolve_project(
    state: AppContext,
    project: str | None,
) -> ProjectRuntime:
    with state.lock:
        if project:
            if project not in state.projects:
                names = sorted(state.projects)
                raise ProjectResolutionError(
                    f"Unknown project '{project}'. Available projects: {', '.join(names)}",
                    names,
                )

            return state.projects[project]

        if len(state.projects) == 1:
            return next(iter(state.projects.values()))

        if not state.projects:
            raise ValueError("No enabled projects are configured.")

        names = sorted(state.projects)
        raise ProjectResolutionError(
            f"Specify a project. Available projects: {', '.join(names)}",
            names,
        )


def _project_paths(config: dict) -> tuple[str, str]:
    return (
        str(Path(config["path"]).resolve()),
        str(Path(config["index_path"]).resolve()),
    )


def _close_project_runtime(runtime: ProjectRuntime):
    try:
        runtime.lexical_store.close()
    finally:
        runtime.vector_store.close()


def _reset_generated_index(index_path: Path):
    """Remove only known generated index artifacts before a project rename."""
    for filename in (
        "lexical.db",
        "lexical.db-wal",
        "lexical.db-shm",
        "lexical.db-journal",
        "file_manifest.json",
        "index_metadata.json",
    ):
        target = index_path / filename
        if target.exists():
            target.unlink()


async def _initialize_project_index_async(
    name: str,
    config: dict,
    embedder: OllamaEmbedder,
    dimensions: int,
    qdrant_url: str,
    qdrant_timeout: int,
) -> ProjectRuntime:
    task = asyncio.create_task(asyncio.to_thread(
        initialize_project_index,
        name,
        config,
        embedder,
        dimensions,
        qdrant_url,
        qdrant_timeout,
    ))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Cancelling asyncio.to_thread does not stop its worker thread.
        # Wait for initialization to finish and close any runtime it made
        # before allowing application shutdown to continue.
        try:
            runtime = await task
        except Exception:
            pass
        else:
            _close_project_runtime(runtime)
        raise


async def _unload_project(
    state: AppContext,
    watcher: ProjectWatcher,
    name: str,
    *,
    delete_collection: bool,
    qdrant_url: str,
    qdrant_timeout: int,
    indexer: BackgroundIndexer | None = None,
):
    if indexer is not None:
        # Never close stores while a reconciliation job may be writing them.
        # Runs in a thread so waiting does not block the event loop.
        await asyncio.to_thread(indexer.stop_project, name, 10)

    await watcher.remove_project(name)

    with state.lock:
        runtime = state.projects.pop(name, None)

    if runtime is not None:
        _close_project_runtime(runtime)
        logger.info("Unloaded project runtime: %s", name)

    if delete_collection:
        from qdrant_client import QdrantClient

        client = QdrantClient(url=qdrant_url, timeout=qdrant_timeout)
        try:
            collection = collection_name_for(name)
            if client.collection_exists(collection):
                client.delete_collection(collection)
                logger.info(
                    "Deleted Qdrant collection for removed/reconfigured project '%s': %s",
                    name,
                    collection,
                )
        finally:
            client.close()


async def reconcile_project_config(
    state: AppContext,
    watcher: ProjectWatcher,
    configured_projects: dict[str, dict],
    dimensions: int,
    qdrant_url: str,
    qdrant_timeout: int,
    indexer: BackgroundIndexer | None = None,
):
    """Apply additions, removals, enablement and path changes safely."""
    previous = state.configured_projects

    # Removed names (including renames) no longer own a live runtime or
    # a Qdrant collection. Local index files are retained unless a new
    # project explicitly reuses the removed project's index directory.
    removed_names = set(previous) - set(configured_projects)
    added_names = set(configured_projects) - set(previous)
    for name in sorted(removed_names):
        await _unload_project(
            state, watcher, name,
            delete_collection=True,
            qdrant_url=qdrant_url,
            qdrant_timeout=qdrant_timeout,
            indexer=indexer,
        )

    # A project rename may keep the same index_path. The persisted metadata
    # and manifest contain the old project name, so reset only the known
    # generated files before initializing the new name.
    for new_name in sorted(added_names):
        new_index_path = Path(configured_projects[new_name]["index_path"]).resolve()
        renamed_from = [
            old_name for old_name in removed_names
            if Path(previous[old_name]["index_path"]).resolve() == new_index_path
        ]
        if renamed_from:
            other_owners = [
                name for name, config in configured_projects.items()
                if name != new_name
                and Path(config["index_path"]).resolve() == new_index_path
            ]
            if other_owners:
                raise ValueError(
                    f"Index path {new_index_path} is shared by projects "
                    f"{new_name!r} and {other_owners!r}"
                )
            _reset_generated_index(new_index_path)
            logger.info(
                "Reset generated index artifacts for renamed project %s (previous name(s): %s)",
                new_name,
                ", ".join(renamed_from),
            )

    # Reload projects whose paths changed. A new index directory has no
    # matching lexical manifest, so its old vector collection must not be
    # reused. A root-only change can reconcile against the existing manifest.
    for name in sorted(set(previous) & set(configured_projects)):
        old_config = previous[name]
        new_config = configured_projects[name]
        old_paths = _project_paths(old_config)
        new_paths = _project_paths(new_config)
        was_enabled = old_config.get("enabled", True)
        is_enabled = new_config.get("enabled", True)
        active = name in state.projects
        # Exclusion changes need no rebuild: reconciliation removes files
        # that became excluded and indexes any that became included.
        excluded_changed = (
            frozenset(old_config.get("excluded_dirs") or ())
            != frozenset(new_config.get("excluded_dirs") or ())
        )

        if (old_paths != new_paths or excluded_changed) and active:
            await _unload_project(
                state, watcher, name,
                delete_collection=(old_paths[1] != new_paths[1]),
                qdrant_url=qdrant_url,
                qdrant_timeout=qdrant_timeout,
                indexer=indexer,
            )
        elif old_paths[1] != new_paths[1] and not active:
            # A disabled project can still have a retained collection.
            from qdrant_client import QdrantClient
            client = QdrantClient(url=qdrant_url, timeout=qdrant_timeout)
            try:
                collection = collection_name_for(name)
                if client.collection_exists(collection):
                    client.delete_collection(collection)
            finally:
                client.close()

        if was_enabled and not is_enabled and name in state.projects:
            await _unload_project(
                state, watcher, name,
                delete_collection=False,
                qdrant_url=qdrant_url,
                qdrant_timeout=qdrant_timeout,
                indexer=indexer,
            )

    # Disabled projects are unloaded but retain their indexes so that
    # re-enabling them does not force a rebuild.
    for name, config in configured_projects.items():
        enabled = config.get("enabled", True)
        if not enabled:
            if name in state.projects:
                await _unload_project(
                    state, watcher, name,
                    delete_collection=False,
                    qdrant_url=qdrant_url,
                    qdrant_timeout=qdrant_timeout,
                    indexer=indexer,
                )
            continue

        if name in state.projects:
            continue

        logger.info("Loading enabled project: %s", name)
        runtime = await _initialize_project_index_async(
            name,
            config,
            state.embedder,
            dimensions,
            qdrant_url,
            qdrant_timeout,
        )

        with state.lock:
            state.projects[name] = runtime
        try:
            watcher.add_project(name)
        except Exception:
            with state.lock:
                state.projects.pop(name, None)
            _close_project_runtime(runtime)
            raise
        if indexer is not None:
            indexer.submit(name, runtime, state.embedder)
        logger.info("Project '%s' loaded; indexing in background.", name)

    state.configured_projects = {
        name: dict(config)
        for name, config in configured_projects.items()
    }

async def monitor_project_config(
    state: AppContext,
    watcher: ProjectWatcher,
    dimensions: int,
    qdrant_url: str,
    qdrant_timeout: int,
    stop_event: asyncio.Event | None = None,
    indexer: BackgroundIndexer | None = None,
):
    while stop_event is None or not stop_event.is_set():
        try:
            config = yaml.safe_load(
                PROJECTS_CONFIG.read_text(encoding="utf-8")
            )
            if not isinstance(config, dict) or "projects" not in config:
                raise ValueError("projects.yaml must contain a 'projects' mapping")
            configured_projects = config["projects"]
            if not isinstance(configured_projects, dict):
                raise ValueError("projects.yaml 'projects' value must be a mapping")

            await reconcile_project_config(
                state,
                watcher,
                configured_projects,
                dimensions,
                qdrant_url,
                qdrant_timeout,
                indexer=indexer,
            )
        except Exception:
            logger.exception("Failed to reconcile projects.yaml")

        if stop_event is None:
            await asyncio.sleep(2)
        else:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=2)
            except asyncio.TimeoutError:
                pass

@asynccontextmanager
async def app_lifespan(
    server: MCPServer,
) -> AsyncIterator[AppContext]:
    projects_config = yaml.safe_load(
        PROJECTS_CONFIG.read_text(encoding="utf-8")
    )

    indexing = yaml.safe_load(
        INDEXING_CONFIG.read_text(encoding="utf-8")
    )
    indexing_config = indexing["embedding"]

    qdrant_config = indexing.get("qdrant") or {}
    qdrant_url = qdrant_config.get("url", "http://localhost:6333")
    qdrant_timeout = int(qdrant_config.get("timeout", 60))

    git_settings = indexing.get("git") or {}
    git_timeout = int(git_settings.get("timeout", gitops.DEFAULT_TIMEOUT))

    execution_settings = indexing.get("execution") or {}
    execution_timeout = int(
        execution_settings.get("timeout", execops.DEFAULT_TIMEOUT)
    )
    execution_max_output_bytes = int(
        execution_settings.get(
            "max_output_bytes", execops.DEFAULT_MAX_OUTPUT_BYTES
        )
    )

    diagnostics_settings = indexing.get("diagnostics") or {}
    diagnostics_max_entries = int(
        diagnostics_settings.get(
            "max_log_entries", diagops.DEFAULT_MAX_LOG_ENTRIES
        )
    )
    diagnostics_max_message_chars = int(
        diagnostics_settings.get(
            "max_log_message_chars", diagops.DEFAULT_MAX_LOG_MESSAGE_CHARS
        )
    )
    diagnostics_capture_level = str(
        diagnostics_settings.get("capture_level", "DEBUG")
    ).upper()

    log_buffer = diagops.RingBufferLogHandler(
        max_entries=diagnostics_max_entries,
        max_message_chars=diagnostics_max_message_chars,
    )
    log_buffer.setLevel(
        getattr(logging, diagnostics_capture_level, logging.DEBUG)
    )
    logging.getLogger("code-intelligence").addHandler(log_buffer)
    service_started_at = datetime.now(timezone.utc).isoformat()
    service_started_wall = time.time()

    commit_message_settings = indexing.get("commit_message") or {}
    commit_message_model = commit_message_settings.get("model")
    commit_message_model = (
        str(commit_message_model) if commit_message_model else None
    )
    commit_message_base_url = str(
        commit_message_settings.get(
            "base_url", indexing_config.get("base_url", "http://localhost:11434")
        )
    )
    commit_message_timeout = float(commit_message_settings.get("timeout", 60))
    commit_message_max_diff_chars = int(
        commit_message_settings.get("max_diff_chars", 8000)
    )

    embedding = OllamaEmbedder(
        base_url=indexing_config["base_url"],
        model=indexing_config["model"],
        dimensions=indexing_config["dimensions"],
        batch_size=indexing_config["batch_size"],
        timeout=indexing_config["timeout"],
    )

    projects: dict[str, ProjectRuntime] = {}
    indexer = BackgroundIndexer()
    watcher = None
    watcher_task = None
    config_task = None
    questions = None
    config_stop_event = asyncio.Event()

    try:
        for name, config in projects_config["projects"].items():
            if not config.get("enabled", True):
                continue

            runtime = initialize_project_index(
                name=name,
                config=config,
                embedder=embedding,
                dimensions=indexing_config["dimensions"],
                qdrant_url=qdrant_url,
                qdrant_timeout=qdrant_timeout,
            )

            projects[name] = runtime

            logger.info(
                "Loaded project '%s' with %d vectors",
                name,
                runtime.vector_store.count(),
            )

        state = AppContext(
            projects=projects,
            embedder=embedding,
            lock=threading.RLock(),
            configured_projects={
                name: dict(config)
                for name, config in projects_config.get("projects", {}).items()
            },
            lexical_weight=float(
                (indexing.get("retrieval") or {}).get("lexical_weight", 1.0)
            ),
            git_timeout=git_timeout,
            execution_timeout=execution_timeout,
            execution_max_output_bytes=execution_max_output_bytes,
            commit_message_model=commit_message_model,
            commit_message_base_url=commit_message_base_url,
            commit_message_timeout=commit_message_timeout,
            commit_message_max_diff_chars=commit_message_max_diff_chars,
            qdrant_url=qdrant_url,
            log_buffer=log_buffer,
            service_started_at=service_started_at,
            service_started_wall=service_started_wall,
            diagnostics_max_log_entries=diagnostics_max_entries,
            diagnostics_max_log_message_chars=diagnostics_max_message_chars,
            diagnostics_capture_level=diagnostics_capture_level,
        )

        watcher = ProjectWatcher(state)
        state.watcher = watcher
        watcher.start()
        watcher_task = asyncio.create_task(watcher.run())

        # Queue whole-project reconciliation on the background indexer. The
        # stores are already open and the watcher running, so the server can
        # serve requests while embedding work proceeds off the event loop.
        for name, runtime in projects.items():
            watcher.add_project(name)
            indexer.submit(name, runtime, embedding)
            logger.info("Project '%s' loaded; indexing in background.", name)

        config_task = asyncio.create_task(
            monitor_project_config(
                state,
                watcher,
                dimensions=indexing_config["dimensions"],
                qdrant_url=qdrant_url,
                qdrant_timeout=qdrant_timeout,
                stop_event=config_stop_event,
                indexer=indexer,
            )
        )

        question_settings = indexing.get("question_generation") or {}
        if question_settings.get("model"):
            questions = QuestionMaintainer(
                state, question_settings, indexing_config["base_url"]
            )
            questions.start()

        yield state

    finally:
        if questions is not None:
            questions.stop()

        if config_task is not None:
            config_stop_event.set()
            await config_task

        if watcher is not None:
            watcher.stop()

        if watcher_task is not None:
            await watcher_task

        # No reconciliation job may still be writing the stores before they
        # are closed.
        indexer.shutdown(timeout=10)

        for project in projects.values():
            project.lexical_store.close()
            project.vector_store.close()

        embedding.close()

        logger.info("Code intelligence server stopped.")

        logging.getLogger("code-intelligence").removeHandler(log_buffer)


mcp = MCPServer(
    "local-code-intelligence",
    instructions=(
        "Local code intelligence server. Use search_code to discover "
        "relevant code, find_symbol to locate declarations, get_symbol "
        "to retrieve complete source, get_file_structure to inspect "
        "files, and index_status to inspect available projects. "
        "Search results identify source locations; the original source "
        "files remain the source of truth."
    ),
    lifespan=app_lifespan,
    middleware=[ToolDispatchLogger()],
)


@mcp.tool(structured_output=False)
def search_code(
    query: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 10,
    offset: int = 0,
    kinds: str | None = None,
    verbose: bool = False,
    all_projects: bool = False,
) -> str:
    """Search indexed source code using hybrid semantic and lexical retrieval.

    Optionally restrict results to chunk kinds with ``kinds`` — a
    comma-separated list such as "readme,adr,api-spec" (documentation)
    or "function,class" (code symbols).

    Each result returns the useful location fields: ``symbol_name``,
    ``qualified_name``, ``symbol_kind``, ``language``, ``file_path``,
    ``start_line``, ``end_line``, ``parent_context`` and ``preview``.
    Pass ``verbose=True`` to also include the retrieval diagnostics
    ``symbol_id``, ``rrf_score``, ``semantic_rank`` and ``lexical_rank``.

    When ``all_projects=True`` the search runs against every loaded project
    and ``results`` is the merged, per-project list (each row carries a
    ``project`` field). Omitting ``project`` with several projects loaded
    returns an ``error`` plus an ``available_projects`` hint.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 30)
    kind_set = _parse_kinds(kinds)
    fetch_count = offset + limit

    output: list[dict[str, Any]] = []
    first_runtime: ProjectRuntime | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        for runtime in selected:
            if first_runtime is None:
                first_runtime = runtime
            with runtime.index_lock:
                results = runtime.retriever.search(
                    query=query,
                    project=runtime.name,
                    limit=fetch_count,
                    candidate_limit=max(40, fetch_count * 4),
                    lexical_weight=state.lexical_weight,
                    kinds=kind_set,
                )

            for result in results:
                source = result.get("source", "")

                row = {
                    "symbol_name": result.get("symbol_name"),
                    "qualified_name": result.get("qualified_name"),
                    "symbol_kind": result.get("symbol_kind"),
                    "language": result.get("language"),
                    "file_path": result.get("file_path"),
                    "start_line": result.get("start_line"),
                    "end_line": result.get("end_line"),
                    "parent_context": result.get("parent_context"),
                    "preview": source[:1200],
                }

                if verbose:
                    row["symbol_id"] = result.get("symbol_id")
                    row["rrf_score"] = result.get("rrf_score")
                    row["semantic_rank"] = result.get("semantic_rank")
                    row["lexical_rank"] = result.get("lexical_rank")

                if all_projects:
                    row["project"] = runtime.name

                output.append(row)

    page = paginate(output, offset, limit)
    total_available = len(output) if len(output) < fetch_count else None

    if all_projects:
        return json_result({
            "all_projects": True,
            "query": query,
            **envelope(page, total_available, results=list(page.items)),
        })

    return json_result({
        "query": query,
        "project": first_runtime.name,
        **envelope(page, total_available, results=list(page.items)),
    })


def _parse_kinds(kinds: str | None) -> set[str] | None:
    """Parse a comma-separated kinds argument into a set, or None."""
    if not kinds:
        return None
    parsed = {part.strip() for part in kinds.split(",") if part.strip()}
    return parsed or None


@mcp.tool(structured_output=False)
def search_docs(
    query: str,
    ctx: Context[AppContext],
    project: str | None = None,
    kind: str | None = None,
    limit: int = 10,
    offset: int = 0,
    verbose: bool = False,
) -> str:
    """Search indexed documentation and configuration content.

    ``kind`` optionally restricts results to one chunk kind:
    "readme", "api-spec", "adr", "guide" or "note".

    Each result returns the useful location fields: ``symbol_name``,
    ``symbol_kind``, ``language``, ``file_path``, ``start_line``,
    ``end_line`` and ``preview``. Pass ``verbose=True`` to also include
    ``symbol_id``.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 30)
    fetch_count = offset + limit

    if kind:
        kind_set = {kind}
    else:
        kind_set = set(DOC_CHUNK_KINDS)

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        with runtime.index_lock:
            results = runtime.retriever.search(
                query=query,
                project=runtime.name,
                limit=fetch_count,
                candidate_limit=max(40, fetch_count * 4),
                lexical_weight=state.lexical_weight,
                kinds=kind_set,
            )

    output = []

    for result in results:
        source = result.get("source", "")

        row = {
            "symbol_name": result.get("symbol_name"),
            "symbol_kind": result.get("symbol_kind"),
            "language": result.get("language"),
            "file_path": result.get("file_path"),
            "start_line": result.get("start_line"),
            "end_line": result.get("end_line"),
            "preview": source[:1200],
        }

        if verbose:
            row["symbol_id"] = result.get("symbol_id")

        output.append(row)

    page = paginate(output, offset, limit)
    total_available = len(output) if len(output) < fetch_count else None

    return json_result({
        "query": query,
        "project": runtime.name,
        "kind": kind,
        **envelope(page, total_available, results=list(page.items)),
    })


@mcp.tool(structured_output=False)
def get_readme(
    ctx: Context[AppContext],
    project: str | None = None,
) -> str:
    """Read the project README from the indexed documentation chunks."""

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        rows = runtime.lexical_store.fetchall(
            """
            SELECT
                file_path,
                symbol_name,
                symbol_kind,
                start_line,
                end_line,
                source
            FROM code_chunks_fts
            WHERE project = ? AND symbol_kind = 'readme'
            ORDER BY file_path ASC, start_line ASC
            """,
            (runtime.name,),
        )

    if not rows:
        return json_result({
            "project": runtime.name,
            "error": "No README found in the index.",
        })

    first_file = rows[0]["file_path"]
    sections = [dict(row) for row in rows if row["file_path"] == first_file]

    content_parts = [
        f"<!-- {section['symbol_name']} (lines {section['start_line']}-{section['end_line']}) -->\n{section['source']}"
        for section in sections
    ]

    return json_result({
        "project": runtime.name,
        "file_path": first_file,
        "sections": len(sections),
        "content": "\n\n".join(content_parts)[:50_000],
    })


@mcp.tool(structured_output=False)
def get_config(
    ctx: Context[AppContext],
    project: str | None = None,
    name: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """Read a project configuration file (YAML/JSON) from the index.

    Omit ``name`` to list indexed configuration files with their
    top-level keys. Provide ``name`` (a file path or key) to return
    its full content.

    In list mode the file listing is paginated: ``limit``/``offset``
    select the page and the result carries ``count``, ``offset``,
    ``total_available`` and ``truncated``.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        rows = runtime.lexical_store.fetchall(
            """
            SELECT
                file_path,
                symbol_name,
                symbol_kind,
                start_line,
                end_line,
                source
            FROM code_chunks_fts
            WHERE project = ?
                AND language IN ('yaml', 'json')
                AND symbol_kind <> 'api-spec'
            ORDER BY file_path ASC, start_line ASC
            """,
            (runtime.name,),
        )

    if not rows:
        return json_result({
            "project": runtime.name,
            "error": "No configuration files found in the index.",
        })

    if name:
        matched = [
            row for row in rows
            if row["file_path"] == name or row["symbol_name"].lower() == name.lower()
        ]

        if not matched:
            matched = [row for row in rows if name in row["file_path"]]

        if not matched:
            return json_result({
                "project": runtime.name,
                "error": f"Configuration file or key '{name}' not found.",
            })

        return json_result({
            "project": runtime.name,
            "file_path": matched[0]["file_path"],
            "key": matched[0]["symbol_name"],
            "content": matched[0]["source"][:50_000],
        })

    files: dict[str, dict] = {}
    for row in rows:
        fp = row["file_path"]
        if fp not in files:
            files[fp] = {"file_path": fp, "keys": []}
        files[fp]["keys"].append(row["symbol_name"])

    all_files = list(files.values())
    page = paginate(all_files, offset, limit)
    total_available = len(all_files)

    return json_result({
        "project": runtime.name,
        **envelope(page, total_available, files=list(page.items)),
    })


@mcp.tool(structured_output=False)
def search_adrs(
    query: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 10,
    offset: int = 0,
    verbose: bool = False,
) -> str:
    """Search indexed Architecture Decision Records (ADRs).

    Each result returns the useful location fields: ``symbol_name``,
    ``file_path``, ``start_line``, ``end_line`` and ``preview``. Pass
    ``verbose=True`` to also include ``symbol_id``.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 30)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        with runtime.index_lock:
            results = runtime.retriever.search(
                query=query,
                project=runtime.name,
                limit=fetch_count,
                candidate_limit=max(40, fetch_count * 4),
                lexical_weight=state.lexical_weight,
                kinds={"adr"},
            )

    output = []

    for result in results:
        source = result.get("source", "")

        row = {
            "symbol_name": result.get("symbol_name"),
            "file_path": result.get("file_path"),
            "start_line": result.get("start_line"),
            "end_line": result.get("end_line"),
            "preview": source[:1200],
        }

        if verbose:
            row["symbol_id"] = result.get("symbol_id")

        output.append(row)

    page = paginate(output, offset, limit)
    total_available = len(output) if len(output) < fetch_count else None

    return json_result({
        "query": query,
        "project": runtime.name,
        **envelope(page, total_available, results=list(page.items)),
    })


@mcp.tool(structured_output=False)
def list_docs(
    ctx: Context[AppContext],
    project: str | None = None,
    kind: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """List indexed documentation and configuration files.

    ``kind`` optionally filters to one chunk kind: "readme", "api-spec",
    "adr", "guide" or "note".

    The file listing is paginated: ``limit``/``offset`` select the page
    and the result carries ``count``, ``offset``, ``total_available``
    and ``truncated``.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 200)
    fetch_count = offset + limit

    if kind:
        kind_set = {kind}
    else:
        kind_set = set(DOC_CHUNK_KINDS)

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        placeholders = ",".join("?" for _ in kind_set)
        params: list = [runtime.name, *sorted(kind_set)]
        where = f"WHERE project = ? AND symbol_kind IN ({placeholders})"

        count_row = runtime.lexical_store.fetchone(
            f"""
            SELECT COUNT(*) AS total FROM (
                SELECT file_path
                FROM code_chunks_fts
                {where}
                GROUP BY file_path, symbol_kind, language
            )
            """,
            params,
        )
        total_available = count_row["total"] if count_row else 0

        rows = runtime.lexical_store.fetchall(
            f"""
            SELECT
                file_path,
                symbol_kind,
                language,
                COUNT(*) AS chunk_count,
                MIN(start_line) AS first_line,
                MAX(end_line) AS last_line
            FROM code_chunks_fts
            {where}
            GROUP BY file_path, symbol_kind, language
            ORDER BY file_path ASC
            LIMIT ?
            OFFSET ?
            """,
            (*params, fetch_count, offset),
        )

    page = paginate([dict(row) for row in rows], offset, limit)

    return json_result({
        "project": runtime.name,
        "kind": kind,
        **envelope(page, total_available, files=list(page.items)),
    })


@mcp.tool(structured_output=False)
def find_symbol(
    name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    exact: bool = False,
    limit: int = 20,
    offset: int = 0,
    verbose: bool = False,
    all_projects: bool = False,
) -> str:
    """Find indexed symbols by exact or partial symbol name.

    Each result returns the useful location fields: ``symbol_name``,
    ``qualified_name``, ``symbol_kind``, ``language``, ``file_path``,
    ``start_line`` and ``end_line``. Pass ``verbose=True`` to also
    include the ``symbol_id``.

    When ``all_projects=True`` the lookup runs against every loaded project
    and ``results`` is the merged list (each row carries a ``project``
    field).
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 100)
    fetch_count = offset + limit

    normalized = normalize_identifiers(name)
    pattern = f"%{name}%"

    # Build the WHERE clause (shared between main query and count query)
    where = "WHERE project = ?"

    where_params: list[Any] = []

    if exact:
        where += """
            AND (
                normalized_symbol = ?
                OR normalized_qualified = ?
            )
        """
        where_params.extend([normalized, normalized])
    else:
        where += """
            AND (
                normalized_symbol LIKE ?
                OR normalized_qualified LIKE ?
                OR symbol_name LIKE ?
                OR qualified_name LIKE ?
            )
        """
        where_params.extend([
            f"%{normalized}%",
            f"%{normalized}%",
            pattern,
            pattern,
        ])

    count_sql = f"SELECT COUNT(*) AS total FROM code_chunks_fts {where}"

    sql = f"""
        SELECT
            symbol_id,
            symbol_name,
            qualified_name,
            symbol_kind,
            language,
            file_path,
            start_line,
            end_line
        FROM code_chunks_fts
        {where}
        ORDER BY
            CASE
                WHEN normalized_symbol = ? THEN 0
                WHEN normalized_qualified = ? THEN 1
                ELSE 2
            END,
            start_line
        LIMIT ?
        OFFSET ?
    """

    query_params: list[Any] = where_params + [
        normalized,
        normalized,
        fetch_count,
        offset,
    ]

    results: list[dict[str, Any]] = []
    first_runtime: ProjectRuntime | None = None
    total_available: int | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        total_sum = 0
        count_reached_cap = False

        for runtime in selected:
            if first_runtime is None:
                first_runtime = runtime

            # Count query: [project, *where_params]
            count_params = [runtime.name] + where_params
            row = runtime.lexical_store.fetchone(count_sql, count_params)
            project_total = row["total"] if row else 0
            total_sum += project_total
            if project_total >= fetch_count:
                count_reached_cap = True

            # Main query: [project, *where_params, normalized, normalized, fetch_count, offset]
            main_params = [runtime.name] + query_params
            rows = runtime.lexical_store.fetchall(sql, main_params)

            for row in rows:
                record = {
                    "symbol_name": row["symbol_name"],
                    "qualified_name": row["qualified_name"],
                    "symbol_kind": row["symbol_kind"],
                    "language": row["language"],
                    "file_path": row["file_path"],
                    "start_line": row["start_line"],
                    "end_line": row["end_line"],
                }

                if verbose:
                    record["symbol_id"] = row["symbol_id"]

                if all_projects:
                    record["project"] = runtime.name

                results.append(record)

    # Exact total if we saw all rows; None if capped
    if not count_reached_cap:
        total_available = total_sum

    page = paginate(results, offset, limit)

    if all_projects:
        return json_result({
            "all_projects": True,
            "query": name,
            **envelope(page, total_available, results=list(page.items)),
        })

    return json_result({
        "project": first_runtime.name,
        "query": name,
        **envelope(page, total_available, results=list(page.items)),
    })


@mcp.tool(structured_output=False)
def query_symbol_edges(
    symbol_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    edge_type: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """Find call, reference and import edges that point at a symbol name.

    Answers "where is this symbol used": call sites, identifier references
    and imports across the project. ``edge_type`` optionally filters to
    ``call``, ``reference`` or ``import``.
    """
    state = ctx.request_context.lifespan_context

    if edge_type is not None and edge_type not in ("call", "reference", "import"):
        return json_result({
            "error": "edge_type must be 'call', 'reference' or 'import'"
        })

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        rows = runtime.lexical_store.edges_for_name(
            runtime.name,
            symbol_name,
            edge_type=edge_type,
            limit=fetch_count,
        )

    page = paginate(rows, offset, limit)
    total_available = len(rows) if len(rows) < fetch_count else None

    return json_result({
        "project": runtime.name,
        "symbol_name": symbol_name,
        "edge_type": edge_type,
        **envelope(page, total_available, results=list(page.items)),
    })


@mcp.tool(structured_output=False)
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


@mcp.tool(structured_output=False)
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


@mcp.tool(structured_output=False)
def importers(
    target: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """Find the files that *import* the module ``target``.

    ``target`` may be a relative file path (``src/app.py``) or a bare module
    name (``app``). Each result row carries the importing file plus the
    import path and name as recorded.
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


@mcp.tool(structured_output=False)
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


@mcp.tool(structured_output=False)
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


@mcp.tool(structured_output=False)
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


@mcp.tool(structured_output=False)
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
    Each hop lists the calling file and line, plus the enclosing symbol when
    the call site lies inside a defined function or method. The trace stops
    early on cycles or when a symbol has no callers, so a non-truncated
    result is the complete caller chain up to ``max_depth``.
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


@mcp.tool(structured_output=False)
def impact(
    symbol_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    max_depth: int = 3,
    limit: int = 200,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """Find the symbols whose behavior could change if ``symbol_name`` changes.

    Follows the precomputed call edges away from ``symbol_name`` for up to
    ``max_depth`` hops (1 to 10) and returns every symbol reached, with the
    depth of first visit and the files where it is defined. The opposite
    direction of :func:`trace_symbol`: "who uses this, transitively".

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
    first_runtime: ProjectRuntime | None = None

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
            )
            truncated = truncated or result["truncated"]
            for node in result["nodes"]:
                if all_projects:
                    node = {**node, "project": runtime.name}
                nodes.append(node)

    page = paginate(nodes, offset, limit)
    total_available = None if truncated else len(nodes)

    if all_projects:
        return json_result({
            "all_projects": True,
            "symbol_name": symbol_name,
            **envelope(page, total_available, nodes=list(page.items)),
        })

    return json_result({
        "project": first_runtime.name,
        "symbol_name": symbol_name,
        **envelope(page, total_available, nodes=list(page.items)),
    })


@mcp.tool(structured_output=False)
def entry_points(
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """List the entry points of the project's call graph.

    Symbols (or files) that have outgoing call edges but no incoming ones:
    code only reachable from outside the index, such as CLI entry points,
    ``main``-style functions and test modules.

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


@mcp.tool(structured_output=False)
def hotspots(
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> str:
    """List the most-referenced symbols in the project.

    Ranks symbols by their incoming call and reference edges: the names the
    codebase leans on most. Falls back to file-level edge involvement when
    the index carries no symbol attribution.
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


@mcp.tool(structured_output=False)
def call_cycles(
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> str:
    """Find call cycles: sets of symbols that (transitively) call each other.

    Mutual recursion and circular dependencies show up as strongly connected
    sets of two or more symbols; a symbol calling itself is a one-element
    cycle. Falls back to file-level cycles when the index carries no symbol
    attribution.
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


@mcp.tool(structured_output=False)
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


@mcp.tool(structured_output=False)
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


@mcp.tool(structured_output=False)
def graph_summary(
    symbol_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    max_depth: int = 2,
    limit: int = 100,
    offset: int = 0,
) -> str:
    """Export a bounded call/reference subgraph centered on a symbol.

    Walks attributed call and reference edges in both directions -- what
    calls the symbol and what it calls -- for up to ``max_depth`` hops
    (1 to 10) and returns the reached symbol names plus the directed edges
    between them. ``limit`` caps the total node count (bounded by 1000).
    Nodes include their definition files and kind when indexed.
    """
    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        result = nav.graph_summary(
            runtime.lexical_store, runtime.name, symbol_name, max_depth, fetch_count
        )

    nodes = result["nodes"]
    page = paginate(nodes, offset, limit)
    total_available = None if result["truncated"] else len(nodes)
    return json_result({
        "project": runtime.name,
        "symbol_name": symbol_name,
        "max_depth": result["max_depth"],
        "node_count": result["node_count"],
        "edge_count": result["edge_count"],
        "edges": result["edges"],
        **envelope(page, total_available, nodes=list(page.items)),
    })


@mcp.tool(structured_output=False)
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


@mcp.tool(structured_output=False)
def get_symbol(
    symbol_id: str,
    ctx: Context[AppContext],
    project: str | None = None,
) -> str:
    """Retrieve the complete source code for an indexed symbol ID.

    Obtain the ``symbol_id`` from ``find_symbol(verbose=True)`` or
    ``search_code(verbose=True)``.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        row = runtime.lexical_store.fetchone(
            """
            SELECT *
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

    return json_result(dict(row))


@mcp.tool(structured_output=False)
def get_file_structure(
    file_path: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """List indexed symbols and their line ranges in a source file.

    When ``all_projects=True`` the lookup runs against every loaded project
    and ``symbols`` is the merged list (each symbol carries a ``project``
    field).
    """

    state = ctx.request_context.lifespan_context

    relative = Path(file_path.replace("\\", "/"))

    if relative.is_absolute() or ".." in relative.parts:
        return json_result({
            "error": "File path must be relative to the project root."
        })

    relative_path = relative.as_posix()
    limit, offset = clamp(limit, offset, 200)
    fetch_count = offset + limit

    symbols: list[dict[str, Any]] = []
    first_runtime: ProjectRuntime | None = None
    total_available: int | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        total_sum = 0
        count_reached_cap = False

        for runtime in selected:
            if first_runtime is None:
                first_runtime = runtime

            # Count query
            count_row = runtime.lexical_store.fetchone(
                """
                SELECT COUNT(*) AS total
                FROM code_chunks_fts
                WHERE project = ? AND file_path = ?
                """,
                (runtime.name, relative_path),
            )
            project_total = count_row["total"] if count_row else 0
            total_sum += project_total
            if project_total >= fetch_count:
                count_reached_cap = True

            # Main query
            rows = runtime.lexical_store.fetchall(
                """
                SELECT
                    symbol_id,
                    symbol_name,
                    qualified_name,
                    symbol_kind,
                    language,
                    start_line,
                    end_line
                FROM code_chunks_fts
                WHERE project = ? AND file_path = ?
                ORDER BY start_line ASC, end_line DESC
                LIMIT ?
                OFFSET ?
                """,
                (runtime.name, relative_path, fetch_count, offset),
            )

            for row in rows:
                if all_projects:
                    symbols.append({**dict(row), "project": runtime.name})
                else:
                    symbols.append(dict(row))

    if not count_reached_cap:
        total_available = total_sum

    page = paginate(symbols, offset, limit)

    if all_projects:
        return json_result({
            "all_projects": True,
            "file_path": relative_path,
            **envelope(page, total_available, symbols=list(page.items)),
        })

    return json_result({
        "project": first_runtime.name,
        "file_path": relative_path,
        **envelope(page, total_available, symbols=list(page.items)),
    })


@mcp.tool(structured_output=False)
def index_status(
    ctx: Context[AppContext],
    project: str | None = None,
) -> str:
    """Report enabled projects, vector counts, lexical counts and index metadata."""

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

        for runtime in selected:
            with runtime.index_lock:
                metadata = load_index_metadata(runtime.index_path)
                vector_count = runtime.vector_store.count()
                lexical_count = runtime.lexical_store.count(runtime.name)
                edge_count = runtime.lexical_store.edge_count(runtime.name)
                unsynced_files = sum(
                    1
                    for digest in runtime.lexical_store.file_states(
                        runtime.name
                    ).values()
                    if not digest
                )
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
            watcher_status = (
                state.watcher.status(runtime.name) if state.watcher else None
            )
            degraded = (
                vector_count != lexical_count
                or unsynced_files > 0
                or metrics["state"] == "error"
                or metrics["last_error"] is not None
                or bool(watcher_status and watcher_status["retrying_files"])
            )

            output.append({
                "project": runtime.name,
                "root": str(runtime.root),
                "index_path": str(runtime.index_path),
                "vector_count": vector_count,
                "lexical_count": lexical_count,
                "edge_count": edge_count,
                "counts_match": vector_count == lexical_count,
                "unsynced_files": unsynced_files,
                "health": "degraded" if degraded else "healthy",
                "metadata": metadata,
                "indexing": metrics,
                "watcher": watcher_status,
            })

    return json_result({
        "project_count": len(output),
        "watcher": state.watcher.status() if state.watcher else None,
        "projects": output,
    })

@mcp.tool(structured_output=False)
def get_service_status(
    ctx: Context[AppContext],
    include_dependencies: bool = True,
) -> str:
    """Report service identity and uptime, per-project index state, and reachability of Ollama and Qdrant."""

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
            info["watcher"] = (
                state.watcher.status(name) if state.watcher else None
            )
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


@mcp.tool(structured_output=False)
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
    return json_result({
        **envelope(
            page, len(matched),
            entries=[diagops.entry_to_dict(entry) for entry in page.items],
        ),
    })


@mcp.tool(structured_output=False)
def search_logs(
    ctx: Context[AppContext],
    query: str,
    regex: bool = False,
    case_sensitive: bool = False,
    level: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> str:
    """Search captured server log messages, paged from the start of the matches."""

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
    return json_result({
        **envelope(
            page, len(matched),
            entries=[diagops.entry_to_dict(entry) for entry in page.items],
        ),
    })


@mcp.tool(structured_output=False)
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
    return json_result({
        "include_warnings": include_warnings,
        "groups": result["groups"],
        **envelope(page, result["count"], errors=list(page.items)),
    })


@mcp.tool(structured_output=False)
def inspect_process(ctx: Context[AppContext]) -> str:
    """Return process statistics for the server process: memory, threads, open file descriptors and CPU time."""

    try:
        return json_result(diagops.process_info())
    except DiagnosticsError as exc:
        return json_result({"error": str(exc)})


@mcp.tool(structured_output=False)
def get_system_resources(ctx: Context[AppContext]) -> str:
    """Return system memory, load and CPU statistics, and disk usage for each project's index directory."""

    state = ctx.request_context.lifespan_context
    with state.lock:
        index_dirs = [
            str(runtime.index_path)
            for runtime in state.projects.values()
        ]
    try:
        return json_result(
            diagops.system_resources(index_dirs=index_dirs)
        )
    except DiagnosticsError as exc:
        return json_result({"error": str(exc)})

@mcp.tool(structured_output=False)
async def git_status(
    ctx: Context[AppContext],
    limit: int = 200,
    offset: int = 0,
    untracked: bool = True,
    project: str | None = None,
) -> str:
    """Show working-tree status: branch, upstream tracking and changed files.

    ``files`` is paged with ``limit``/``offset``; ``total_available`` is the
    number of changed files the working tree reports.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        try:
            result = await asyncio.to_thread(
                gitops.status,
                runtime.root,
                untracked=untracked,
                limit=fetch_count,
                timeout=state.git_timeout,
            )
        except GitError as exc:
            return json_result({"error": str(exc), "project": runtime.name})

    files = result["files"]
    page = paginate(files, offset, limit)
    return json_result({
        "project": runtime.name,
        "branch": result["branch"],
        "upstream": result["upstream"],
        "ahead": result["ahead"],
        "behind": result["behind"],
        "counts": result["counts"],
        **envelope(page, len(files), files=list(page.items)),
    })


@mcp.tool(structured_output=False)
async def git_diff(
    ctx: Context[AppContext],
    file_path: str | None = None,
    staged: bool = False,
    base: str | None = None,
    project: str | None = None,
) -> str:
    """Show a unified diff of the worktree, the index, or against a revision."""

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        try:
            result = await asyncio.to_thread(
                gitops.diff,
                runtime.root,
                file_path=file_path,
                staged=staged,
                base=base,
                timeout=state.git_timeout,
            )
        except GitError as exc:
            return json_result({"error": str(exc), "project": runtime.name})

    return json_result({"project": runtime.name, **result})


@mcp.tool(structured_output=False)
async def git_log(
    ctx: Context[AppContext],
    limit: int = 20,
    offset: int = 0,
    file_path: str | None = None,
    since: str | None = None,
    project: str | None = None,
) -> str:
    """List recent commits, optionally restricted to one file path, paged.

    ``commits`` is paged with ``limit``/``offset`` (newest first);
    ``total_available`` is the number of commits returned by git.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        try:
            result = await asyncio.to_thread(
                gitops.log,
                runtime.root,
                n=fetch_count,
                file_path=file_path,
                since=since,
                timeout=state.git_timeout,
            )
        except GitError as exc:
            return json_result({"error": str(exc), "project": runtime.name})

    commits = result["commits"]
    page = paginate(commits, offset, limit)
    return json_result({
        "project": runtime.name,
        **envelope(page, len(commits), commits=list(page.items)),
    })



@mcp.tool(structured_output=False)
async def git_blame(
    ctx: Context[AppContext],
    file_path: str,
    revision: str = "HEAD",
    start_line: int | None = None,
    end_line: int | None = None,
    limit: int = 200,
    offset: int = 0,
    project: str | None = None,
) -> str:
    """Show per-line commit attribution for a file, collapsed into runs, paged.

    ``runs`` is paged with ``limit``/``offset``; ``total_available`` is the
    number of blame runs returned for the line range.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        try:
            result = await asyncio.to_thread(
                gitops.blame,
                runtime.root,
                file_path=file_path,
                revision=revision,
                start_line=start_line,
                end_line=end_line,
                limit=fetch_count,
                timeout=state.git_timeout,
            )
        except GitError as exc:
            return json_result({"error": str(exc), "project": runtime.name})

    runs = result["runs"]
    page = paginate(runs, offset, limit)
    return json_result({
        "project": runtime.name,
        "path": result["path"],
        "revision": result["revision"],
        **envelope(page, len(runs), runs=list(page.items)),
    })


@mcp.tool(structured_output=False)
async def git_changed_files(
    ctx: Context[AppContext],
    base: str,
    head: str | None = None,
    limit: int = 500,
    offset: int = 0,
    project: str | None = None,
) -> str:
    """List files changed between two revisions, or a revision and the worktree.

    ``files`` is paged with ``limit``/``offset`` (rename-aware);
    ``total_available`` is the number of changed paths git reports.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        try:
            result = await asyncio.to_thread(
                gitops.changed_files,
                runtime.root,
                base=base,
                head=head,
                limit=fetch_count,
                timeout=state.git_timeout,
            )
        except GitError as exc:
            return json_result({"error": str(exc), "project": runtime.name})

    files = result["files"]
    page = paginate(files, offset, limit)
    return json_result({
        "project": runtime.name,
        "base": result["base"],
        "head": result["head"],
        **envelope(page, len(files), files=list(page.items)),
    })


@mcp.tool(structured_output=False)
async def git_commit_summary(
    ctx: Context[AppContext],
    revision: str = "HEAD",
    limit: int = 100,
    offset: int = 0,
    project: str | None = None,
) -> str:
    """Summarize a commit: author, date, message and per-file change statistics.

    ``files`` is paged with ``limit``/``offset``; ``total_available`` is the
    number of files changed in the commit.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        try:
            result = await asyncio.to_thread(
                gitops.commit_summary,
                runtime.root,
                revision=revision,
                max_files=fetch_count,
                timeout=state.git_timeout,
            )
        except GitError as exc:
            return json_result({"error": str(exc), "project": runtime.name})

    files = result["files"]
    page = paginate(files, offset, limit)
    return json_result({
        "project": runtime.name,
        "commit": result["commit"],
        "author": result["author"],
        "email": result["email"],
        "date": result["date"],
        "subject": result["subject"],
        "body": result["body"],
        "files_changed": result["files_changed"],
        "insertions": result["insertions"],
        "deletions": result["deletions"],
        **envelope(page, len(files), files=list(page.items)),
    })


@mcp.tool(structured_output=False)
async def git_branch_context(
    ctx: Context[AppContext],
    limit: int = 20,
    offset: int = 0,
    project: str | None = None,
) -> str:
    """Show current branch, upstream, ahead/behind, all branches and recent commits.

    ``recent_commits`` is paged with ``limit``/``offset`` (newest first);
    ``total_available`` is the number of commits returned by git.
    ``branches`` is the complete local-branch list (not paged).
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        try:
            result = await asyncio.to_thread(
                gitops.branch_context,
                runtime.root,
                limit=fetch_count,
                timeout=state.git_timeout,
            )
        except GitError as exc:
            return json_result({"error": str(exc), "project": runtime.name})

    commits = result["recent_commits"]
    page = paginate(commits, offset, limit)
    return json_result({
        "project": runtime.name,
        "branch": result["branch"],
        "upstream": result["upstream"],
        "ahead": result["ahead"],
        "behind": result["behind"],
        "branches": result["branches"],
        **envelope(page, len(commits), recent_commits=list(page.items)),
    })


@mcp.tool(structured_output=False)
async def generate_conventional_commit_message(
    ctx: Context[AppContext],
    staged: bool = True,
    base: str | None = None,
    project: str | None = None,
) -> str:
    """Draft a Conventional Commits message from the pending changes.

    Asks the Ollama chat model configured under ``commit_message:`` in
    ``indexing.yaml`` to read the diff and write the message; when no
    model is configured, the model is unreachable, or its reply fails
    validation, falls back to a deterministic heuristic over the
    changeset (type from what changed, scope from the common directory,
    description from the per-file actions). ``fallback_reason`` is null
    when the model drafted the message. Summarizes staged changes by
    default; pass staged=False for the worktree or base for a revision.
    Nothing is committed.
    """
    state = ctx.request_context.lifespan_context
    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        try:
            result = await asyncio.to_thread(
                commitmsg.draft,
                runtime.root,
                staged=staged,
                base=base,
                model=state.commit_message_model,
                base_url=state.commit_message_base_url,
                timeout=state.commit_message_timeout,
                max_diff_chars=state.commit_message_max_diff_chars,
                git_timeout=state.git_timeout,
            )
        except GitError as exc:
            return json_result({"error": str(exc), "project": runtime.name})

    return json_result({"project": runtime.name, **result})


async def _execution_call(state: AppContext, project: str | None, fn, **kwargs) -> str:
    """Resolve the project and run a test/build command in a worker thread."""
    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        try:
            result = await asyncio.to_thread(
                fn,
                runtime.root,
                timeout=state.execution_timeout,
                max_output_bytes=state.execution_max_output_bytes,
                **kwargs,
            )
        except ExecutionError as exc:
            return json_result({"error": str(exc), "project": runtime.name})

    return json_result({"project": runtime.name, **result})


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

    Unlike ``_execution_call`` (which returns the tool's full bounded payload),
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
            max_output_bytes=state.execution_max_output_bytes,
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


@mcp.tool(structured_output=False)
async def run_tests(
    ctx: Context[AppContext],
    file_path: str | None = None,
    project: str | None = None,
) -> str:
    """Run the project's test suite, optionally scoped to one test file.

    Detects the runner from the project root (Cargo.toml, go.mod, Python
    project files, package.json, pom.xml or build.gradle) and returns the
    exit code, pass/fail status, duration and bounded stdout/stderr. The
    command runs in the project root and is killed on timeout.
    """

    state = ctx.request_context.lifespan_context
    return await _execution_call(
        state, project, execops.run_tests, file_path=file_path
    )


@mcp.tool(structured_output=False)
async def run_test_for_file(
    ctx: Context[AppContext],
    file_path: str,
    project: str | None = None,
) -> str:
    """Run only the tests for one test file (path relative to the project root)."""

    state = ctx.request_context.lifespan_context
    return await _execution_call(
        state, project, execops.run_tests, file_path=file_path
    )


@mcp.tool(structured_output=False)
async def run_build(
    ctx: Context[AppContext],
    project: str | None = None,
) -> str:
    """Compile/build the project without running its tests.

    Uses the detected runner (cargo check, go build, compileall, npm run
    build, mvn compile or gradle assemble) and reports exit status plus
    bounded compiler output.
    """

    state = ctx.request_context.lifespan_context
    return await _execution_call(state, project, execops.run_build)


@mcp.tool(structured_output=False)
async def get_test_failures(
    ctx: Context[AppContext],
    file_path: str | None = None,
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
    from text output.
    """

    state = ctx.request_context.lifespan_context
    return await _execution_call_paged(
        state, project,
        execops.get_test_failures,
        list_key="failures",
        limit=limit,
        offset=offset,
        total_key="failure_count",
        file_path=file_path,
    )


@mcp.tool(structured_output=False)
async def get_coverage(
    ctx: Context[AppContext],
    file_path: str | None = None,
    limit: int = 100,
    offset: int = 0,
    project: str | None = None,
) -> str:
    """Run the Python test suite under coverage and report per-file coverage.

    Python (pytest) projects only; requires the ``coverage`` package in the
    project's Python environment. ``file_path`` optionally scopes the test run
    to one test file. ``files`` is paged with ``limit``/``offset``; the
    aggregate ``total`` and per-file line percentages plus uncovered line
    ranges are preserved.
    """

    state = ctx.request_context.lifespan_context
    return await _execution_call_paged(
        state, project,
        execops.get_coverage,
        list_key="files",
        limit=limit,
        offset=offset,
        file_path=file_path,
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
    **layer_kwargs,
) -> str:
    """Resolve the project, run a paged read-only filesystem tool.

    Fetches up to ``offset + limit`` items from the backing tool (bounded by
    the tool's own cap), pages the returned list (``list_key``) with the shared
    ``clamp``/``paginate``/``envelope`` helpers and returns the uniform
    pagination envelope alongside the tool's other fields.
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
    extras = {
        key: value for key, value in result.items() if key not in (list_key, "count", "truncated")
    }
    page = paginate(items, offset, limit)
    return json_result(
        {"project": name, **extras, **envelope(page, len(items), **{list_key: list(page.items)})}
    )


@mcp.tool(structured_output=False)
async def list_directory(
    ctx: Context[AppContext],
    path: str = ".",
    recursive: bool = False,
    max_depth: int = 3,
    limit: int = 500,
    offset: int = 0,
    project: str | None = None,
) -> str:
    """List directory contents, optionally recursive with a depth bound.

    ``entries`` is paged with ``limit``/``offset``.
    """

    state = ctx.request_context.lifespan_context
    return await _filesystem_call_paged(
        state,
        project,
        fstools.list_directory,
        list_key="entries",
        limit=limit,
        offset=offset,
        path=path,
        recursive=recursive,
        max_depth=max_depth,
    )


@mcp.tool(structured_output=False)
async def read_file(
    ctx: Context[AppContext],
    path: str,
    start_line: int | None = None,
    end_line: int | None = None,
    project: str | None = None,
) -> str:
    """Read a text file, optionally a 1-based inclusive line range."""

    state = ctx.request_context.lifespan_context
    return await _filesystem_call(
        state,
        project,
        fstools.read_file,
        path=path,
        start_line=start_line,
        end_line=end_line,
    )


@mcp.tool(structured_output=False)
async def read_files(
    ctx: Context[AppContext],
    files: list,
    project: str | None = None,
) -> str:
    """Read several files in one request; each entry is {path, start_line?, end_line?}."""

    state = ctx.request_context.lifespan_context
    return await _filesystem_call(
        state,
        project,
        fstools.read_files,
        files=files,
    )


@mcp.tool(structured_output=False)
async def get_file_info(
    ctx: Context[AppContext],
    path: str,
    project: str | None = None,
) -> str:
    """Size, type, timestamps and word/line/character counts for a file."""

    state = ctx.request_context.lifespan_context
    return await _filesystem_call(state, project, fstools.get_file_info, path=path)


@mcp.tool(structured_output=False)
async def find_files(
    ctx: Context[AppContext],
    pattern: str,
    limit: int = 200,
    offset: int = 0,
    project: str | None = None,
    all_projects: bool = False,
) -> str:
    """Find files matching a glob pattern, skipping excluded directories.

    ``files`` is paged with ``limit``/``offset``. When ``all_projects=True``
    the search runs against every loaded project and ``files`` is the merged
    list (each entry carries a ``project`` field).
    """

    state = ctx.request_context.lifespan_context

    if not all_projects:
        return await _filesystem_call_paged(
            state,
            project,
            fstools.find_files,
            list_key="files",
            limit=limit,
            offset=offset,
            pattern=pattern,
        )

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit
    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects=True)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        runs = [(runtime.name, runtime.root) for runtime in selected]

    files: list[dict[str, Any]] = []
    for name, root in runs:
        try:
            result = await asyncio.to_thread(
                fstools.find_files, root, pattern=pattern, limit=fetch_count
            )
        except fstools.FilesystemError as exc:
            return json_result({"error": str(exc), "project": name})
        for entry in result["files"]:
            files.append({**entry, "project": name})

    page = paginate(files, offset, limit)
    return json_result(
        {
            "all_projects": True,
            "pattern": pattern,
            **envelope(page, len(files), files=list(page.items)),
        }
    )


@mcp.tool(structured_output=False)
async def search_text(
    ctx: Context[AppContext],
    query: str,
    regex: bool = False,
    case_sensitive: bool = False,
    path: str | None = None,
    limit: int = 100,
    offset: int = 0,
    project: str | None = None,
    all_projects: bool = False,
) -> str:
    """Search file lines for a literal string or a validated regular expression.

    ``results`` is paged with ``limit``/``offset``. When ``all_projects=True``
    the search runs against every loaded project and ``results`` is the merged
    list (each entry carries a ``project`` field).
    """

    state = ctx.request_context.lifespan_context

    if not all_projects:
        return await _filesystem_call_paged(
            state,
            project,
            fstools.search_text,
            list_key="results",
            limit=limit,
            offset=offset,
            query=query,
            regex=regex,
            case_sensitive=case_sensitive,
            path=path,
        )

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit
    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects=True)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        runs = [(runtime.name, runtime.root) for runtime in selected]

    results: list[dict[str, Any]] = []
    for name, root in runs:
        try:
            result = await asyncio.to_thread(
                fstools.search_text,
                root,
                query=query,
                regex=regex,
                case_sensitive=case_sensitive,
                path=path,
                limit=fetch_count,
            )
        except fstools.FilesystemError as exc:
            return json_result({"error": str(exc), "project": name})
        for entry in result["results"]:
            results.append({**entry, "project": name})

    page = paginate(results, offset, limit)
    return json_result(
        {
            "all_projects": True,
            "query": query,
            "regex": regex,
            **envelope(page, len(results), results=list(page.items)),
        }
    )


@mcp.tool(structured_output=False)
async def get_directory_tree(
    ctx: Context[AppContext],
    path: str = ".",
    max_depth: int = 3,
    max_entries: int = 500,
    project: str | None = None,
    all_projects: bool = False,
) -> str:
    """A bounded nested directory tree, skipping excluded directories.

    When ``all_projects=True`` the tree is built for every loaded project and
    returned as a ``projects`` list (each entry carries the project name and
    its own tree).
    """

    state = ctx.request_context.lifespan_context

    if not all_projects:
        return await _filesystem_call(
            state,
            project,
            fstools.get_directory_tree,
            path=path,
            max_depth=max_depth,
            max_entries=max_entries,
        )

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects=True)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        runs = [(runtime.name, runtime.root) for runtime in selected]

    projects: list[dict[str, Any]] = []

    for name, root in runs:
        try:
            result = await asyncio.to_thread(
                fstools.get_directory_tree,
                root,
                path=path,
                max_depth=max_depth,
                max_entries=max_entries,
            )
        except fstools.FilesystemError as exc:
            return json_result({"error": str(exc), "project": name})
        projects.append({**result, "project": name})

    return json_result({
        "all_projects": True,
        "path": path,
        "projects": projects,
        "count": len(projects),
    })


@mcp.tool(structured_output=False)
async def file_exists(
    ctx: Context[AppContext],
    path: str,
    project: str | None = None,
) -> str:
    """Check whether a path exists inside the project root."""

    state = ctx.request_context.lifespan_context
    return await _filesystem_call(state, project, fstools.file_exists, path=path)


@mcp.tool(structured_output=False)
async def get_project_roots(
    ctx: Context[AppContext],
) -> str:
    """List configured projects with their source roots and load state."""

    state = ctx.request_context.lifespan_context

    with state.lock:
        configured = {
            name: dict(config or {}) for name, config in state.configured_projects.items()
        }
        loaded = set(state.projects)

    roots = fstools.project_roots(configured, loaded)
    return json_result({"project_count": len(roots), "projects": roots})


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[
            "192.168.1.28:8000",
            "localhost:8000",
            "127.0.0.1:8000",
        ],
        allowed_origins=[],
    )

    mcp.run(
        transport="streamable-http",
        host="0.0.0.0",
        port=8000,
        streamable_http_path="/mcp",
        transport_security=transport_security,
    )

if __name__ == "__main__":
    main()