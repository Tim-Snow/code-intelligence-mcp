from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import sys
if __name__ == "__main__":
    sys.modules.setdefault("code_intelligence.server", sys.modules["__main__"])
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
from code_intelligence import database as databaseops
from code_intelligence.database import DatabaseError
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
    db_timeout: int = databaseops.DEFAULT_TIMEOUT
    db_max_query_rows: int = databaseops.DEFAULT_MAX_QUERY_ROWS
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

    database_settings = indexing.get("database") or {}
    db_timeout = int(database_settings.get("timeout", databaseops.DEFAULT_TIMEOUT))
    db_max_query_rows = int(
        database_settings.get("max_query_rows", databaseops.DEFAULT_MAX_QUERY_ROWS)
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
            db_timeout=db_timeout,
            db_max_query_rows=db_max_query_rows,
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


def _parse_kinds(kinds: str | None) -> set[str] | None:
    """Parse a comma-separated kinds argument into a set, or None."""
    if not kinds:
        return None
    parsed = {part.strip() for part in kinds.split(",") if part.strip()}
    return parsed or None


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

    Unlike ``_execution_call`` (which returns the tool's full payload),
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
    total_key: str | None = None,
    **layer_kwargs,
) -> str:
    """Resolve the project, run a paged read-only filesystem tool.

    Fetches up to ``offset + limit`` items from the backing tool (bounded by
    the tool's own cap), pages the returned list (``list_key``) with the shared
    ``clamp``/``paginate``/``envelope`` helpers and returns the uniform
    pagination envelope alongside the tool's other fields.

    ``total_key`` names a result field holding the exact item count (e.g.
    ``total``); when it is omitted or absent from the result,
    ``total_available`` falls back to the fetched list length only if the op
    reports no truncation, otherwise it is ``None`` (and ``truncated`` is
    derived from the page being full). Never ``len()`` of a truncated list.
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
    if total_key is not None and total_key in result:
        total_available = result[total_key]
    else:
        total_available = len(items) if not result.get("truncated") else None
    extras = {
        key: value for key, value in result.items() if key not in (list_key, "count", "truncated")
    }
    page = paginate(items, offset, limit)
    return json_result(
        {"project": name, **extras, **envelope(page, total_available, **{list_key: list(page.items)})}
    )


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


# Re-export the tool handlers (now living in code_intelligence.tools)
# so existing `server.<name>` references and test patches keep working.
from code_intelligence.tools.search import (
    search_code,
    search_docs,
    get_readme,
    get_config,
    get_doc_config,
    search_adrs,
    explain_architecture,
    find_related_decisions,
    list_docs,
    find_symbol,
    query_symbol_edges,
    get_file_structure,
    get_symbol,
)

from code_intelligence.tools.filesystem import (
    list_directory,
    read_file,
    read_files,
    get_file_info,
    find_files,
    search_text,
    get_directory_tree,
    file_exists,
    get_project_roots,
    append_file,
)

from code_intelligence.tools.git import (
    git_status,
    git_diff,
    git_log,
    git_blame,
    git_changed_files,
    git_commit_summary,
    git_branch_context,
    generate_conventional_commit_message,
)

from code_intelligence.tools.database import (
    db_list_databases,
    db_inspect_schema,
    db_relationships,
    db_migrations,
    db_search_sql,
    db_query,
    db_explain,
)

from code_intelligence.tools.diagnostics import (
    index_status,
    get_service_status,
    get_recent_logs,
    search_logs,
    get_application_errors,
    inspect_process,
    get_system_resources,
    run_tests,
    run_test_for_file,
    run_build,
    get_test_failures,
    get_coverage,
)

from code_intelligence.tools.graph import (
    data_flow,
    dataflow_trace,
    graph_summary,
    explain_module,
    entry_points,
    hotspots,
    call_cycles,
    impact,
    trace_symbol,
    callers,
    callees,
    references_in,
    references_out,
    importees,
    importers,
)

if __name__ == "__main__":
    main()
