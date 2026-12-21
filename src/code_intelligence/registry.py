"""Project registration, configuration reconciliation and lifespan.

Owns the initialization sequence for project runtimes (validate config,
prepare the index directory, open the stores, build the retriever, register
the runtime and watcher), the ``projects.yaml`` reconciler and the MCP
application lifespan. Application state lives in :mod:`code_intelligence.app`.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator

import yaml
from mcp.server import MCPServer

from code_intelligence.app import AppContext, ProjectRuntime
from code_intelligence.background_indexing import BackgroundIndexer
from code_intelligence import commit_message as cmops
from code_intelligence import database as databaseops
from code_intelligence import diagnostics as diagops
from code_intelligence import execution as execops
from code_intelligence import filesystem_tools as fstools
from code_intelligence import git as gitops
from code_intelligence.constants import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_QDRANT_TIMEOUT,
    DEFAULT_QDRANT_URL,
    resolve_index_path,
)
from code_intelligence.discovery import validate_excluded_dirs
from code_intelligence.embedding import OllamaEmbedder
from code_intelligence.question_maintainer import QuestionMaintainer
from code_intelligence.retrieval.hybrid import HybridRetriever
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.storage.memory import MemoryStore
from code_intelligence.storage.metadata import load_index_metadata
from code_intelligence.storage.qdrant import (
    CodeVectorStore,
    collection_name_for,
)
from code_intelligence.watcher import ProjectWatcher


BASE_DIR = Path(__file__).resolve().parents[2]
PROJECTS_CONFIG = BASE_DIR / "config" / "projects.yaml"
INDEXING_CONFIG = BASE_DIR / "config" / "indexing.yaml"

DEFAULT_REPAIR_INTERVAL_SECONDS = 300.0

logger = logging.getLogger("code-intelligence")

def initialize_project_index(
    name: str,
    config: dict,
    embedder: OllamaEmbedder,
    dimensions: int,
    qdrant_url: str,
    qdrant_timeout: int,
) -> ProjectRuntime:
    root = Path(config["path"]).resolve()
    index_path = resolve_index_path(name, config)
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

    try:
        memory_store = MemoryStore(index_path / "memory.db")
    except Exception:
        lexical_store.close()
        vector_store.close()
        raise

    runtime = ProjectRuntime(
        name=name,
        root=root,
        index_path=index_path,
        vector_store=vector_store,
        lexical_store=lexical_store,
        memory_store=memory_store,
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


def _project_paths(name: str, config: dict) -> tuple[str, str]:
    return (
        str(Path(config["path"]).resolve()),
        str(resolve_index_path(name, config)),
    )


def _close_project_runtime(runtime: ProjectRuntime):
    try:
        runtime.memory_store.close()
    finally:
        try:
            runtime.lexical_store.close()
        finally:
            runtime.vector_store.close()


def _reset_generated_index(index_path: Path):
    """Remove only known generated index artifacts before a project rename.

    The agent memory scratchpad is also reset: a rename is treated as
    removal of the old project name plus addition of the new one, so its
    notes belong to the removed name.
    """
    for filename in (
        "lexical.db",
        "lexical.db-wal",
        "lexical.db-shm",
        "lexical.db-journal",
        "memory.db",
        "memory.db-wal",
        "memory.db-shm",
        "memory.db-journal",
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
        new_index_path = resolve_index_path(new_name, configured_projects[new_name])
        renamed_from = [
            old_name for old_name in removed_names
            if resolve_index_path(old_name, previous[old_name]) == new_index_path
        ]
        if renamed_from:
            other_owners = [
                name for name, config in configured_projects.items()
                if name != new_name
                and resolve_index_path(name, config) == new_index_path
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
        old_paths = _project_paths(name, old_config)
        new_paths = _project_paths(name, new_config)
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

async def run_periodic_consistency_repair(
    state: AppContext,
    indexer: BackgroundIndexer,
    interval_seconds: float,
    stop_event: asyncio.Event,
):
    """Periodically re-run reconciliation for every loaded project.

    Bounds the window in which a cross-store interruption (an update that
    reached only one store, or a stopped reconcile job) stays visible to
    searches until the next restart or manual command. Reconciliation is
    hash-based, so an unchanged project costs only a comparison. Jobs
    already in flight are reused, and the whole-project reconcile takes the
    project lock exclusively, so watcher single-file updates defer while a
    repair runs.
    """
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
        except asyncio.TimeoutError:
            pass
        if stop_event.is_set():
            break

        with state.lock:
            jobs = [(name, runtime) for name, runtime in state.projects.items()]

        for name, runtime in jobs:
            if stop_event.is_set():
                break
            indexer.submit(name, runtime, state.embedder)
        logger.debug(
            "Periodic consistency repair queued for %d project(s)", len(jobs)
        )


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
    qdrant_url = qdrant_config.get("url", DEFAULT_QDRANT_URL)
    qdrant_timeout = int(qdrant_config.get("timeout", DEFAULT_QDRANT_TIMEOUT))

    git_settings = indexing.get("git") or {}
    git_timeout = int(git_settings.get("timeout", gitops.DEFAULT_TIMEOUT))
    git_write_enabled = bool(
        (git_settings.get("write") or {}).get("enabled", False)
    )

    execution_settings = indexing.get("execution") or {}
    execution_timeout = int(
        execution_settings.get("timeout", execops.DEFAULT_TIMEOUT)
    )

    database_settings = indexing.get("database") or {}
    db_timeout = int(database_settings.get("timeout", databaseops.DEFAULT_TIMEOUT))
    db_max_query_rows = int(
        database_settings.get("max_query_rows", databaseops.DEFAULT_MAX_QUERY_ROWS)
    )
    db_max_scan_files = int(
        database_settings.get("max_scan_files", databaseops.MAX_SCAN_FILES)
    )

    filesystem_settings = indexing.get("filesystem") or {}
    filesystem_max_scan_files = int(
        filesystem_settings.get("max_scan_files", fstools.MAX_SCAN_FILES)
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
            "base_url",
            indexing_config.get("base_url", DEFAULT_OLLAMA_BASE_URL),
        )
    )
    commit_message_timeout = float(
        commit_message_settings.get("timeout", cmops.DEFAULT_TIMEOUT)
    )
    commit_message_max_diff_chars = int(
        commit_message_settings.get(
            "max_diff_chars", cmops.DEFAULT_MAX_DIFF_CHARS
        )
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

    # Periodic cross-store repair: bounds how long an interrupted
    # Qdrant/SQLite update stays inconsistent without a restart.
    consistency_settings = indexing.get("consistency") or {}
    repair_interval = float(
        consistency_settings.get(
            "repair_interval_seconds", DEFAULT_REPAIR_INTERVAL_SECONDS
        )
    )
    repair_task = None
    repair_stop_event = asyncio.Event()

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
            indexer=indexer,
            lexical_weight=float(
                (indexing.get("retrieval") or {}).get("lexical_weight", 1.0)
            ),
            git_timeout=git_timeout,
            git_write_enabled=git_write_enabled,
            execution_timeout=execution_timeout,
            db_timeout=db_timeout,
            db_max_query_rows=db_max_query_rows,
            db_max_scan_files=db_max_scan_files,
            filesystem_max_scan_files=filesystem_max_scan_files,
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

        if repair_interval > 0:
            repair_task = asyncio.create_task(
                run_periodic_consistency_repair(
                    state, indexer, repair_interval, repair_stop_event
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

        # No repair job may be queued after the indexer shuts down.
        repair_stop_event.set()
        if repair_task is not None:
            await repair_task

        # No reconciliation job may still be writing the stores before they
        # are closed.
        indexer.shutdown(timeout=10)

        for project in projects.values():
            project.memory_store.close()
            project.lexical_store.close()
            project.vector_store.close()

        embedding.close()

        logger.info("Code intelligence server stopped.")

        logging.getLogger("code-intelligence").removeHandler(log_buffer)