"""Application state shared by the MCP server and its tool handlers.

Holds the per-project runtime, the application context and project
resolution helpers. Deliberately free of MCP wiring so ``server`` stays a
thin entrypoint and the ``tools`` package never imports from it.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from code_intelligence import commit_message as cmops
from code_intelligence import database as databaseops
from code_intelligence import diagnostics as diagops
from code_intelligence import execution as execops
from code_intelligence import filesystem_tools as fstools
from code_intelligence import git as gitops
from code_intelligence.constants import DEFAULT_QDRANT_URL
from code_intelligence.embedding import OllamaEmbedder
from code_intelligence.retrieval.hybrid import HybridRetriever
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.storage.memory import MemoryStore
from code_intelligence.storage.qdrant import CodeVectorStore
from code_intelligence.watcher import ProjectWatcher


@dataclass
class ProjectRuntime:
    name: str
    root: Path
    index_path: Path
    vector_store: CodeVectorStore
    lexical_store: LexicalStore
    memory_store: MemoryStore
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


@dataclass
class AppContext:
    projects: dict[str, ProjectRuntime]
    embedder: OllamaEmbedder
    lock: threading.RLock
    configured_projects: dict[str, dict] = field(default_factory=dict)
    watcher: ProjectWatcher | None = None
    lexical_weight: float = 1.0
    git_timeout: int = gitops.DEFAULT_TIMEOUT
    git_write_enabled: bool = False
    execution_timeout: int = execops.DEFAULT_TIMEOUT
    db_timeout: int = databaseops.DEFAULT_TIMEOUT
    db_max_query_rows: int = databaseops.DEFAULT_MAX_QUERY_ROWS
    db_max_scan_files: int = databaseops.MAX_SCAN_FILES
    filesystem_max_scan_files: int = fstools.MAX_SCAN_FILES
    commit_message_model: str | None = None
    commit_message_base_url: str = cmops.DEFAULT_BASE_URL
    commit_message_timeout: float = cmops.DEFAULT_TIMEOUT
    commit_message_max_diff_chars: int = cmops.DEFAULT_MAX_DIFF_CHARS
    # Runtime diagnostics
    log_buffer: "diagops.RingBufferLogHandler | None" = None
    service_started_at: str = ""
    service_started_wall: float = 0.0
    qdrant_url: str = DEFAULT_QDRANT_URL
    diagnostics_max_log_entries: int = diagops.DEFAULT_MAX_LOG_ENTRIES
    diagnostics_max_log_message_chars: int = diagops.DEFAULT_MAX_LOG_MESSAGE_CHARS
    diagnostics_capture_level: str = "DEBUG"
    # Whole-project reconciliation queue (set by the application lifespan).
    indexer: Any = None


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


def _parse_kinds(kinds: str | None) -> set[str] | None:
    """Parse a comma-separated kinds argument into a set, or None."""
    if not kinds:
        return None
    parsed = {part.strip() for part in kinds.split(",") if part.strip()}
    return parsed or None
