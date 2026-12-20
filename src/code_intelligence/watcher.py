from __future__ import annotations

import asyncio
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from code_intelligence.discovery import (
    ALL_LANGUAGES,
    EXCLUDED_DIRS,
    discover_file,
    discover_files,
)
from code_intelligence.indexing import index_file, remove_file
from code_intelligence.locking import IndexBusy, project_lock
from code_intelligence.storage.manifest import file_hash


logger = logging.getLogger("code-intelligence.watcher")

DEBOUNCE_SECONDS = 1.0
MAX_INDEX_WORKERS = 4
MAX_RETRIES = 5


class ProjectEventHandler(FileSystemEventHandler):
    def __init__(self, project_name: str, enqueue):
        self.project_name = project_name
        self.enqueue = enqueue

    # Directory events are enqueued too: moving or deleting a directory
    # does not necessarily produce an event for each file inside it.
    def on_created(self, event: FileSystemEvent):
        self.enqueue(self.project_name, Path(event.src_path))

    def on_modified(self, event: FileSystemEvent):
        # Directory modifications only reflect changes to their entries,
        # which arrive as their own events.
        if not event.is_directory:
            self.enqueue(self.project_name, Path(event.src_path))

    def on_deleted(self, event: FileSystemEvent):
        self.enqueue(self.project_name, Path(event.src_path))

    def on_moved(self, event):
        self.enqueue(self.project_name, Path(event.src_path))
        self.enqueue(self.project_name, Path(event.dest_path))


class ProjectWatcher:
    """Debounce filesystem events and index files on parser-owning workers.

    Each worker lazily creates its own Tree-sitter Pack and parsers via
    ``parsing.get_language_parser``. Work is bounded by the executor size;
    per-file locks prevent overlapping replacements of the same file.
    """

    def __init__(self, state, max_workers: int = MAX_INDEX_WORKERS):
        self.state = state
        self.observer = Observer()
        self.pending: dict[tuple[str, str], float] = {}
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.watched_projects: set[str] = set()
        self.watches = {}
        self.max_workers = max_workers
        self.executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="code-index",
        )
        self.tasks: dict[asyncio.Task, str] = {}
        self.tasks_lock = threading.Lock()
        # Fixed striped locks avoid retaining one lock for every path ever
        # observed while still serializing identical project/file keys.
        self.file_locks = [threading.Lock() for _ in range(256)]
        self.retry_attempts: dict[tuple[str, str], int] = {}

    def start(self):
        for name in list(self.state.projects):
            self.add_project(name)

        self.observer.start()
        logger.info(
            "Automatic code indexing watcher started (%d workers).",
            self.max_workers,
        )

    def add_project(self, project_name: str):
        with self.lock:
            if project_name in self.watched_projects:
                return

        with self.state.lock:
            project = self.state.projects.get(project_name)
        if project is None:
            return

        handler = ProjectEventHandler(project_name, self.enqueue)
        with self.lock:
            self.watched_projects.add(project_name)
        try:
            watch = self.observer.schedule(
                handler,
                str(project.root),
                recursive=True,
            )
        except Exception:
            with self.lock:
                self.watched_projects.discard(project_name)
            raise
        self.watches[project_name] = watch

        logger.info(
            "Now watching project: %s (%s)",
            project_name,
            project.root,
        )

        # Catch changes made between startup reconciliation and this watch.
        self.enqueue(project_name, project.root)

    async def remove_project(self, project_name: str):
        with self.lock:
            self.watched_projects.discard(project_name)
        watch = self.watches.pop(project_name, None)
        if watch is not None and self.observer.is_alive():
            self.observer.unschedule(watch)

        with self.lock:
            for key in [key for key in self.pending if key[0] == project_name]:
                self.pending.pop(key, None)
                self.retry_attempts.pop(key, None)

        await self.wait_for_project(project_name)
        # A task that was already in flight may have scheduled a retry
        # after the first pending-event cleanup.
        with self.lock:
            for key in [key for key in self.pending if key[0] == project_name]:
                self.pending.pop(key, None)
                self.retry_attempts.pop(key, None)

    async def wait_for_project(self, project_name: str):
        with self.tasks_lock:
            tasks = [
                task for task, name in list(self.tasks.items())
                if name == project_name
            ]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def enqueue(self, project_name: str, path: Path):
        if self.stop_event.is_set():
            return
        with self.lock:
            if project_name not in self.watched_projects:
                return

        with self.state.lock:
            project = self.state.projects.get(project_name)
        if project is None:
            return

        try:
            relative = path.absolute().relative_to(project.root)
        except ValueError:
            return

        if self._is_churn_under_excluded_dir(project, project_name, relative):
            return

        key = (project_name, relative.as_posix())
        with self.lock:
            if project_name not in self.watched_projects:
                return
            self.pending[key] = time.monotonic()
            self.retry_attempts.pop(key, None)

    def _is_churn_under_excluded_dir(
        self, project, project_name: str, relative: Path
    ) -> bool:
        """True for events under an excluded directory with no index records.

        The server watches trees it never indexes: its own index directory
        (Qdrant storage churns continuously) and dependency trees such as
        ``.venv``. Without this filter those events flood the pending queue
        and delay real file events behind them, so renames and deletions
        stay cited by stale index reads for minutes. Excluded prefixes that
        still hold index records (e.g. after an ``excluded_dirs`` change)
        keep flowing so stale records are reconciled away.
        """
        excluded = EXCLUDED_DIRS | project.excluded_dirs
        parts = relative.parts[:-1]
        for depth, part in enumerate(parts):
            if part in excluded:
                prefix = "/".join(parts[: depth + 1]) + "/"
                return not project.lexical_store.has_records_under(
                    project_name, prefix
                )
        return False

    def _file_lock(self, key: tuple[str, str]) -> threading.Lock:
        return self.file_locks[hash(key) % len(self.file_locks)]

    def _record_success(self, project_name: str, chunks: int):
        with self.state.lock:
            project = self.state.projects.get(project_name)
        if project is None:
            return

        with project.metrics_lock:
            project.last_indexed_at = datetime.now(timezone.utc).isoformat()
            project.last_error = None
            project.indexed_files_total += 1
            project.indexed_chunks_total += chunks

    def _record_failure(self, project_name: str, error: Exception):
        with self.state.lock:
            project = self.state.projects.get(project_name)
        if project is None:
            return

        with project.metrics_lock:
            project.last_error = f"{type(error).__name__}: {error}"
            project.failed_files_total += 1

    def _schedule_retry(self, key: tuple[str, str]):
        with self.lock:
            attempts = self.retry_attempts.get(key, 0) + 1
            self.retry_attempts[key] = attempts
            if attempts > MAX_RETRIES or self.stop_event.is_set():
                self.retry_attempts.pop(key, None)
                logger.error(
                    "Giving up after %d indexing retries for %s:%s",
                    MAX_RETRIES,
                    key[0],
                    key[1],
                )
                return

            delay = min(30.0, 2 ** (attempts - 1))
            self.pending[key] = time.monotonic() + delay - DEBOUNCE_SECONDS

        logger.warning(
            "Retrying indexing for %s:%s in %.1fs (attempt %d/%d)",
            key[0],
            key[1],
            delay,
            attempts,
            MAX_RETRIES,
        )

    async def _dispatch(self, loop, key: tuple[str, str]):
        try:
            await loop.run_in_executor(
                self.executor,
                self._process_file,
                key[0],
                key[1],
            )
            with self.lock:
                self.retry_attempts.pop(key, None)
        except IndexBusy:
            # Another process is indexing this project. Try again later
            # without using up the retry budget or blocking a worker.
            with self.lock:
                if key[0] in self.watched_projects:
                    self.pending.setdefault(key, time.monotonic())
        except Exception as exc:
            logger.exception(
                "Automatic indexing failed for %s:%s",
                key[0],
                key[1],
            )
            self._record_failure(key[0], exc)
            self._schedule_retry(key)

    async def run(self):
        loop = asyncio.get_running_loop()
        try:
            while not self.stop_event.is_set():
                now = time.monotonic()
                ready = []
                with self.tasks_lock:
                    available = max(0, self.max_workers - len(self.tasks))

                with self.lock:
                    if available:
                        for key, event_time in list(self.pending.items()):
                            if now - event_time >= DEBOUNCE_SECONDS:
                                ready.append(key)
                                del self.pending[key]
                                if len(ready) >= available:
                                    break

                for key in ready:
                    task = asyncio.create_task(self._dispatch(loop, key))
                    with self.tasks_lock:
                        self.tasks[task] = key[0]
                    task.add_done_callback(self._task_done)

                await asyncio.sleep(0.2)
        except Exception:
            # Without this, the task exception is only reported by asyncio
            # on shutdown (or never, if the task is garbage collected), and
            # the pending queue silently stops draining.
            logger.exception(
                "Watcher event loop crashed; pending events will stop draining."
            )
            raise
        finally:
            if self.tasks:
                await asyncio.gather(*list(self.tasks), return_exceptions=True)
            self.executor.shutdown(wait=True)

    def _task_done(self, task: asyncio.Task):
        with self.tasks_lock:
            self.tasks.pop(task, None)

    def _process_file(self, project_name: str, relative_path: str):
        key = (project_name, relative_path)
        with self._file_lock(key):
            with self.state.lock:
                project = self.state.projects.get(project_name)
            if project is None:
                return

            path = project.root / relative_path
            relative = Path(relative_path)

            excluded = EXCLUDED_DIRS | project.excluded_dirs
            if any(part in excluded for part in relative.parts[:-1]):
                # File is under an excluded directory: _update_file will
                # call discover_file (returns None here) and remove any
                # stale index records if the file was previously indexed.
                with project_lock(
                    project.index_path, exclusive=False, blocking=False
                ):
                    self._update_file(project_name, project, relative_path)
                return

            if path.is_dir() and not path.is_symlink():
                self._enqueue_tree(project_name, project, relative_path)
                return

            if not path.exists():
                # This may have been a directory with indexed files.
                self._enqueue_tree(project_name, project, relative_path)

            if relative.suffix.lower() not in ALL_LANGUAGES:
                return

            with project_lock(
                project.index_path, exclusive=False, blocking=False
            ):
                self._update_file(project_name, project, relative_path)

    def _enqueue_tree(self, project_name: str, project, directory: str):
        """Queue files under a directory whose index may be out of date."""
        prefix = "" if directory == "." else f"{directory}/"
        excluded = EXCLUDED_DIRS | project.excluded_dirs
        states = project.lexical_store.file_states(project_name)

        if any(part in excluded for part in directory.split("/")):
            # An excluded ancestor is never indexed, but files indexed
            # underneath it (e.g. after a config change) must be reconciled
            # away.
            for indexed in sorted(states):
                if indexed.startswith(prefix):
                    self.enqueue(project_name, project.root / indexed)
            return

        on_disk = {}
        path = project.root / directory
        if path.is_dir():
            for source_file in discover_files(path, excluded):
                on_disk[prefix + source_file.relative_path] = source_file.path

        candidates = {
            indexed for indexed in states
            if indexed.startswith(prefix) and indexed not in on_disk
        }
        for relative_path, file_path in on_disk.items():
            try:
                if states.get(relative_path) != file_hash(file_path):
                    candidates.add(relative_path)
            except OSError:
                candidates.add(relative_path)

        for relative_path in candidates:
            self.enqueue(project_name, project.root / relative_path)

    def _update_file(self, project_name: str, project, relative_path: str):
        path = project.root / relative_path
        source_file = discover_file(project.root, path, project.excluded_dirs)
        known_hash = project.lexical_store.file_hash(
            project_name, relative_path
        )

        if source_file is None:
            # Deleted, or no longer indexable (oversized, now a symlink).
            # Never-indexed files (e.g. anything under .git) have no records
            # to remove; skipping also avoids removal churn from internal
            # directory rewrites such as git commits.
            if known_hash is None:
                return

            remove_file(
                project_name,
                relative_path,
                project.vector_store,
                project.lexical_store,
                commit_lock=project.index_lock,
            )
            logger.info(
                "Removed file from index: %s:%s",
                project_name,
                relative_path,
            )
            self._record_success(project_name, 0)
            return

        # Touch events, or another process already indexed this content.
        if known_hash and known_hash == file_hash(source_file.path):
            return

        count = index_file(
            project=project_name,
            file_path=source_file.path,
            relative_path=source_file.relative_path,
            language=source_file.language,
            embedder=self.state.embedder,
            vector_store=project.vector_store,
            lexical_store=project.lexical_store,
            commit_lock=project.index_lock,
        )

        logger.info(
            "Automatically indexed %s:%s (%d chunks)",
            project_name,
            relative_path,
            count,
        )
        self._record_success(project_name, count)

    def status(self, project_name: str | None = None) -> dict:
        with self.lock:
            pending = [key for key in self.pending if project_name is None or key[0] == project_name]
            retrying = [key for key in self.retry_attempts if project_name is None or key[0] == project_name]
        with self.tasks_lock:
            in_flight = [
                name for name in self.tasks.values()
                if project_name is None or name == project_name
            ]
        return {
            "pending_events": len(pending),
            "retrying_files": len(retrying),
            "in_flight_files": len(in_flight),
            "workers": self.max_workers,
        }

    def stop(self):
        self.stop_event.set()
        self.observer.stop()
        if self.observer.is_alive():
            self.observer.join()
        logger.info("Automatic code indexing watcher stopped.")
