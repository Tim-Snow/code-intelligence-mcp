
from __future__ import annotations

import asyncio
import logging
import threading
import time

from pathlib import Path
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from code_intelligence.discovery import (
    EXCLUDED_DIRS,
    LANGUAGES,
    discover_file,
)
from code_intelligence.indexing import index_file


logger = logging.getLogger("code-intelligence.watcher")

DEBOUNCE_SECONDS = 1.0


class ProjectEventHandler(FileSystemEventHandler):
    def __init__(self, project_name: str, root: Path, enqueue):
        self.project_name = project_name
        self.root = root
        self.enqueue = enqueue

    def on_created(self, event: FileSystemEvent):
        if not event.is_directory:
            self.enqueue(self.project_name, Path(event.src_path))

    def on_modified(self, event: FileSystemEvent):
        if not event.is_directory:
            self.enqueue(self.project_name, Path(event.src_path))

    def on_deleted(self, event: FileSystemEvent):
        if not event.is_directory:
            self.enqueue(self.project_name, Path(event.src_path))

    def on_moved(self, event):
        if event.is_directory:
            return

        self.enqueue(self.project_name, Path(event.src_path))
        self.enqueue(self.project_name, Path(event.dest_path))


class ProjectWatcher:
    def __init__(self, state):
        self.state = state
        self.observer = Observer()
        self.pending: dict[tuple[str, str], float] = {}
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.watched_projects: set[str] = set()

    def start(self):
        for name in self.state.projects:
            self.add_project(name)

        self.observer.start()
        logger.info("Automatic code indexing watcher started.")
        
    def add_project(self, project_name: str):
        if project_name in self.watched_projects:
            return

        project = self.state.projects[project_name]

        handler = ProjectEventHandler(
            project_name,
            project.root,
            self.enqueue,
        )

        self.observer.schedule(
            handler,
            str(project.root),
            recursive=True,
        )

        self.watched_projects.add(project_name)

        logger.info(
            "Now watching project: %s (%s)",
            project_name,
            project.root,
        )

    def enqueue(self, project_name: str, path: Path):
        project = self.state.projects.get(project_name)
        if project is None:
            return

        try:
            relative = path.absolute().relative_to(project.root)
        except ValueError:
            return

        key = (project_name, relative.as_posix())

        with self.lock:
            self.pending[key] = time.monotonic()

    async def run(self):
        while not self.stop_event.is_set():
            now = time.monotonic()
            ready = []

            with self.lock:
                for key, event_time in list(self.pending.items()):
                    if now - event_time >= DEBOUNCE_SECONDS:
                        ready.append(key)
                        del self.pending[key]

            for project_name, relative_path in ready:
                try:
                    self._process_file(project_name, relative_path)
                except Exception:
                    logger.exception(
                        "Automatic indexing failed for %s:%s",
                        project_name,
                        relative_path,
                    )

            await asyncio.sleep(0.2)

    def _process_file(self, project_name: str, relative_path: str):
        project = self.state.projects[project_name]
        path = project.root / relative_path
        
        relative = Path(relative_path)

        if relative.suffix.lower() not in LANGUAGES:
            return

        if any(part in EXCLUDED_DIRS for part in relative.parts[:-1]):
            return

        with self.state.lock:
            source_file = discover_file(project.root, path)

            if source_file is None:
                if path.exists() and not path.is_symlink():
                    # Unsupported or oversized file: leave existing
                    # index entries untouched.
                    return

                project.vector_store.delete_file(
                    project_name,
                    relative_path,
                )
                project.lexical_store.delete_file(
                    project_name,
                    relative_path,
                )

                logger.info(
                    "Removed deleted file from index: %s:%s",
                    project_name,
                    relative_path,
                )
                return

            try:
                count = index_file(
                    project=project_name,
                    file_path=source_file.path,
                    relative_path=source_file.relative_path,
                    language=source_file.language,
                    embedder=self.state.embedder,
                    vector_store=project.vector_store,
                    lexical_store=project.lexical_store,
                )
            except (FileNotFoundError, PermissionError, OSError):
                logger.warning(
                    "File changed or became unavailable during indexing; "
                    "will retry: %s:%s",
                    project_name,
                    relative_path,
                )
                self.enqueue(project_name, path)
                return

            logger.info(
                "Automatically indexed %s:%s (%d chunks)",
                project_name,
                relative_path,
                count,
            )

    def stop(self):
        self.stop_event.set()
        self.observer.stop()
        self.observer.join()

        logger.info("Automatic code indexing watcher stopped.")
