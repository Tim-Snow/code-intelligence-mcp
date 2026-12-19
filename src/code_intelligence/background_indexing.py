"""Run whole-project reconciliation off the event loop.

The MCP server accepts connections as soon as a project's stores are open;
initial or changed-file indexing then proceeds on a bounded worker pool.
Projects reconcile one at a time so the shared embedder and local model are
not saturated and watcher jobs stay responsive.

Reconciliation is resumable: files aborted mid-index remain pending in
``file_state`` and are repaired by the next reconciliation.
"""

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from code_intelligence.locking import project_lock
from code_intelligence.reconcile import IndexingStopped, reconcile_project


logger = logging.getLogger("code-intelligence.indexer")


@dataclass
class _Job:
    future: Future | None = None
    stop: threading.Event = field(default_factory=threading.Event)


class BackgroundIndexer:
    """Bounded pool that reconciles projects in worker threads."""

    def __init__(self, max_workers: int = 1):
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="index-worker"
        )
        self._shutdown = threading.Event()
        self._lock = threading.Lock()
        self._jobs: dict[str, _Job] = {}

    def submit(self, name: str, runtime, embedder) -> Future:
        """Queue a reconciliation for one project.

        A job that is already queued or running is reused instead of
        stacking duplicates; reconciliation is hash-based, so a later run
        after real source changes is cheap if nothing else changed.
        """
        with self._lock:
            current = self._jobs.get(name)
            if (
                current is not None
                and current.future is not None
                and not current.future.done()
                and not current.stop.is_set()
            ):
                return current.future
            job = _Job()
            self._jobs[name] = job

        job.future = self._executor.submit(self._run, name, runtime, embedder, job)
        return job.future

    def wait_project(self, name: str, timeout: float | None = None) -> bool:
        """Wait for the project's job to finish. False on timeout."""
        with self._lock:
            job = self._jobs.get(name)
        if job is None or job.future is None:
            return True
        try:
            job.future.result(timeout)
        except TimeoutError:
            return False
        except Exception:
            pass  # _run owns its error handling
        return True

    def stop_project(self, name: str, timeout: float | None = None) -> None:
        """Ask the project's job to stop and wait until it has."""
        with self._lock:
            job = self._jobs.get(name)
        if job is None or job.future is None:
            return
        job.stop.set()
        self.wait_project(name, timeout)

    def shutdown(self, timeout: float | None = None) -> None:
        """Stop running jobs and wait before the executor threads exit."""
        self._shutdown.set()
        with self._lock:
            jobs = list(self._jobs.values())
        deadline = None if timeout is None else time.monotonic() + timeout
        for job in jobs:
            if job.future is None:
                continue
            job.stop.set()
            remaining = None if deadline is None else max(deadline - time.monotonic(), 0)
            try:
                job.future.result(remaining)
            except Exception:
                pass  # _run owns its error handling
        self._executor.shutdown(wait=True, cancel_futures=True)

    def _run(self, name: str, runtime, embedder, job: _Job) -> None:
        def stop_check():
            if self._shutdown.is_set() or job.stop.is_set():
                raise IndexingStopped()

        try:
            with project_lock(runtime.index_path, exclusive=True):
                reconcile_project(
                    name,
                    runtime.root,
                    runtime.index_path,
                    runtime.vector_store,
                    runtime.lexical_store,
                    embedder,
                    runtime.dimensions,
                    on_indexed=getattr(runtime, "on_indexed", None),
                    excluded_dirs=runtime.excluded_dirs,
                    stop_check=stop_check,
                    on_progress=lambda done, total: self._progress(runtime, done, total),
                )
        except IndexingStopped:
            logger.info("Stopped background indexing for %s", name)
        except Exception as error:
            logger.exception("Background indexing failed for %s", name)
            runtime.index_state = "error"
            runtime.index_error = f"{type(error).__name__}: {error}"
        else:
            if not (self._shutdown.is_set() or job.stop.is_set()):
                runtime.index_state = "ready"

    @staticmethod
    def _progress(runtime, done: int, total: int) -> None:
        runtime.index_done = done
        runtime.index_total = total