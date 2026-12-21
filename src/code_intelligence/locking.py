"""Cross-process writer coordination for one project index (Linux ``flock``)."""

import fcntl
import hashlib
import logging
import time
from contextlib import contextmanager
from pathlib import Path


logger = logging.getLogger("code-intelligence.locking")

LOCK_FILENAME = "index.lock"
FILE_LOCK_DIRNAME = "locks"
FLOCK_POLL_SECONDS = 0.05


class IndexBusy(RuntimeError):
    """A writer holds the project lock and the caller did not get it.

    Raised either because the caller would not wait (non-blocking) or
    because a bounded blocking wait timed out.
    """


@contextmanager
def _flock(lock_path: Path, *, exclusive: bool, blocking: bool, timeout: float | None = None):
    """Hold an ``flock`` on ``lock_path`` while the context body runs.

    With ``blocking`` and a ``timeout``, the lock is awaited up to
    ``timeout`` seconds and :class:`IndexBusy` is raised when the deadline
    passes. ``flock`` has no native timeout, so the wait polls.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH

    # Never delete the lock file: a new inode would not exclude holders
    # of the old one.
    with lock_path.open("a") as handle:
        try:
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            if not blocking:
                raise IndexBusy(f"Index is locked by another writer: {lock_path.parent}")
            logger.info("Waiting for another writer to release %s", lock_path)
            deadline = None if timeout is None else time.monotonic() + timeout
            while True:
                time.sleep(FLOCK_POLL_SECONDS)
                try:
                    fcntl.flock(handle, mode | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if deadline is not None and time.monotonic() >= deadline:
                        raise IndexBusy(
                            f"Index still locked by another writer after {timeout:g}s: "
                            f"{lock_path.parent}"
                        )
        # Closing the file releases the lock.
        yield


@contextmanager
def project_lock(index_path: Path, *, exclusive: bool, blocking: bool = True,
                 timeout: float | None = None):
    """Lock a project index against writers in this and other processes.

    Whole-project operations (reconciliation, full rebuild) take the lock
    exclusively. Single-file updates share it, so they can still overlap
    each other. The kernel releases the lock if the holder dies.

    ``timeout`` bounds a blocking acquisition; when the deadline passes
    before the lock is granted, :class:`IndexBusy` is raised.

    Every call opens its own descriptor, so the lock also excludes other
    threads. It is not re-entrant: do not nest calls for the same index.
    """
    with _flock(
        Path(index_path) / LOCK_FILENAME,
        exclusive=exclusive,
        blocking=blocking,
        timeout=timeout,
    ):
        yield


@contextmanager
def file_lock(index_path: Path, key: str, *, blocking: bool = True):
    """Exclusive per-file writer lock inside one project's index directory.

    ``key`` identifies the (project, file) pair a store is replacing or
    removing. Each key maps to its own lock file, so two writers of the
    same file are serialized while writers of different files never block
    each other. The lock covers threads in this process as well as other
    processes, is released by the kernel if the holder dies, and lives in
    a separate file from ``project_lock`` so it never conflicts with a
    shared project-level hold.
    """
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    with _flock(
        Path(index_path) / FILE_LOCK_DIRNAME / f"file_{digest}.lock",
        exclusive=True,
        blocking=blocking,
    ):
        yield
