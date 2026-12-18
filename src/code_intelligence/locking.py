"""Cross-process writer coordination for one project index (Linux ``flock``)."""

import fcntl
import hashlib
import logging
from contextlib import contextmanager
from pathlib import Path


logger = logging.getLogger("code-intelligence.locking")

LOCK_FILENAME = "index.lock"
FILE_LOCK_DIRNAME = "locks"


class IndexBusy(RuntimeError):
    """Another writer holds the project lock and the caller would not wait."""


@contextmanager
def _flock(lock_path: Path, *, exclusive: bool, blocking: bool):
    """Hold an ``flock`` on ``lock_path`` while the context body runs."""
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
            fcntl.flock(handle, mode)
        # Closing the file releases the lock.
        yield


@contextmanager
def project_lock(index_path: Path, *, exclusive: bool, blocking: bool = True):
    """Lock a project index against writers in this and other processes.

    Whole-project operations (reconciliation, full rebuild) take the lock
    exclusively. Single-file updates share it, so they can still overlap
    each other. The kernel releases the lock if the holder dies.

    Every call opens its own descriptor, so the lock also excludes other
    threads. It is not re-entrant: do not nest calls for the same index.
    """
    with _flock(
        Path(index_path) / LOCK_FILENAME,
        exclusive=exclusive,
        blocking=blocking,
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
