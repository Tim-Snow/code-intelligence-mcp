"""Cross-process writer coordination for one project index (Linux ``flock``)."""

import fcntl
import logging
from contextlib import contextmanager
from pathlib import Path


logger = logging.getLogger("code-intelligence.locking")

LOCK_FILENAME = "index.lock"


class IndexBusy(RuntimeError):
    """Another writer holds the project lock and the caller would not wait."""


@contextmanager
def project_lock(index_path: Path, *, exclusive: bool, blocking: bool = True):
    """Lock a project index against writers in this and other processes.

    Whole-project operations (reconciliation, full rebuild) take the lock
    exclusively. Single-file updates share it, so they can still overlap
    each other. The kernel releases the lock if the holder dies.

    Every call opens its own descriptor, so the lock also excludes other
    threads. It is not re-entrant: do not nest calls for the same index.
    """
    index_path = Path(index_path)
    index_path.mkdir(parents=True, exist_ok=True)
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH

    # Never delete the lock file: a new inode would not exclude holders
    # of the old one.
    with (index_path / LOCK_FILENAME).open("a") as handle:
        try:
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            if not blocking:
                raise IndexBusy(f"Index is locked by another writer: {index_path}")
            logger.info("Waiting for another writer to release %s", index_path)
            fcntl.flock(handle, mode)
        # Closing the file releases the lock.
        yield
