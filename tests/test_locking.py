"""Tests for ``locking.project_lock`` bounded blocking acquisition.

Covers non-blocking refusal, blocking wait that succeeds when the holder
releases, and the timeout that raises ``IndexBusy``. Uses real ``flock``
on a temporary index directory.
"""

import fcntl
import threading

import pytest

from code_intelligence.locking import IndexBusy, project_lock


def _acquire_exclusive(lock_dir, held, release):
    """Hold the exclusive project lock from a thread until released."""

    def hold():
        with (lock_dir / "index.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held.set()
            release.wait(10)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert held.wait(5), "lock holder thread did not acquire the lock"
    return thread


def test_non_blocking_wait_refuses(tmp_path):
    held, release = threading.Event(), threading.Event()
    holder = _acquire_exclusive(tmp_path, held, release)
    try:
        with pytest.raises(IndexBusy):
            with project_lock(tmp_path, exclusive=False, blocking=False):
                pass
    finally:
        release.set()
        holder.join(10)


def test_bounded_wait_succeeds_when_lock_released(tmp_path):
    held, release = threading.Event(), threading.Event()
    holder = _acquire_exclusive(tmp_path, held, release)
    releaser = threading.Timer(0.3, release.set)
    releaser.start()
    try:
        with project_lock(tmp_path, exclusive=False, blocking=True, timeout=5):
            pass
    finally:
        release.set()
        holder.join(10)
        releaser.join(10)


def test_bounded_wait_times_out(tmp_path):
    held, release = threading.Event(), threading.Event()
    holder = _acquire_exclusive(tmp_path, held, release)
    try:
        with pytest.raises(IndexBusy, match="still locked"):
            with project_lock(tmp_path, exclusive=False, blocking=True, timeout=0.2):
                pass
    finally:
        release.set()
        holder.join(10)


def test_shared_holders_do_not_block_each_other(tmp_path):
    with project_lock(tmp_path, exclusive=False):
        with project_lock(tmp_path, exclusive=False, blocking=True, timeout=1):
            pass
