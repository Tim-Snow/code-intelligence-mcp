"""Periodic cross-store consistency repair. Runs without Qdrant or Ollama."""

import asyncio
import threading

from code_intelligence.app import AppContext
from code_intelligence.registry import run_periodic_consistency_repair


class RecordingIndexer:
    def __init__(self):
        self.submitted = []

    def submit(self, name, runtime, embedder):
        self.submitted.append(name)


def _state(*names):
    runtime = object()
    return AppContext(
        projects={name: runtime for name in names},
        embedder=None,
        lock=threading.RLock(),
    )


async def test_submits_every_loaded_project_each_interval():
    state = _state("alpha", "beta")
    indexer = RecordingIndexer()
    stop = asyncio.Event()

    task = asyncio.create_task(
        run_periodic_consistency_repair(state, indexer, 0.01, stop)
    )
    try:
        while len(indexer.submitted) < 4:
            await asyncio.sleep(0.01)
        assert set(indexer.submitted) == {"alpha", "beta"}

        # Stop must end the loop: no further rounds are queued.
        stop.set()
        await asyncio.wait_for(task, timeout=5)
        settled = len(indexer.submitted)
        await asyncio.sleep(0.05)
        assert len(indexer.submitted) == settled
    finally:
        stop.set()
        await asyncio.wait_for(task, timeout=5)


async def test_no_projects_means_no_submits():
    state = _state()
    indexer = RecordingIndexer()
    stop = asyncio.Event()

    task = asyncio.create_task(
        run_periodic_consistency_repair(state, indexer, 0.01, stop)
    )
    try:
        await asyncio.sleep(0.05)
        assert indexer.submitted == []
    finally:
        stop.set()
        await asyncio.wait_for(task, timeout=5)