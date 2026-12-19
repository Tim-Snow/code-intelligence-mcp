from threading import Lock
from types import SimpleNamespace
import time

from code_intelligence import watcher as watcher_module
from code_intelligence.watcher import ProjectWatcher


class DummyStore:
    def delete_file(self, *_args):
        pass

    def file_hash(self, *_args):
        return None


class DummyRuntime:
    def __init__(self, root):
        self.root = root
        self.index_path = root / ".index"
        self.excluded_dirs = frozenset()
        self.vector_store = DummyStore()
        self.lexical_store = DummyStore()
        self.metrics_lock = Lock()
        self.last_indexed_at = None
        self.last_error = None
        self.indexed_files_total = 0
        self.indexed_chunks_total = 0
        self.failed_files_total = 0
        self.index_lock = Lock()


def test_watcher_indexes_independent_projects_concurrently(tmp_path, monkeypatch):
    names = ["one", "two"]
    while hash((names[0], "sample.py")) % 256 == hash((names[1], "sample.py")) % 256:
        names[1] += "_"
    roots = [tmp_path / name for name in names]
    for root in roots:
        root.mkdir()
        (root / "sample.py").write_text("def sample(): pass\n")

    state = SimpleNamespace(
        projects={
            names[0]: DummyRuntime(roots[0]),
            names[1]: DummyRuntime(roots[1]),
        },
        embedder=object(),
        lock=Lock(),
    )
    watcher = ProjectWatcher(state, max_workers=2)
    active = 0
    maximum_active = 0
    active_lock = Lock()

    def fake_index_file(**_kwargs):
        nonlocal active, maximum_active
        with active_lock:
            active += 1
            maximum_active = max(maximum_active, active)
        time.sleep(0.15)
        with active_lock:
            active -= 1
        return 1

    monkeypatch.setattr(watcher_module, "index_file", fake_index_file)

    try:
        futures = [
            watcher.executor.submit(watcher._process_file, names[0], "sample.py"),
            watcher.executor.submit(watcher._process_file, names[1], "sample.py"),
        ]
        for future in futures:
            future.result(timeout=5)

        assert maximum_active == 2
        assert state.projects[names[0]].indexed_files_total == 1
        assert state.projects[names[1]].indexed_files_total == 1
    finally:
        watcher.executor.shutdown(wait=True)
