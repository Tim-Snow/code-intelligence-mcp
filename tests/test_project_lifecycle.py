import asyncio
import threading
from types import SimpleNamespace

from code_intelligence import registry


class Closeable:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakeWatcher:
    def __init__(self):
        self.removed = []
        self.added = []

    async def remove_project(self, name):
        self.removed.append(name)

    def add_project(self, name):
        self.added.append(name)


class FakeQdrantClient:
    deleted = []

    def __init__(self, **_kwargs):
        pass

    def collection_exists(self, _name):
        return True

    def delete_collection(self, name):
        self.deleted.append(name)

    def close(self):
        pass


def make_runtime():
    return SimpleNamespace(
        lexical_store=Closeable(),
        memory_store=Closeable(),
        vector_store=Closeable(),
    )


def make_state(projects, configured):
    return registry.AppContext(
        projects=projects,
        embedder=object(),
        lock=threading.RLock(),
        configured_projects=configured,
    )


def test_removed_project_closes_runtime_and_deletes_collection(monkeypatch):
    import qdrant_client

    FakeQdrantClient.deleted = []
    monkeypatch.setattr(qdrant_client, "QdrantClient", FakeQdrantClient)
    runtime = make_runtime()
    state = make_state(
        {"old-name": runtime},
        {"old-name": {"path": "/repo", "index_path": "/indexes/old"}},
    )
    watcher = FakeWatcher()

    asyncio.run(registry.reconcile_project_config(state, watcher, {}, 3, "http://qdrant", 10))

    assert "old-name" not in state.projects
    assert runtime.lexical_store.closed
    assert runtime.vector_store.closed
    assert watcher.removed == ["old-name"]
    assert FakeQdrantClient.deleted == [registry.collection_name_for("old-name")]


def test_disabling_project_unloads_runtime_but_preserves_collection(monkeypatch):
    import qdrant_client

    FakeQdrantClient.deleted = []
    monkeypatch.setattr(qdrant_client, "QdrantClient", FakeQdrantClient)
    runtime = make_runtime()
    config = {"path": "/repo", "index_path": "/indexes/project", "enabled": True}
    state = make_state({"project": runtime}, {"project": config})
    watcher = FakeWatcher()

    asyncio.run(
        registry.reconcile_project_config(
            state,
            watcher,
            {"project": {**config, "enabled": False}},
            3,
            "http://qdrant",
            10,
        )
    )

    assert "project" not in state.projects
    assert runtime.lexical_store.closed
    assert runtime.vector_store.closed
    assert watcher.removed == ["project"]
    assert FakeQdrantClient.deleted == []


def test_index_path_change_recreates_project_runtime_and_collection(
    monkeypatch,
):
    import qdrant_client

    FakeQdrantClient.deleted = []
    monkeypatch.setattr(qdrant_client, "QdrantClient", FakeQdrantClient)
    old_runtime = make_runtime()
    new_runtime = make_runtime()
    old_config = {"path": "/repo", "index_path": "/indexes/old"}
    new_config = {"path": "/repo", "index_path": "/indexes/new"}
    state = make_state({"project": old_runtime}, {"project": old_config})
    watcher = FakeWatcher()

    monkeypatch.setattr(
        registry,
        "initialize_project_index",
        lambda *_args, **_kwargs: new_runtime,
    )

    asyncio.run(
        registry.reconcile_project_config(
            state, watcher, {"project": new_config}, 3, "http://qdrant", 10
        )
    )

    assert old_runtime.lexical_store.closed
    assert old_runtime.vector_store.closed
    assert state.projects["project"] is new_runtime
    assert watcher.removed == ["project"]
    assert watcher.added == ["project"]
    assert FakeQdrantClient.deleted == [registry.collection_name_for("project")]


def test_renamed_project_reuses_index_path_after_resetting_generated_files(
    tmp_path,
    monkeypatch,
):
    import qdrant_client

    FakeQdrantClient.deleted = []
    monkeypatch.setattr(qdrant_client, "QdrantClient", FakeQdrantClient)
    old_runtime = make_runtime()
    new_runtime = make_runtime()
    index_path = tmp_path / "indexes" / "old-name"
    index_path.mkdir(parents=True)
    for filename in ("lexical.db", "memory.db", "file_manifest.json", "index_metadata.json"):
        (index_path / filename).write_text("generated")

    state = make_state(
        {"old-name": old_runtime},
        {"old-name": {"path": "/repo", "index_path": str(index_path)}},
    )
    watcher = FakeWatcher()
    monkeypatch.setattr(
        registry,
        "initialize_project_index",
        lambda *_args, **_kwargs: new_runtime,
    )

    asyncio.run(
        registry.reconcile_project_config(
            state,
            watcher,
            {"new-name": {"path": "/repo", "index_path": str(index_path)}},
            3,
            "http://qdrant",
            10,
        )
    )

    assert old_runtime.lexical_store.closed
    assert old_runtime.vector_store.closed
    assert state.projects["new-name"] is new_runtime
    assert not (index_path / "lexical.db").exists()
    assert not (index_path / "memory.db").exists()
    assert not (index_path / "file_manifest.json").exists()
    assert not (index_path / "index_metadata.json").exists()
    assert FakeQdrantClient.deleted == [registry.collection_name_for("old-name")]


def test_resolve_index_path_defaults_per_project(monkeypatch, tmp_path):
    from code_intelligence import constants

    monkeypatch.setattr(constants, "BASE_DIR", tmp_path)

    # Unset index_path: the per-project default directory is used.
    assert (
        constants.resolve_index_path("proj", {"path": "/repo"})
        == (tmp_path / "data" / "indexes" / "proj").resolve()
    )
    # Configured index_path wins over the default.
    assert (
        constants.resolve_index_path("proj", {"index_path": str(tmp_path / "custom")})
        == (tmp_path / "custom").resolve()
    )
