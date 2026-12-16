"""Tests for the standalone-Qdrant migration copy/verification helpers.

The copy and verification helpers work between arbitrary Qdrant
clients, so the bulk of the suite runs against embedded local stores
(no network needed). Tests that touch the shared standalone server
skip when it is unreachable.
"""

import uuid

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import models

from code_intelligence.migrate_to_standalone_qdrant import (
    AlreadyMigratedError,
    MigrationError,
    _copy_points,
    _count_points,
    _create_collection_like,
    _migrate_local_to_server,
    _relocate_legacy,
    _verify_copy,
)
from code_intelligence.storage.qdrant import (
    collection_name_for,
    legacy_collection_name_for,
)

QDRANT_URL = "http://localhost:6333"


@pytest.fixture(scope="module")
def server_available():
    """Skip the server-backed tests when Qdrant is not running."""
    client = QdrantClient(url=QDRANT_URL, timeout=3)

    try:
        client.get_collections()
    except Exception as exc:
        pytest.skip(
            f"Qdrant server is not reachable at {QDRANT_URL} ({exc}); "
            "start it with: docker compose up -d qdrant"
        )
    finally:
        client.close()


def sample_points(count: int) -> list[models.PointStruct]:
    return [
        models.PointStruct(
            id=i + 1,
            vector=[float(i), 1.0, 0.5],
            payload={
                "project": "sample",
                "file_path": f"src/file_{i}.py",
                "symbol_id": f"symbol-{i}",
            },
        )
        for i in range(count)
    ]


def make_embedded_store(path, points: list[models.PointStruct]) -> QdrantClient:
    """An embedded (local path) Qdrant store seeded with the points."""
    client = QdrantClient(path=str(path), timeout=30)
    client.create_collection(
        collection_name="code_chunks",
        vectors_config=models.VectorParams(
            size=3,
            distance=models.Distance.COSINE,
        ),
    )
    client.upsert(collection_name="code_chunks", points=points)
    return client


def new_server_target() -> tuple[str, QdrantClient]:
    """A uniquely named target collection on the shared server."""
    project = f"migtest-{uuid.uuid4().hex[:8]}"
    return collection_name_for(project), QdrantClient(url=QDRANT_URL, timeout=60)


def test_copy_points_between_embedded_stores(tmp_path):
    source = make_embedded_store(tmp_path / "src", sample_points(5))
    target = QdrantClient(path=str(tmp_path / "dst"), timeout=30)

    try:
        _create_collection_like(target, "code_chunks", dimensions=3)

        copied = _copy_points(source, "code_chunks", target, "code_chunks")

        assert copied == 5
        _verify_copy(target, "code_chunks", expected=5)
        assert _count_points(target, "code_chunks") == 5

        records, _ = target.scroll(
            collection_name="code_chunks",
            scroll_filter=None,
            limit=10,
            with_payload=True,
            with_vectors=True,
        )
        by_id = {record.id: record for record in records}

        expected = sample_points(5)
        assert set(by_id) == {point.id for point in expected}

        for point in expected:
            record = by_id[point.id]
            assert record.payload == point.payload
            # COSINE collections store normalized vectors, so compare
            # against the normalized original.
            norm = (sum(value * value for value in point.vector)) ** 0.5
            for dimension, value in enumerate(point.vector):
                assert record.vector[dimension] == pytest.approx(value / norm)
    finally:
        source.close()
        target.close()


def test_verify_copy_rejects_incomplete_copy(tmp_path):
    source = make_embedded_store(tmp_path / "src", sample_points(3))
    target = QdrantClient(path=str(tmp_path / "dst"), timeout=30)

    try:
        _create_collection_like(target, "code_chunks", dimensions=3)
        _copy_points(source, "code_chunks", target, "code_chunks")

        target.delete(
            collection_name="code_chunks",
            points_selector=models.PointIdsList(points=[2]),
        )

        with pytest.raises(MigrationError):
            _verify_copy(target, "code_chunks", expected=3)
    finally:
        source.close()
        target.close()



def test_migrate_local_to_server_creates_target(tmp_path, server_available):
    target_name, server = new_server_target()
    local = make_embedded_store(tmp_path / "src", sample_points(4))

    try:
        migrated = _migrate_local_to_server(
            local_client=local,
            local_collection="code_chunks",
            server_client=server,
            target=target_name,
            dimensions=3,
            force=False,
        )

        assert migrated == 4
        assert _count_points(server, target_name) == 4
        assert not server.collection_exists(f"{target_name}__migrating")

        records, _ = server.scroll(
            collection_name=target_name,
            scroll_filter=None,
            limit=10,
            with_payload=True,
        )
        payloads = {record.payload["symbol_id"] for record in records}
        assert payloads == {f"symbol-{i}" for i in range(4)}
    finally:
        if server.collection_exists(target_name):
            server.delete_collection(target_name)
        local.close()
        server.close()


def test_migrate_local_to_server_rejects_existing_target_without_force(
    tmp_path,
    server_available,
):
    target_name, server = new_server_target()
    local = make_embedded_store(tmp_path / "src", sample_points(2))

    try:
        server.create_collection(
            collection_name=target_name,
            vectors_config=models.VectorParams(
                size=3,
                distance=models.Distance.COSINE,
            ),
        )
        server.upsert(
            collection_name=target_name,
            points=[
                models.PointStruct(
                    id=1,
                    vector=[1.0, 0.0, 0.0],
                    payload={"symbol_id": "pre-existing"},
                )
            ],
        )

        with pytest.raises(AlreadyMigratedError):
            _migrate_local_to_server(
                local_client=local,
                local_collection="code_chunks",
                server_client=server,
                target=target_name,
                dimensions=3,
                force=False,
            )

        # The pre-existing data must be untouched.
        assert _count_points(server, target_name) == 1
        assert not server.collection_exists(f"{target_name}__migrating")
    finally:
        if server.collection_exists(target_name):
            server.delete_collection(target_name)
        local.close()
        server.close()


def test_migrate_local_to_server_force_replaces_existing_target(
    tmp_path,
    server_available,
):
    target_name, server = new_server_target()
    local = make_embedded_store(tmp_path / "src", sample_points(3))

    try:
        server.create_collection(
            collection_name=target_name,
            vectors_config=models.VectorParams(
                size=3,
                distance=models.Distance.COSINE,
            ),
        )
        server.upsert(
            collection_name=target_name,
            points=[
                models.PointStruct(
                    id=1,
                    vector=[1.0, 0.0, 0.0],
                    payload={"symbol_id": "old-1"},
                ),
                models.PointStruct(
                    id=2,
                    vector=[0.0, 1.0, 0.0],
                    payload={"symbol_id": "old-2"},
                ),
            ],
        )

        migrated = _migrate_local_to_server(
            local_client=local,
            local_collection="code_chunks",
            server_client=server,
            target=target_name,
            dimensions=3,
            force=True,
        )

        assert migrated == 3
        assert _count_points(server, target_name) == 3
        assert not server.collection_exists(f"{target_name}__migrating")

        records, _ = server.scroll(
            collection_name=target_name,
            scroll_filter=None,
            limit=10,
            with_payload=True,
        )
        payloads = {record.payload["symbol_id"] for record in records}
        assert payloads == {f"symbol-{i}" for i in range(3)}
    finally:
        if server.collection_exists(target_name):
            server.delete_collection(target_name)
        local.close()
        server.close()


def test_relocate_legacy_moves_legacy_collection(server_available):
    project = f"migtest-legacy-{uuid.uuid4().hex[:8]}"
    legacy_name = legacy_collection_name_for(project)
    target_name = collection_name_for(project)
    server = QdrantClient(url=QDRANT_URL, timeout=60)

    try:
        server.create_collection(
            collection_name=legacy_name,
            vectors_config=models.VectorParams(
                size=3,
                distance=models.Distance.COSINE,
            ),
        )
        server.upsert(
            collection_name=legacy_name,
            points=sample_points(2),
        )

        relocated = _relocate_legacy(server, project)

        assert relocated == 2
        assert _count_points(server, target_name) == 2
        assert not server.collection_exists(legacy_name)
    finally:
        if server.collection_exists(legacy_name):
            server.delete_collection(legacy_name)
        if server.collection_exists(target_name):
            server.delete_collection(target_name)
        server.close()
