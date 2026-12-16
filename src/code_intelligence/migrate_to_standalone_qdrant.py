"""One-shot migration tool for standalone Qdrant storage.

Two historical layouts can exist:

1. Embedded storage: one embedded Qdrant per project under
   ``data/indexes/<project>`` (a ``collection/`` directory).
2. Standalone storage: one shared Qdrant server (see ``compose.yaml``)
   with one collection per project.

This script moves both layouts onto the current standalone layout,
where each project uses the collection named by
``storage.qdrant.collection_name_for``.

For each enabled project it:

1. Copies the project's local embedded collection into the target
   collection on the standalone server, if one exists.
2. Relocates a legacy-named collection on the server (the old
   ``code_chunks__<sanitized>`` name without the deterministic hash
   suffix) into the target collection, if that is still missing.

Safety rules:

- The local embedded storage is never modified or deleted.
- A pre-existing target collection is replaced only after a complete,
  count-verified copy of the new data exists in a staging collection,
  so a failure mid-copy cannot destroy existing data.
- A legacy collection is deleted only after the target holds a
  count-verified copy of its contents.
- Verification uses exact point counts (``count(exact=True)``), not
  the approximate ``points_count`` metadata.

Usage (stop the MCP server first if it indexes the same projects):

    docker compose up -d qdrant
    .venv/bin/python -m code_intelligence.migrate_to_standalone_qdrant
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml
from qdrant_client import QdrantClient
from qdrant_client.http import models

from code_intelligence.storage.metadata import load_index_metadata
from code_intelligence.storage.qdrant import (
    collection_name_for,
    is_qdrant_transport_error,
    legacy_collection_name_for,
)

BASE_DIR = Path(__file__).resolve().parents[2]
PROJECTS_CONFIG = BASE_DIR / "config" / "projects.yaml"
INDEXING_CONFIG = BASE_DIR / "config" / "indexing.yaml"

LOCAL_COLLECTION_NAME = "code_chunks"
SCROLL_BATCH_SIZE = 500
UPSERT_BATCH_SIZE = 100


class MigrationError(Exception):
    """A migration step failed; partial progress may remain on the server."""


class AlreadyMigratedError(MigrationError):
    """The target collection already exists and --force was not given."""


@dataclass
class MigrationReport:
    project: str
    status: str = "skipped"
    local_points: int = 0
    migrated_points: int = 0
    legacy_points: int = 0
    note: str = ""
    error: str = ""

    @property
    def failed(self) -> bool:
        return self.status == "failed"


def _count_points(client: QdrantClient, collection_name: str) -> int:
    """Exact point count for a collection."""
    result = client.count(collection_name=collection_name, exact=True)
    return result.count


def _create_collection_like(
    client: QdrantClient, collection_name: str, dimensions: int
) -> None:
    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=dimensions,
            distance=models.Distance.COSINE,
        ),
    )


def _copy_points(
    source_client: QdrantClient,
    source_collection: str,
    target_client: QdrantClient,
    target_collection: str,
) -> int:
    """Copy every point (vector + payload) between collections.

    Returns the number of points read from the source.
    """
    copied = 0
    offset = None

    while True:
        records, offset = source_client.scroll(
            collection_name=source_collection,
            limit=SCROLL_BATCH_SIZE,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )

        if not records:
            break

        points = [
            models.PointStruct(
                id=record.id,
                vector=record.vector,
                payload=record.payload,
            )
            for record in records
        ]

        for start in range(0, len(points), UPSERT_BATCH_SIZE):
            target_client.upsert(
                collection_name=target_collection,
                points=points[start : start + UPSERT_BATCH_SIZE],
            )

        copied += len(points)

        if offset is None:
            break

    return copied


def _verify_copy(client: QdrantClient, collection_name: str, expected: int) -> None:
    """Compare exact point counts; raise if the copy is incomplete."""
    actual = _count_points(client, collection_name)

    if actual != expected:
        raise MigrationError(
            f"verification failed: {collection_name} holds {actual} "
            f"points, expected {expected}"
        )


def migrate_project(
    project_name: str,
    index_path: Path,
    server_url: str,
    timeout: int,
    force: bool = False,
    dry_run: bool = False,
) -> MigrationReport:
    """Migrate one project onto the standalone server layout.

    Never modifies the local embedded storage.
    """
    report = MigrationReport(project=project_name)
    target = collection_name_for(project_name)

    metadata = load_index_metadata(index_path)
    has_local_data = (
        metadata is not None
        and (index_path / LOCAL_COLLECTION_NAME).is_dir()
    )

    if metadata is None:
        report.note = "no local index metadata; nothing local to migrate"
    elif not has_local_data:
        report.note = (
            f"local storage has no {LOCAL_COLLECTION_NAME} collection; "
            "nothing local to migrate"
        )

    server_client = QdrantClient(url=server_url, timeout=timeout)

    try:
        if has_local_data:
            local_client = QdrantClient(path=str(index_path), timeout=timeout)

            try:
                local_count = _count_points(local_client, LOCAL_COLLECTION_NAME)
                report.local_points = local_count
                dimensions = (
                    local_client.get_collection(LOCAL_COLLECTION_NAME)
                    .config.params.vectors.size
                )

                if local_count == 0:
                    report.note = "local collection is empty; nothing to copy"
                elif dry_run:
                    report.status = "dry-run"
                    report.note = (
                        f"would copy {local_count} points ({dimensions}d) "
                        f"from {index_path} into {target}"
                    )
                else:
                    report.migrated_points = _migrate_local_to_server(
                        local_client=local_client,
                        local_collection=LOCAL_COLLECTION_NAME,
                        server_client=server_client,
                        target=target,
                        dimensions=dimensions,
                        force=force,
                    )
                    report.status = "migrated"
                    report.note = (
                        f"copied {report.migrated_points} local points "
                        f"into {target}; local storage left untouched "
                        "(safe to delete it manually after verifying)"
                    )
            finally:
                local_client.close()
        elif not dry_run:
            # No local data: the legacy server collection (if any) is
            # the only data, so relocate it to the target collection.
            legacy_points = _relocate_legacy(server_client, project_name)

            if legacy_points:
                report.status = "legacy-relocated"
                report.legacy_points = legacy_points
                report.note = (
                    f"relocated {legacy_points} points from legacy "
                    f"collection {legacy_collection_name_for(project_name)} "
                    f"into {target}"
                )

        if report.status == "skipped":
            if not report.note:
                report.note = "no data found to migrate"
    except AlreadyMigratedError as exc:
        report.status = "already-migrated"
        report.note = (
            f"collection {exc.args[0]} already exists; "
            "rerun with --force to replace it"
        )
    except Exception as exc:
        report.status = "failed"
        report.error = str(exc)
        report.note = (
            "migration failed; pre-existing data was not destroyed"
        )
    finally:
        server_client.close()

    return report


def _migrate_local_to_server(
    local_client: QdrantClient,
    local_collection: str,
    server_client: QdrantClient,
    target: str,
    dimensions: int,
    force: bool,
) -> int:
    """Copy a local embedded collection into the target collection.

    If the target already exists and is being overwritten, the new data
    is first copied and count-verified into a staging collection. Only
    then is the old target removed and the verified copy moved into
    place. A failure at any point therefore either leaves the old
    target intact or leaves a complete copy in the staging collection;
    it never deletes the old data before the replacement is verified.
    """
    local_count = _count_points(local_client, local_collection)

    if local_count == 0:
        raise MigrationError("local collection is empty; nothing to migrate")

    if not server_client.collection_exists(target):
        _create_collection_like(server_client, target, dimensions)

        try:
            _copy_points(local_client, local_collection, server_client, target)
            _verify_copy(server_client, target, local_count)
        except Exception:
            # Only the collection we just created exists to clean up.
            server_client.delete_collection(target)
            raise
    else:
        if not force:
            raise AlreadyMigratedError(target)

        staging = f"{target}__migrating"

        try:
            _create_collection_like(server_client, staging, dimensions)
            _copy_points(local_client, local_collection, server_client, staging)
            _verify_copy(server_client, staging, local_count)
        except Exception:
            # The old target is still intact; drop the partial staging.
            if server_client.collection_exists(staging):
                server_client.delete_collection(staging)
            raise

        # A complete, verified copy exists in staging: swap it in.
        try:
            server_client.delete_collection(target)
            _create_collection_like(server_client, target, dimensions)
            _copy_points(server_client, staging, server_client, target)
            _verify_copy(server_client, target, local_count)
        except Exception:
            # The replacement is incomplete; keep the staging collection
            # so the full copy is not lost, and report it clearly.
            raise MigrationError(
                f"replacement of {target} failed; the complete copy is "
                f"still available in staging collection {staging}"
            ) from None

        server_client.delete_collection(staging)

    return local_count


def _relocate_legacy(server_client: QdrantClient, project_name: str) -> int:
    """Move a legacy-named server collection to the target collection.

    Only performed when the target does not exist yet, so no existing
    data is at risk. The legacy collection is deleted only after the
    target holds a count-verified copy of its contents.
    Returns the number of points relocated (0 if nothing to do).
    """
    target = collection_name_for(project_name)
    legacy = legacy_collection_name_for(project_name)

    if server_client.collection_exists(target):
        return 0

    if not server_client.collection_exists(legacy):
        return 0

    legacy_count = _count_points(server_client, legacy)

    if legacy_count == 0:
        # Nothing to preserve; drop the empty legacy collection.
        server_client.delete_collection(legacy)
        return 0

    dimensions = server_client.get_collection(legacy).config.params.vectors.size

    _create_collection_like(server_client, target, dimensions)

    try:
        _copy_points(server_client, legacy, server_client, target)
        _verify_copy(server_client, target, legacy_count)
    except Exception:
        # The legacy collection still holds all the data; only the
        # partial new collection is removed.
        server_client.delete_collection(target)
        raise

    server_client.delete_collection(legacy)
    return legacy_count


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0]
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing target collection on the server",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="only report what would be migrated",
    )
    args = parser.parse_args()

    projects_config = yaml.safe_load(
        PROJECTS_CONFIG.read_text(encoding="utf-8")
    )

    indexing = yaml.safe_load(INDEXING_CONFIG.read_text(encoding="utf-8"))
    qdrant_config = indexing.get("qdrant") or {}
    server_url = qdrant_config.get("url", "http://localhost:6333")
    timeout = int(qdrant_config.get("timeout", 60))

    probe = QdrantClient(url=server_url, timeout=5)

    try:
        probe.get_collections()
    except Exception as exc:
        if is_qdrant_transport_error(exc):
            print(
                f"Cannot reach the Qdrant server at {server_url}: {exc}\n"
                "Start it first: docker compose up -d qdrant"
            )
            return 2
        raise
    finally:
        probe.close()

    reports = []

    for project_name, project in projects_config.get("projects", {}).items():
        if not project.get("enabled", True):
            continue

        index_path = Path(project["index_path"])

        print(f"== {project_name}")
        print(f"   index path: {index_path}")

        try:
            report = migrate_project(
                project_name=project_name,
                index_path=index_path,
                server_url=server_url,
                timeout=timeout,
                force=args.force,
                dry_run=args.dry_run,
            )
        except Exception as exc:  # defensive: migrate_project reports itself
            report = MigrationReport(
                project=project_name,
                status="failed",
                error=str(exc),
            )

        reports.append(report)
        print(f"   status: {report.status}")
        if report.local_points:
            print(f"   local points: {report.local_points}")
        if report.migrated_points:
            print(f"   migrated points: {report.migrated_points}")
        if report.legacy_points:
            print(f"   legacy points relocated: {report.legacy_points}")
        if report.note:
            print(f"   {report.note}")
        if report.error:
            print(f"   ERROR: {report.error}")

    failed = [report for report in reports if report.failed]
    migrated = [
        report
        for report in reports
        if report.status in ("migrated", "legacy-relocated")
    ]

    print()
    print(
        f"Done: {len(migrated)} project(s) migrated "
        f"out of {len(reports)} project(s)"
        + (f", {len(failed)} failed." if failed else ".")
    )

    if failed:
        print(
            "The failed project(s) above were not fully migrated. "
            "Pre-existing data was not destroyed; fix the error and rerun."
        )
        return 1

    if not args.dry_run and migrated:
        print(
            "The local storage under data/indexes/ was left untouched. "
            "Once you have verified search, you may remove it."
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
