"""One-shot migration from embedded to standalone Qdrant storage.

The MCP server used to run one embedded Qdrant per project under
``data/indexes/<project>``.  The vector data now lives in a single
shared standalone Qdrant server (see ``compose.yaml``), with one
collection per project (``code_chunks__<project>``).

This script copies every point from each project's local collection
into its dedicated collection on the standalone server.  It never
deletes the local storage, so the migration can be rolled back.

Usage (MCP server must be stopped first):

    docker compose up -d qdrant
    .venv/bin/python -m code_intelligence.migrate_to_standalone_qdrant
"""

from pathlib import Path

import yaml
from qdrant_client import QdrantClient
from qdrant_client.http import models

from code_intelligence.storage.metadata import load_index_metadata
from code_intelligence.storage.qdrant import collection_name_for

BASE_DIR = Path(__file__).resolve().parents[2]
PROJECTS_CONFIG = BASE_DIR / "config" / "projects.yaml"
INDEXING_CONFIG = BASE_DIR / "config" / "indexing.yaml"

BATCH_SIZE = 1000


def migrate_project(
    project_name: str,
    index_path: Path,
    server_url: str,
    timeout: int,
    force: bool = False,
    dry_run: bool = False,
) -> dict:
    """Copy one project's local collection into the standalone server."""
    report = {
        "project": project_name,
        "status": "skipped",
        "local_points": 0,
        "migrated_points": 0,
        "note": "",
    }

    metadata = load_index_metadata(index_path)

    if metadata is None:
        report["note"] = "no local index metadata; nothing to migrate"
        return report

    local_client = QdrantClient(path=str(index_path), timeout=timeout)

    try:
        local_collections = [
            collection.name
            for collection in local_client.get_collections().collections
        ]

        local_collection = None

        for candidate in ("code_chunks",):
            if candidate in local_collections:
                local_collection = candidate
                break

        if local_collection is None:
            report["note"] = (
                "local storage has no code_chunks collection; "
                f"found: {local_collections or 'none'}"
            )
            return report

        local_info = local_client.get_collection(local_collection)
        local_count = local_info.points_count or 0
        report["local_points"] = local_count
        local_dimensions = local_info.config.params.vectors.size

        if local_count == 0:
            report["note"] = "local collection is empty; nothing to copy"
            return report

        if dry_run:
            report["status"] = "dry-run"
            report["note"] = (
                f"would copy {local_count} points "
                f"({local_dimensions}d) into {collection_name_for(project_name)}"
            )
            return report

        server_client = QdrantClient(url=server_url, timeout=timeout)

        try:
            target = collection_name_for(project_name)

            if server_client.collection_exists(target):
                if not force:
                    report["status"] = "already-migrated"
                    report["note"] = (
                        f"collection {target} already exists; "
                        "rerun with --force to overwrite it"
                    )
                    return report

                server_client.delete_collection(target)

            server_client.create_collection(
                collection_name=target,
                vectors_config=models.VectorParams(
                    size=local_dimensions,
                    distance=models.Distance.COSINE,
                ),
            )

            migrated = 0
            offset = None

            while True:
                records, offset = local_client.scroll(
                    collection_name=local_collection,
                    limit=BATCH_SIZE,
                    offset=offset,
                    with_payload=True,
                    with_vectors=True,
                )

                if not records:
                    break

                server_client.upsert(
                    collection_name=target,
                    points=[
                        models.PointStruct(
                            id=record.id,
                            vector=record.vector,
                            payload=record.payload,
                        )
                        for record in records
                    ],
                )

                migrated += len(records)
                report["migrated_points"] = migrated

                if offset is None:
                    break

            report["status"] = "migrated"
            report["note"] = (
                f"copied {migrated} points into {target}; "
                "local storage left untouched (safe to delete it manually)"
            )
        finally:
            server_client.close()

    finally:
        local_client.close()

    return report


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0]
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing target collection on the server",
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
        raise SystemExit(
            f"Cannot reach the Qdrant server at {server_url}: {exc}\n"
            "Start it first: docker compose up -d qdrant"
        )
    finally:
        probe.close()

    reports = []

    for project_name, project in projects_config.get("projects", {}).items():
        if not project.get("enabled", True):
            continue

        index_path = Path(project["index_path"])

        print(f"== {project_name}")
        print(f"   index path: {index_path}")

        report = migrate_project(
            project_name=project_name,
            index_path=index_path,
            server_url=server_url,
            timeout=timeout,
            force=args.force,
            dry_run=args.dry_run,
        )

        reports.append(report)
        print(f"   status: {report['status']}")
        if report["local_points"]:
            print(f"   local points: {report['local_points']}")
        if report["migrated_points"]:
            print(f"   migrated points: {report['migrated_points']}")
        if report["note"]:
            print(f"   {report['note']}")

    migrated = [
        report
        for report in reports
        if report["status"] == "migrated"
    ]

    print()
    print(f"Done: {len(migrated)} project(s) migrated "
          f"out of {len(reports)} project(s).")

    if not args.dry_run and migrated:
        print(
            "The local storage under data/indexes/ was left untouched. "
            "Once you have verified search, you may remove it."
        )


if __name__ == "__main__":
    main()
