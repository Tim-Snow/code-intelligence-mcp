
from pathlib import Path
import argparse
import time

import yaml

from qdrant_client import models

from code_intelligence.discovery import discover_files
from code_intelligence.embedding import OllamaEmbedder
from code_intelligence.indexing import index_file
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.storage.qdrant import (
    CodeVectorStore,
    collection_name_for,
)
from code_intelligence.storage.metadata import (
    save_index_metadata,
    load_index_metadata,
)
from code_intelligence.storage.manifest import (
    load_manifest,
    save_manifest,
    compare_files,
)


BASE_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = BASE_DIR / "config" / "projects.yaml"
INDEXING_CONFIG_PATH = BASE_DIR / "config" / "indexing.yaml"


def main():
    parser = argparse.ArgumentParser(description="Index a code project")
    parser.add_argument(
        "project_name",
        nargs="?",
        default="advent-of-code",
        help="Project name from config/projects.yaml",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Rebuild the entire project index",
    )
    args = parser.parse_args()

    projects_config = yaml.safe_load(
        CONFIG_PATH.read_text(encoding="utf-8")
    )
    indexing = yaml.safe_load(
        INDEXING_CONFIG_PATH.read_text(encoding="utf-8")
    )
    indexing_config = indexing["embedding"]

    qdrant_config = indexing.get("qdrant") or {}
    qdrant_url = qdrant_config.get("url", "http://localhost:6333")
    qdrant_timeout = int(qdrant_config.get("timeout", 60))

    projects = projects_config["projects"]

    if args.project_name not in projects:
        raise SystemExit(
            f"Unknown project: {args.project_name}. "
            f"Available projects: {', '.join(projects)}"
        )

    project_name = args.project_name
    project = projects[project_name]

    if not project.get("enabled", True):
        raise SystemExit(f"Project is disabled: {project_name}")

    root = Path(project["path"])
    storage_path = Path(project["index_path"])

    if not root.is_dir():
        raise RuntimeError(f"Project directory does not exist: {root}")

    model = indexing_config["model"]
    dimensions = indexing_config["dimensions"]
    batch_size = indexing_config["batch_size"]

    existing = load_index_metadata(storage_path)
    
    if existing and existing.get("project") != project_name:
        raise RuntimeError(
            f"Index belongs to {existing.get('project')}, "
            f"not {project_name}"
        )

    if existing and (
        existing["embedding_model"] != model
        or existing["embedding_dimensions"] != dimensions
    ):
        raise RuntimeError(
            "Embedding configuration changed. "
            "Use a fresh index directory to rebuild."
        )

    files = discover_files(root)
    manifest_path = storage_path / "file_manifest.json"
    previous = {} if args.full else load_manifest(manifest_path)

    current, changed, deleted, unchanged = compare_files(
        root,
        files,
        previous,
    )

    print(f"Project: {project_name}")
    print(f"Source files: {len(files)}")
    print(f"Changed/new files: {len(changed)}")
    print(f"Deleted files: {len(deleted)}")
    print(f"Unchanged files: {len(unchanged)}")

    start = time.perf_counter()

    lexical_store = LexicalStore(storage_path / "lexical.db")
    vector_store = CodeVectorStore(
        url=qdrant_url,
        collection_name=collection_name_for(project_name),
        dimensions=dimensions,
        timeout=qdrant_timeout,
    )

    try:
        # A full rebuild clears all existing records first.
        if args.full:
            print("Performing full index rebuild...")

            lexical_store.rebuild([])

            vector_store.client.delete_collection(
                vector_store.collection_name
            )

            vector_store.client.create_collection(
                collection_name=vector_store.collection_name,
                vectors_config=models.VectorParams(
                    size=dimensions,
                    distance=models.Distance.COSINE,
                ),
            )

        # Remove records belonging to deleted files.
        for relative_path in deleted:
            lexical_store.delete_file(project_name, relative_path)
            vector_store.delete_file(project_name, relative_path)

        if changed:
            with OllamaEmbedder(
                base_url=indexing_config["base_url"],
                model=model,
                dimensions=dimensions,
                batch_size=batch_size,
                timeout=indexing_config["timeout"],
            ) as embedder:
                for file in files:
                    if file.relative_path not in changed:
                        continue

                    count = index_file(
                        project=project_name,
                        file_path=file.path,
                        relative_path=file.relative_path,
                        language=file.language,
                        embedder=embedder,
                        vector_store=vector_store,
                        lexical_store=lexical_store,
                    )

                    print(
                        f"Indexed {file.relative_path}: "
                        f"{count} chunks"
                    )

        count = vector_store.count()

        save_index_metadata(
            storage_path,
            model,
            dimensions,
            project_name,
            count,
        )

        save_manifest(manifest_path, current)

        print(f"Stored vectors: {count}")
        print(f"Elapsed: {time.perf_counter() - start:.2f}s")

    finally:
        lexical_store.close()
        vector_store.close()


if __name__ == "__main__":
    main()
