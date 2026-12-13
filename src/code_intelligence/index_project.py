
from pathlib import Path
import time

import yaml

from code_intelligence.discovery import discover_files
from code_intelligence.chunking.ast import extract_chunks
from code_intelligence.embedding import OllamaEmbedder
from code_intelligence.storage.qdrant import CodeVectorStore
from code_intelligence.storage.metadata import (
    save_index_metadata,
    load_index_metadata,
)


CONFIG_PATH = Path("config/projects.yaml")
INDEXING_CONFIG_PATH = Path("config/indexing.yaml")


def main():
    projects_config = yaml.safe_load(
        CONFIG_PATH.read_text(encoding="utf-8")
    )

    indexing_config = yaml.safe_load(
        INDEXING_CONFIG_PATH.read_text(encoding="utf-8")
    )["embedding"]

    project_name = "advent-of-code"
    project = projects_config["projects"][project_name]

    root = Path(project["path"])
    storage_path = Path(project["index_path"])

    model = indexing_config["model"]
    dimensions = indexing_config["dimensions"]
    batch_size = indexing_config["batch_size"]

    existing = load_index_metadata(storage_path)

    if existing:
        if (
            existing["embedding_model"] != model
            or existing["embedding_dimensions"] != dimensions
        ):
            raise RuntimeError(
                "Embedding configuration changed. "
                "Use a fresh index directory to rebuild."
            )

    files = discover_files(root)
    chunks = []

    print(f"Project: {project_name}")
    print(f"Source files: {len(files)}")

    for file in files:
        chunks.extend(
            extract_chunks(
                path=file.path,
                relative_path=file.relative_path,
                language=file.language,
                source=file.path.read_bytes(),
                project=project_name,
            )
        )

    print(f"Chunks: {len(chunks)}")

    start = time.perf_counter()

    with OllamaEmbedder(
        base_url=indexing_config["base_url"],
        model=model,
        dimensions=dimensions,
        batch_size=batch_size,
        timeout=indexing_config["timeout"],
    ) as embedder:

        embedded = embedder.embed_chunks(chunks)

    print(f"Embedded: {len(embedded)}")

    store = CodeVectorStore(
        storage_path=storage_path,
        dimensions=dimensions,
    )

    try:
        store.upsert(embedded)
        count = store.count()

        save_index_metadata(
            storage_path,
            model,
            dimensions,
            project_name,
            count,
        )

        print(f"Stored vectors: {count}")
        print(f"Elapsed: {time.perf_counter() - start:.2f}s")

    finally:
        store.close()


if __name__ == "__main__":
    main()
