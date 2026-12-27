import argparse
import time
from pathlib import Path

import yaml

from code_intelligence.constants import (
    DEFAULT_QDRANT_TIMEOUT,
    DEFAULT_QDRANT_URL,
    resolve_index_path,
)
from code_intelligence.discovery import validate_excluded_dirs
from code_intelligence.embedding import OllamaEmbedder
from code_intelligence.locking import project_lock
from code_intelligence.reconcile import (
    MANIFEST_FILENAME,
    check_project,
    reconcile_project,
)
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.storage.metadata import load_index_metadata
from code_intelligence.storage.qdrant import (
    CodeVectorStore,
    collection_name_for,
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
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Report inconsistencies without repairing; exit 1 if any",
    )
    args = parser.parse_args()

    projects_config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    indexing = yaml.safe_load(INDEXING_CONFIG_PATH.read_text(encoding="utf-8"))
    indexing_config = indexing["embedding"]

    qdrant_config = indexing.get("qdrant") or {}
    qdrant_url = qdrant_config.get("url", DEFAULT_QDRANT_URL)
    qdrant_timeout = int(qdrant_config.get("timeout", DEFAULT_QDRANT_TIMEOUT))

    projects = projects_config["projects"]

    if args.project_name not in projects:
        raise SystemExit(
            f"Unknown project: {args.project_name}. Available projects: {', '.join(projects)}"
        )

    project_name = args.project_name
    project = projects[project_name]

    if not project.get("enabled", True):
        raise SystemExit(f"Project is disabled: {project_name}")

    root = Path(project["path"])
    storage_path = resolve_index_path(project_name, project)
    excluded_dirs = validate_excluded_dirs(project.get("excluded_dirs"))

    if not root.is_dir():
        raise RuntimeError(f"Project directory does not exist: {root}")

    model = indexing_config["model"]
    dimensions = indexing_config["dimensions"]
    start = time.perf_counter()

    # Held for the whole run: the watcher defers its updates meanwhile.
    with project_lock(storage_path, exclusive=True):
        existing = load_index_metadata(storage_path)

        if existing and existing.get("project") != project_name:
            raise RuntimeError(f"Index belongs to {existing.get('project')}, not {project_name}")

        if existing and (
            existing["embedding_model"] != model or existing["embedding_dimensions"] != dimensions
        ):
            raise RuntimeError(
                "Embedding configuration changed. Use a fresh index directory to rebuild."
            )

        lexical_store = LexicalStore(storage_path / "lexical.db")
        vector_store = None
        try:
            vector_store = CodeVectorStore(
                url=qdrant_url,
                collection_name=collection_name_for(project_name),
                dimensions=dimensions,
                timeout=qdrant_timeout,
                index_path=storage_path,
            )

            if args.verify:
                report, _files, _current = check_project(
                    project_name,
                    root,
                    storage_path,
                    vector_store,
                    lexical_store,
                    excluded_dirs,
                )
                print_report(project_name, report)
                if not report.consistent:
                    raise SystemExit(1)
                return

            if args.full:
                print("Performing full index rebuild...")
                # Forget recorded state first, so an interrupted rebuild
                # cannot be mistaken for a complete index.
                (storage_path / MANIFEST_FILENAME).unlink(missing_ok=True)
                lexical_store.rebuild([])
                vector_store.reset()

            with OllamaEmbedder(
                base_url=indexing_config["base_url"],
                model=model,
                dimensions=dimensions,
                batch_size=indexing_config["batch_size"],
                timeout=indexing_config["timeout"],
            ) as embedder:
                report = reconcile_project(
                    project_name,
                    root,
                    storage_path,
                    vector_store,
                    lexical_store,
                    embedder,
                    dimensions,
                    on_indexed=lambda path, count: print(f"Indexed {path}: {count} chunks"),
                    excluded_dirs=excluded_dirs,
                )

            print_report(project_name, report)
            print(f"Stored vectors: {vector_store.count()}")
            print(f"Elapsed: {time.perf_counter() - start:.2f}s")

        finally:
            lexical_store.close()
            if vector_store is not None:
                vector_store.close()


def print_report(project_name, report):
    print(f"Project: {project_name}")
    print(f"Source files: {report.source_files}")
    print(f"Changed/new/interrupted files: {len(report.stale)}")
    print(f"Orphaned files: {len(report.orphaned)}")
    print(f"Files where Qdrant and SQLite differ: {len(report.diverged)}")


if __name__ == "__main__":
    main()
