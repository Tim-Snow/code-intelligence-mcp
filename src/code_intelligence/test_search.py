
from pathlib import Path

import yaml

from code_intelligence.embedding import OllamaEmbedder
from code_intelligence.storage.qdrant import CodeVectorStore


def main():
    indexing_config = yaml.safe_load(
        Path("config/indexing.yaml").read_text(encoding="utf-8")
    )["embedding"]

    projects_config = yaml.safe_load(
        Path("config/projects.yaml").read_text(encoding="utf-8")
    )

    project_name = "advent-of-code"
    storage_path = Path(
        projects_config["projects"][project_name]["index_path"]
    )

    queries = [
        "Find code that calculates Manhattan distance",
        "Where is input data downloaded and cached?",
        "Find implementations that use a HashMap to count occurrences",
    ]

    with OllamaEmbedder(
        base_url=indexing_config["base_url"],
        model=indexing_config["model"],
        dimensions=indexing_config["dimensions"],
        batch_size=1,
        timeout=indexing_config["timeout"],
    ) as embedder:

        store = CodeVectorStore(
            storage_path=storage_path,
            dimensions=indexing_config["dimensions"],
        )

        try:
            for query in queries:
                print(f"\n{'=' * 70}")
                print(f"QUERY: {query}")
                print("=" * 70)

                vector = embedder.embed_texts([query])[0]

                results = store.search(
                    vector=vector,
                    limit=5,
                    project=project_name,
                )

                for index, result in enumerate(results, 1):
                    print(
                        f"\n{index}. {result['qualified_name']} "
                        f"({result['file_path']}:"
                        f"{result['start_line']}-"
                        f"{result['end_line']})"
                    )
                    print(
                        f"   Kind: {result['symbol_kind']} | "
                        f"Score: {result['score']:.4f}"
                    )
                    print(f"\n{result['source'][:500]}")

        finally:
            store.close()


if __name__ == "__main__":
    main()
