
from pathlib import Path

import yaml

from code_intelligence.constants import DEFAULT_QDRANT_TIMEOUT, DEFAULT_QDRANT_URL
from code_intelligence.embedding import OllamaEmbedder
from code_intelligence.storage.qdrant import (
    CodeVectorStore,
    collection_name_for,
)


def main():
    indexing = yaml.safe_load(
        Path("config/indexing.yaml").read_text(encoding="utf-8")
    )
    indexing_config = indexing["embedding"]

    qdrant_config = indexing.get("qdrant") or {}
    qdrant_url = qdrant_config.get("url", DEFAULT_QDRANT_URL)
    qdrant_timeout = int(qdrant_config.get("timeout", DEFAULT_QDRANT_TIMEOUT))

    project_name = "advent-of-code"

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
            url=qdrant_url,
            collection_name=collection_name_for(project_name),
            dimensions=indexing_config["dimensions"],
            timeout=qdrant_timeout,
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
