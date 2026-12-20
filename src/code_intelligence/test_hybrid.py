
from pathlib import Path

from code_intelligence.constants import DEFAULT_QDRANT_URL
from code_intelligence.embedding import OllamaEmbedder
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.storage.qdrant import (
    CodeVectorStore,
    collection_name_for,
)
from code_intelligence.retrieval.hybrid import HybridRetriever


INDEX = Path(
    "/mnt/dev/code-intelligence/data/indexes/advent-of-code"
)


def main():
    embedder = OllamaEmbedder()

    vector_store = CodeVectorStore(
        url=DEFAULT_QDRANT_URL,
        collection_name=collection_name_for("advent-of-code"),
        dimensions=2560,
    )

    lexical_store = LexicalStore(
        INDEX / "lexical.db",
    )

    try:
        retriever = HybridRetriever(
            embedder=embedder,
            vector_store=vector_store,
            lexical_store=lexical_store,
        )

        queries = [
            "getDayData",
            "Where is input data downloaded and cached?",
            "Find code that calculates Manhattan distance",
            "Find implementations that count occurrences using a HashMap",
        ]

        for query in queries:
            print(f"\n{'=' * 70}")
            print(f"QUERY: {query}")
            print("=" * 70)

            results = retriever.search(
                query=query,
                project="advent-of-code",
                limit=10,
            )
            
            lexical_results = lexical_store.search(
                query=query,
                project="advent-of-code",
                limit=10,
            )

            print("\nLEXICAL ONLY:")
            for result in lexical_results:
                print(
                    f"{result['qualified_name']} "
                    f"({result['file_path']}:{result['start_line']}-{result['end_line']}) "
                    f"BM25={result['rank']:.5f}"
                )

            for result in results:
                print(
                    f"{result['qualified_name']} "
                    f"({result['file_path']}:{result['start_line']}-"
                    f"{result['end_line']}) "
                    f"RRF={result['rrf_score']:.5f} "
                    f"semantic={result['semantic_rank']} "
                    f"lexical={result['lexical_rank']}"
                )

    finally:
        embedder.close()
        vector_store.close()
        lexical_store.close()


if __name__ == "__main__":
    main()
