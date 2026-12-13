
from code_intelligence.embedding import OllamaEmbedder
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.storage.qdrant import CodeVectorStore


class HybridRetriever:
    def __init__(
        self,
        embedder: OllamaEmbedder,
        vector_store: CodeVectorStore,
        lexical_store: LexicalStore,
        rrf_k: int = 60,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.lexical_store = lexical_store
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        project: str | None = None,
        limit: int = 10,
        candidate_limit: int = 40,
    ) -> list[dict]:

        # Generate the query embedding.
        vector = self.embedder.embed_texts([query])[0]

        # Retrieve candidates independently.
        semantic_results = self.vector_store.search(
            vector=vector,
            limit=candidate_limit,
            project=project,
        )

        lexical_results = self.lexical_store.search(
            query=query,
            project=project,
            limit=candidate_limit,
        )

        # Merge candidates by stable symbol ID.
        combined = {}

        def add_results(results, source):
            for rank, result in enumerate(results, start=1):
                symbol_id = result.get("symbol_id")

                if not symbol_id:
                    continue

                if symbol_id not in combined:
                    combined[symbol_id] = dict(result)
                    combined[symbol_id]["semantic_rank"] = None
                    combined[symbol_id]["lexical_rank"] = None
                    combined[symbol_id]["rrf_score"] = 0.0

                item = combined[symbol_id]

                item[f"{source}_rank"] = rank
                item["rrf_score"] += 1.0 / (
                    self.rrf_k + rank
                )

                # Preserve both original retrieval scores.
                if source == "semantic":
                    item["semantic_score"] = result.get("score")

                elif source == "lexical":
                    item["lexical_score"] = result.get("rank")

                # Fill missing metadata from either source.
                for key, value in result.items():
                    if key not in item or item[key] is None:
                        item[key] = value

        add_results(semantic_results, "semantic")
        add_results(lexical_results, "lexical")

        ranked = sorted(
            combined.values(),
            key=lambda item: item["rrf_score"],
            reverse=True,
        )

        return ranked[:limit]
