
import re

from code_intelligence.embedding import OllamaEmbedder
from code_intelligence.storage.lexical import (
    LexicalStore,
    normalize_identifiers,
)
from code_intelligence.storage.qdrant import CodeVectorStore

# Fixed demotion factor applied to test chunks during fusion so that an
# implementation ranks above a test of similar relevance for the same query.
TEST_DEMOTION = 0.5

# Test-file conventions: tests/ directories, test_*.py, *.test.ts, *_test.go,
# Test*.java / *Tests.java, conftest.py.
_TEST_PATH = re.compile(
    r"(^|/)(tests?|__tests__)/"
    r"|(^|/)test_"
    r"|[._](test|spec)\."
    r"|(^|/)conftest\.py$"
    r"|(^|/)Test[^/]*\.(java|kt)$"
    r"|Tests?\.(java|kt)$"
)
# Test-style symbol names: test_foo (Python) and TestFoo (Java/Kotlin/Go).
_TEST_SYMBOL = re.compile(r"^(test_|Test[A-Z])")


def is_test_chunk(file_path: str, symbol_name: str = "") -> bool:
    """Heuristic: does a search result belong to a test?

    Based on file-path conventions and test-style symbol names only, so no
    reindexing is required. A mild false positive (e.g. a helper named
    ``Test*``) only shifts ranking; ``exclude_tests`` is opt-in.
    """
    if _TEST_PATH.search(file_path or ""):
        return True
    return bool(_TEST_SYMBOL.match(symbol_name or ""))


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
        lexical_weight: float = 1.0,
        kinds: set[str] | None = None,
        exclude_tests: bool = False,
    ) -> list[dict]:

        # Generate the query embedding.
        vector = self.embedder.embed_texts([query])[0]

        # Retrieve candidates independently.
        semantic_results = self.vector_store.search(
            vector=vector,
            limit=candidate_limit,
            project=project,
            kinds=kinds,
        )

        lexical_results = self.lexical_store.search(
            query=query,
            project=project,
            limit=candidate_limit,
            kinds=kinds,
        )

        if exclude_tests:
            # Drop test candidates before fusion so tests cannot consume
            # the candidate budget for "how does X work" style queries.
            semantic_results = [
                item for item in semantic_results if not is_test_chunk(
                    item.get("file_path") or "",
                    item.get("symbol_name") or "",
                )
            ]
            lexical_results = [
                item for item in lexical_results if not is_test_chunk(
                    item.get("file_path") or "",
                    item.get("symbol_name") or "",
                )
            ]

        return fuse(
            query,
            semantic_results,
            lexical_results,
            rrf_k=self.rrf_k,
            lexical_weight=lexical_weight,
        )[:limit]


def fuse(
    query: str,
    semantic_results: list[dict],
    lexical_results: list[dict],
    rrf_k: int = 60,
    lexical_weight: float = 1.0,
) -> list[dict]:
    """Weighted Reciprocal Rank Fusion of the two candidate lists.

    ``lexical_weight`` scales keyword matches, except a symbol whose name is
    the whole query: a lookup by name must survive a low weight.

    Test chunks (by path convention or test-style name) are demoted by
    ``TEST_DEMOTION`` so implementations outrank tests for the same query.
    """
    wanted = normalize_identifiers(query).split()

    def weight(result, source):
        if source == "semantic":
            base = 1.0
        else:
            name = normalize_identifiers(result.get("symbol_name") or "").split()
            base = 1.0 if name == wanted else lexical_weight
        if is_test_chunk(
            result.get("file_path") or "",
            result.get("symbol_name") or "",
        ):
            return base * TEST_DEMOTION
        return base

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
            item["rrf_score"] += weight(result, source) / (rrf_k + rank)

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

    return ranked
