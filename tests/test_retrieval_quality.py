"""Offline retrieval regression benchmark for the hybrid ranking pipeline.

The fixture uses a small, representative code corpus and deterministic
semantic candidates so it runs without Ollama or a live Qdrant server.
It measures retrieval/ranking behaviour, not embedding-model quality.
"""

import json
from pathlib import Path

from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.retrieval.hybrid import HybridRetriever
from code_intelligence.storage.lexical import LexicalStore

FIXTURE = Path(__file__).parent / "fixtures" / "retrieval_cases.json"

CORPUS = [
    (
        "load_project_config",
        "server.py",
        "load project config yaml parse enabled projects mapping",
    ),
    (
        "_unload_project",
        "server.py",
        "remove project runtime stop filesystem watcher close stores and delete qdrant collection",
    ),
    (
        "get_language_parser",
        "parsing.py",
        "thread local tree sitter parser pack worker thread parser cache",
    ),
    (
        "replace_file",
        "storage/lexical.py",
        "replace lexical records transactionally delete old chunks insert replacement rows",
    ),
    (
        "enqueue",
        "watcher.py",
        "debounce filesystem file events enqueue create modify delete paths",
    ),
    (
        "search",
        "retrieval/hybrid.py",
        "combine vector semantic candidates and lexical search results using reciprocal rank fusion",
    ),
]


class FakeEmbedder:
    def embed_texts(self, texts):
        return [texts[0]]


class FixtureVectorStore:
    def __init__(self, corpus):
        self.corpus = corpus

    def search(self, vector, limit=10, project=None, kinds=None):
        by_name = {item["symbol_name"]: item for item in self.corpus}
        names = vector
        results = []
        for rank, name in enumerate(names[:limit]):
            if name not in by_name:
                continue
            item = by_name[name]
            if kinds is not None and item.get("symbol_kind") not in kinds:
                continue
            results.append({**item, "score": 1.0 - rank * 0.01})
        return results


def make_chunk(symbol_name, file_path, source):
    return CodeChunk(
        project="evaluation",
        file_path=file_path,
        language="python",
        symbol_name=symbol_name,
        symbol_kind="function",
        parent_context=None,
        start_line=1,
        end_line=max(1, len(source.splitlines())),
        source=source,
        symbol_id=f"evaluation:{symbol_name}",
        qualified_name=symbol_name,
    )


def test_hybrid_retrieval_quality_regression(tmp_path):
    cases = json.loads(FIXTURE.read_text(encoding="utf-8"))
    lexical = LexicalStore(tmp_path / "lexical.db")
    chunks = [make_chunk(*item) for item in CORPUS]
    try:
        by_file = {}
        for chunk in chunks:
            by_file.setdefault(chunk.file_path, []).append(chunk)
        for file_path, file_chunks in by_file.items():
            lexical.replace_file("evaluation", file_path, file_chunks)

        semantic_orders = {case["query"]: case["semantic_order"] for case in cases}
        retriever = HybridRetriever(
            embedder=FakeEmbedder(),
            vector_store=FixtureVectorStore(
                [
                    {
                        "symbol_name": chunk.symbol_name,
                        "symbol_id": chunk.symbol_id,
                        "file_path": chunk.file_path,
                        "source": chunk.source,
                        "qualified_name": chunk.qualified_name,
                    }
                    for chunk in chunks
                ]
            ),
            lexical_store=lexical,
        )

        reciprocal_ranks = []
        hits_at_three = 0

        for case in cases:
            # The fake embedding adapter returns this fixed candidate order;
            # the real lexical index supplies the independent second ranking.
            retriever.embedder.embed_texts = lambda _texts, order=semantic_orders[case["query"]]: [
                order
            ]
            results = retriever.search(
                case["query"],
                project="evaluation",
                limit=5,
                candidate_limit=6,
            )
            ranked_ids = [item["symbol_id"] for item in results]
            expected_id = f"evaluation:{case['expected_symbol']}"

            if expected_id in ranked_ids[:3]:
                hits_at_three += 1
            rank = ranked_ids.index(expected_id) + 1 if expected_id in ranked_ids else None
            reciprocal_ranks.append(1 / rank if rank else 0)

        recall_at_three = hits_at_three / len(cases)
        mean_reciprocal_rank = sum(reciprocal_ranks) / len(reciprocal_ranks)

        assert recall_at_three >= 0.8
        assert mean_reciprocal_rank >= 0.6
    finally:
        lexical.close()
