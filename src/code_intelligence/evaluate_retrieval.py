"""Measure retrieval quality with questions that have known answers.

``--mode lexical`` needs only the source tree. ``semantic`` and ``hybrid``
query a configured project's existing index with the configured embedding
model, so they need Ollama and Qdrant.
"""

import argparse
import json
import tempfile
from pathlib import Path

import yaml

from code_intelligence.chunking.ast import extract_chunks
from code_intelligence.discovery import discover_files
from code_intelligence.embedding import OllamaEmbedder
from code_intelligence.retrieval.hybrid import HybridRetriever
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.storage.metadata import load_index_metadata
from code_intelligence.storage.qdrant import CodeVectorStore, collection_name_for


BASE_DIR = Path(__file__).resolve().parents[2]
CUTOFFS = (1, 5, 10)


def first_relevant_rank(results: list[dict], expected: list[dict]) -> int | None:
    """Rank of the first result matching any expected file (and symbol)."""
    for rank, result in enumerate(results, start=1):
        for answer in expected:
            if result.get("file_path") == answer["file"] and (
                "symbol" not in answer
                or result.get("symbol_name") == answer["symbol"]
            ):
                return rank
    return None


def summarize(ranks: list[int | None]) -> dict[str, float]:
    total = len(ranks)
    summary = {
        f"recall@{k}": sum(1 for rank in ranks if rank and rank <= k) / total
        for k in CUTOFFS
    }
    summary[f"mrr@{max(CUTOFFS)}"] = sum(1 / rank for rank in ranks if rank) / total
    return summary


def evaluate(cases: list[dict], search) -> dict:
    ranks = [
        first_relevant_rank(search(case["query"])[: max(CUTOFFS)], case["expected"])
        for case in cases
    ]
    return {
        "cases": len(cases),
        **summarize(ranks),
        "ranks": [
            {"query": case["query"], "rank": rank}
            for case, rank in zip(cases, ranks)
        ],
    }


def build_lexical_index(project: str, root: Path, database: Path) -> LexicalStore:
    store = LexicalStore(database)
    for source_file in discover_files(root):
        store.replace_file(
            project,
            source_file.relative_path,
            extract_chunks(
                path=source_file.path,
                relative_path=source_file.relative_path,
                language=source_file.language,
                source=source_file.path.read_bytes(),
                project=project,
            ),
        )
    return store


def _print(mode: str, result: dict):
    print(f"\n{mode} ({result['cases']} cases)")
    for name, value in result.items():
        if name not in ("cases", "ranks"):
            print(f"  {name:10} {value:.3f}")
    for item in result["ranks"]:
        if item["rank"] is None or item["rank"] > 5:
            print(f"  miss@5: rank={item['rank']} {item['query']!r}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate code retrieval")
    parser.add_argument("cases", type=Path, help="JSON list of {query, expected}")
    parser.add_argument("--project", help="Project name from config/projects.yaml")
    parser.add_argument(
        "--root", type=Path, help="Source tree (lexical mode, no configured index)"
    )
    parser.add_argument(
        "--mode",
        choices=("lexical", "semantic", "hybrid", "all"),
        default="all",
    )
    parser.add_argument("--output", type=Path, help="Also write results as JSON")
    args = parser.parse_args()

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if not cases:
        raise SystemExit("No evaluation cases")
    report = {}

    if args.root:
        if args.mode != "lexical":
            raise SystemExit("--root only supports --mode lexical")
        with tempfile.TemporaryDirectory() as directory:
            store = build_lexical_index(
                "evaluation", args.root, Path(directory) / "lexical.db"
            )
            try:
                report["lexical"] = evaluate(
                    cases,
                    lambda query: store.search(query, "evaluation", limit=40),
                )
            finally:
                store.close()
    else:
        if not args.project:
            raise SystemExit("Specify --project, or --root with --mode lexical")
        report = _evaluate_project(cases, args.project, args.mode)

    for mode, result in report.items():
        if mode != "configuration":
            _print(mode, result)

    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _evaluate_project(cases: list[dict], project: str, mode: str) -> dict:
    projects = yaml.safe_load(
        (BASE_DIR / "config" / "projects.yaml").read_text(encoding="utf-8")
    )["projects"]
    indexing = yaml.safe_load(
        (BASE_DIR / "config" / "indexing.yaml").read_text(encoding="utf-8")
    )
    if project not in projects:
        raise SystemExit(f"Unknown project: {project}")

    index_path = Path(projects[project]["index_path"])
    settings = indexing["embedding"]
    qdrant = indexing.get("qdrant") or {}

    metadata = load_index_metadata(index_path)
    if not metadata:
        raise SystemExit(f"No index at {index_path}; index the project first")
    if (
        metadata.get("embedding_model") != settings["model"]
        or metadata.get("embedding_dimensions") != settings["dimensions"]
    ):
        raise SystemExit("Index was built with a different embedding model")

    lexical = LexicalStore(index_path / "lexical.db")
    vector = None
    embedder = None
    try:
        vector = CodeVectorStore(
            url=qdrant.get("url", "http://localhost:6333"),
            collection_name=collection_name_for(project),
            dimensions=settings["dimensions"],
            timeout=int(qdrant.get("timeout", 60)),
        )
        embedder = OllamaEmbedder(
            **{
                key: settings[key]
                for key in (
                    "base_url", "model", "dimensions", "batch_size", "timeout"
                )
            }
        )
        retriever = HybridRetriever(embedder, vector, lexical)
        searches = {
            "lexical": lambda q: lexical.search(q, project, limit=40),
            "semantic": lambda q: vector.search(
                embedder.embed_texts([q])[0], limit=40, project=project
            ),
            # Same candidate depth as the search_code tool.
            "hybrid": lambda q: retriever.search(
                q, project, limit=max(CUTOFFS), candidate_limit=40
            ),
        }
        report = {
            "configuration": {
                "project": project,
                "model": settings["model"],
                "dimensions": settings["dimensions"],
                "chunks": lexical.count(project),
            }
        }
        for name, search in searches.items():
            if mode in (name, "all"):
                report[name] = evaluate(cases, search)
        return report
    finally:
        if embedder is not None:
            embedder.close()
        if vector is not None:
            vector.close()
        lexical.close()


if __name__ == "__main__":
    main()
