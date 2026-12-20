"""Measure retrieval quality with questions that have known answers.

``--mode lexical`` needs only the source tree. ``semantic`` and ``hybrid``
query a configured project's existing index with the configured embedding
model, so they need Ollama and Qdrant.

Question sets about your own repositories belong in ``evaluation/local/``,
which is not tracked by Git. ``--local`` runs all of them and records the
results there.
"""

import argparse
import hashlib
import json
import random
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import yaml

from code_intelligence.chunking.ast import extract_chunks
from code_intelligence.chunking.docs import extract_doc_chunks
from code_intelligence.constants import (
    DEFAULT_QDRANT_TIMEOUT,
    DEFAULT_QDRANT_URL,
    resolve_index_path,
)
from code_intelligence.discovery import DOC_LANGUAGE_SET, discover_files
from code_intelligence.embedding import OllamaEmbedder
from code_intelligence.retrieval.hybrid import HybridRetriever, fuse
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.storage.metadata import load_index_metadata
from code_intelligence.storage.qdrant import CodeVectorStore, collection_name_for


BASE_DIR = Path(__file__).resolve().parents[2]
# Git-ignored: question sets and results describe private repositories.
LOCAL_DIR = BASE_DIR / "evaluation" / "local"
CUTOFFS = (1, 5, 10)
WEIGHTS = (1.0, 0.75, 0.5, 0.25, 0.1, 0.0)
NAME_CASES = 50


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


def load_cases(path: Path) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise SystemExit(f"{path}: expected a non-empty list of cases")
    for number, case in enumerate(cases, start=1):
        if not (
            isinstance(case, dict)
            and str(case.get("query", "")).strip()
            and case.get("expected")
            and all("file" in answer for answer in case["expected"])
        ):
            raise SystemExit(
                f"{path}: case {number} needs a query and expected files"
            )
    return cases


def symbol_hashes(store: LexicalStore, project: str) -> dict[tuple[str, str], str]:
    """Fingerprint of the code behind each indexed (file, symbol).

    Whitespace is ignored, so reformatting does not count as a change.
    """
    sources: dict[tuple[str, str], list[str]] = {}
    for path, symbol, source in store.fetchall(
        "SELECT file_path, symbol_name, source FROM code_chunks_fts "
        "WHERE project = ?",
        (project,),
    ):
        sources.setdefault((path, symbol), []).append(" ".join(source.split()))
    return {
        key: hashlib.sha256("\0".join(sorted(parts)).encode()).hexdigest()[:16]
        for key, parts in sources.items()
    }


def stale_reason(case: dict, hashes: dict[tuple[str, str], str]) -> str | None:
    """Why a case can no longer be scored, or None if it can.

    A typo or a moved symbol would otherwise look like a retrieval miss.
    Generated cases also expire when the code they were written from changes.
    """
    files = {path for path, _symbol in hashes}
    found = [
        (answer["file"], answer["symbol"]) in hashes
        if "symbol" in answer
        else answer["file"] in files
        for answer in case["expected"]
    ]
    if not any(found):
        names = ", ".join(
            f"{a['file']} {a.get('symbol', '')}".strip() for a in case["expected"]
        )
        return f"not indexed: {names}"

    if "source_hash" in case:
        answer = case["expected"][0]
        current = hashes.get((answer["file"], answer.get("symbol")))
        if current != case["source_hash"]:
            return "code changed since the question was generated"
    return None


def name_cases(store: LexicalStore, project: str, count: int = NAME_CASES) -> list[dict]:
    """Lookups by exact symbol name, for names defined in only one file."""
    files: dict[str, set[str]] = {}
    for name, path in store.fetchall(
        "SELECT symbol_name, file_path FROM code_chunks_fts "
        "WHERE project = ? AND symbol_name NOT LIKE '<%'",
        (project,),
    ):
        files.setdefault(name, set()).add(path)
    unique = sorted(
        (name, next(iter(paths)))
        for name, paths in files.items()
        if len(paths) == 1
    )
    sample = random.Random(0).sample(unique, min(count, len(unique)))
    return [
        {"query": name, "expected": [{"file": path, "symbol": name}]}
        for name, path in sample
    ]


def compare_weights(
    question_cases: list[dict], by_name: list[dict], candidates
) -> list[dict]:
    """Score every weight on the same candidates, embedding each query once."""
    sets = {"questions": question_cases, "names": by_name}
    fetched = {
        case["query"]: candidates(case["query"])
        for cases in sets.values()
        for case in cases
    }
    rows = []
    for value in WEIGHTS:
        row = {"lexical_weight": value}
        for label, cases in sets.items():
            if cases:
                row[label] = evaluate(
                    cases,
                    lambda q: fuse(q, *fetched[q], lexical_weight=value),
                )
        rows.append(row)
    return rows


def print_weights(rows: list[dict]):
    for label, title in (
        ("questions", "Your questions"),
        ("names", "Lookups by symbol name"),
    ):
        if label not in rows[0]:
            continue
        print(f"\n{title} ({rows[0][label]['cases']} cases)")
        print("  weight  recall@1  recall@5  recall@10  mrr@10")
        for row in rows:
            r = row[label]
            print(
                f"  {row['lexical_weight']:<6}  {r['recall@1']:<8.3f}  "
                f"{r['recall@5']:<8.3f}  {r['recall@10']:<9.3f}  {r['mrr@10']:.3f}"
            )


def build_lexical_index(project: str, root: Path, database: Path) -> LexicalStore:
    store = LexicalStore(database)
    for source_file in discover_files(root):
        if source_file.language in DOC_LANGUAGE_SET:
            chunks = extract_doc_chunks(
                path=source_file.path,
                relative_path=source_file.relative_path,
                language=source_file.language,
                source=source_file.path.read_bytes(),
                project=project,
            )
        else:
            chunks = extract_chunks(
                path=source_file.path,
                relative_path=source_file.relative_path,
                language=source_file.language,
                source=source_file.path.read_bytes(),
                project=project,
            )
        store.replace_file(project, source_file.relative_path, chunks)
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
    parser.add_argument(
        "cases",
        type=Path,
        nargs="?",
        help="JSON list of {query, expected}; omit with --local",
    )
    parser.add_argument("--project", help="Project name from config/projects.yaml")
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run every evaluation/local/<project>.json and record the results",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only verify that expected answers are indexed (no services needed)",
    )
    parser.add_argument(
        "--root", type=Path, help="Source tree (lexical mode, no configured index)"
    )
    parser.add_argument(
        "--mode",
        choices=("lexical", "semantic", "hybrid", "all"),
        default="all",
    )
    parser.add_argument(
        "--compare-weights",
        action="store_true",
        help="Score hybrid search at several lexical weights",
    )
    parser.add_argument("--output", type=Path, help="Also write results as JSON")
    args = parser.parse_args()

    if args.compare_weights and (args.root or args.check or args.mode != "all"):
        parser.error("--compare-weights cannot be combined with --root, --check or --mode")

    if args.local:
        if args.cases or args.project or args.root or args.output:
            parser.error("--local takes no cases, --project, --root or --output")
        _run_local(args.mode, args.check, args.compare_weights)
        return

    if not args.cases:
        parser.error("Specify a cases file or --local")
    cases = load_cases(args.cases)

    if args.root:
        if args.mode != "lexical" or args.check:
            parser.error("--root only supports --mode lexical")
        with tempfile.TemporaryDirectory() as directory:
            store = build_lexical_index(
                "evaluation", args.root, Path(directory) / "lexical.db"
            )
            try:
                report = {"lexical": evaluate(
                    cases,
                    lambda query: store.search(query, "evaluation", limit=40),
                )}
            finally:
                store.close()
    else:
        if not args.project:
            parser.error("Specify --project, or --root with --mode lexical")
        report = _evaluate_project(
            cases, args.project, args.mode, args.check, args.compare_weights
        )

    _finish(report, args.output)


def _run_local(mode: str, check: bool, compare: bool = False):
    paths = sorted(LOCAL_DIR.glob("*.json"))
    if not paths:
        raise SystemExit(f"No question sets. Create {LOCAL_DIR}/<project>.json")

    failed = []
    for path in paths:
        project = path.stem
        print(f"\n=== {project} ===")
        try:
            report = _evaluate_project(
                load_cases(path), project, mode, check, compare
            )
        except SystemExit as error:
            print(error)
            failed.append(project)
            continue
        output = None
        if not check:
            # A new file per run keeps earlier results for comparison.
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            suffix = "-weights" if compare else ""
            output = LOCAL_DIR / "results" / f"{project}-{stamp}{suffix}.json"
        _finish(report, output)

    if failed:
        raise SystemExit(f"\nNot evaluated: {', '.join(failed)}")


def _finish(report: dict, output: Path | None):
    for mode, result in report.items():
        if mode == "weights":
            print_weights(result)
        elif mode != "configuration":
            _print(mode, result)

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nRecorded: {output}")


def _evaluate_project(
    cases: list[dict],
    project: str,
    mode: str,
    check: bool = False,
    compare: bool = False,
) -> dict:
    projects = yaml.safe_load(
        (BASE_DIR / "config" / "projects.yaml").read_text(encoding="utf-8")
    )["projects"]
    indexing = yaml.safe_load(
        (BASE_DIR / "config" / "indexing.yaml").read_text(encoding="utf-8")
    )
    if project not in projects:
        raise SystemExit(f"Unknown project: {project}")

    index_path = resolve_index_path(project, projects[project])
    database = index_path / "lexical.db"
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
    if not database.is_file():
        raise SystemExit(f"No lexical index at {database}")

    lexical = LexicalStore(database)
    vector = None
    embedder = None
    try:
        hashes = symbol_hashes(lexical, project)
        usable = []
        stale = []
        for case in cases:
            reason = stale_reason(case, hashes)
            if reason:
                stale.append(f"{case['query']!r}: {reason}")
            else:
                usable.append(case)
        if stale:
            print(f"Skipping {len(stale)} stale case(s):\n  " + "\n  ".join(stale))
        if check:
            if stale:
                raise SystemExit(f"{len(stale)} of {len(cases)} cases are stale")
            print(f"{len(cases)} cases OK")
            return {}
        if not usable:
            raise SystemExit("No usable cases left")
        cases = usable
        # Runs are only comparable when they scored the same questions.
        question_set = hashlib.sha256(
            json.dumps(cases, sort_keys=True).encode()
        ).hexdigest()[:12]

        vector = CodeVectorStore(
            url=qdrant.get("url", DEFAULT_QDRANT_URL),
            collection_name=collection_name_for(project),
            dimensions=settings["dimensions"],
            timeout=int(qdrant.get("timeout", DEFAULT_QDRANT_TIMEOUT)),
        )
        chunks = lexical.count(project)
        if mode != "lexical" and vector.count() != chunks:
            raise SystemExit(
                "Qdrant and SQLite chunk counts differ; run "
                f"index_project {project} first"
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
        lexical_weight = float(
            (indexing.get("retrieval") or {}).get("lexical_weight", 1.0)
        )
        searches = {
            "lexical": lambda q: lexical.search(q, project, limit=40),
            "semantic": lambda q: vector.search(
                embedder.embed_texts([q])[0], limit=40, project=project
            ),
            # Same candidate depth as the search_code tool.
            "hybrid": lambda q: retriever.search(
                q, project, limit=max(CUTOFFS), candidate_limit=40,
                lexical_weight=lexical_weight,
            ),
        }
        report = {
            "configuration": {
                "project": project,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "model": settings["model"],
                "dimensions": settings["dimensions"],
                "chunks": chunks,
                "question_set": question_set,
                "skipped_stale": len(stale),
                "lexical_weight": lexical_weight,
            }
        }
        if compare:
            report["weights"] = compare_weights(
                cases,
                name_cases(lexical, project),
                lambda q: (searches["semantic"](q), searches["lexical"](q)),
            )
            return report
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
