import json
from pathlib import Path

import pytest

from code_intelligence.evaluate_retrieval import (
    build_lexical_index,
    first_relevant_rank,
    load_cases,
    stale_reason,
    summarize,
    symbol_hashes,
)

REPOSITORY = Path(__file__).resolve().parents[1]


def test_metrics():
    results = [{"file_path": "a.py", "symbol_name": "x"}, {"file_path": "b.py", "symbol_name": "y"}]

    assert first_relevant_rank(results, [{"file": "b.py", "symbol": "y"}]) == 2
    assert first_relevant_rank(results, [{"file": "a.py"}]) == 1
    assert first_relevant_rank(results, [{"file": "c.py"}]) is None
    assert summarize([1, 2, None, None]) == {
        "recall@1": 0.25,
        "recall@5": 0.5,
        "recall@10": 0.5,
        "mrr@10": 0.375,
    }


def test_evaluation_cases_point_at_existing_symbols(tmp_path):
    """Keeps the question set from rotting as the code moves."""
    cases = json.loads((REPOSITORY / "evaluation" / "code_intelligence.json").read_text())
    store = build_lexical_index("evaluation", REPOSITORY / "src", tmp_path / "lexical.db")
    try:
        known = {
            (f"src/{path}", name)
            for path, name in store.fetchall("SELECT file_path, symbol_name FROM code_chunks_fts")
        }
    finally:
        store.close()

    for case in cases:
        for answer in case["expected"]:
            assert (answer["file"], answer["symbol"]) in known, case["query"]


def test_invalid_cases_are_rejected(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text('[{"query": "", "expected": [{"file": "a.py"}]}]')

    with pytest.raises(SystemExit, match="case 1"):
        load_cases(path)


def test_unindexed_answers_are_reported(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.py").write_text("def alpha(): pass\n")
    store = build_lexical_index("demo", source, tmp_path / "lexical.db")
    cases = [
        {
            "query": "q",
            "expected": [
                {"file": "a.py"},
                {"file": "a.py", "symbol": "alpha"},
                {"file": "a.py", "symbol": "typo"},
                {"file": "missing.py"},
            ],
        }
    ]
    try:
        hashes = symbol_hashes(store, "demo")
        reasons = [
            stale_reason({"query": "q", "expected": [answer]}, hashes)
            for answer in cases[0]["expected"]
        ]
        assert reasons == [
            None,
            None,
            "not indexed: a.py typo",
            "not indexed: missing.py",
        ]
    finally:
        store.close()
