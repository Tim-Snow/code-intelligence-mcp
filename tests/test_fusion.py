from code_intelligence.evaluate_retrieval import (
    WEIGHTS,
    build_lexical_index,
    compare_weights,
    name_cases,
)
from code_intelligence.retrieval.hybrid import fuse


def result(identifier, name=None):
    return {
        "symbol_id": identifier,
        "symbol_name": name or identifier,
        "file_path": "a.py",
    }


def ids(results):
    return [item["symbol_id"] for item in results]


SEMANTIC = [result(f"s{n}") for n in range(40)]


def test_lower_weight_stops_noisy_keyword_matches_outranking_the_best():
    lexical = [result(f"x{n}") for n in range(29)] + [result("s29")]

    assert ids(fuse("how is it done", SEMANTIC, lexical))[0] == "s29"
    assert ids(fuse("how is it done", SEMANTIC, lexical, lexical_weight=0.25))[0] == "s0"


def test_exact_name_match_survives_zero_weight():
    lexical = [result("target", "loadConfig"), result("other", "saveConfig")]

    for query in ("loadConfig", "load_config"):
        ranked = ids(fuse(query, SEMANTIC, lexical, lexical_weight=0.0))
        assert ranked.index("target") < 10
        assert ranked.index("other") >= 40


def test_name_cases_and_weight_comparison(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.py").write_text("def alpha(): pass\ndef shared(): pass\n")
    (source / "b.py").write_text("def shared(): pass\n")
    store = build_lexical_index("demo", source, tmp_path / "lexical.db")
    try:
        by_name = name_cases(store, "demo")
    finally:
        store.close()
    assert by_name == [
        {"query": "alpha", "expected": [{"file": "a.py", "symbol": "alpha"}]}
    ]

    asked = []

    def candidates(query):
        asked.append(query)
        return [], [result("alpha")]

    rows = compare_weights([], by_name, candidates)

    assert asked == ["alpha"]
    assert [row["lexical_weight"] for row in rows] == list(WEIGHTS)
    assert all(row["names"]["recall@1"] == 1 for row in rows)
