import json
import threading
from types import SimpleNamespace

import pytest

from code_intelligence import question_maintainer
from code_intelligence.evaluate_retrieval import (
    build_lexical_index,
    load_cases,
    stale_reason,
    symbol_hashes,
)
from code_intelligence.generate_questions import (
    clean_question,
    generate_cases,
    sample_symbols,
    topic_words,
    update_question_set,
)


def test_questions_naming_the_symbol_are_rejected():
    assert clean_question("What does loadConfig do here?", "loadConfig") is None
    assert clean_question("How do we load config files?", "load_config") is None
    assert clean_question("Here is a question.", "load_config") is None
    assert (
        clean_question('<think>hmm?</think>\n"How are settings read?"', "load_config")
        == "How are settings read?"
    )
    # An ordinary word is allowed.
    assert clean_question("How does search rank results?", "search")


@pytest.mark.parametrize(
    "question",
    [
        "What does this function do?",
        "What does this Rust struct represent in the project?",
        "What does the given code calculate?",
    ],
)
def test_questions_that_only_point_at_code_are_rejected(question):
    assert clean_question(question, "total") is None


@pytest.mark.parametrize(
    "question, symbol",
    [
        ("How are totals computed in src/shop/basket.ts?", "total"),
        ("How does basket.go apply a discount?", "total"),
        ("What does `total` add up for a basket?", "total"),
        ("How does pt1 combine the basket prices?", "pt1"),
    ],
)
def test_questions_that_give_away_the_answer_are_rejected(question, symbol):
    assert clean_question(question, symbol) is None


def test_paths_reach_the_model_as_topic_words():
    assert topic_words("src/shop/orderBasket.ts") == "shop order basket"


def test_specific_questions_are_accepted():
    question = "How is the total price of a basket with discounts calculated?"
    assert clean_question(question, "total") == question


def test_generated_cases_are_valid_and_skip_tests(tmp_path):
    source = tmp_path / "source"
    (source / "tests").mkdir(parents=True)
    body = "\n" + "    x = 1\n" * 5
    (source / "a.py").write_text(f"def alpha():{body}\ndef beta():{body}")
    (source / "b.py").write_text(f"def gamma():{body}\ndef tiny(): pass\n")
    (source / "tests" / "test_a.py").write_text(f"def check():{body}")
    store = build_lexical_index("demo", source, tmp_path / "lexical.db")
    try:
        symbols = sample_symbols(store, "demo")
        names = [symbol["symbol_name"] for symbol in symbols]
        assert sorted(names) == ["alpha", "beta", "gamma"]
        # Both files are covered before either is sampled twice.
        assert {s["file_path"] for s in symbols[:2]} == {"a.py", "b.py"}

        replies = iter(f"What is behaviour number {n}?" for n in range(3))
        hashes = symbol_hashes(store, "demo")
        cases = generate_cases(symbols, lambda _: next(replies), 2, "stub", hashes)
        assert len(cases) == 2
        assert not any(stale_reason(case, hashes) for case in cases)

        path = tmp_path / "cases.json"
        path.write_text(json.dumps(cases))
        assert load_cases(path) == cases
    finally:
        store.close()


BODY = "\n" + "    x = 1\n" * 5


def test_only_expired_generated_questions_are_replaced(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    code = source / "a.py"
    code.write_text(f"def alpha():{BODY}\ndef beta():{BODY}")
    path = tmp_path / "set.json"
    database = tmp_path / "lexical.db"
    asked = []

    def ask(_prompt):
        asked.append(1)
        return f"What is behaviour number {len(asked)}?"

    def update():
        build_lexical_index("demo", source, database).close()
        return update_question_set(path, database, "demo", ask, 2, "stub")

    assert update() == "2 questions (2 new, 0 retired)"
    mine = {"query": "Mine?", "expected": [{"file": "gone.py"}]}
    path.write_text(json.dumps([mine, *json.loads(path.read_text())]))
    before = {c["expected"][0].get("symbol"): c for c in load_cases(path)}

    # Reformatting is not a change, so the model is not called again.
    code.write_text(code.read_text().replace("x = 1", "x  =  1"))
    assert update() is None
    assert len(asked) == 2

    code.write_text(f"def alpha():{BODY}\ndef beta():{BODY}    return x\n")
    assert update() == "3 questions (1 new, 1 retired)"
    after = {c["expected"][0].get("symbol"): c for c in load_cases(path)}
    assert after["alpha"] == before["alpha"]
    assert after["beta"]["query"] != before["beta"]["query"]
    assert after[None] == mine


def test_model_failure_leaves_the_set_untouched(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.py").write_text(f"def alpha():{BODY}")
    path = tmp_path / "set.json"
    database = tmp_path / "lexical.db"
    build_lexical_index("demo", source, database).close()
    update_question_set(path, database, "demo", lambda _: "What is this doing?", 1, "stub")
    original = path.read_text()
    (source / "a.py").write_text(f"def alpha():{BODY}    return x\n")
    build_lexical_index("demo", source, database).close()

    def fail(_prompt):
        raise RuntimeError("model unavailable")

    with pytest.raises(RuntimeError):
        update_question_set(path, database, "demo", fail, 1, "stub")
    assert path.read_text() == original


def test_maintainer_generates_at_once_then_waits_for_quiet(tmp_path, monkeypatch):
    monkeypatch.setattr(question_maintainer, "LOCAL_DIR", tmp_path / "local")
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.py").write_text(f"def alpha():{BODY}")
    database = tmp_path / "lexical.db"
    build_lexical_index("demo", source, database).close()
    state = SimpleNamespace(
        lock=threading.RLock(),
        watcher=None,
        projects={"demo": SimpleNamespace(name="demo", index_path=tmp_path)},
    )
    maintainer = question_maintainer.QuestionMaintainer(
        state, {"model": "stub", "count": 1, "quiet_minutes": 10}, "http://unused"
    )
    path = tmp_path / "local" / "demo.json"

    def ask(_):
        return "What is this doing?"

    maintainer.step(ask, now=0)
    original = path.read_text()

    (source / "a.py").write_text(f"def alpha():{BODY}    return x\n")
    store = build_lexical_index("demo", source, database)
    store.mark_pending("demo", "a.py")  # any change of recorded state
    store.close()
    maintainer.step(ask, now=100)
    maintainer.step(ask, now=600)
    assert path.read_text() == original

    maintainer.step(ask, now=701)
    assert path.read_text() != original
