from code_intelligence.evaluate_retrieval import (
    WEIGHTS,
    build_lexical_index,
    compare_weights,
    name_cases,
)
from code_intelligence.retrieval.hybrid import (
    HybridRetriever,
    TEST_DEMOTION,
    fuse,
    is_test_chunk,
)


def result(identifier, name=None):
    return {
        "symbol_id": identifier,
        "symbol_name": name or identifier,
        "file_path": "a.py",
    }


def ids(results):
    return [item["symbol_id"] for item in results]


SEMANTIC = [result(f"s{n}") for n in range(40)]


def test_is_test_chunk_detects_common_conventions():
    assert is_test_chunk("src/app.py", "run") is False
    assert is_test_chunk("src/service.rs", "Service") is False
    assert is_test_chunk("tests/test_run.py", "test_run") is True
    assert is_test_chunk("src/app_test.go", "TestRun") is True
    assert is_test_chunk("src/app.test.ts", "run") is True
    assert is_test_chunk("src/main/java/FooTest.java", "FooTest") is True
    assert is_test_chunk("src/main/java/TestFoo.java", "TestFoo") is True
    assert is_test_chunk("src/conftest.py", "fixture_x") is True
    # Name-based detection for test files outside conventional paths.
    assert is_test_chunk("src/runner.py", "test_run") is True
    assert is_test_chunk("src/runner.py", "TestRunner") is True


def test_impl_outranks_test_chunk_with_equal_ranks():
    """A test chunk must not outrank an implementation for the same query."""
    impl = {"symbol_id": "impl", "symbol_name": "run", "file_path": "src/run.py"}
    test = {
        "symbol_id": "tst",
        "symbol_name": "test_run",
        "file_path": "tests/test_run.py",
    }
    semantic = [test, impl]
    lexical = [test, impl]

    ranked = ids(fuse("how does run work", semantic, lexical))
    assert ranked[0] == "impl"

    # Without demotion the top semantic rank would win outright.
    assert TEST_DEMOTION < 1.0


class _FakeEmbedder:
    def embed_texts(self, texts):
        return [[0.0]]


class _CountingEmbedder:
    def __init__(self):
        self.calls = 0

    def embed_texts(self, texts):
        self.calls += 1
        return [[float(self.calls)]]


def test_identical_queries_reuse_cached_embeddings(monkeypatch):
    import code_intelligence.retrieval.hybrid as hybrid_module

    embedder = _CountingEmbedder()
    retriever = HybridRetriever(
        embedder=embedder,
        vector_store=_StubVectorStore([]),
        lexical_store=_StubLexicalStore([]),
    )

    # The same query at different limits must not re-embed.
    retriever.search("lock scope", limit=5)
    retriever.search("lock scope", limit=10)
    assert embedder.calls == 1

    # A distinct query embeds separately.
    retriever.search("other query")
    assert embedder.calls == 2

    # An expired cache entry forces a fresh embedding.
    monkeypatch.setattr(hybrid_module, "QUERY_EMBED_CACHE_TTL", 0.0)
    retriever.search("lock scope")
    assert embedder.calls == 3


def test_query_cache_stays_bounded(monkeypatch):
    import code_intelligence.retrieval.hybrid as hybrid_module

    monkeypatch.setattr(hybrid_module, "QUERY_EMBED_CACHE_SIZE", 4)
    retriever = HybridRetriever(
        embedder=_FakeEmbedder(),
        vector_store=_StubVectorStore([]),
        lexical_store=_StubLexicalStore([]),
    )

    for index in range(20):
        retriever.search(f"distinct query {index}")
        assert len(retriever._query_cache) <= hybrid_module.QUERY_EMBED_CACHE_SIZE


class _StubVectorStore:
    def __init__(self, results):
        self.results = results

    def search(self, vector, limit=10, project=None, kinds=None):
        return list(self.results)


class _StubLexicalStore:
    def __init__(self, results):
        self.results = results

    def search(self, query, project=None, limit=10, kinds=None):
        return list(self.results)


def test_exclude_tests_drops_test_candidates_before_fusion():
    impl = {
        "symbol_id": "impl",
        "symbol_name": "load_config",
        "file_path": "src/config.py",
        "score": 0.9,
    }
    test = {
        "symbol_id": "tst",
        "symbol_name": "test_load_config",
        "file_path": "tests/test_config.py",
        "score": 0.95,
    }
    retriever = HybridRetriever(
        embedder=_FakeEmbedder(),
        vector_store=_StubVectorStore([test, impl]),
        lexical_store=_StubLexicalStore([test, impl]),
    )

    with_excluded = retriever.search(
        "how does config loading work", exclude_tests=True
    )
    assert ids(with_excluded) == ["impl"]

    included = retriever.search("how does config loading work")
    assert set(ids(included)) == {"impl", "tst"}
    assert ids(included)[0] == "impl"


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
