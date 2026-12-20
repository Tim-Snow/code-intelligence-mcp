"""Tests for the ``index_status`` health check.

``counts_match`` must account for the persisted metadata ``chunk_count``
in addition to the live vector and lexical counts, so a stale metadata
count (e.g. 1210 recorded vs 1211 live after watcher activity) is
surfaced as degraded instead of silently reported healthy.
"""

import json
import threading
from types import SimpleNamespace

from code_intelligence import server
from code_intelligence.app import AppContext
from code_intelligence.storage.metadata import save_index_metadata


def _make_ctx(tmp_path, *, vector_count, lexical_count, metadata_chunk_count):
    """Build a fake MCP ``ctx`` with one stubbed runtime.

    When ``metadata_chunk_count`` is None, no ``index_metadata.json`` is
    written, so ``load_index_metadata`` returns None.
    """
    vector_store = SimpleNamespace(count=lambda: vector_count)
    lexical_store = SimpleNamespace(
        count=lambda _project: lexical_count,
        edge_count=lambda _project: 0,
        file_states=lambda _project: {},
    )
    runtime = SimpleNamespace(
        name="proj",
        root=tmp_path,
        index_path=tmp_path,
        index_lock=threading.RLock(),
        metrics_lock=threading.RLock(),
        vector_store=vector_store,
        lexical_store=lexical_store,
        last_indexed_at=None,
        last_error=None,
        indexed_files_total=0,
        indexed_chunks_total=0,
        failed_files_total=0,
        index_state="idle",
        index_done=0,
        index_total=0,
        index_error=None,
    )
    if metadata_chunk_count is not None:
        save_index_metadata(
            tmp_path,
            "test-model",
            768,
            "proj",
            metadata_chunk_count,
        )
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
    )
    return SimpleNamespace(
        request_context=SimpleNamespace(lifespan_context=state)
    )


def _report(ctx) -> dict:
    payload = json.loads(server.index_status(ctx))
    return payload["projects"][0]


def test_matching_counts_are_healthy(tmp_path):
    report = _report(_make_ctx(
        tmp_path,
        vector_count=1211,
        lexical_count=1211,
        metadata_chunk_count=1211,
    ))
    assert report["counts_match"] is True
    assert report["metadata_matches"] is True
    assert report["health"] == "healthy"


def test_stale_metadata_count_is_degraded(tmp_path):
    # Baseline regression: metadata recorded 1210 while the live index has
    # 1211 chunks; vector and lexical still agree with each other.
    report = _report(_make_ctx(
        tmp_path,
        vector_count=1211,
        lexical_count=1211,
        metadata_chunk_count=1210,
    ))
    assert report["counts_match"] is False
    assert report["metadata_matches"] is False
    assert report["health"] == "degraded"


def test_missing_metadata_is_not_degraded(tmp_path):
    report = _report(_make_ctx(
        tmp_path,
        vector_count=1211,
        lexical_count=1211,
        metadata_chunk_count=None,
    ))
    assert report["counts_match"] is True
    assert report["metadata_matches"] is True
    assert report["health"] == "healthy"


def test_store_mismatch_is_degraded(tmp_path):
    report = _report(_make_ctx(
        tmp_path,
        vector_count=1211,
        lexical_count=1210,
        metadata_chunk_count=1211,
    ))
    assert report["counts_match"] is False
    assert report["metadata_matches"] is True
    assert report["health"] == "degraded"