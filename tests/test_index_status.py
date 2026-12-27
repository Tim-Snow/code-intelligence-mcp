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
from code_intelligence.reconcile import MANIFEST_FILENAME
from code_intelligence.storage.metadata import save_index_metadata


def _make_ctx(
    tmp_path,
    *,
    vector_count,
    lexical_count,
    metadata_chunk_count,
    file_states=None,
    manifest=False,
):
    """Build a fake MCP ``ctx`` with one stubbed runtime.

    When ``metadata_chunk_count`` is None, no ``index_metadata.json`` is
    written, so ``load_index_metadata`` returns None. ``file_states`` maps
    file paths to recorded digests (None values count as unsynced). When
    ``manifest`` is true, an ``index_manifest`` file is present in the index
    path so the repair hint does not treat the index as an interrupted
    rebuild.
    """
    vector_store = SimpleNamespace(count=lambda: vector_count)
    lexical_store = SimpleNamespace(
        count=lambda _project: lexical_count,
        edge_count=lambda _project: 0,
        file_states=lambda _project: dict(file_states or {}),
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
    if manifest:
        (tmp_path / MANIFEST_FILENAME).write_text("{}", encoding="utf-8")
    state = AppContext(
        projects={"proj": runtime},
        embedder=object(),
        lock=threading.RLock(),
    )
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))


def _report(ctx) -> dict:
    payload = json.loads(server.index_status(ctx))
    return payload["projects"][0]


def test_matching_counts_are_healthy(tmp_path):
    report = _report(
        _make_ctx(
            tmp_path,
            vector_count=1211,
            lexical_count=1211,
            metadata_chunk_count=1211,
        )
    )
    assert report["counts_match"] is True
    assert report["metadata_matches"] is True
    assert report["health"] == "healthy"


def test_stale_metadata_count_is_degraded(tmp_path):
    # Baseline regression: metadata recorded 1210 while the live index has
    # 1211 chunks; vector and lexical still agree with each other.
    report = _report(
        _make_ctx(
            tmp_path,
            vector_count=1211,
            lexical_count=1211,
            metadata_chunk_count=1210,
        )
    )
    assert report["counts_match"] is False
    assert report["metadata_matches"] is False
    assert report["health"] == "degraded"


def test_missing_metadata_is_not_degraded(tmp_path):
    report = _report(
        _make_ctx(
            tmp_path,
            vector_count=1211,
            lexical_count=1211,
            metadata_chunk_count=None,
        )
    )
    assert report["counts_match"] is True
    assert report["metadata_matches"] is True
    assert report["health"] == "healthy"


def test_store_mismatch_is_degraded(tmp_path):
    report = _report(
        _make_ctx(
            tmp_path,
            vector_count=1211,
            lexical_count=1210,
            metadata_chunk_count=1211,
        )
    )
    assert report["counts_match"] is False
    assert report["metadata_matches"] is True
    assert report["health"] == "degraded"


def test_healthy_project_requires_no_repair(tmp_path):
    report = _report(
        _make_ctx(
            tmp_path,
            vector_count=1211,
            lexical_count=1211,
            metadata_chunk_count=1211,
            manifest=True,
        )
    )
    assert report["repair"] == {
        "needed": False,
        "diverged_stores": [],
        "action": "none",
        "reason": None,
    }


def test_store_mismatch_names_diverged_stores_and_reconcile(tmp_path):
    report = _report(
        _make_ctx(
            tmp_path,
            vector_count=1211,
            lexical_count=1210,
            metadata_chunk_count=1211,
            manifest=True,
        )
    )
    repair = report["repair"]
    assert repair["needed"] is True
    assert repair["diverged_stores"] == ["vector", "lexical"]
    assert repair["action"] == "reconcile"
    assert "vector store holds 1211" in repair["reason"]


def test_stale_metadata_is_named_as_diverged_store(tmp_path):
    report = _report(
        _make_ctx(
            tmp_path,
            vector_count=1211,
            lexical_count=1211,
            metadata_chunk_count=1210,
            manifest=True,
        )
    )
    repair = report["repair"]
    assert repair["needed"] is True
    assert repair["diverged_stores"] == ["metadata"]
    assert repair["action"] == "reconcile"
    assert "chunk_count 1210" in repair["reason"]


def test_unsynced_files_request_reconcile(tmp_path):
    report = _report(
        _make_ctx(
            tmp_path,
            vector_count=1211,
            lexical_count=1211,
            metadata_chunk_count=1211,
            file_states={"a.py": "digest-a", "b.py": None},
            manifest=True,
        )
    )
    repair = report["repair"]
    assert repair["needed"] is True
    assert repair["diverged_stores"] == []
    assert repair["action"] == "reconcile"
    assert "pending cross-store update" in repair["reason"]


def test_interrupted_rebuild_requests_full(tmp_path):
    # State cleared while store records remain: reconciliation would trust
    # the empty recorded state, so the minimal correct repair is a full
    # rebuild.
    report = _report(
        _make_ctx(
            tmp_path,
            vector_count=1211,
            lexical_count=0,
            metadata_chunk_count=None,
            file_states={},
            manifest=False,
        )
    )
    repair = report["repair"]
    assert repair["needed"] is True
    assert repair["diverged_stores"] == ["vector", "lexical"]
    assert repair["action"] == "full"


def test_recorded_state_keeps_repair_on_reconcile(tmp_path):
    # Per-file recorded state survives even without the manifest, so a
    # reconcile remains the minimal repair.
    report = _report(
        _make_ctx(
            tmp_path,
            vector_count=1211,
            lexical_count=1210,
            metadata_chunk_count=1211,
            file_states={"a.py": "digest-a"},
            manifest=False,
        )
    )
    assert report["repair"]["action"] == "reconcile"
