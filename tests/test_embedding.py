"""Unit tests for OllamaEmbedder request handling.

Runs without a live Ollama server: the HTTP layer is mocked with
httpx.MockTransport and sleeps are stubbed out.
"""

import httpx
import pytest

from code_intelligence.embedding import OllamaEmbedder

MODEL = "qwen3-embedding:4b"
DIMENSIONS = 4
VECTORS = [[0.1] * DIMENSIONS, [0.2] * DIMENSIONS]


def _embedder(fail_times: int, max_attempts: int = 3):
    """An OllamaEmbedder whose client fails `fail_times` requests, then succeeds."""
    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if state["calls"] <= fail_times:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(
            200, json={"model": MODEL, "embeddings": VECTORS}
        )

    embedder = OllamaEmbedder(model=MODEL, dimensions=DIMENSIONS,
                              max_attempts=max_attempts)
    original = embedder.client
    original.close()
    embedder.client = httpx.Client(transport=httpx.MockTransport(handler))
    return embedder, state


def test_retries_transient_timeouts_then_succeeds(monkeypatch):
    monkeypatch.setattr("code_intelligence.embedding.time.sleep", lambda d: None)

    embedder, state = _embedder(fail_times=2)
    try:
        vectors = embedder.embed_texts(["a", "b"])
    finally:
        embedder.client.close()

    assert state["calls"] == 3
    assert vectors == VECTORS


def test_connect_error_is_retried(monkeypatch):
    monkeypatch.setattr("code_intelligence.embedding.time.sleep", lambda d: None)

    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if state["calls"] == 1:
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(
            200, json={"model": MODEL, "embeddings": VECTORS}
        )

    embedder = OllamaEmbedder(model=MODEL, dimensions=DIMENSIONS)
    original = embedder.client
    original.close()
    embedder.client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        vectors = embedder.embed_texts(["a", "b"])
    finally:
        embedder.client.close()

    assert state["calls"] == 2
    assert vectors == VECTORS


def test_raises_after_exhausting_attempts(monkeypatch):
    monkeypatch.setattr("code_intelligence.embedding.time.sleep", lambda d: None)

    embedder, state = _embedder(fail_times=99)
    try:
        with pytest.raises(RuntimeError, match="after 3 attempts"):
            embedder.embed_texts(["a", "b"])
    finally:
        embedder.client.close()

    assert state["calls"] == 3


def test_max_attempts_one_does_not_retry():
    embedder, state = _embedder(fail_times=99, max_attempts=1)
    try:
        with pytest.raises(RuntimeError, match="after 1 attempt"):
            embedder.embed_texts(["a", "b"])
    finally:
        embedder.client.close()

    assert state["calls"] == 1


def test_http_error_is_not_retried_and_reports_body():
    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        return httpx.Response(
            400, json={"error": "input is too long for the context window"}
        )

    embedder = OllamaEmbedder(model=MODEL, dimensions=DIMENSIONS)
    original = embedder.client
    original.close()
    embedder.client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(RuntimeError, match="400 Bad Request") as excinfo:
            embedder.embed_texts(["a", "b"])
        assert "input is too long" in str(excinfo.value)
    finally:
        embedder.client.close()

    assert state["calls"] == 1


def test_empty_texts_makes_no_request():
    embedder, state = _embedder(fail_times=0)
    try:
        assert embedder.embed_texts([]) == []
    finally:
        embedder.client.close()

    assert state["calls"] == 0
