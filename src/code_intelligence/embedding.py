
import logging
import time
from dataclasses import dataclass

import httpx

from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.constants import DEFAULT_EMBEDDING_MODEL, DEFAULT_OLLAMA_BASE_URL
from code_intelligence.discovery import DOC_LANGUAGE_SET

logger = logging.getLogger("code-intelligence.embedding")


@dataclass
class EmbeddedChunk:
    chunk: CodeChunk
    vector: list[float]


class OllamaEmbedder:
    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        model: str = DEFAULT_EMBEDDING_MODEL,
        dimensions: int = 2560,
        batch_size: int = 16,
        timeout: float = 120,
        max_attempts: int = 3,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.timeout = timeout
        self.max_attempts = max(1, max_attempts)

        self.client = httpx.Client(timeout=timeout)

    def close(self):
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


    @staticmethod
    def format_chunk(chunk: CodeChunk) -> str:
        metadata = [
            f"Language: {chunk.language}",
            f"File: {chunk.file_path}",
            f"Kind: {chunk.symbol_kind}",
            f"Symbol: {chunk.qualified_name}",
        ]

        if chunk.parent_context:
            metadata.append(f"Context: {chunk.parent_context}")

        metadata.append(
            f"Lines: {chunk.start_line}-{chunk.end_line}"
        )

        if chunk.language in DOC_LANGUAGE_SET:
            body_label = "Content"
        else:
            body_label = "Source code"

        return (
            "\n".join(metadata)
            + f"\n\n{body_label}:\n"
            + chunk.source
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        response = None

        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self.client.post(
                    f"{self.base_url}/api/embed",
                    json={
                        "model": self.model,
                        "input": texts,
                        # truncate=true so oversized chunks are truncated by
                        # Ollama instead of failing the whole batch with 400
                        # "input length exceeds the context length".
                        "truncate": True,
                    },
                )
                break
            except httpx.TransportError as exc:
                if attempt == self.max_attempts:
                    raise RuntimeError(
                        f"Embedding request failed after "
                        f"{self.max_attempts} attempts: {exc}"
                    ) from exc

                delay = 2 * attempt
                logger.warning(
                    "Embedding request failed (%s); retrying in %ss "
                    "(attempt %d of %d)",
                    exc, delay, attempt, self.max_attempts,
                )
                time.sleep(delay)

        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Ollama /api/embed returned "
                f"{exc.response.status_code} {exc.response.reason_phrase}: "
                f"{exc.response.text[:500]}"
            ) from exc

        data = response.json()

        if data.get("model") != self.model:
            raise RuntimeError(
                f"Unexpected embedding model: {data.get('model')}"
            )

        vectors = data.get("embeddings")

        if vectors is None or len(vectors) != len(texts):
            raise RuntimeError(
                "Embedding response count does not match input count"
            )

        for index, vector in enumerate(vectors):
            if len(vector) != self.dimensions:
                raise RuntimeError(
                    f"Vector {index} has {len(vector)} dimensions; "
                    f"expected {self.dimensions}"
                )

        return vectors

    def embed_chunks(
        self,
        chunks: list[CodeChunk],
    ) -> list[EmbeddedChunk]:

        results = []

        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start:start + self.batch_size]

            texts = [
                self.format_chunk(chunk)
                for chunk in batch
            ]

            vectors = self.embed_texts(texts)

            results.extend(
                EmbeddedChunk(chunk=chunk, vector=vector)
                for chunk, vector in zip(batch, vectors)
            )

        return results
