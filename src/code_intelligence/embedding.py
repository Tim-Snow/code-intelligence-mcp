
from dataclasses import dataclass

import httpx

from code_intelligence.chunking.ast import CodeChunk


@dataclass
class EmbeddedChunk:
    chunk: CodeChunk
    vector: list[float]


class OllamaEmbedder:
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen3-embedding:4b",
        dimensions: int = 2560,
        batch_size: int = 16,
        timeout: float = 120,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.timeout = timeout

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

        return (
            "\n".join(metadata)
            + "\n\nSource code:\n"
            + chunk.source
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        response = self.client.post(
            f"{self.base_url}/api/embed",
            json={
                "model": self.model,
                "input": texts,
                "truncate": False,
            },
        )

        response.raise_for_status()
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
