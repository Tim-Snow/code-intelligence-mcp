import uuid

from pathlib import Path

from qdrant_client import QdrantClient, models

from code_intelligence.embedding import EmbeddedChunk


class CodeVectorStore:
    def __init__(
        self,
        storage_path: Path,
        collection_name: str = "code_chunks",
        dimensions: int = 2560,
    ):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.collection_name = collection_name
        self.dimensions = dimensions

        self.client = QdrantClient(
            path=str(self.storage_path)
        )

        self._ensure_collection()

    def _ensure_collection(self):
        if self.client.collection_exists(self.collection_name):
            info = self.client.get_collection(self.collection_name)
            configured = info.config.params.vectors.size

            if configured != self.dimensions:
                raise RuntimeError(
                    f"Collection dimension is {configured}, "
                    f"expected {self.dimensions}. "
                    "Use a new collection or rebuild the index."
                )
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.dimensions,
                distance=models.Distance.COSINE,
            ),
        )

    def upsert(self, embedded_chunks: list[EmbeddedChunk]):
        if not embedded_chunks:
            return

        points = []

        for item in embedded_chunks:
            chunk = item.chunk

            points.append(
                models.PointStruct(
                    id=str(uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        chunk.symbol_id,
                    )),
                    vector=item.vector,
                    payload={
                        "project": chunk.project,
                        "file_path": chunk.file_path,
                        "language": chunk.language,
                        "symbol_name": chunk.symbol_name,
                        "symbol_kind": chunk.symbol_kind,
                        "symbol_id": chunk.symbol_id,
                        "qualified_name": chunk.qualified_name,
                        "parent_context": chunk.parent_context,
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                        "line_count": chunk.line_count,
                        "is_anonymous": chunk.is_anonymous,
                        "source": chunk.source,
                    },
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )
        
        
    def delete_file(self, project: str, file_path: str):
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="project",
                            match=models.MatchValue(value=project),
                        ),
                        models.FieldCondition(
                            key="file_path",
                            match=models.MatchValue(value=file_path),
                        ),
                    ]
                )
            ),
            wait=True,
        )


    def replace_file(self, project: str, file_path: str, embedded_chunks: list[EmbeddedChunk]):
        new_ids = set()

        for item in embedded_chunks:
            new_ids.add(
                str(uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    item.chunk.symbol_id,
                ))
            )

        # Insert or update new points first.
        self.upsert(embedded_chunks)

        # Find old points for this file.
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="project",
                    match=models.MatchValue(value=project),
                ),
                models.FieldCondition(
                    key="file_path",
                    match=models.MatchValue(value=file_path),
                ),
            ]
        )

        old_ids = set()
        offset = None

        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )

            old_ids.update(str(record.id) for record in records)

            if offset is None:
                break

        obsolete_ids = old_ids - new_ids

        if obsolete_ids:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(
                    points=list(obsolete_ids),
                ),
                wait=True,
            )


    def count(self) -> int:
        result = self.client.count(
            collection_name=self.collection_name,
            exact=True,
        )
        return result.count

    def close(self):
        self.client.close()


    def search(
        self,
        vector: list[float],
        limit: int = 10,
        project: str | None = None,
    ) -> list[dict]:
        query_filter = None

        if project:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="project",
                        match=models.MatchValue(value=project),
                    )
                ]
            )

        result = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )

        return [
            {
                "score": point.score,
                **point.payload,
            }
            for point in result.points
        ]
