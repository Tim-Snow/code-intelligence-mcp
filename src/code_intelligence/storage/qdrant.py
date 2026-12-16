import re
import uuid

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException

from code_intelligence.embedding import EmbeddedChunk

DEFAULT_COLLECTION_NAME = "code_chunks"


def collection_name_for(project: str) -> str:
    """Derive a Qdrant collection name that is unique per project.

    The standalone Qdrant server is shared by all projects, so each
    project needs its own collection. The project name is sanitized to
    the characters Qdrant accepts (letters, digits, underscores), e.g.
    ``advent-of-code`` -> ``code_chunks__advent_of_code``.
    """
    sanitized = re.sub(r"[^a-zA-Z0-9]+", "_", project).strip("_").lower()

    if not sanitized:
        raise ValueError(
            f"Cannot derive a Qdrant collection name from project: {project!r}"
        )

    return f"{DEFAULT_COLLECTION_NAME}__{sanitized}"


class CodeVectorStore:
    def __init__(
        self,
        url: str,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        dimensions: int = 2560,
        timeout: int = 60,
    ):
        self.url = url
        self.collection_name = collection_name
        self.dimensions = dimensions
        self.timeout = timeout

        self.client = QdrantClient(
            url=url,
            timeout=timeout,
        )

        try:
            self._ensure_collection()
        except ApiException as exc:
            raise RuntimeError(
                f"Cannot reach the Qdrant server at {url} ({exc}). "
                "Is it running? Start it with: docker compose up -d"
            ) from exc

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
