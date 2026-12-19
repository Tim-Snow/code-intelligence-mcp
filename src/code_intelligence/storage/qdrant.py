from contextlib import nullcontext
from dataclasses import replace
import hashlib
import re
import uuid
from pathlib import Path

import httpx
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException

from code_intelligence.embedding import EmbeddedChunk
from code_intelligence.locking import file_lock

DEFAULT_COLLECTION_NAME = "code_chunks"
COLLECTION_NAME_HASH_LENGTH = 12
# Qdrant accepts collection names of at most 255 characters.
MAX_COLLECTION_NAME_LENGTH = 255


def _sanitize_project_name(project: str) -> str:
    """Reduce a project name to characters allowed in collection names."""
    sanitized = re.sub(r"[^a-zA-Z0-9]+", "_", project).strip("_").lower()

    if not sanitized:
        raise ValueError(
            f"Cannot derive a Qdrant collection name from project: {project!r}"
        )

    return sanitized


def collection_name_for(project: str) -> str:
    """Derive a Qdrant collection name that is unique per project.

    The standalone Qdrant server is shared by all projects, so each
    project needs its own collection. The project name is sanitized to
    the characters Qdrant accepts (letters, digits, underscores), and a
    short deterministic hash of the original name is appended so names
    that sanitize identically (e.g. ``my-project`` and ``my_project``)
    still map to distinct collections.

    ``advent-of-code`` -> ``code_chunks__advent_of_code_<12 hex>``.
    The name is kept within Qdrant's 255-character collection name
    limit by bounding the sanitized prefix; the hash is derived from
    the original (untruncated) name, so distinct projects remain
    distinct.
    """
    sanitized = _sanitize_project_name(project)

    digest = hashlib.sha256(project.encode("utf-8")).hexdigest()
    suffix = f"_{digest[:COLLECTION_NAME_HASH_LENGTH]}"

    max_prefix = (
        MAX_COLLECTION_NAME_LENGTH
        - len(DEFAULT_COLLECTION_NAME)
        - 2  # the "__" separator
        - len(suffix)
    )
    sanitized = sanitized[:max_prefix]

    return f"{DEFAULT_COLLECTION_NAME}__{sanitized}{suffix}"


def legacy_collection_name_for(project: str) -> str:
    """The pre-hash collection name used by the previous naming scheme.

    Only used to locate collections created before the deterministic
    suffix was introduced, so the migration tool can relocate them.
    """
    return f"{DEFAULT_COLLECTION_NAME}__{_sanitize_project_name(project)}"


def is_qdrant_transport_error(exc: BaseException) -> bool:
    """Whether a qdrant-client exception is a transport-level failure.

    The HTTP client surfaces connection refused, timeouts and similar
    network problems as ``ResponseHandlingException`` wrapping the
    underlying ``httpx`` error. Server-side responses (4xx/5xx) and
    programming errors do not match this shape.
    """
    candidates = [exc]
    if isinstance(exc, ResponseHandlingException):
        candidates.append(exc.source)

    for candidate in candidates:
        if isinstance(candidate, httpx.HTTPError):
            return True
        if isinstance(candidate, (TimeoutError, ConnectionError)):
            return True

    return False


class CodeVectorStore:
    def __init__(
        self,
        url: str,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        dimensions: int = 2560,
        timeout: int = 60,
        index_path: Path | None = None,
    ):
        self.url = url
        self.collection_name = collection_name
        self.dimensions = dimensions
        self.timeout = timeout

        # Directory holding the per-file writer locks. Set so the store
        # serializes concurrent replace/delete of the same file itself
        # (see ``locking.file_lock``). Without it, callers must keep
        # serializing file writes through ``locking.project_lock``.
        self.index_path = Path(index_path) if index_path is not None else None

        self.client = QdrantClient(
            url=url,
            timeout=timeout,
        )

        try:
            self._ensure_collection()
        except ApiException as exc:
            if not is_qdrant_transport_error(exc):
                # A server-side or client-side failure (not a
                # connection problem) - keep the original exception so
                # it is not misread as an unavailable server.
                raise

            raise RuntimeError(
                f"Cannot reach the Qdrant server at {url}: {exc}. "
                "Is it running? Start it with: docker compose up -d qdrant"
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

    def reset(self):
        """Drop every point by recreating this project's collection."""
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
        self._ensure_collection()

    def file_records(self, project: str) -> list[tuple[str, str, str]]:
        """(file_path, symbol_id, source) of every point, for verification."""
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="project",
                    match=models.MatchValue(value=project),
                )
            ]
        )
        rows = []
        offset = None

        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=256,
                offset=offset,
                with_payload=["file_path", "symbol_id", "source"],
                with_vectors=False,
            )
            rows.extend(
                (
                    record.payload.get("file_path"),
                    record.payload.get("symbol_id"),
                    record.payload.get("source"),
                )
                for record in records
            )
            if offset is None:
                return rows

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
        
        
    def _file_write_lock(self, project: str, file_path: str):
        """Serialize writers of one (project, file) pair.

        Uses ``locking.file_lock`` when the store was constructed with an
        ``index_path``; otherwise a no-op, keeping the store usable by
        callers that serialize file writes themselves.
        """
        if self.index_path is None:
            return nullcontext()
        return file_lock(self.index_path, f"{project}\x1f{file_path}")

    def delete_file(self, project: str, file_path: str):
        """Remove all points for one file.

        Held under the per-file write lock, so a concurrent
        ``replace_file`` for the same file cannot re-add points behind
        this delete.
        """
        with self._file_write_lock(project, file_path):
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


    def delete_project(self, project: str):
        """Remove all points belonging to one project from this collection."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="project",
                            match=models.MatchValue(value=project),
                        )
                    ]
                )
            ),
            wait=True,
        )


    def replace_file(self, project: str, file_path: str, embedded_chunks: list[EmbeddedChunk]):
        """Replace all index points for one file.

        The upsert-then-delete sequence is not atomic in Qdrant, so the
        store holds its per-file write lock (``locking.file_lock``) for
        the whole sequence when it was constructed with an ``index_path``:
        two writers of the same file are serialized and can no longer
        delete each other's points. Writers of different files still
        overlap. Without an ``index_path``, callers must serialize file
        writes themselves (e.g. through ``locking.project_lock``).
        """
        with self._file_write_lock(project, file_path):
            self._replace_file(project, file_path, embedded_chunks)

    def _replace_file(self, project: str, file_path: str, embedded_chunks: list[EmbeddedChunk]):
        new_ids = set()

        for item in embedded_chunks:
            new_ids.add(
                str(uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    item.chunk.symbol_id,
                ))
            )

        # The explicit method arguments are authoritative. This keeps
        # storage filters and payloads consistent even if a caller passes
        # chunks carrying stale project/path metadata.
        normalized_chunks = [
            EmbeddedChunk(
                chunk=replace(item.chunk, project=project, file_path=file_path),
                vector=item.vector,
            )
            for item in embedded_chunks
        ]

        # Insert or update new points first.
        self.upsert(normalized_chunks)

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
        kinds: set[str] | None = None,
    ) -> list[dict]:
        must_conditions = []

        if project:
            must_conditions.append(
                models.FieldCondition(
                    key="project",
                    match=models.MatchValue(value=project),
                )
            )

        if kinds:
            must_conditions.append(
                models.FieldCondition(
                    key="symbol_kind",
                    match=models.MatchAny(any=list(kinds)),
                )
            )

        query_filter = None

        if must_conditions:
            query_filter = models.Filter(must=must_conditions)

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
