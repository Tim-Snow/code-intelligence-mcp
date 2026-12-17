
import hashlib
from contextlib import nullcontext
from pathlib import Path

from code_intelligence.chunking.ast import extract_chunks
from code_intelligence.embedding import OllamaEmbedder
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.storage.qdrant import CodeVectorStore


def index_file(
    project: str,
    file_path: Path,
    relative_path: str,
    language: str,
    embedder: OllamaEmbedder,
    vector_store: CodeVectorStore,
    lexical_store: LexicalStore,
    commit_lock=None,
):
    source = file_path.read_bytes()

    chunks = extract_chunks(
        path=file_path,
        relative_path=relative_path,
        language=language,
        source=source,
        project=project,
    )

    # Embed before modifying either index.
    embedded = embedder.embed_chunks(chunks)

    content_hash = hashlib.sha256(source).hexdigest()

    # Qdrant and SQLite cannot share a transaction. Serialize the pair
    # of writes with the project's read/commit lock so hybrid searches do
    # not observe the normal intermediate state between the two stores.
    # The file stays marked as pending until SQLite commits, so an
    # interrupted update is repaired by the next reconciliation.
    with commit_lock or nullcontext():
        lexical_store.mark_pending(project, relative_path)
        vector_store.replace_file(project, relative_path, embedded)
        lexical_store.replace_file(
            project, relative_path, chunks, content_hash=content_hash
        )

    return len(chunks)


def remove_file(
    project: str,
    relative_path: str,
    vector_store: CodeVectorStore,
    lexical_store: LexicalStore,
    commit_lock=None,
):
    """Remove one file from both indexes, resumable if interrupted."""
    with commit_lock or nullcontext():
        lexical_store.mark_pending(project, relative_path)
        vector_store.delete_file(project, relative_path)
        lexical_store.delete_file(project, relative_path)
