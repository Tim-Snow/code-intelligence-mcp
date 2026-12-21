
import hashlib
import logging
from contextlib import nullcontext
from pathlib import Path

from code_intelligence.chunking.ast import extract_chunks
from code_intelligence.chunking.docs import extract_doc_chunks, lint_adr_document
from code_intelligence.chunking.edges import extract_edges
from code_intelligence.discovery import DOC_LANGUAGE_SET
from code_intelligence.embedding import OllamaEmbedder
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.storage.qdrant import CodeVectorStore

logger = logging.getLogger("code-intelligence")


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

    if language in DOC_LANGUAGE_SET:
        # Documentation and configuration files chunk by structure
        # (headings, top-level keys, paragraphs); they carry no symbol
        # edges.
        chunks = extract_doc_chunks(
            path=file_path,
            relative_path=relative_path,
            language=language,
            source=source,
            project=project,
        )
        edges, imports = [], []

        # Lint ADR records before the store writes so a record missing
        # MADR sections is reported while indexing, not after the fact.
        text = source.decode("utf-8", errors="replace")
        issues = lint_adr_document(relative_path, language, text)
        if issues:
            logger.warning(
                "adr_lint file=%s issues=%s", relative_path, "; ".join(issues)
            )
    else:
        chunks = extract_chunks(
            path=file_path,
            relative_path=relative_path,
            language=language,
            source=source,
            project=project,
        )

        # Symbol edges are cheap and deterministic; extract them before the
        # commit lock so the critical section only performs store writes.
        edges, imports = extract_edges(source, language, relative_path)

    # Embed before modifying either index.
    embedded = embedder.embed_chunks(chunks)

    content_hash = hashlib.sha256(source).hexdigest()

    # Qdrant and SQLite cannot share a transaction. Serialize the pair
    # of writes with the project's read/commit lock so hybrid searches do
    # not observe the normal intermediate state between the two stores.
    # The file stays marked as pending until the chunk rows and content
    # hash commit last, so an interrupted update is repaired by the next
    # reconciliation and committed edges can never disagree with a
    # committed hash.
    with commit_lock or nullcontext():
        lexical_store.mark_pending(project, relative_path)
        vector_store.replace_file(project, relative_path, embedded)
        lexical_store.replace_file_edges(project, relative_path, edges, imports)
        lexical_store.replace_file(
            project, relative_path, chunks, content_hash=content_hash
        )

    return len(chunks)


def update_file_edges(
    project: str,
    file_path: Path,
    relative_path: str,
    language: str,
    lexical_store: LexicalStore,
    commit_lock=None,
):
    """(Re)extract and replace one file's edge records.

    Edge-only backfill: no chunking, no embeddings. Used by reconciliation
    for indexed files that predate the edge index.
    """
    source = file_path.read_bytes()
    edges, imports = extract_edges(source, language, relative_path)

    with commit_lock or nullcontext():
        lexical_store.replace_file_edges(project, relative_path, edges, imports)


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
        # delete_file also removes the file's edge, import and edge_state
        # records.
        lexical_store.delete_file(project, relative_path)
