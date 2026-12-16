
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

    # Replace lexical records transactionally.
    vector_store.replace_file(project, relative_path, embedded)
    lexical_store.replace_file(project, relative_path, chunks)

    return len(chunks)
