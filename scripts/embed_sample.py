
import time

from _common import root_parser

from code_intelligence.discovery import DOC_LANGUAGE_SET, discover_files
from code_intelligence.chunking.ast import extract_chunks
from code_intelligence.embedding import OllamaEmbedder


def main():
    parser = root_parser("Embed a sample of chunks and report pipeline timings.")
    args = parser.parse_args()
    files = [
        f
        for f in discover_files(args.root)
        if f.language not in DOC_LANGUAGE_SET
    ]
    chunks = []

    for file in files:
        chunks.extend(
            extract_chunks(
                path=file.path,
                relative_path=file.relative_path,
                language=file.language,
                source=file.path.read_bytes(),
            )
        )

    print(f"Chunks to embed: {len(chunks)}")

    # Start with a small sample to validate the pipeline.
    sample = chunks[:20]

    start = time.perf_counter()

    with OllamaEmbedder() as embedder:
        embedded = embedder.embed_chunks(sample)

    elapsed = time.perf_counter() - start

    dimensions = {
        len(item.vector)
        for item in embedded
    }

    print(f"Embedded: {len(embedded)}")
    print(f"Vector dimensions: {dimensions}")
    print(f"Time taken: {elapsed:.2f}s")
    print(
        f"Average time per chunk: "
        f"{elapsed / len(embedded):.2f}s"
    )

    print("\nExample embedded chunk:")
    item = embedded[0]

    print("Symbol:", item.chunk.qualified_name)
    print("File:", item.chunk.file_path)
    print("Vector preview:", item.vector[:5])


if __name__ == "__main__":
    main()
