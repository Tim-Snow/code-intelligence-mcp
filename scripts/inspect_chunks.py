
from collections import Counter

from _common import root_parser

from code_intelligence.chunking.ast import extract_chunks
from code_intelligence.discovery import DOC_LANGUAGE_SET, discover_files


def main():
    parser = root_parser("Summarize extracted chunks by language and kind.")
    args = parser.parse_args()
    files = [
        f
        for f in discover_files(args.root)
        if f.language not in DOC_LANGUAGE_SET
    ]
    all_chunks = []

    for source_file in files:
        chunks = extract_chunks(
            path=source_file.path,
            relative_path=source_file.relative_path,
            language=source_file.language,
            source=source_file.path.read_bytes(),
        )
        all_chunks.extend(chunks)

    print(f"Files scanned: {len(files)}")
    print(f"Chunks extracted: {len(all_chunks)}")

    print("\nChunks by language:")

    language_counts = Counter(c.language for c in all_chunks)

    for language, count in sorted(language_counts.items()):
        print(f"  {language:<15} {count:>5}")

    print("\nChunks by kind:")

    kind_counts = Counter(c.symbol_kind for c in all_chunks)

    for kind, count in kind_counts.most_common():
        print(f"  {kind:<15} {count:>5}")

    print("\nSample chunks:")

    for chunk in all_chunks[:30]:
        context = (
            f" [{chunk.parent_context}]"
            if chunk.parent_context
            else ""
        )

        print(
            f"\n{chunk.language:<12} "
            f"{chunk.symbol_kind:<10} "
            f"{chunk.symbol_name}"
            f"{context}"
        )
        print(
            f"  {chunk.file_path}:"
            f"{chunk.start_line}-{chunk.end_line}"
        )


if __name__ == "__main__":
    main()
