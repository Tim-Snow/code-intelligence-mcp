
from collections import Counter
from pathlib import Path

from code_intelligence.discovery import discover_files
from code_intelligence.chunking.ast import extract_chunks


ROOT = Path("/mnt/dev/advent-of-code")
PROJECT = "advent-of-code"


def main():
    files = discover_files(ROOT)
    all_chunks = []

    for file in files:
        source = file.path.read_bytes()

        chunks = extract_chunks(
            path=file.path,
            relative_path=file.relative_path,
            language=file.language,
            source=source,
            project=PROJECT,
        )

        all_chunks.extend(chunks)

    print(f"Files scanned: {len(files)}")
    print(f"Chunks extracted: {len(all_chunks)}")

    print("\nChunks by language:")
    for language, count in sorted(
        Counter(c.language for c in all_chunks).items()
    ):
        print(f"  {language:15} {count:5}")

    print("\nChunks by kind:")
    for kind, count in sorted(
        Counter(c.symbol_kind for c in all_chunks).items()
    ):
        print(f"  {kind:15} {count:5}")

    ids = [c.symbol_id for c in all_chunks]
    print("\nUnique symbol IDs:", len(ids) == len(set(ids)))

    print("\nNamed symbol examples:")
    for chunk in all_chunks:
        if (
            chunk.symbol_kind in {"function", "method", "struct", "enum"}
            and not chunk.is_anonymous
        ):
            print(
                f"  {chunk.language:12} "
                f"{chunk.qualified_name:35} "
                f"{chunk.file_path}:{chunk.start_line}-{chunk.end_line}"
            )
            if sum(
                1 for c in all_chunks[:all_chunks.index(chunk) + 1]
                if c.symbol_kind in {"function", "method", "struct", "enum"}
                and not c.is_anonymous
            ) >= 12:
                break

    print("\nClosure examples:")
    closures = [c for c in all_chunks if c.symbol_kind == "closure"]

    for chunk in closures[:10]:
        print(
            f"  {chunk.language:12} "
            f"{chunk.qualified_name:35} "
            f"{chunk.file_path}:{chunk.start_line}-{chunk.end_line}"
        )

    print(f"\nTotal closures: {len(closures)}")


if __name__ == "__main__":
    main()
