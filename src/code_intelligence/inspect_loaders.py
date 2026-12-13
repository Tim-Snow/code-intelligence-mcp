
from pathlib import Path

from code_intelligence.discovery import discover_files
from code_intelligence.chunking.ast import extract_chunks


ROOT = Path("/mnt/dev/advent-of-code")

TARGETS = {
    "getDayData",
    "get_day_data",
    "GetDayData",
}


def main():
    files = discover_files(ROOT)

    for file in files:
        chunks = extract_chunks(
            path=file.path,
            relative_path=file.relative_path,
            language=file.language,
            source=file.path.read_bytes(),
            project="advent-of-code",
        )

        for chunk in chunks:
            if chunk.symbol_name in TARGETS:
                print(f"\n{'=' * 70}")
                print(f"Symbol: {chunk.qualified_name}")
                print(f"File: {chunk.file_path}")
                print(f"Lines: {chunk.start_line}-{chunk.end_line}")
                print(f"Kind: {chunk.symbol_kind}")
                print(f"Parent: {chunk.parent_context}")
                print("-" * 70)
                print(chunk.source)


if __name__ == "__main__":
    main()
