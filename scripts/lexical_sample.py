
import argparse
from pathlib import Path

from _common import project_name

from code_intelligence.discovery import DOC_LANGUAGE_SET, discover_files
from code_intelligence.chunking.ast import extract_chunks
from code_intelligence.storage.lexical import LexicalStore


def main():
    parser = argparse.ArgumentParser(
        description="Rebuild the lexical index for a project and run sample queries."
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="absolute path of the project source directory",
    )
    parser.add_argument(
        "--database",
        type=Path,
        required=True,
        help="path of the project's lexical.db",
    )
    args = parser.parse_args()
    project = project_name(args.root)
    chunks = []

    for file in discover_files(args.root):
        if file.language in DOC_LANGUAGE_SET:
            continue
        chunks.extend(
            extract_chunks(
                path=file.path,
                relative_path=file.relative_path,
                language=file.language,
                source=file.path.read_bytes(),
                project=project,
            )
        )

    print(f"Chunks discovered: {len(chunks)}")

    store = LexicalStore(args.database)

    try:
        store.rebuild(chunks)
        
        rows = store.connection.execute("""
            SELECT
                symbol_name,
                normalized_symbol,
                normalized_qualified
            FROM code_chunks_fts
            WHERE symbol_name IN ('getDayData', 'get_day_data', 'GetDayData')
        """).fetchall()

        for row in rows:
            print(dict(row))
        
        print(f"Chunks indexed: {len(chunks)}")

        queries = [
            "getDayData",
            "get_day_data",
            "GetDayData",
            "HashMap",
            "Manhattan distance",
        ]

        for query in queries:
            print(f"\n{'=' * 60}")
            print(f"QUERY: {query}")
            print("=" * 60)

            results = store.search(
                query=query,
                project="advent-of-code",
                limit=5,
            )

            for result in results:
                print(
                    f"{result['qualified_name']} "
                    f"({result['file_path']}) "
                    f"rank={result['rank']:.4f}"
                )

    finally:
        store.close()


if __name__ == "__main__":
    main()
