
from pathlib import Path

from code_intelligence.discovery import discover_files
from code_intelligence.chunking.ast import extract_chunks
from code_intelligence.storage.lexical import LexicalStore


ROOT = Path("/mnt/dev/advent-of-code")
DATABASE = Path(
    "/mnt/dev/code-intelligence/data/indexes/advent-of-code/lexical.db"
)


def main():
    chunks = []

    for file in discover_files(ROOT):
        chunks.extend(
            extract_chunks(
                path=file.path,
                relative_path=file.relative_path,
                language=file.language,
                source=file.path.read_bytes(),
                project="advent-of-code",
            )
        )

    print(f"Chunks discovered: {len(chunks)}")

    store = LexicalStore(DATABASE)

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
