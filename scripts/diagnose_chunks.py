
from collections import Counter

from _common import root_parser

from code_intelligence.chunking.ast import extract_chunks
from code_intelligence.discovery import DOC_LANGUAGE_SET, discover_files


def main():
    parser = root_parser("Diagnose chunk parent context and anonymous chunks.")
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

    print("CHUNKS WITH PARENT CONTEXT")
    print("=" * 60)

    contextual = [c for c in chunks if c.parent_context]

    for chunk in contextual:
        print(
            f"{chunk.language:<12} "
            f"{chunk.symbol_kind:<10} "
            f"{chunk.symbol_name:<25} "
            f"{chunk.parent_context}"
        )

    print("\nANONYMOUS CHUNKS")
    print("=" * 60)

    anonymous = [c for c in chunks if c.symbol_name == "<anonymous>"]

    for chunk in anonymous:
        print(
            f"{chunk.language:<12} "
            f"{chunk.file_path}:"
            f"{chunk.start_line}-{chunk.end_line}"
        )

    print("\nSUMMARY")
    print("=" * 60)

    for language in ("typescript", "rust", "go"):
        selected = [c for c in chunks if c.language == language]

        print(f"\n{language}:")
        print(f"  Total: {len(selected)}")
        print(
            f"  With parent context: "
            f"{sum(bool(c.parent_context) for c in selected)}"
        )
        print(
            f"  Anonymous: "
            f"{sum(c.symbol_name == '<anonymous>' for c in selected)}"
        )
        print(
            "  Kinds:",
            dict(Counter(c.symbol_kind for c in selected)),
        )


if __name__ == "__main__":
    main()
