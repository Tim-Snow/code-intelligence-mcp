
from _common import project_name, root_parser

from code_intelligence.discovery import DOC_LANGUAGE_SET, discover_files
from code_intelligence.chunking.ast import extract_chunks


TARGETS = {
    "getDayData",
    "get_day_data",
    "GetDayData",
}


def main():
    parser = root_parser("Print chunk source for selected symbol names.")
    parser.add_argument(
        "--names",
        nargs="+",
        default=sorted(TARGETS),
        help="symbol names to print chunks for",
    )
    args = parser.parse_args()
    files = [
        f
        for f in discover_files(args.root)
        if f.language not in DOC_LANGUAGE_SET
    ]

    for file in files:
        chunks = extract_chunks(
            path=file.path,
            relative_path=file.relative_path,
            language=file.language,
            source=file.path.read_bytes(),
            project=project_name(args.root),
        )

        for chunk in chunks:
            if chunk.symbol_name in set(args.names):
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
