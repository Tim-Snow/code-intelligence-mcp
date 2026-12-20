from collections import Counter

from _common import root_parser

from code_intelligence.discovery import discover_files
from code_intelligence.parsing import parse_file


def main():
    parser = root_parser("Scan file discovery and parsing statistics.")
    args = parser.parse_args()
    print(f"Scanning: {args.root}\n")

    files = discover_files(args.root)

    print(f"Discovered {len(files)} source files\n")

    language_counts = Counter(f.language for f in files)
    results = []
    failures = []

    for source_file in files:
        try:
            result = parse_file(
                source_file.path,
                source_file.relative_path,
                source_file.language,
            )
            results.append(result)

        except Exception as exc:
            failures.append((source_file.relative_path, str(exc)))

    print("Language breakdown:")

    for language, count in sorted(language_counts.items()):
        print(f"  {language:<15} {count:>5}")

    print("\nParsing results:")

    print(f"  Successfully parsed: {len(results)}")
    print(f"  Files with syntax errors: {sum(r.has_errors for r in results)}")
    print(f"  Failed to parse: {len(failures)}")
    print(f"  Total syntax nodes: {sum(r.node_count for r in results):,}")

    print("\nLargest parsed files:")

    for result in sorted(results, key=lambda r: r.bytes, reverse=True)[:10]:
        print(
            f"  {result.path:<55} "
            f"{result.lines:>5} lines  "
            f"{result.node_count:>7} nodes"
        )

    if failures:
        print("\nFailures:")

        for path, error in failures:
            print(f"  {path}: {error}")


if __name__ == "__main__":
    main()