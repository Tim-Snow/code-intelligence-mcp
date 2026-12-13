
from collections import Counter
from pathlib import Path

from code_intelligence.discovery import discover_files
from code_intelligence.parsing import get_language_parser

ROOT = Path("/mnt/dev/advent-of-code")

SYMBOL_TERMS = (
    "function",
    "method",
    "class",
    "interface",
    "struct",
    "enum",
    "trait",
    "impl",
    "type",
    "module",
    "mod_item",
    "declaration",
    "item",
)


def main():
    files = discover_files(ROOT)

    for language in ("typescript", "rust", "go"):
        selected = [f for f in files if f.language == language]
        counts = Counter()

        for source_file in selected:
            tree = get_language_parser(language).parse(
                source_file.path.read_bytes()
            )

            def walk(node):
                if node.is_named:
                    counts[node.type] += 1

                for child in node.named_children:
                    walk(child)

            walk(tree.root_node)

        print(f"\n{'=' * 50}")
        print(f"{language.upper()} — {len(selected)} files")
        print("=" * 50)

        for node_type, count in sorted(counts.items()):
            if any(term in node_type.lower() for term in SYMBOL_TERMS):
                print(f"{node_type:<35} {count:>5}")


if __name__ == "__main__":
    main()
