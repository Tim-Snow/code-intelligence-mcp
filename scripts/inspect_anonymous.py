
from _common import root_parser

from code_intelligence.discovery import discover_files
from code_intelligence.parsing import get_language_parser


def main():
    parser = root_parser("Print sample anonymous closure AST nodes.")
    args = parser.parse_args()
    files = discover_files(args.root)
    limits = {"typescript": 5, "rust": 5}
    counts = {"typescript": 0, "rust": 0}

    for source_file in files:
        language = source_file.language

        if language not in limits or counts[language] >= limits[language]:
            continue

        source = source_file.path.read_bytes()
        tree = get_language_parser(language).parse(source)

        def walk(node):
            if counts[language] >= limits[language]:
                return

            if node.type in ("arrow_function", "closure_expression"):
                parent = node.parent
                grandparent = parent.parent if parent else None

                print(f"\n{language}: {source_file.relative_path}")
                print(f"Node: {node.type}")
                print(f"Parent: {parent.type if parent else None}")
                print(f"Grandparent: {grandparent.type if grandparent else None}")
                print(f"Line: {node.start_point.row + 1}")
                print(
                    node.text.decode("utf-8", errors="replace")[:120]
                    .replace("\n", " ")
                )

                counts[language] += 1

            for child in node.named_children:
                walk(child)

        walk(tree.root_node)

        if all(counts[k] >= limits[k] for k in limits):
            break

    print("\nExamples collected:", counts)


if __name__ == "__main__":
    main()
