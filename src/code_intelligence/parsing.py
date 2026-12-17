
import threading

from dataclasses import dataclass
from pathlib import Path

from tree_sitter import Parser
from tree_sitter_language_pack import Pack


# tree-sitter-language-pack's Pack is thread-affine in the current
# language-pack build. Each indexing worker therefore owns its Pack and
# Parser instances; no native parser object crosses thread boundaries.
_PARSER_STATE = threading.local()


def _thread_parsers() -> dict:
    parsers = getattr(_PARSER_STATE, "parsers", None)
    if parsers is None:
        _PARSER_STATE.pack = Pack.new()
        parsers = {}
        _PARSER_STATE.parsers = parsers
    return parsers


@dataclass
class ParseResult:
    path: str
    language: str
    bytes: int
    lines: int
    root_type: str
    top_level_nodes: list[str]
    node_count: int
    has_errors: bool
    error_count: int


def get_language_parser(language: str):
    parsers = _thread_parsers()
    if language not in parsers:
        grammar = _PARSER_STATE.pack.language(language)
        parsers[language] = Parser(grammar)

    return parsers[language]


def count_nodes(node):
    count = 1
    errors = 1 if node.type == "ERROR" or node.is_missing else 0

    for child in node.children:
        child_count, child_errors = count_nodes(child)
        count += child_count
        errors += child_errors

    return count, errors


def parse_file(path: Path, relative_path: str, language: str) -> ParseResult:
    source = path.read_bytes()
    parser = get_language_parser(language)

    tree = parser.parse(source)
    root = tree.root_node

    node_count, error_count = count_nodes(root)

    return ParseResult(
        path=relative_path,
        language=language,
        bytes=len(source),
        lines=len(source.splitlines()),
        root_type=root.type,
        top_level_nodes=[
            child.type for child in root.named_children
        ],
        node_count=node_count,
        has_errors=root.has_error,
        error_count=error_count,
    )
