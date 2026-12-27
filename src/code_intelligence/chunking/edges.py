"""Extract symbol edges (calls, references, imports) from source code.

An edge records a relationship from a file to a symbol name:

* ``call`` -- the file calls a function/method whose final name is ``dst_name``.
* ``reference`` -- the file uses an identifier that names ``dst_name``.
* ``import`` -- the file imports a symbol from a module.

Extraction is driven by a small per-language spec so that supporting a new
language means adding one entry to :data:`_SPECS`. Languages without a spec
safely yield no edges rather than raising, so a missing grammar never breaks
indexing.

Node structures were verified against ``tree-sitter-language-pack`` for each
language. ``node.text`` is ``bytes`` and node ``id`` is a stable ``int``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

from code_intelligence.chunking.ast import CLOSURE_TYPES, SYMBOL_TYPES, node_name
from code_intelligence.parsing import get_language_parser


@dataclass(frozen=True)
class Edge:
    """A call or reference edge from one file to a symbol name."""

    src_file: str
    src_line: int
    dst_name: str
    edge_type: str  # "call" | "reference"
    # Nearest enclosing named definition (function, method, class, ...),
    # or None for module-level sites.
    src_symbol: str | None = None
    # For self-named calls (callee name equals the enclosing symbol), the
    # receiver expression text (e.g. "self", "cursor"); None for bare calls
    # and for calls whose name differs from the enclosing symbol.
    receiver: str | None = None


@dataclass(frozen=True)
class ImportEdge:
    """An import relationship recorded for a file."""

    src_file: str
    import_path: str
    import_name: str
    language: str


# Languages whose AST is parsed with a different grammar than their name
# (e.g. ``.tsx`` is discovered as language "tsx" but shares the TypeScript
# call/import/identifier node types). The value is the spec to reuse.
_ALIASES: dict[str, str] = {
    "tsx": "typescript",
}


def _walk(node) -> Iterator:
    """Iterate every node in a subtree, depth first, without recursion."""
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        for child in current.children:
            stack.append(child)


def _name_node(node, name_types: frozenset[str]):
    """Return the source-order last node of a name type inside ``node``."""
    best = None
    best_pos = None
    for n in _walk(node):
        if n.type in name_types:
            pos = (n.start_point.row, n.start_point.column)
            if best_pos is None or pos > best_pos:
                best = n
                best_pos = pos
    return best


def _unquoted(node) -> str:
    """Text of a string node with its surrounding quotes removed."""
    text = node.text.decode()
    if len(text) >= 2 and text[0] in "\"'" and text[-1] == text[0]:
        return text[1:-1]
    return text


def _callee_node(node):
    """The function/method expression of a call, excluding its arguments."""
    for field in ("function", "method", "name"):
        target = node.child_by_field_name(field)
        if target is not None:
            return target
    # Languages without a named callee field (e.g. Kotlin) attach the
    # callee as the first identifier child.
    for child in node.children:
        if child.type in ("simple_identifier", "identifier"):
            return child
    return node


def _callee_name(node, name_types: frozenset[str], callee_node=None) -> str | None:
    """Final name of a call (handles ``a.b.c()`` -> ``c``)."""
    resolve = callee_node or _callee_node
    target = _name_node(resolve(node), name_types)
    return target.text.decode() if target is not None else None


def _callee_id(node, name_types: frozenset[str], callee_node=None) -> int | None:
    resolve = callee_node or _callee_node
    target = _name_node(resolve(node), name_types)
    return target.id if target is not None else None


def _split_path(text: str, sep: str) -> tuple[str, str]:
    """Split a dotted/:: path into (path, name) at the last separator."""
    idx = text.rfind(sep)
    if idx <= 0:
        return "", text
    return text[:idx], text[idx + len(sep) :]


def _receiver_prefix(callee_text: str, name: str) -> str:
    """Receiver text of a dotted self-named call (``self.fetch`` -> ``self``)."""
    prefix = callee_text[: max(0, len(callee_text) - len(name))]
    stripped = prefix.rstrip(".:")
    return stripped or prefix


@dataclass(frozen=True)
class _LangSpec:
    """Per-language extraction rules."""

    # Node types that name a symbol value (identifier, method name, ...).
    name_types: frozenset[str]
    # Node types that represent a call expression.
    call_types: frozenset[str]
    # Node types that represent an import statement.
    import_types: frozenset[str]
    # Returns imported (path, name) pairs for one import node.
    import_edges: Callable[["object"], list[tuple[str, str]]]
    # True when an identifier node is a value reference (not a declaration
    # name, import binding or callee).
    is_reference: Callable[["object"], bool]
    # Resolves the callee sub-node of a call expression. Defaults to the
    # shared resolver; overridden where the call's callee is its first
    # child (e.g. Kotlin ``a.b(...)``).
    callee_node: Callable[["object"], "object"] = _callee_node


def _py_import_name(child) -> str:
    if child.type == "aliased_import":
        original = child.child_by_field_name("name")
        if original is not None:
            return original.text.decode()
    return child.text.decode()


def _py_import_edges(node) -> list[tuple[str, str]]:
    if node.type == "import_statement":
        pairs = []
        for child in node.named_children:
            if child.type == "comment":
                # Trailing comments (e.g. ``# noqa``) are named children of
                # the statement; they are not import bindings.
                continue
            name = _py_import_name(child)
            pairs.append((name, name))
        return pairs

    if node.type == "import_from_statement":
        module = node.child_by_field_name("module_name")
        path = module.text.decode() if module is not None else ""
        module_id = module.id if module is not None else None
        pairs = []
        for child in node.named_children:
            if child.type == "comment":
                continue
            if module_id is not None and child.id == module_id:
                continue
            pairs.append((path, _py_import_name(child)))
        if not pairs:
            pairs.append((path, ""))
        return pairs

    return []


def _py_is_reference(node) -> bool:
    parent = node.parent
    if parent is None:
        return False
    if parent.type in (
        "function_definition",
        "class_definition",
        "parameters",
        "parameter",
        "typed_parameter",
        "default_parameter",
        "import_as_clause",
        "dotted_name",
        "keyword_argument",
    ):
        return False
    # Left-hand side of an assignment is a target, not a reference.
    if parent.type in ("assignment", "augmented_assignment"):
        left = parent.child_by_field_name("left")
        if left is not None and left.id == node.id:
            return False
    return True


def _ts_import_edges(node) -> list[tuple[str, str]]:
    source = None
    clause = None
    for child in node.named_children:
        if child.type == "string":
            source = child
        elif child.type == "import_clause":
            clause = child
    path = _unquoted(source) if source is not None else ""

    pairs: list[tuple[str, str]] = []
    if clause is not None:
        for n in _walk(clause):
            if n.type == "import_specifier":
                name = n.child_by_field_name("name")
                pairs.append((path, name.text.decode() if name is not None else n.text.decode()))
            elif n.type == "namespace_import":
                pairs.append((path, "*"))
            elif n.type == "identifier" and n.parent.type == "import_clause":
                # Default import, e.g. ``import def from "util"``.
                pairs.append((path, n.text.decode()))

    if not pairs:
        pairs.append((path, ""))
    return pairs


_TS_DECL_PARENTS = frozenset(
    {
        "function_declaration",
        "class_declaration",
        "interface_declaration",
        "type_alias_declaration",
        "enum_declaration",
        "enum_assignment",
        "variable_declarator",
        "required_parameter",
        "optional_parameter",
        "type_parameter",
        "object_assignment_pattern",
    }
)


def _ts_is_reference(node) -> bool:
    parent = node.parent
    if parent is None:
        return False
    return parent.type not in _TS_DECL_PARENTS


# --- Rust -----------------------------------------------------------------
def _rs_import_edges(node) -> list[tuple[str, str]]:
    for child in node.named_children:
        if child.type in ("scoped_identifier", "identifier"):
            return [_split_path(child.text.decode(), "::")]
    return []


def _rs_is_reference(node) -> bool:
    parent = node.parent
    if parent is None:
        return False
    # Let bindings are declarations, not references.
    if parent.type == "let_declaration":
        pattern = parent.child_by_field_name("pattern")
        return pattern is None or pattern.id != node.id
    # Item names (fn / struct / enum / trait / impl / mod / type).
    if parent.type in (
        "function_item",
        "trait_item",
        "impl_item",
        "mod_item",
        "struct_item",
        "enum_item",
        "type_item",
    ):
        name = parent.child_by_field_name("name")
        return name is None or name.id != node.id
    # Struct field declaration: keep the field's type, drop its name.
    if parent.type == "struct_field_declaration":
        return node.type == "type_identifier"
    # Function parameters are declarations.
    if parent.type in ("function_parameter", "parameter"):
        return False
    return True


# --- Go -------------------------------------------------------------------
def _go_import_edges(node) -> list[tuple[str, str]]:
    pairs = []
    for n in _walk(node):
        if n.type == "import_spec":
            path_node = n.child_by_field_name("path")
            name_node = n.child_by_field_name("name")
            path = _unquoted(path_node) if path_node is not None else ""
            name = name_node.text.decode() if name_node is not None else ""
            pairs.append((path, name))
    if not pairs:
        path_node = node.child_by_field_name("path")
        if path_node is not None:
            pairs.append((_unquoted(path_node), ""))
    return pairs


_GO_DECL_PARENTS = frozenset(
    {
        "package_clause",
        "function_declaration",
        "type_declaration",
        "type_spec",
        "var_declaration",
        "var_spec",
        "short_var_declaration",
        "parameter_list",
        "parameter_declaration",
        "field_declaration",
        "field_declaration_list",
    }
)


def _go_is_reference(node) -> bool:
    parent = node.parent
    if parent is None:
        return False
    if parent.type in _GO_DECL_PARENTS:
        return False
    # Left-hand side of ``v := ...`` / ``v = ...`` is wrapped in an
    # expression_list rather than parented directly by the declaration.
    if (
        parent.type == "expression_list"
        and parent.parent is not None
        and parent.parent.type in ("short_var_declaration", "assignment_statement")
    ):
        return False
    return True


# --- Java -----------------------------------------------------------------
def _java_import_edges(node) -> list[tuple[str, str]]:
    for child in node.named_children:
        if child.type in ("scoped_identifier", "identifier"):
            text = child.text.decode()
            if text.endswith(".*"):
                return [(text[:-2], "*")]
            return [_split_path(text, ".")]
    return []


_JAVA_DECL_PARENTS = frozenset(
    {
        "class_declaration",
        "interface_declaration",
        "enum_declaration",
        "method_declaration",
        "constructor_declaration",
        "variable_declarator",
        "formal_parameter",
    }
)


def _java_is_reference(node) -> bool:
    parent = node.parent
    if parent is None:
        return False
    return parent.type not in _JAVA_DECL_PARENTS


# --- Kotlin ---------------------------------------------------------------
def _kt_import_edges(node) -> list[tuple[str, str]]:
    for child in node.named_children:
        if child.type == "identifier":
            return [_split_path(child.text.decode(), ".")]
    return []


def _kt_callee_node(node):
    """Kotlin attaches the callee as the first callee-shaped child."""
    for child in node.children:
        if child.type in (
            "simple_identifier",
            "navigation_expression",
            "call_expression",
        ):
            return child
    return node


_KT_DECL_PARENTS = frozenset(
    {
        "variable_declaration",
        "function_declaration",
        "parameter",
        "class_declaration",
        "object_declaration",
        "type_alias",
        "import_header",
    }
)


def _kt_is_reference(node) -> bool:
    parent = node.parent
    if parent is None:
        return False
    return parent.type not in _KT_DECL_PARENTS


_SPECS: dict[str, _LangSpec] = {
    "python": _LangSpec(
        name_types=frozenset({"identifier"}),
        call_types=frozenset({"call"}),
        import_types=frozenset({"import_statement", "import_from_statement"}),
        import_edges=_py_import_edges,
        is_reference=_py_is_reference,
    ),
    "typescript": _LangSpec(
        name_types=frozenset({"identifier", "property_identifier"}),
        call_types=frozenset({"call_expression"}),
        import_types=frozenset({"import_statement"}),
        import_edges=_ts_import_edges,
        is_reference=_ts_is_reference,
    ),
    "rust": _LangSpec(
        name_types=frozenset({"identifier", "field_identifier", "type_identifier"}),
        call_types=frozenset({"call_expression"}),
        import_types=frozenset({"use_declaration"}),
        import_edges=_rs_import_edges,
        is_reference=_rs_is_reference,
    ),
    "go": _LangSpec(
        name_types=frozenset({"identifier", "field_identifier"}),
        call_types=frozenset({"call_expression"}),
        import_types=frozenset({"import_declaration"}),
        import_edges=_go_import_edges,
        is_reference=_go_is_reference,
    ),
    "java": _LangSpec(
        name_types=frozenset({"identifier", "type_identifier"}),
        call_types=frozenset({"method_invocation", "object_creation_expression"}),
        import_types=frozenset({"import_declaration"}),
        import_edges=_java_import_edges,
        is_reference=_java_is_reference,
    ),
    "kotlin": _LangSpec(
        name_types=frozenset({"simple_identifier"}),
        call_types=frozenset({"call_expression"}),
        import_types=frozenset({"import_header"}),
        import_edges=_kt_import_edges,
        is_reference=_kt_is_reference,
        callee_node=_kt_callee_node,
    ),
}


# Node types that name a definition, per canonical language. Reuses the
# chunker's symbol and closure lists so edge attribution and chunking
# disagree only on languages neither supports.
_DEFINITION_TYPES: dict[str, frozenset[str]] = {
    language: frozenset(SYMBOL_TYPES[language] | CLOSURE_TYPES.get(language, frozenset()))
    for language in SYMBOL_TYPES
}


def _enclosing_symbol(node, language: str) -> str | None:
    """Nearest enclosing *named* definition, or None at module level.

    Anonymous definitions (closures without a variable name) are skipped so
    the call site is attributed to the outermost definition that has a name.
    """
    types = _DEFINITION_TYPES.get(language, frozenset())
    if not types:
        return None

    current = node.parent
    while current is not None:
        if current.type in types:
            name = node_name(current, language)
            if name is not None:
                return name
        current = current.parent

    return None


def supported_language(language: str) -> bool:
    return language in _SPECS or language in _ALIASES


def _spec_for(language: str) -> _LangSpec | None:
    return _SPECS.get(language) or _SPECS.get(_ALIASES.get(language, ""), None)


def extract_edges(
    source: bytes,
    language: str,
    src_file: str,
) -> tuple[list[Edge], list[ImportEdge]]:
    """Parse ``source`` and extract call/reference/import edges.

    Returns empty lists for languages without an extraction spec or that
    fail to parse, so a single bad file never aborts indexing.
    """
    spec = _spec_for(language)
    if spec is None:
        return [], []

    # Parse with the canonical grammar name so aliased languages (e.g.
    # ``tsx``) resolve to a grammar the language pack actually provides.
    canonical = _ALIASES.get(language, language)
    try:
        root = get_language_parser(canonical).parse(source).root_node
    except Exception:
        return [], []

    name_types = spec.name_types

    call_nodes: list = []
    import_nodes: list = []
    callee_ids: set[int] = set()

    for node in _walk(root):
        if node.type in spec.call_types:
            call_nodes.append(node)
            last_id = _callee_id(node, name_types, spec.callee_node)
            if last_id is not None:
                callee_ids.add(last_id)
        elif node.type in spec.import_types:
            import_nodes.append(node)
            for descendant in _walk(node):
                callee_ids.add(descendant.id)

    edges: list[Edge] = []
    imports: list[ImportEdge] = []

    for node in call_nodes:
        name = _callee_name(node, name_types, spec.callee_node)
        if not name:
            continue
        src_symbol = _enclosing_symbol(node, canonical)
        receiver = None
        if name == src_symbol:
            # Self-named call: record the receiver so cycle detection can
            # tell ``self.name()`` recursion from ``cursor.name()``
            # collisions with a same-named library method.
            callee = spec.callee_node(node)
            callee_text = callee.text.decode() if callee is not None else ""
            if callee_text and callee_text != name:
                receiver = _receiver_prefix(callee_text, name)
        edges.append(
            Edge(
                src_file,
                node.start_point.row + 1,
                name,
                "call",
                src_symbol,
                receiver,
            )
        )

    for node in import_nodes:
        for path, name in spec.import_edges(node):
            imports.append(ImportEdge(src_file, path, name, _ALIASES.get(language, language)))

    for node in _walk(root):
        if node.type not in name_types:
            continue
        if node.id in callee_ids:
            continue
        if not spec.is_reference(node):
            continue
        edges.append(
            Edge(
                src_file,
                node.start_point.row + 1,
                node.text.decode(),
                "reference",
                _enclosing_symbol(node, canonical),
            )
        )

    return edges, imports
