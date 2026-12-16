
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from code_intelligence.parsing import get_language_parser


SYMBOL_TYPES = {
    "typescript": {
        "function_declaration",
        "generator_function_declaration",
        "arrow_function",
        "method_definition",
        "class_declaration",
        "abstract_class_declaration",
        "interface_declaration",
        "type_alias_declaration",
        "enum_declaration",
        "internal_module",
    },
    "rust": {
        "function_item",
        "struct_item",
        "enum_item",
        "trait_item",
        "type_item",
        "mod_item",
        "static_item",
        "const_item",
    },
    "go": {
        "function_declaration",
        "method_declaration",
        "type_spec",
    },
    "java": {
        "class_declaration",
        "interface_declaration",
        "enum_declaration",
        "record_declaration",
        "method_declaration",
        "constructor_declaration",
        "field_declaration",
    },
    "kotlin": {
        "class_declaration",
        "object_declaration",
        "companion_object",
        "function_declaration",
        "property_declaration",
        "secondary_constructor",
    },
    "python": {
        "function_definition",
        "class_definition",
    },
}

CLOSURE_TYPES = {
    "typescript": {"arrow_function"},
    "rust": {"closure_expression"},
    "go": {"func_literal"},
    "python": {"lambda"},
}

CONTEXT_TYPES = {
    "typescript": {
        "class_declaration",
        "abstract_class_declaration",
        "interface_declaration",
        "internal_module",
    },
    "rust": {
        "impl_item",
        "trait_item",
        "mod_item",
    },
    "go": set(),
    "java": {
        "class_declaration",
        "interface_declaration",
        "enum_declaration",
        "record_declaration",
    },
    "kotlin": {
        "class_declaration",
        "object_declaration",
        "companion_object",
    },
    "python": {
        "class_definition",
    },
}

KIND_ALIASES = {
    "function_declaration": "function",
    "generator_function_declaration": "function",
    "function_item": "function",
    "method_definition": "method",
    "method_declaration": "method",
    "class_declaration": "class",
    "abstract_class_declaration": "class",
    "interface_declaration": "interface",
    "trait_item": "trait",
    "struct_item": "struct",
    "enum_item": "enum",
    "type_item": "type",
    "type_spec": "type",
    "type_alias_declaration": "type",
    "enum_declaration": "enum",
    "internal_module": "module",
    "mod_item": "module",
    "static_item": "static",
    "const_item": "constant",
    "interface_declaration": "interface",
    "enum_declaration": "enum",
    "record_declaration": "record",
    "constructor_declaration": "constructor",
    "field_declaration": "field",
    "object_declaration": "object",
    "companion_object": "object",
    "property_declaration": "property",
    "secondary_constructor": "constructor",
    "function_definition": "function",
    "class_definition": "class",
}


@dataclass
class CodeChunk:
    project: str
    file_path: str
    language: str
    symbol_name: str
    symbol_kind: str
    parent_context: str | None
    start_line: int
    end_line: int
    source: str
    symbol_id: str
    qualified_name: str
    is_anonymous: bool = False

    @property
    def line_count(self):
        return self.end_line - self.start_line + 1


def text_of(node):
    if node is None:
        return None
    return node.text.decode("utf-8", errors="replace")


def field(node, name):
    return node.child_by_field_name(name)


def enclosing_variable_name(node):
    current = node.parent

    while current is not None:
        if current.type == "variable_declarator":
            return text_of(field(current, "name"))

        if current.type in {
            "function_declaration",
            "generator_function_declaration",
            "method_definition",
            "arrow_function",
        }:
            break

        current = current.parent

    return None

def first_descendant(node, node_type):
    if node.type == node_type:
        return node

    for child in node.named_children:
        found = first_descendant(child, node_type)
        if found is not None:
            return found

    return None

def node_name(node, language):
    name = field(node, "name")

    if name is not None:
        return text_of(name)
    
    if language == "kotlin" and node.type == "companion_object":
        for child in node.named_children:
            if child.type == "simple_identifier":
                return text_of(child)
        return "Companion"

    if language == "kotlin":
        if node.type in {
            "class_declaration",
            "object_declaration",
            "function_declaration",
        }:
            for child in node.named_children:
                if child.type in {"type_identifier", "simple_identifier"}:
                    return text_of(child)

        if node.type == "companion_object":
            for child in node.named_children:
                if child.type == "simple_identifier":
                    return text_of(child)
            return "Companion"

        if node.type == "property_declaration":
            variable = first_descendant(node, "variable_declaration")
            if variable is not None:
                identifier = first_descendant(variable, "simple_identifier")
                return text_of(identifier)

    if language == "java" and node.type == "field_declaration":
        variable = first_descendant(node, "variable_declarator")
        if variable is not None:
            return text_of(field(variable, "name"))

    if language == "typescript" and node.type == "arrow_function":
        return enclosing_variable_name(node)

    return None


def rust_impl_type(node):
    type_node = field(node, "type")
    return text_of(type_node)


def receiver_type(node):
    receiver = field(node, "receiver")

    if receiver is None:
        return None

    for child in receiver.named_children:
        type_node = field(child, "type")
        if type_node is not None:
            return text_of(type_node).lstrip("*")

    return None


def context_name(node, language):
    if node.type == "impl_item":
        return rust_impl_type(node) or "<unknown>"

    return node_name(node, language) or "<anonymous>"


def enclosing_context(node, language):
    current = node.parent

    while current is not None:
        if current.type in CONTEXT_TYPES.get(language, set()):
            return (
                f"{current.type}:"
                f"{context_name(current, language)}"
            )

        current = current.parent

    return None


def enclosing_symbol(node, language):
    current = node.parent

    while current is not None:
        if current.type in SYMBOL_TYPES.get(language, set()):
            name = node_name(current, language)

            if name:
                kind = KIND_ALIASES.get(current.type, current.type)

                # A TypeScript arrow function stored in a variable
                # is itself a function and can enclose other closures.
                return f"{kind}:{name}"

        current = current.parent

    return None


def qualified_name(name, parent_context, parent_symbol):
    parts = []

    if parent_context:
        context = parent_context.split(":", 1)[-1]
        if context not in ("<anonymous>", "<unknown>"):
            parts.append(context)

    if parent_symbol:
        symbol = parent_symbol.split(":", 1)[-1]
        if symbol not in parts:
            parts.append(symbol)

    if name:
        if not parts or parts[-1] != name:
            parts.append(name)
    else:
        parts.append("<anonymous-closure>")

    return "::".join(parts)


def make_symbol_id(
    project,
    file_path,
    kind,
    qualified,
    start_byte,
    end_byte,
):
    raw = (
        f"{project}|{file_path}|{kind}|{qualified}|"
        f"{start_byte}|{end_byte}"
    )
    return sha256(raw.encode("utf-8")).hexdigest()


def extract_chunks(
    path: Path,
    relative_path: str,
    language: str,
    source: bytes,
    project: str = "advent-of-code",
) -> list[CodeChunk]:

    if language not in SYMBOL_TYPES:
        raise ValueError(f"Unsupported language: {language}")

    tree = get_language_parser(language).parse(source)
    candidates = []

    def walk(node):
        if node.type in SYMBOL_TYPES[language]:
            name = node_name(node, language)

            # Named arrow functions are functions, not closures.
            if node.type != "arrow_function" or name is not None:
                candidates.append((node, False))
            else:
                candidates.append((node, True))

        elif node.type in CLOSURE_TYPES.get(language, set()):
            candidates.append((node, True))

        for child in node.named_children:
            walk(child)

    walk(tree.root_node)

    chunks = []
    seen_ranges = set()

    for node, is_closure in candidates:
        start_byte = node.start_byte
        end_byte = node.end_byte

        # The same AST range must only produce one chunk.
        range_key = (start_byte, end_byte)

        if range_key in seen_ranges:
            continue

        seen_ranges.add(range_key)

        name = node_name(node, language)
        anonymous = name is None

        if is_closure:
            kind = "closure"
            display_name = "<anonymous-closure>"
        else:
            kind = KIND_ALIASES.get(node.type, node.type)
            display_name = name or "<anonymous>"

        parent_context = enclosing_context(node, language)
        parent_symbol = enclosing_symbol(node, language)
        
        if language == "kotlin" and node.type == "class_declaration":
            modifiers = first_descendant(node, "modifiers")
            if modifiers is not None:
                modifier_text = text_of(modifiers) or ""
                if "enum" in modifier_text:
                    kind = "enum"
                elif "interface" in modifier_text:
                    kind = "interface"

        if language == "java" and node.type == "method_declaration":
            parent = node.parent
            if parent is not None and parent.type == "interface_body":
                kind = "method"
            else:
                kind = "method"
        if language == "rust" and node.type == "function_item":
            if parent_context and parent_context.startswith("impl_item:"):
                kind = "method"

        if language == "go" and node.type == "method_declaration":
            kind = "method"
            receiver = receiver_type(node)

            if receiver:
                parent_context = f"receiver:{receiver}"

        qualified = qualified_name(
            None if anonymous else display_name,
            parent_context,
            parent_symbol,
        )

        symbol_id = make_symbol_id(
            project,
            relative_path,
            kind,
            qualified,
            start_byte,
            end_byte,
        )

        chunks.append(
            CodeChunk(
                project=project,
                file_path=relative_path,
                language=language,
                symbol_name=display_name,
                symbol_kind=kind,
                parent_context=parent_context,
                start_line=node.start_point.row + 1,
                end_line=node.end_point.row + 1,
                source=source[start_byte:end_byte].decode(
                    "utf-8", errors="replace"
                ),
                symbol_id=symbol_id,
                qualified_name=qualified,
                is_anonymous=anonymous,
            )
        )

    return sorted(
        chunks,
        key=lambda chunk: (
            chunk.file_path,
            chunk.start_line,
            chunk.end_line,
            chunk.symbol_kind,
        ),
    )
