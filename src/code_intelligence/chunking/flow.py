"""Best-effort intra-function data-flow extraction.

Walks the tree-sitter AST of a single function's source and follows how
parameters and locally assigned variables are read (plain uses), passed as
call arguments, or returned. Nested function and class bodies are traversed:
an occurrence inside a nested scope counts only when that scope does not
define the same name itself (shadowed occurrences are skipped), so closure
reads of outer names are captured. When a single variable is requested, plain
copies (``b = a``) are followed as aliases of it, and a name that is not
defined in the function body is traced as a best-effort dynamic-scope read.
Occurrences inside composite arguments carry a ``composite_operator``
descriptor (best-effort). The result is always bounded by ``limit``.
"""

from dataclasses import dataclass

from code_intelligence.parsing import get_language_parser


@dataclass(frozen=True)
class _LangSpec:
    """Per-language AST node types driving the flow walk."""

    #: node types that hold a function's parameters
    param_containers: frozenset[str]
    #: node types whose text is a local/parameter name (excludes type refs)
    name_identifiers: frozenset[str]
    #: node types that introduce a local variable
    def_nodes: frozenset[str]
    #: field names tried in order to find the assigned-name subtree
    def_fields: tuple[str, ...]
    #: node types that are reads; skipped while extracting definition names
    def_readers: frozenset[str]
    #: node types holding call arguments
    arg_containers: frozenset[str]
    #: (parent_type, field_name) pairs naming the callee; field_name None = parent itself
    callee_rules: tuple[tuple[str, str | None], ...]
    #: node types that are return statements
    return_nodes: frozenset[str]
    #: node types treated as identifier occurrences
    identifiers: frozenset[str]
    #: node types that start a nested scope; their bodies are skipped
    scope_breakers: frozenset[str]


_SPECS = {
    "python": _LangSpec(
        param_containers=frozenset({"parameters"}),
        name_identifiers=frozenset({"identifier"}),
        def_nodes=frozenset(
            {"assignment", "augmented_assignment", "for_in_loop", "named_expression"}
        ),
        def_fields=("left", "target"),
        def_readers=frozenset({"subscript_expression", "attribute", "call"}),
        arg_containers=frozenset({"argument_list"}),
        callee_rules=(("call", "function"),),
        return_nodes=frozenset({"return_statement"}),
        identifiers=frozenset({"identifier"}),
        scope_breakers=frozenset({"function_definition", "class_definition"}),
    ),
    "typescript": _LangSpec(
        param_containers=frozenset({"formal_parameters"}),
        name_identifiers=frozenset({"identifier"}),
        def_nodes=frozenset(
            {"lexical_declaration", "variable_declaration", "assignment_expression"}
        ),
        def_fields=("left",),
        def_readers=frozenset(
            {"element_access_expression", "member_expression", "call_expression"}
        ),
        arg_containers=frozenset({"arguments"}),
        callee_rules=(("call_expression", "function"),),
        return_nodes=frozenset({"return_statement"}),
        identifiers=frozenset({"identifier"}),
        scope_breakers=frozenset(
            {
                "function_declaration",
                "generator_function_declaration",
                "arrow_function",
                "method_definition",
                "class_declaration",
            }
        ),
    ),
    "rust": _LangSpec(
        param_containers=frozenset({"parameters"}),
        name_identifiers=frozenset({"identifier"}),
        def_nodes=frozenset({"let_declaration", "assignment_expression"}),
        def_fields=("pattern", "left"),
        def_readers=frozenset({"field_expression", "call_expression", "type_path"}),
        arg_containers=frozenset({"arguments"}),
        callee_rules=(("call_expression", "function"),),
        return_nodes=frozenset({"return_expression"}),
        identifiers=frozenset({"identifier"}),
        scope_breakers=frozenset({"closure_expression", "function_item"}),
    ),
    "go": _LangSpec(
        param_containers=frozenset({"parameter_list"}),
        name_identifiers=frozenset({"identifier"}),
        def_nodes=frozenset({"short_var_declaration", "variable_declaration"}),
        def_fields=("left",),
        def_readers=frozenset({"selector_expression", "call_expression"}),
        arg_containers=frozenset({"argument_list"}),
        callee_rules=(("call_expression", "function"),),
        return_nodes=frozenset({"return_statement"}),
        identifiers=frozenset({"identifier"}),
        scope_breakers=frozenset({"func_literal"}),
    ),
    "java": _LangSpec(
        param_containers=frozenset({"formal_parameters"}),
        name_identifiers=frozenset({"identifier"}),
        def_nodes=frozenset({"local_variable_declaration", "assignment_expression"}),
        def_fields=("declarator", "left"),
        def_readers=frozenset({"field_access", "method_invocation", "array_access"}),
        arg_containers=frozenset({"argument_list"}),
        callee_rules=(("method_invocation", "name"),),
        return_nodes=frozenset({"return_statement"}),
        identifiers=frozenset({"identifier"}),
        scope_breakers=frozenset(
            {"class_declaration", "interface_declaration", "enum_declaration"}
        ),
    ),
    "kotlin": _LangSpec(
        param_containers=frozenset({"function_value_parameters"}),
        name_identifiers=frozenset({"simple_identifier"}),
        def_nodes=frozenset({"property_declaration", "variable_declaration"}),
        def_fields=(),
        def_readers=frozenset(
            {"postfix_unary_expression", "navigation_expression", "call_expression"}
        ),
        arg_containers=frozenset({"value_arguments"}),
        callee_rules=(("call_expression", None),),
        return_nodes=frozenset({"jump_expression"}),
        identifiers=frozenset({"simple_identifier", "type_identifier"}),
        scope_breakers=frozenset({"class_declaration", "object_declaration", "function_literal"}),
    ),
}


def _iter_nodes(root):
    """Yield every node in the tree, depth-first from ``root``."""
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        for child in reversed(node.named_children):
            stack.append(child)


def _in_scope(spec: _LangSpec, node) -> bool:
    """Return True when ``node`` is not inside a *nested* scope.

    The function whose body is being analysed is itself a scope breaker, so
    exactly one breaker ancestor is allowed; more means a nested function.
    """
    breakers = 0
    ancestor = node.parent
    while ancestor is not None:
        if ancestor.type in spec.scope_breakers:
            breakers += 1
        ancestor = ancestor.parent
    return breakers <= 1


def _innermost_nested_scope(spec: _LangSpec, node):
    """Return the innermost nested scope containing ``node``, or None.

    None means the node sits directly in the analysed function body; an
    innermost breaker node means it sits inside one or more nested
    functions/classes.
    """
    breakers = 0
    innermost = None
    ancestor = node.parent
    while ancestor is not None:
        if ancestor.type in spec.scope_breakers:
            breakers += 1
            if innermost is None:
                # Walking upwards, the first breaker is the innermost scope.
                innermost = ancestor
        ancestor = ancestor.parent
    if breakers <= 1:
        return None
    return innermost


def _defines_name_in_scope(spec: _LangSpec, scope_node, name: str) -> bool:
    """True when ``scope_node`` (a nested function/class) defines ``name``
    itself as a parameter or local, without descending into its own nested
    scopes. Such occurrences shadow the outer name."""
    stack = list(scope_node.named_children)
    while stack:
        node = stack.pop()
        if node.type in spec.scope_breakers:
            continue
        if node.type in spec.param_containers:
            if any(n.text.decode() == name for n in _parameter_names(spec, node)):
                return True
        if node.type in spec.def_nodes:
            if any(n.text.decode() == name for n in _definition_names(spec, node)):
                return True
        stack.extend(node.named_children)
    return False


def _names_in(spec: _LangSpec, root):
    """Yield name identifiers under ``root``, skipping read sub-expressions."""

    def walk(node):
        if node.type in spec.name_identifiers:
            yield node
            return
        if node.type in spec.def_readers:
            return
        for child in node.named_children:
            yield from walk(child)

    yield from walk(root)


def _parameter_names(spec: _LangSpec, container) -> list:
    """Ordered parameter name nodes of a parameter container.

    Each direct child is either the name itself or a wrapper node
    (``default_parameter``, ``formal_parameter``, ``parameter_declaration``,
    ...) whose first identifier child is the name.
    """
    names: list = []
    for child in container.named_children:
        if child.type in spec.name_identifiers:
            names.append(child)
            continue
        first = next(_names_in(spec, child), None)
        if first is not None:
            names.append(first)
    return names


def _definition_names(spec: _LangSpec, node) -> list:
    """Extract the assigned-name identifier node(s) from a definition node."""
    source = node
    for field_name in spec.def_fields:
        candidate = node.child_by_field_name(field_name)
        if candidate is not None:
            source = candidate
            break
    return list(_names_in(spec, source))


def _definition_rhs(spec: _LangSpec, node, name_node) -> object | None:
    """Best-effort right-hand-side node of a definition, or None.

    Probes ``right``/``value``/``initializer`` fields on the definition node
    and, when the value is wrapped in a declarator-like child, one level into
    that child. Only nodes outside the assigned-name subtree are returned.
    """
    for field in ("right", "value", "initializer"):
        candidate = node.child_by_field_name(field)
        if candidate is not None and not _ranges_overlap(candidate, name_node):
            return candidate
    for child in node.named_children:
        if _ranges_overlap(child, name_node):
            for field in ("value", "initializer", "right"):
                candidate = child.child_by_field_name(field)
                if candidate is not None and not _ranges_overlap(candidate, name_node):
                    return candidate
    return None


def _copy_definitions(spec: _LangSpec, root) -> dict[str, tuple[str, object]]:
    """Single-identifier copy assignments as ``dest -> (source_name, dest_node)``.

    Only plain copies (``b = a``) are recognized: one assigned name and a
    right-hand side that is exactly one identifier. Detection is best-effort
    per language and depends on the grammar exposing the value fields probed
    by ``_definition_rhs``.
    """
    copies: dict[str, tuple[str, object]] = {}
    for node in _iter_nodes(root):
        if node.type not in spec.def_nodes or not _in_scope(spec, node):
            continue
        names = _definition_names(spec, node)
        if len(names) != 1:
            continue
        name_node = names[0]
        rhs = _definition_rhs(spec, node, name_node)
        if rhs is None or rhs.type not in spec.name_identifiers:
            continue
        dest = name_node.text.decode()
        source = rhs.text.decode()
        if source != dest:
            copies.setdefault(dest, (source, name_node))
    return copies


def _alias_closure(copies: dict[str, tuple[str, object]], variable: str) -> dict[str, object]:
    """``dest -> dest_name_node`` for every name that copies from ``variable``.

    Follows transitive chains (``c = b``; ``b = a``) and is cycle-safe.
    """
    resolved: dict[str, object] = {}
    frontier = [dest for dest, (source, _) in copies.items() if source == variable]
    while frontier:
        dest = frontier.pop()
        if dest in resolved:
            continue
        resolved[dest] = copies[dest][1]
        frontier.extend(
            other
            for other, (source, _) in copies.items()
            if source == dest and other not in resolved
        )
    return resolved


def _ranges_overlap(a, b) -> bool:
    return a.start_byte < b.end_byte and b.start_byte < a.end_byte


def _composite_operator(spec: _LangSpec, child, occurrence) -> str:
    """Describe how ``occurrence`` is combined inside argument ``child``.

    Returns the operator token of the nearest operator-bearing node on the
    path from ``occurrence`` up to ``child`` (e.g. ``"+"`` for ``a + b``), or
    the argument's own node type when no single operator node is found (e.g.
    a nested call or a literal). Best-effort: the mapped argument is still
    identifiable, but the exact value depends on the operator.
    """
    node = child
    operator = node.child_by_field_name("operator")
    if operator is not None and operator.type not in spec.name_identifiers:
        return operator.text.decode()
    node = occurrence.parent
    while node is not None and node.id != child.id:
        operator = node.child_by_field_name("operator")
        if operator is not None and operator.type not in spec.name_identifiers:
            return operator.text.decode()
        node = node.parent
    return child.type


def _argument_binding(
    spec: _LangSpec, container, occurrence
) -> tuple[int | None, str | None, str | None]:
    """Locate ``occurrence`` inside the argument container.

    Returns ``(position, keyword, composite_operator)`` where ``position`` is
    the 0-based index of the argument the occurrence reaches, ``keyword`` is
    the named-argument label when the argument is labeled (e.g. Python
    ``f(extra=a)``), and all values are None when the variable is not inside
    any argument. An occurrence nested inside a composite argument expression
    (``f(a + b)``, ``f(extra=a * 2)``) still maps to that argument: by
    position when unlabeled, by keyword when labeled — the variable reaches
    the argument, and ``composite_operator`` describes the operator that
    combines it (None when the argument is the occurrence itself).
    """
    for index, child in enumerate(container.named_children):
        if not (
            child.start_byte <= occurrence.start_byte and occurrence.end_byte <= child.end_byte
        ):
            continue
        if child.id == occurrence.id:
            return index, None, None
        keyword = None
        for field_name in ("name", "field"):
            label = child.child_by_field_name(field_name)
            if label is not None and label.type in spec.name_identifiers:
                keyword = label.text.decode()
                break
        if keyword is not None:
            value = child.child_by_field_name("value")
            if value is None:
                children = child.named_children
                value = children[-1] if children else None
            if value is not None and value.id == occurrence.id:
                return None, keyword, None
            return None, keyword, _composite_operator(spec, child, occurrence)
        return index, None, _composite_operator(spec, child, occurrence)
    return None, None, None


def _callee_name(spec: _LangSpec, args_node) -> str | None:
    """Resolve the called name from an argument-container node, if possible."""
    parent = args_node.parent
    if parent is None:
        return None
    if parent.type == "call_suffix":  # kotlin: value_arguments -> call_suffix -> call_expression
        parent = parent.parent
        if parent is None:
            return None
    for parent_type, field_name in spec.callee_rules:
        if parent.type != parent_type:
            continue
        target = parent.child_by_field_name(field_name) if field_name else parent
        if target is None:
            return None
        names = list(_names_in(spec, target))
        if not names:
            for child in target.named_children:
                if child.type in spec.name_identifiers:
                    return child.text.decode()
        return next(iter(names)).text.decode()
    return None


def _classify(spec: _LangSpec, occurrence) -> tuple[str, str | None, object]:
    """Classify an occurrence as call-argument, return or plain use.

    Returns ``(dst_kind, dst, args_node)`` where ``args_node`` is the
    argument container for call-arguments (enabling argument-binding
    lookup) and None otherwise.
    """
    node = occurrence.parent
    while node is not None:
        if node.type in spec.arg_containers:
            return "call-argument", _callee_name(spec, node), node
        node = node.parent

    node = occurrence.parent
    while node is not None:
        if node.type in spec.return_nodes:
            return "return", "return", None
        node = node.parent

    return "use", "use", None


def function_flows(
    language: str,
    source: str,
    variable: str | None = None,
    limit: int = 100,
) -> tuple[list[dict], bool]:
    """Follow parameters and local assignments in one function body.

    Returns ``(flows, truncated)`` where each flow is
    ``{"src", "src_kind", "dst", "dst_kind", "line", "argument_position",
    "keyword", "alias", "composite_operator"}``. ``src_kind`` is ``"param"``,
    ``"assign"``, ``"alias"`` or ``"dynamic"``; ``dst_kind`` is ``"use"``,
    ``"call-argument"`` (``dst`` is the callee name) or ``"return"``.
    ``argument_position`` is the 0-based argument index and ``keyword`` the
    named-argument label for call-arguments.

    When ``variable`` is given, ``src`` is always that name: plain copies
    (``b = a``) are followed as aliases (``alias`` names the copy) and a name
    not defined in the function body is traced as a best-effort dynamic-scope
    read (``src_kind`` ``"dynamic"``). An occurrence inside a composite
    argument expression maps to that argument by position or keyword, and
    ``composite_operator`` describes the operator that combines it (the
    argument's node type when no single operator node is found); the exact
    value depends on the operator, so downstream use is best-effort.

    Raises ``KeyError`` when the language has no flow spec.
    """
    spec = _SPECS[language]
    tree = get_language_parser(language).parse(source.encode())
    root = tree.root_node

    def collect(names: dict[str, object], container_types: frozenset[str]) -> None:
        for node in _iter_nodes(root):
            if node.type not in container_types:
                continue
            if not _in_scope(spec, node):
                continue
            for name_node in _definition_names(spec, node):
                names.setdefault(name_node.text.decode(), name_node)

    param_names: dict[str, object] = {}
    collect(param_names, spec.param_containers)
    assign_names: dict[str, object] = {}
    collect(assign_names, spec.def_nodes)
    known: dict[str, tuple[str, object]] = {
        name: ("param", node) for name, node in param_names.items()
    }
    known.update(
        {name: ("assign", node) for name, node in assign_names.items() if name not in known}
    )

    tracked = variable is not None
    if tracked:
        if variable in known:
            known = {variable: known[variable]}
            for dest, name_node in _alias_closure(_copy_definitions(spec, root), variable).items():
                known[dest] = ("alias", name_node)
        else:
            # Not defined in this function: when explicitly requested, trace
            # it as a best-effort dynamic-scope name (a global or an outer
            # binding) instead of dropping the trace.
            known = {variable: ("dynamic", None)}

    edges: list[dict] = []
    seen: set[tuple] = set()

    for node in _iter_nodes(root):
        if node.type not in spec.identifiers:
            continue
        name = node.text.decode()
        if name not in known:
            continue
        src_kind, def_node = known[name]
        if def_node is not None and node.id == def_node.id:
            continue
        nested_scope = _innermost_nested_scope(spec, node)
        if nested_scope is not None and _defines_name_in_scope(spec, nested_scope, name):
            # The nested scope defines the same name: shadowed, not a read
            # of the outer variable.
            continue

        parent = node.parent
        if parent is not None:
            # Skip keyword-argument labels (e.g. ``extra=scale``): the label
            # names the callee's parameter, it is not a value occurrence of
            # the variable. Without this, ``max_workers=max_workers`` reports
            # the same call site twice (label and value).
            value = parent.child_by_field_name("value")
            if value is not None:
                label = parent.child_by_field_name("name") or parent.child_by_field_name("field")
                if label is not None and label.id == node.id:
                    continue

        dst_kind, dst, args_node = _classify(spec, node)
        if dst_kind == "call-argument" and dst is None:
            dst = "<unknown>"

        argument_position = None
        keyword = None
        composite_operator = None
        if dst_kind == "call-argument" and args_node is not None:
            argument_position, keyword, composite_operator = _argument_binding(
                spec, args_node, node
            )

        key = (name, dst_kind, dst, node.start_point[0], argument_position, keyword)
        if key in seen:
            continue
        seen.add(key)

        edges.append(
            {
                "src": variable if tracked else name,
                "src_kind": src_kind,
                "dst": dst,
                "dst_kind": dst_kind,
                "line": node.start_point[0] + 1,
                "argument_position": argument_position,
                "keyword": keyword,
                "alias": name if src_kind == "alias" else None,
                "composite_operator": composite_operator,
            }
        )

    edges.sort(key=lambda e: (e["line"], e["src"], e["dst"]))
    truncated = len(edges) > limit
    return edges[:limit], truncated


def function_parameters(language: str, source: str) -> list[str]:
    """Ordered parameter names of the function in ``source``.

    Returns the ordered names of the first in-scope parameter container
    (empty list when the source defines no parameters). Used to map call
    arguments onto callee parameters for cross-function flow tracing.

    Raises ``KeyError`` when the language has no flow spec.
    """
    spec = _SPECS[language]
    tree = get_language_parser(language).parse(source.encode())
    root = tree.root_node
    for node in _iter_nodes(root):
        if node.type not in spec.param_containers:
            continue
        if not _in_scope(spec, node):
            continue
        return [name_node.text.decode() for name_node in _parameter_names(spec, node)]
    return []
