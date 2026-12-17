"""Read-only navigation queries over the precomputed symbol-edge index.

This is a thin query layer on top of :class:`~code_intelligence.storage.lexical.LexicalStore`.
It answers six navigation questions using the edge and import records that
indexing writes (see :mod:`code_intelligence.chunking.edges`):

* :func:`callers` -- which files and lines call a symbol (by name).
* :func:`references_in` -- which files and lines reference a symbol (by name).
* :func:`importers` -- which files import a module (by path or name).
* :func:`callees` -- which symbols a given file calls.
* :func:`references_out` -- which symbols a given file references.
* :func:`importees` -- which modules a given file imports.

Every function takes the lexical store and project name explicitly so it is
independent of the MCP server and easy to test against an in-memory store.
Each returns a plain ``list[dict]`` that callers can serialize or assert on
directly. All of these are read-only; they never mutate the index.
"""

from __future__ import annotations

from code_intelligence.storage.lexical import LexicalStore

#: Default ceiling on returned rows. Kept high enough for large symbols but
#: bounded so a single MCP tool call cannot dump an unbounded result set.
DEFAULT_LIMIT = 200


def callers(
    store: LexicalStore,
    project: str,
    symbol_name: str,
    limit: int = DEFAULT_LIMIT,
) -> list[dict]:
    """Files and lines that *call* the symbol ``symbol_name``.

    Each row: ``{"edge_type": "call", "src_file", "src_line", "detail"}``
    where ``detail`` is the callee name. Results are bounded by ``limit`` and
    ordered by source file and line.
    """
    return store.edges_for_name(
        project, symbol_name, edge_type="call", limit=limit
    )


def references_in(
    store: LexicalStore,
    project: str,
    symbol_name: str,
    limit: int = DEFAULT_LIMIT,
) -> list[dict]:
    """Files and lines that *reference* the symbol ``symbol_name``.

    Each row: ``{"edge_type": "reference", "src_file", "src_line", "detail"}``.
    """
    return store.edges_for_name(
        project, symbol_name, edge_type="reference", limit=limit
    )


def importers(
    store: LexicalStore,
    project: str,
    target: str,
    limit: int = DEFAULT_LIMIT,
) -> list[dict]:
    """Files whose import records point at the module ``target``.

    ``target`` may be a relative file path (``src/app.py``) or a bare module
    name (``app``). Each row:
    ``{"src_file", "import_path", "import_name"}``.
    """
    return store.files_importing(project, target, limit=limit)


def callees(
    store: LexicalStore,
    project: str,
    file_path: str,
    limit: int = DEFAULT_LIMIT,
) -> list[dict]:
    """Symbols that the file ``file_path`` *calls*, in source order.

    Each row: ``{"edge_type": "call", "dst_name", "src_line"}``.
    """
    return store.outgoing_edges(
        project, file_path, edge_type="call", limit=limit
    )


def references_out(
    store: LexicalStore,
    project: str,
    file_path: str,
    limit: int = DEFAULT_LIMIT,
) -> list[dict]:
    """Symbols that the file ``file_path`` *references*, in source order.

    Each row: ``{"edge_type": "reference", "dst_name", "src_line"}``.
    """
    return store.outgoing_edges(
        project, file_path, edge_type="reference", limit=limit
    )


def importees(
    store: LexicalStore,
    project: str,
    file_path: str,
    limit: int = DEFAULT_LIMIT,
) -> list[dict]:
    """Modules that the file ``file_path`` *imports*.

    Each row: ``{"import_path", "import_name", "language"}``.
    """
    return store.imports_for_file(project, file_path, limit=limit)