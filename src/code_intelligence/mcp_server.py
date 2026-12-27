"""Owns the shared ``MCPServer`` instance that tool handlers register against.

``server.py`` is the entrypoint: it imports ``mcp`` from here and re-exports
it. Tool modules (``code_intelligence.tools``) register onto the same
instance through ``tools._shared.register``. Keeping the instance in a module
that depends on neither ``server`` nor ``tools`` breaks what would otherwise
be a circular import when ``code_intelligence.tools`` is imported before
``code_intelligence.server``.
"""

from __future__ import annotations

from mcp.server import MCPServer

from code_intelligence.registry import app_lifespan
from code_intelligence.tool_logging import ToolDispatchLogger

mcp = MCPServer(
    "local-code-intelligence",
    instructions=(
        "Local code intelligence server. Use search_code to discover "
        "relevant code, find_symbol to locate declarations, get_symbol "
        "to retrieve complete source, get_file_structure to inspect "
        "files, and index_status to inspect available projects. "
        "Search results identify source locations; the original source "
        "files remain the source of truth."
    ),
    lifespan=app_lifespan,
    middleware=[ToolDispatchLogger()],
)
