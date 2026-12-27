"""Tool handler modules.

Importing this package imports every handler module, which registers each
handler on the shared ``mcp`` server object (``code_intelligence.mcp_server``).
``server.py`` imports the individual modules directly and re-exports the
handlers under their original ``server.<name>`` paths.
"""

from __future__ import annotations

from code_intelligence.tools import (
    adr,
    database,
    diagnostics,
    docs,
    filesystem,
    flow,
    git,
    graph,
    memory,
    reports,
    resources,
    search,
    symbols,
)

__all__ = [
    "adr",
    "database",
    "diagnostics",
    "docs",
    "filesystem",
    "flow",
    "git",
    "graph",
    "memory",
    "reports",
    "resources",
    "search",
    "symbols",
]
