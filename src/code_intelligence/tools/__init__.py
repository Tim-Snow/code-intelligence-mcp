"""Tool handler modules.

Importing this package registers every handler on the shared ``mcp`` server
object and re-exports the handlers so ``server.py`` can expose them under
their original ``server.<name>`` paths.
"""
from __future__ import annotations

from code_intelligence.tools import (
    diagnostics,
    filesystem,
    git,
    graph,
    search,
)

__all__ = ["diagnostics", "filesystem", "git", "graph", "search"]
