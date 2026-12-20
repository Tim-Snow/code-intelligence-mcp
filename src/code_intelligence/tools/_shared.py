"""Shared registration decorator for the tools package.

``register`` is the drop-in replacement for ``@mcp.tool(structured_output=False)``
used by the tool modules that moved out of ``server.py``. It imports ``mcp``
from ``code_intelligence.server`` lazily (inside the call) so this module can
be imported while ``server`` is still initialising without a circular-import
problem. The original function is returned unchanged so its ``__name__``
(which mcp uses as the tool name) and its defining-module ``__globals__`` are
preserved.
"""
from __future__ import annotations


def register(func):
    """Register ``func`` as an MCP tool (structured output disabled)."""
    from code_intelligence.server import mcp

    return mcp.tool(structured_output=False)(func)
