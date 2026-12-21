"""Shared registration decorator for the tools package.

``register`` is the drop-in replacement for ``@mcp.tool(structured_output=False)``
used by the tool modules that moved out of ``server.py``. It imports the shared
``mcp`` instance from ``code_intelligence.mcp_server``, a module that depends on
neither ``server`` nor ``tools``, so tool modules can be imported before or after
``code_intelligence.server`` without a circular-import problem. The wrapper
preserves ``__name__``/signature (which mcp uses as the tool name) and logs any
exception a tool raises with its traceback before re-raising, because the SDK
replaces unexpected tool failures with a generic ``Error executing tool <name>``
result and the original cause would otherwise never reach the logs.
"""
from __future__ import annotations

import functools
import inspect
import logging

from code_intelligence.mcp_server import mcp

logger = logging.getLogger("code-intelligence")


def _log_failure(name: str, exc: BaseException) -> None:
    logger.warning(
        "tool_failure tool=%s error=%s: %s",
        name,
        type(exc).__name__,
        exc,
        exc_info=exc,
    )


def register(func):
    """Register ``func`` as an MCP tool (structured output disabled)."""
    name = getattr(func, "__name__", "?")

    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                return await func(*args, **kwargs)
            except Exception as exc:
                _log_failure(name, exc)
                raise

    else:

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                _log_failure(name, exc)
                raise

    return mcp.tool(structured_output=False)(wrapper)
