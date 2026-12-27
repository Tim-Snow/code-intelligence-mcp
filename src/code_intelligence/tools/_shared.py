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

``register`` also accepts optional ``ToolAnnotations`` so write tools can
advertise ``readOnlyHint``/``destructiveHint``/``idempotentHint`` hints for
client-side auto-approval: use ``@register(annotations=...)`` or the plain
``@register`` form for tools without hints.
"""

from __future__ import annotations

import functools
import inspect
import logging

from mcp.types import ToolAnnotations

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


def local_annotations(
    *,
    read_only: bool = False,
    destructive: bool = False,
    idempotent: bool = False,
) -> ToolAnnotations:
    """ToolAnnotations for tools that only act on this server's local state.

    Every tool in this package reads and writes local sources, indexes and
    git repositories, so ``openWorldHint`` is always false.
    """
    return ToolAnnotations(
        readOnlyHint=read_only,
        destructiveHint=destructive,
        idempotentHint=idempotent,
        openWorldHint=False,
    )


def register(func=None, *, annotations: ToolAnnotations | None = None):
    """Register ``func`` as an MCP tool (structured output disabled).

    Usable as ``@register`` or ``@register(annotations=ToolAnnotations(...))``.
    """

    def _decorate(f):
        name = getattr(f, "__name__", "?")

        if inspect.iscoroutinefunction(f):

            @functools.wraps(f)
            async def wrapper(*args, **kwargs):
                try:
                    return await f(*args, **kwargs)
                except Exception as exc:
                    _log_failure(name, exc)
                    raise

        else:

            @functools.wraps(f)
            def wrapper(*args, **kwargs):
                try:
                    return f(*args, **kwargs)
                except Exception as exc:
                    _log_failure(name, exc)
                    raise

        return mcp.tool(structured_output=False, annotations=annotations)(wrapper)

    if func is None:
        return _decorate
    return _decorate(func)
