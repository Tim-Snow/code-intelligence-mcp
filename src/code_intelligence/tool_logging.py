"""Structured logging for MCP tool dispatches.

Observes every ``tools/call`` message through the SDK middleware chain and
emits one INFO record per dispatch — tool name, project, duration, response
size and outcome — on the ``code-intelligence`` logger, where the
diagnostics ring buffer captures it for ``get_recent_logs`` and
``search_logs``.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from typing import Any

from mcp.server.context import CallNext, HandlerResult, ServerRequestContext

logger = logging.getLogger("code-intelligence")

TOOLS_CALL = "tools/call"


def _project_from(params: Any) -> str:
    if not isinstance(params, Mapping):
        return "-"
    arguments = params.get("arguments")
    if not isinstance(arguments, Mapping):
        return "-"
    project = arguments.get("project")
    return project if isinstance(project, str) and project else "-"


def _result_bytes(result: Any) -> int:
    if result is None:
        return 0
    dump = getattr(result, "model_dump_json", None)
    if callable(dump):
        try:
            return len(dump().encode("utf-8"))
        except Exception:
            pass
    if isinstance(result, Mapping):
        try:
            return len(json.dumps(result, default=str).encode("utf-8"))
        except (TypeError, ValueError):
            pass
    return 0


class ToolDispatchLogger:
    """SDK ``ServerMiddleware`` recording one INFO line per tool dispatch.

    Sits before parameter validation, so both validation failures and tool
    errors are observed: a raised exception is logged with ``ok=false`` and
    re-raised, and a successful result carrying ``is_error`` is logged the
    same way before being returned to the client.
    """

    async def __call__(
        self,
        ctx: ServerRequestContext[Any, Any],
        call_next: CallNext,
    ) -> HandlerResult:
        if ctx.method != TOOLS_CALL:
            return await call_next(ctx)

        tool = str(ctx.params.get("name", "?")) if isinstance(ctx.params, Mapping) else "?"
        project = _project_from(ctx.params)

        started = time.monotonic()
        try:
            result = await call_next(ctx)
        except Exception as exc:
            duration_ms = (time.monotonic() - started) * 1000.0
            logger.info(
                "tool_dispatch tool=%s project=%s duration_ms=%.1f "
                "response_bytes=0 ok=false error=%s",
                tool,
                project,
                duration_ms,
                type(exc).__name__,
            )
            raise

        duration_ms = (time.monotonic() - started) * 1000.0
        is_error = bool(getattr(result, "is_error", False))
        logger.info(
            "tool_dispatch tool=%s project=%s duration_ms=%.1f "
            "response_bytes=%d ok=%s",
            tool,
            project,
            duration_ms,
            _result_bytes(result),
            "false" if is_error else "true",
        )
        return result
