"""Tests for the MCP tool dispatch logging middleware."""

import logging

import pytest

from mcp.types import CallToolResult, TextContent

from code_intelligence.tool_logging import ToolDispatchLogger


class _Ctx:
    """Minimal stand-in for ``ServerRequestContext`` (method + params)."""

    def __init__(self, method: str, params=None):
        self.method = method
        self.params = params


def _text_result(text: str, is_error: bool = False) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        is_error=is_error,
    )


def _dispatch_log(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.message
        for record in caplog.records
        if record.name == "code-intelligence" and record.getMessage().startswith("tool_dispatch ")
    ]


async def test_logs_successful_dispatch(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, "code-intelligence")
    ctx = _Ctx("tools/call", {"name": "search_code", "arguments": {"query": "x", "project": "proj"}})
    result = _text_result('{"ok": true}')
    seen = object()

    async def call_next(c):
        nonlocal seen
        seen = c
        return result

    out = await ToolDispatchLogger()(ctx, call_next)

    assert out is result
    assert seen is ctx
    (line,) = _dispatch_log(caplog)
    assert "tool=search_code" in line
    assert "project=proj" in line
    assert "duration_ms=" in line
    assert "response_bytes=0" not in line
    assert "ok=true" in line
    assert "error=" not in line


async def test_logs_error_result_as_not_ok(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, "code-intelligence")
    ctx = _Ctx("tools/call", {"name": "index_status", "arguments": {}})
    result = _text_result("boom", is_error=True)

    async def call_next(c):
        return result

    out = await ToolDispatchLogger()(ctx, call_next)

    assert out is result
    (line,) = _dispatch_log(caplog)
    assert "tool=index_status" in line
    assert "project=-" in line
    assert "ok=false" in line


async def test_logs_raised_failure_and_reraises(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, "code-intelligence")
    ctx = _Ctx("tools/call", {"name": "find_symbol", "arguments": {"project": "proj"}})

    async def call_next(c):
        raise ValueError("bad arguments")

    with pytest.raises(ValueError, match="bad arguments"):
        await ToolDispatchLogger()(ctx, call_next)

    (line,) = _dispatch_log(caplog)
    assert "tool=find_symbol" in line
    assert "project=proj" in line
    assert "response_bytes=0" in line
    assert "ok=false" in line
    assert "error=ValueError" in line


async def test_ignores_non_tool_messages(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, "code-intelligence")
    ctx = _Ctx("initialize", None)
    result = {"serverInfo": {"name": "ci"}}

    async def call_next(c):
        return result

    out = await ToolDispatchLogger()(ctx, call_next)

    assert out is result
    assert _dispatch_log(caplog) == []


async def test_missing_project_argument_logs_dash(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, "code-intelligence")
    ctx = _Ctx("tools/call", {"name": "run_tests"})

    async def call_next(c):
        return _text_result("ok")

    await ToolDispatchLogger()(ctx, call_next)

    (line,) = _dispatch_log(caplog)
    assert "project=-" in line
    assert "ok=true" in line


def test_result_bytes_serialization() -> None:
    from code_intelligence.tool_logging import _result_bytes

    assert _result_bytes(None) == 0
    assert _result_bytes(_text_result("hello")) > len("hello")
    assert _result_bytes({"a": 1}) == len('{"a": 1}'.encode("utf-8"))
    assert _result_bytes(object()) == 0


def test_register_wrapper_logs_sync_tool_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Import server first: register() lazily imports code_intelligence.server,
    # and importing the tools package before the server module would otherwise
    # hit a partially-initialized-module circular import.
    import code_intelligence.server  # noqa: F401
    from code_intelligence.tools import _shared

    def boom():
        """Tool docstring."""
        raise RuntimeError("kaboom")

    wrapped = _shared.register(boom)
    assert wrapped.__name__ == "boom"
    assert wrapped.__doc__ == "Tool docstring."
    with caplog.at_level(logging.WARNING, logger="code-intelligence"):
        with pytest.raises(RuntimeError, match="kaboom"):
            wrapped()
    assert any(
        record.name == "code-intelligence"
        and "tool_failure tool=boom" in record.getMessage()
        and "error=RuntimeError" in record.getMessage()
        and record.exc_info is not None
        for record in caplog.records
    )


async def test_register_wrapper_logs_async_tool_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import code_intelligence.server  # noqa: F401
    from code_intelligence.tools import _shared

    async def boom():
        """Tool docstring."""
        raise ValueError("async kaboom")

    wrapped = _shared.register(boom)
    assert wrapped.__name__ == "boom"
    with caplog.at_level(logging.WARNING, logger="code-intelligence"):
        with pytest.raises(ValueError, match="async kaboom"):
            await wrapped()
    assert any(
        record.name == "code-intelligence"
        and "tool_failure tool=boom" in record.getMessage()
        and "error=ValueError" in record.getMessage()
        for record in caplog.records
    )
