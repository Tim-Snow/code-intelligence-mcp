"""Write tools must advertise MCP tool annotations for client auto-approval.

Each mutating tool declares readOnlyHint/destructiveHint/idempotentHint, and
every annotated tool sets openWorldHint to false (all tools act only on this
server's local state).
"""

import asyncio

import code_intelligence.server  # noqa: F401  (registers all tools)
from code_intelligence.mcp_server import mcp

_EXPECTED = {
    "write_file": {
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": False,
        "openWorldHint": False,
    },
    "delete_file": {
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "rename_symbol": {
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "append_file": {
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": False,
    },
    "git_stage": {
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "git_commit": {
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": False,
        "openWorldHint": False,
    },
    "git_checkout": {
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "git_restore": {
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "reindex_project": {
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "memory_add": {
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": False,
    },
    "memory_update": {
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "memory_list": {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "memory_search": {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "memory_remove": {
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
}


def _annotations_by_name():
    tools = asyncio.run(mcp.list_tools())
    return {tool.name: tool.annotations for tool in tools}


def test_write_tools_declare_annotations():
    annotations = _annotations_by_name()
    for name, expected in _EXPECTED.items():
        actual = annotations[name]
        assert actual is not None, f"{name} has no annotations"
        assert actual.read_only_hint == expected["readOnlyHint"], name
        assert actual.destructive_hint == expected["destructiveHint"], name
        assert actual.idempotent_hint == expected["idempotentHint"], name
        assert actual.open_world_hint == expected["openWorldHint"], name


def test_read_only_tools_without_hints_stay_unannotated():
    # Tools registered with the plain @register form keep no annotations,
    # so clients fall back to their own defaults.
    annotations = _annotations_by_name()
    assert annotations["search_code"] is None
    assert annotations["git_status"] is None
