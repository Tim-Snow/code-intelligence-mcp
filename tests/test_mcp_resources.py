"""Unit tests for the MCP resource and prompt registrations.

Covers the ``ci://projects`` static resource, the ``ci://docs/{project}`` and
``ci://docs/{project}/{path}`` templates and the ``project_task`` prompt.
Runs without Qdrant/Ollama: handlers read only from a stubbed lexical store.
"""

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest
from mcp.server.mcpserver.exceptions import ResourceError
from mcp.server.mcpserver.context import Context
from mcp.server.context import ServerRequestContext

from code_intelligence.mcp_server import mcp
from code_intelligence.tools.resources import (
    project_doc_file_resource,
    project_docs_index_resource,
    project_task,
    projects_resource,
)


OVERVIEW_ROWS = [
    {
        "file_path": "README.md",
        "symbol_kind": "readme",
        "chunk_count": 2,
        "first_line": 1,
        "last_line": 120,
    },
    {
        "file_path": "docs/adr/0001-one-shared-mcp-server.md",
        "symbol_kind": "adr",
        "chunk_count": 5,
        "first_line": 1,
        "last_line": 40,
    },
    {
        "file_path": "docs/architecture.md",
        "symbol_kind": "guide",
        "chunk_count": 10,
        "first_line": 1,
        "last_line": 300,
    },
]

STATUS_ROWS = [
    {
        "file_path": "docs/adr/0001-one-shared-mcp-server.md",
        "source": "## Status\n\nAccepted",
    },
]

DOC_CHUNKS = [
    {"symbol_name": "# Architecture", "start_line": 1, "end_line": 2, "source": "# Architecture"},
    {"symbol_name": "Overview", "start_line": 3, "end_line": 9, "source": "## Overview\n\nBody."},
]

KNOWN_FILES = [{"file_path": "README.md"}, {"file_path": "docs/architecture.md"}]


class StubLexicalStore:
    def fetchall(self, sql, params=()):
        if "GROUP BY file_path, symbol_kind, language" in sql:
            return [dict(row) for row in OVERVIEW_ROWS]
        if "lower(symbol_name) = 'status'" in sql:
            return [dict(row) for row in STATUS_ROWS]
        if "AND file_path = ?" in sql:
            path = params[1]
            if path == "docs/architecture.md":
                return [dict(row) for row in DOC_CHUNKS]
            return []
        if "SELECT DISTINCT file_path" in sql:
            return [dict(row) for row in KNOWN_FILES]
        raise AssertionError(f"unexpected SQL: {sql}")


def _make_state():
    runtime = SimpleNamespace(
        name="proj",
        lexical_store=StubLexicalStore(),
    )
    state = SimpleNamespace(
        lock=threading.RLock(),
        projects={"proj": runtime},
    )
    return state


def _ctx(state):
    return SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))


def test_projects_resource_lists_loaded_projects():
    payload = json.loads(projects_resource(ctx=_ctx(_make_state()), project=None))
    assert payload["projects"] == ["proj"]
    assert "ci://docs/{project}" in payload["templates"]


def test_docs_index_resource_lists_files_and_adr_status():
    content = project_docs_index_resource(project="proj", ctx=_ctx(_make_state()))
    assert "# Documentation index: proj" in content
    assert "README.md" in content
    assert "docs/architecture.md" in content
    assert "status: Accepted" in content
    assert "ci://docs/{project}/{file_path}" in content


def test_docs_index_resource_unknown_project():
    with pytest.raises(ResourceError) as exc:
        project_docs_index_resource(project="nope", ctx=_ctx(_make_state()))
    assert "Unknown project" in str(exc.value)
    assert "proj" in str(exc.value)


def test_doc_file_resource_joins_indexed_chunks():
    content = project_doc_file_resource(
        project="proj", path="docs/architecture.md", ctx=_ctx(_make_state())
    )
    assert content == "# Architecture\n\n## Overview\n\nBody."


def test_doc_file_resource_reports_available_files_when_missing():
    with pytest.raises(ResourceError) as exc:
        project_doc_file_resource(
            project="proj", path="docs/missing.md", ctx=_ctx(_make_state())
        )
    message = str(exc.value)
    assert "not indexed" in message
    assert "README.md" in message


def test_doc_file_resource_rejects_empty_path():
    with pytest.raises(ResourceError):
        project_doc_file_resource(project="proj", path="", ctx=_ctx(_make_state()))


def test_doc_file_resource_truncates_long_content(monkeypatch):
    long_chunks = [
        {"symbol_name": f"S{i}", "start_line": i, "end_line": i, "source": "x" * 30_000}
        for i in range(2)
    ]

    class TruncatingStore(StubLexicalStore):
        def fetchall(self, sql, params=()):
            if "AND file_path = ?" in sql:
                return [dict(row) for row in long_chunks]
            return super().fetchall(sql, params)

    runtime = SimpleNamespace(name="proj", lexical_store=TruncatingStore())
    state = SimpleNamespace(lock=threading.RLock(), projects={"proj": runtime})
    content = project_doc_file_resource(
        project="proj", path="docs/architecture.md", ctx=_ctx(state)
    )
    assert content.endswith("[truncated]")
    assert len(content) <= 50_000 + len("\n\n[truncated]")


def test_project_task_prompt_embeds_task_and_grounded_steps():
    text = project_task(ctx=_ctx(_make_state()), project="proj", task="Fix the watcher.")
    assert "Fix the watcher." in text
    assert "loaded projects: proj" in text
    assert "ci://docs/proj" in text
    assert "search_adrs" in text


def test_registration_is_wired_onto_shared_mcp_server():
    templates = asyncio.run(mcp.list_resource_templates())
    prompts = asyncio.run(mcp.list_prompts())

    assert any(t.uri_template == "ci://projects{?project}" for t in templates)
    template_uris = {t.uri_template for t in templates}
    assert "ci://docs/{project}" in template_uris
    assert "ci://docs/{project}/{+path}" in template_uris
    assert any(p.name == "project_task" for p in prompts)


def _sdk_ctx(state):
    """A real SDK Context so resources go through template matching."""
    request_context = ServerRequestContext(
        session=None,
        lifespan_context=state,
        protocol_version="2025-06-18",
        method="resources/read",
        request_id=1,
    )
    return Context(request_context=request_context, mcp_server=mcp)


def _read(uri, state):
    out = asyncio.run(mcp.read_resource(uri, context=_sdk_ctx(state)))
    item = out[0] if isinstance(out, list) else out
    return getattr(item, "text", None) or getattr(item, "content", "")


def test_sdk_template_matching_for_bare_and_slash_paths():
    state = _make_state()

    payload = json.loads(_read("ci://projects", state))
    assert payload["projects"] == ["proj"]

    index = _read("ci://docs/proj", state)
    assert "docs/adr/0001-one-shared-mcp-server.md" in index

    # The {+path} template must match a multi-segment project-relative path.
    content = _read("ci://docs/proj/docs/architecture.md", state)
    assert "## Overview" in content

    with pytest.raises(Exception):
        _read("ci://docs/proj/docs/missing.md", state)


def test_sdk_prompt_renders_project_task():
    state = _make_state()
    result = asyncio.run(
        mcp.get_prompt("project_task", {"project": "proj", "task": "Fix it."}, context=_sdk_ctx(state))
    )
    text = result.messages[0].content.text
    assert "Fix it." in text
    assert "ci://docs/proj" in text