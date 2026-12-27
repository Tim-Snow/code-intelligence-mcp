"""MCP resource and prompt registrations for durable documentation context.

Architecture docs, ADRs and templates are otherwise reachable only through
search tools. Exposing them as MCP resources lets a client list and read them
directly (``resources/list`` / ``resources/read``) without embedding queries,
and the ``project_task`` prompt templates a task around those resources.

Content is assembled from the indexed documentation chunks in the lexical
store (kinds: readme, adr, guide, note, api-spec), the same source the
``list_docs``/``get_readme`` tools read.
"""

from __future__ import annotations

from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ResourceError

from code_intelligence.app import (
    AppContext,
    json_result,
    resolve_project,
)
from code_intelligence.chunking.docs import DOC_CHUNK_KINDS
from code_intelligence.mcp_server import mcp

DOC_CONTENT_CHAR_LIMIT = 50_000
OVERVIEW_MAX_FILES = 200

# One row per indexed doc file; ``symbol_kind`` groups the listing.
_OVERVIEW_SQL = """
SELECT
    file_path,
    symbol_kind,
    COUNT(*) AS chunk_count,
    MIN(start_line) AS first_line,
    MAX(end_line) AS last_line
FROM code_chunks
WHERE project = ? AND symbol_kind IN ({placeholders})
GROUP BY file_path, symbol_kind, language
ORDER BY symbol_kind ASC, file_path ASC
LIMIT ?
"""

# The MADR "Status" chunk of every ADR record, for status display.
_ADR_STATUS_SQL = """
SELECT file_path, source
FROM code_chunks
WHERE project = ? AND symbol_kind = 'adr' AND lower(symbol_name) = 'status'
ORDER BY file_path ASC
"""


def _extract_status(source: str) -> str:
    """Extract the status value line from a MADR Status chunk source."""
    for line in source.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return stripped
    return "unknown"


def _overview_markdown(runtime, state: AppContext) -> str:
    """Build the documentation index markdown for one project."""
    placeholders = ",".join("?" for _ in DOC_CHUNK_KINDS)
    with state.lock:
        rows = runtime.lexical_store.fetchall(
            _OVERVIEW_SQL.format(placeholders=placeholders),
            (runtime.name, *sorted(DOC_CHUNK_KINDS), OVERVIEW_MAX_FILES),
        )
        status_rows = runtime.lexical_store.fetchall(
            _ADR_STATUS_SQL,
            (runtime.name,),
        )

    statuses = {str(row["file_path"]): _extract_status(str(row["source"])) for row in status_rows}

    lines = [f"# Documentation index: {runtime.name}", ""]
    if not rows:
        lines.append("No documentation files are indexed for this project.")
        return "\n".join(lines)

    by_kind: dict[str, list] = {}
    for row in rows:
        by_kind.setdefault(str(row["symbol_kind"]), []).append(dict(row))

    for kind in sorted(by_kind):
        lines.append(f"## {kind}")
        for row in by_kind[kind]:
            file_path = str(row["file_path"])
            extra = ""
            if kind == "adr":
                extra = f" (status: {statuses.get(file_path, 'unknown')})"
            lines.append(
                f"- {file_path} — {row['chunk_count']} section(s), "
                f"lines {row['first_line']}-{row['last_line']}{extra}"
            )
        lines.append("")

    truncated = len(rows) >= OVERVIEW_MAX_FILES
    if truncated:
        lines.append(f"Listing capped at {OVERVIEW_MAX_FILES} files.")
    lines.append(
        "Read a file's full content with the resource "
        "ci://docs/{project}/{file_path} (the indexed path exactly as listed above)."
    )
    return "\n".join(lines)


# A bare ``ci://projects`` URI matches: ``{?project}`` is an optional query
# variable. The SDK does not inject ``Context`` into parameter-less static
# resources, so the optional template variable is what makes the handler able
# to reach the application state.
@mcp.resource(
    "ci://projects{?project}",
    name="projects",
    title="Loaded projects",
    description=(
        "JSON list of the loaded projects and how to read their documentation "
        "through the ci://docs/{project} and ci://docs/{project}/{path} resource "
        "templates."
    ),
    mime_type="application/json",
)
def projects_resource(ctx: Context[AppContext], project: str | None = None) -> str:
    state = ctx.request_context.lifespan_context

    with state.lock:
        names = sorted(state.projects)

    return json_result(
        {
            "projects": names,
            "templates": {
                "ci://docs/{project}": "Markdown documentation index (files per kind, ADR statuses).",
                "ci://docs/{project}/{path}": "Full content of one indexed documentation file.",
            },
            "hint": (
                "Read ci://docs/<project> for a project's documentation index, then "
                "ci://docs/<project>/<file_path> for a file's full content. Use "
                "search_docs/search_adrs for content-level lookup."
            ),
        }
    )


@mcp.resource(
    "ci://docs/{project}",
    name="project_docs_index",
    title="Project documentation index",
    description=(
        "Markdown index of a project's indexed documentation: one line per file "
        "with its kind, section count and line range, plus each ADR's status."
    ),
    mime_type="text/markdown",
)
def project_docs_index_resource(project: str, ctx: Context[AppContext]) -> str:
    state = ctx.request_context.lifespan_context

    try:
        runtime = resolve_project(state, project)
    except ValueError as exc:
        raise ResourceError(str(exc)) from exc

    return _overview_markdown(runtime, state)


@mcp.resource(
    "ci://docs/{project}/{+path}",
    name="project_doc_file",
    title="Project documentation file",
    description=(
        "Full content of one indexed documentation file (README, guide, note, "
        "ADR record or template), assembled from the index. The path is the "
        "project-relative file path listed by ci://docs/{project}."
    ),
    mime_type="text/markdown",
)
def project_doc_file_resource(project: str, path: str, ctx: Context[AppContext]) -> str:
    state = ctx.request_context.lifespan_context

    try:
        runtime = resolve_project(state, project)
    except ValueError as exc:
        raise ResourceError(str(exc)) from exc

    if not path:
        raise ResourceError("Empty documentation path.")

    with state.lock:
        rows = runtime.lexical_store.fetchall(
            """
            SELECT symbol_name, start_line, end_line, source
            FROM code_chunks
            WHERE project = ? AND file_path = ?
            ORDER BY start_line ASC
            """,
            (runtime.name, path),
        )
        if not rows:
            known = runtime.lexical_store.fetchall(
                """
                SELECT DISTINCT file_path
                FROM code_chunks
                WHERE project = ? AND symbol_kind IN ({placeholders})
                ORDER BY file_path ASC
                LIMIT 50
                """.format(placeholders=",".join("?" for _ in DOC_CHUNK_KINDS)),
                (runtime.name, *sorted(DOC_CHUNK_KINDS)),
            )

    if not rows:
        available = [str(row["file_path"]) for row in known]
        raise ResourceError(
            f"Documentation file {path!r} is not indexed for project {project!r}. "
            f"Available documentation files (first 50): {', '.join(available) or 'none'}."
        )

    content = "\n\n".join(str(row["source"]) for row in rows)
    if len(content) > DOC_CONTENT_CHAR_LIMIT:
        content = content[:DOC_CONTENT_CHAR_LIMIT] + "\n\n[truncated]"
    return content


@mcp.prompt(
    name="project_task",
    title="Start a task with project documentation context",
    description=(
        "Template a coding task so the agent first grounds itself in the "
        "project's documentation and architecture decisions via the ci:// "
        "resource templates."
    ),
)
def project_task(ctx: Context[AppContext], project: str, task: str) -> str:
    state = ctx.request_context.lifespan_context

    with state.lock:
        names = sorted(state.projects)

    available = ", ".join(names) or "none"
    return (
        f"Task in project '{project}' (loaded projects: {available}):\n\n"
        f"{task.strip()}\n\n"
        "Before implementing:\n"
        f"1. Read the project documentation index: resource ci://docs/{project}\n"
        f"2. Read the full content of relevant files listed there, e.g. "
        f"ci://docs/{project}/docs/architecture.md (project-relative paths).\n"
        f"3. Find related architecture decisions with search_adrs(query=..., project='{project}') "
        "and read the records via ci://docs/{project}/<adr_path>.\n"
        "4. Check the repository conventions (AGENTS.md / README) via read_file "
        "before editing.\n"
    )
