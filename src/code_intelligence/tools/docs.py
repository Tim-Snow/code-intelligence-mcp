"""Documentation and configuration MCP tool handlers.

Search and inspection tools over the indexed documentation chunks
(readme, adr, api-spec, guide, note) and the indexed YAML/JSON
configuration files.
"""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import Context

from code_intelligence.app import (
    AppContext,
    ProjectRuntime,
    _project_error_payload,
    _selected_runtimes,
    json_result,
    resolve_project,
)
from code_intelligence.chunking.docs import DOC_CHUNK_KINDS
from code_intelligence.pagination import clamp, envelope, paginate
from code_intelligence.tools._shared import register


@register
def search_docs(
    query: str,
    ctx: Context[AppContext],
    project: str | None = None,
    kind: str | None = None,
    limit: int = 10,
    offset: int = 0,
    verbose: bool = False,
    all_projects: bool = False,
) -> str:
    """Search indexed documentation and configuration content.

    ``kind`` optionally restricts results to one chunk kind:
    "readme", "api-spec", "adr", "guide" or "note".

    Each result returns the useful location fields: ``symbol_name``,
    ``symbol_kind``, ``language``, ``file_path``, ``start_line``,
    ``end_line`` and ``preview``. Pass ``verbose=True`` to also include
    ``symbol_id``.

    When ``all_projects=True`` the search runs against every loaded project
    and ``results`` is the merged list: projects are interleaved round-robin
    (each keeps its own ranked order) so no single project dominates the page
    and each row carries a ``project`` field.

    ``results`` is paged with ``limit``/``offset`` and the response carries
    ``count``, ``offset``, ``total_available`` and ``truncated``.
    """

    state = ctx.request_context.lifespan_context

    if kind and kind not in DOC_CHUNK_KINDS:
        return json_result({"error": f"kind must be one of: {', '.join(sorted(DOC_CHUNK_KINDS))}"})

    limit, offset = clamp(limit, offset, 30)
    fetch_count = offset + limit

    if kind:
        kind_set = {kind}
    else:
        kind_set = set(DOC_CHUNK_KINDS)

    per_project: list[list[dict[str, Any]]] = []
    first_runtime: ProjectRuntime | None = None
    capped = False

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

    # Retrieval runs outside ``state.lock``: the hybrid retriever performs
    # network I/O (embedding + Qdrant) and other tools must not stall behind
    # the app lock. ``runtime.index_lock`` guards store consistency.
    for runtime in selected:
        if first_runtime is None:
            first_runtime = runtime
        with runtime.index_lock:
            results = runtime.retriever.search(
                query=query,
                project=runtime.name,
                limit=fetch_count,
                candidate_limit=max(40, fetch_count * 4),
                lexical_weight=state.lexical_weight,
                kinds=kind_set,
            )

        # A project whose results fill the fetch window can hide further
        # matches, so the merged total is no longer exact (same guard as
        # search_code).
        if len(results) >= fetch_count:
            capped = True

        rows: list[dict[str, Any]] = []
        for result in results:
            source = result.get("source", "")

            row = {
                "symbol_name": result.get("symbol_name"),
                "symbol_kind": result.get("symbol_kind"),
                "language": result.get("language"),
                "file_path": result.get("file_path"),
                "start_line": result.get("start_line"),
                "end_line": result.get("end_line"),
                "preview": source[:1200],
            }

            if verbose:
                row["symbol_id"] = result.get("symbol_id")

            if all_projects:
                row["project"] = runtime.name

            rows.append(row)
        per_project.append(rows)

    if all_projects:
        # Round-robin across projects so one project cannot dominate the
        # merged page; each project keeps its own ranked order.
        output: list[dict[str, Any]] = []
        depth = 0
        while any(depth < len(rows) for rows in per_project):
            for rows in per_project:
                if depth < len(rows):
                    output.append(rows[depth])
            depth += 1
    else:
        output = [row for rows in per_project for row in rows]

    page = paginate(output, offset, limit)
    total_available = None if capped else len(output)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "query": query,
                "kind": kind,
                **envelope(page, total_available, results=list(page.items)),
            }
        )

    return json_result(
        {
            "query": query,
            "project": first_runtime.name,
            "kind": kind,
            **envelope(page, total_available, results=list(page.items)),
        }
    )


@register
def get_readme(
    ctx: Context[AppContext],
    project: str | None = None,
    section: str | None = None,
    file: str | None = None,
    full: bool = False,
) -> str:
    """Read the project README from the indexed documentation chunks.

    The README is indexed as one chunk per Markdown section (heading). To
    keep responses small, the default call returns a section index —
    heading names with their line ranges — without any content.

    When several README files are indexed (e.g. nested directories), the
    first one by path order is used; the remaining candidates are reported
    as ``other_readme_files`` and ``file`` selects one of them.

    Pass ``section`` to fetch a single section's content. The heading is
    matched case-insensitively; a partial match is accepted when it is
    unique, otherwise the ambiguous candidates are reported. Repeated
    headings return all their chunks in file order. Pass ``full=True``
    for the entire README. ``section``/``full`` content is capped at 50 000
    characters; ``truncated`` reports when the cap cut the content short.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        rows = runtime.lexical_store.fetchall(
            """
            SELECT
                file_path,
                symbol_name,
                symbol_kind,
                start_line,
                end_line,
                source
            FROM code_chunks
            WHERE project = ? AND symbol_kind = 'readme'
            ORDER BY file_path ASC, start_line ASC
            """,
            (runtime.name,),
        )

    if not rows:
        return json_result(
            {
                "project": runtime.name,
                "error": "No README found in the index.",
            }
        )

    all_files = sorted({row["file_path"] for row in rows})

    if file:
        if file not in all_files:
            return json_result(
                {
                    "project": runtime.name,
                    "error": f"README file {file!r} not found in the index.",
                    "available_files": all_files,
                }
            )
        selected = file
    else:
        selected = all_files[0]

    sections = [dict(row) for row in rows if row["file_path"] == selected]
    others = [path for path in all_files if path != selected]
    others_field = {"other_readme_files": others} if others else {}

    if full:
        content_parts = [
            f"<!-- {row['symbol_name']} (lines {row['start_line']}-{row['end_line']}) -->\n{row['source']}"
            for row in sections
        ]
        content = "\n\n".join(content_parts)
        return json_result(
            {
                "project": runtime.name,
                "file_path": selected,
                "sections": len(sections),
                "content": content[:50_000],
                "truncated": len(content) > 50_000,
                **others_field,
            }
        )

    if section:
        wanted = section.strip().lower()
        matched = [row for row in sections if str(row["symbol_name"]).strip().lower() == wanted]
        if not matched:
            matched = [row for row in sections if wanted in str(row["symbol_name"]).strip().lower()]
        if not matched:
            available = sorted({str(row["symbol_name"]) for row in sections})
            return json_result(
                {
                    "project": runtime.name,
                    "file_path": selected,
                    "error": f"Section {section!r} not found.",
                    "available_sections": available,
                    **others_field,
                }
            )
        names = sorted({str(row["symbol_name"]) for row in matched})
        if len(names) > 1:
            return json_result(
                {
                    "project": runtime.name,
                    "file_path": selected,
                    "error": f"Section {section!r} is ambiguous.",
                    "available_sections": names,
                    **others_field,
                }
            )
        content = "\n\n".join(str(row["source"]) for row in matched)
        return json_result(
            {
                "project": runtime.name,
                "file_path": selected,
                "section": names[0],
                "start_line": matched[0]["start_line"],
                "end_line": matched[-1]["end_line"],
                "content": content[:50_000],
                "truncated": len(content) > 50_000,
                **others_field,
            }
        )

    index = [
        {
            "name": str(row["symbol_name"]),
            "start_line": row["start_line"],
            "end_line": row["end_line"],
        }
        for row in sections
    ]
    hint = "Pass section='...' to fetch a single section, or full=true for the whole README."
    if others:
        hint += " Other indexed README files are listed in other_readme_files; pass file='...' to read one."
    return json_result(
        {
            "project": runtime.name,
            "file_path": selected,
            "sections": index,
            "count": len(index),
            "hint": hint,
            **others_field,
        }
    )


@register
def get_config(
    ctx: Context[AppContext],
    project: str | None = None,
) -> str:
    """Read a project's configuration entry from the live server config.

    Returns the resolved project's entry as recorded in the server's
    ``config/projects.yaml`` (source path, index path,
    excluded directories, enabled state and any other configured keys).
    When no entry exists in the live configuration, values derived from
    the loaded runtime are returned instead.

    For the project's *indexed* YAML/JSON configuration files (doc
    chunks stored in the index), use ``get_doc_config`` instead.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        entry = state.configured_projects.get(runtime.name)
        if entry:
            return json_result({"project": runtime.name, "config": dict(entry)})

        # No live configuration entry: fall back to runtime-derived values.
        return json_result(
            {
                "project": runtime.name,
                "config": {
                    "path": str(runtime.root),
                    "index_path": str(runtime.index_path),
                    "enabled": True,
                },
            }
        )


@register
def get_doc_config(
    ctx: Context[AppContext],
    project: str | None = None,
    name: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """Read indexed YAML/JSON configuration files from the project index.

    These are configuration *document* chunks stored in the index, not
    the server's live project configuration (see ``get_config``).

    Omit ``name`` to list indexed configuration files with their
    top-level keys. Provide ``name`` to return full content: an exact
    file path returns every chunk of that file; a top-level key returns
    that key's chunk(s). When the name resolves to more than one file
    (an ambiguous key or a substring path match), the candidate files
    are listed instead of one being chosen silently.

    In list mode the file listing is paginated: ``limit``/``offset``
    select the page and the result carries ``count``, ``offset``,
    ``total_available`` and ``truncated``.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        if name:
            # Name mode needs every chunk's source, so the full rows load.
            rows = runtime.lexical_store.fetchall(
                """
                SELECT
                    file_path,
                    symbol_name,
                    symbol_kind,
                    start_line,
                    end_line,
                    source
                FROM code_chunks
                WHERE project = ?
                    AND language IN ('yaml', 'json')
                    AND symbol_kind <> 'api-spec'
                ORDER BY file_path ASC, start_line ASC
                """,
                (runtime.name,),
            )
        else:
            # List mode aggregates in SQLite: one row per file with the
            # keys joined by a unit separator (ordered by start_line inside
            # the subquery), instead of loading every chunk's source.
            rows = runtime.lexical_store.fetchall(
                """
                SELECT
                    file_path,
                    GROUP_CONCAT(symbol_name, char(31)) AS keys_blob
                FROM (
                    SELECT file_path, symbol_name
                    FROM code_chunks
                    WHERE project = ?
                        AND language IN ('yaml', 'json')
                        AND symbol_kind <> 'api-spec'
                    ORDER BY file_path ASC, start_line ASC
                )
                GROUP BY file_path
                ORDER BY file_path ASC
                """,
                (runtime.name,),
            )

    if not rows:
        return json_result(
            {
                "project": runtime.name,
                "error": "No configuration files found in the index.",
            }
        )

    if name:
        matched = [
            row
            for row in rows
            if row["file_path"] == name or str(row["symbol_name"]).lower() == name.lower()
        ]

        if not matched:
            matched = [row for row in rows if name in row["file_path"]]

        if not matched:
            return json_result(
                {
                    "project": runtime.name,
                    "error": f"Configuration file or key '{name}' not found.",
                }
            )

        # Configuration files are chunked per top-level key, so a match can
        # span several chunks and several files. Group by file: one file
        # yields the full joined content, more than one is ambiguous.
        file_paths = sorted({row["file_path"] for row in matched})
        if len(file_paths) > 1:
            return json_result(
                {
                    "project": runtime.name,
                    "error": f"Name '{name}' matches multiple configuration files.",
                    "files": file_paths,
                    "hint": "Pass the exact file_path to read a single file.",
                }
            )

        file_rows = [row for row in matched if row["file_path"] == file_paths[0]]
        content = "\n\n".join(str(row["source"]) for row in file_rows)
        return json_result(
            {
                "project": runtime.name,
                "file_path": file_paths[0],
                "keys": sorted({str(row["symbol_name"]) for row in file_rows}),
                "start_line": file_rows[0]["start_line"],
                "end_line": file_rows[-1]["end_line"],
                "content": content[:50_000],
                "truncated": len(content) > 50_000,
            }
        )

    # List mode: the SQL aggregation returns one row per file with the
    # top-level keys joined by a unit separator.
    all_files = [
        {
            "file_path": row["file_path"],
            "keys": str(row["keys_blob"]).split("\x1f"),
        }
        for row in rows
    ]
    page = paginate(all_files, offset, limit)
    total_available = len(all_files)

    return json_result(
        {
            "project": runtime.name,
            **envelope(page, total_available, files=list(page.items)),
        }
    )


@register
def list_docs(
    ctx: Context[AppContext],
    project: str | None = None,
    kind: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """List indexed documentation and configuration files.

    ``kind`` optionally filters to one chunk kind: "readme", "api-spec",
    "adr", "guide" or "note".

    The file listing is paginated: ``limit``/``offset`` select the page
    and the result carries ``count``, ``offset``, ``total_available``
    and ``truncated``.
    """

    state = ctx.request_context.lifespan_context

    if kind and kind not in DOC_CHUNK_KINDS:
        return json_result({"error": f"kind must be one of: {', '.join(sorted(DOC_CHUNK_KINDS))}"})

    limit, offset = clamp(limit, offset, 200)
    fetch_count = offset + limit

    if kind:
        kind_set = {kind}
    else:
        kind_set = set(DOC_CHUNK_KINDS)

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        placeholders = ",".join("?" for _ in kind_set)
        params: list = [runtime.name, *sorted(kind_set)]
        where = f"WHERE project = ? AND symbol_kind IN ({placeholders})"

        count_row = runtime.lexical_store.fetchone(
            f"""
            SELECT COUNT(*) AS total FROM (
                SELECT file_path
                FROM code_chunks
                {where}
                GROUP BY file_path, symbol_kind, language
            )
            """,
            params,
        )
        total_available = count_row["total"] if count_row else 0

        # The SQL fetches the whole window from row 0; ``paginate`` applies
        # the caller's offset once. Passing ``offset`` here too would skip
        # the offset twice.
        rows = runtime.lexical_store.fetchall(
            f"""
            SELECT
                file_path,
                symbol_kind,
                language,
                COUNT(*) AS chunk_count,
                MIN(start_line) AS first_line,
                MAX(end_line) AS last_line
            FROM code_chunks
            {where}
            GROUP BY file_path, symbol_kind, language
            ORDER BY file_path ASC
            LIMIT ?
            """,
            (*params, fetch_count),
        )

    page = paginate([dict(row) for row in rows], offset, limit)

    return json_result(
        {
            "project": runtime.name,
            "kind": kind,
            **envelope(page, total_available, files=list(page.items)),
        }
    )


@register
def explain_architecture(
    ctx: Context[AppContext],
    project: str | None = None,
    max_items: int = 50,
) -> str:
    """Return a documentation-driven overview of a project's architecture.

    Composes bounded, deterministic listings from the index: chunk/file
    counts per documentation kind, a README section index, one row per ADR
    record, one row per guide and one row per note (e.g. architecture docs).
    ``max_items`` caps each listing. Use ``search_docs``, ``get_readme`` and
    ``search_adrs`` for content-level lookup.
    """

    state = ctx.request_context.lifespan_context

    max_items = min(max(1, int(max_items)), 200)

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        placeholders = ",".join("?" for _ in DOC_CHUNK_KINDS)
        count_rows = runtime.lexical_store.fetchall(
            f"""
            SELECT
                symbol_kind,
                COUNT(*) AS chunk_count,
                COUNT(DISTINCT file_path) AS file_count
            FROM code_chunks
            WHERE project = ? AND symbol_kind IN ({placeholders})
            GROUP BY symbol_kind
            """,
            (runtime.name, *sorted(DOC_CHUNK_KINDS)),
        )

        def _listing_rows(kind: str) -> list:
            return runtime.lexical_store.fetchall(
                """
                SELECT
                    file_path,
                    symbol_name,
                    start_line,
                    end_line
                FROM code_chunks
                WHERE project = ? AND symbol_kind = ?
                ORDER BY file_path ASC, start_line ASC
                LIMIT ?
                """,
                (runtime.name, kind, max_items),
            )

        readme_rows = _listing_rows("readme")
        adr_rows = _listing_rows("adr")
        guide_rows = _listing_rows("guide")
        note_rows = _listing_rows("note")

    doc_kinds = {
        str(row["symbol_kind"]): {
            "chunks": row["chunk_count"],
            "files": row["file_count"],
        }
        for row in count_rows
    }

    if not doc_kinds:
        return json_result(
            {
                "project": runtime.name,
                "error": "No documentation found in the index.",
            }
        )

    def _file_listings(rows: list) -> dict:
        files: dict[str, dict] = {}
        ordered: list[dict] = []
        for row in rows:
            file_path = row["file_path"]
            entry = files.get(file_path)
            if entry is None:
                entry = {
                    "file_path": file_path,
                    "title": str(row["symbol_name"]),
                    "sections": 0,
                    "first_line": row["start_line"],
                    "last_line": row["end_line"],
                }
                files[file_path] = entry
                ordered.append(entry)
            entry["sections"] += 1
            entry["last_line"] = max(entry["last_line"], row["end_line"])
        return {
            "files": ordered,
            "truncated": len(rows) >= max_items,
        }

    readme = None
    if readme_rows:
        first_file = readme_rows[0]["file_path"]
        sections = [
            {
                "name": str(row["symbol_name"]),
                "start_line": row["start_line"],
                "end_line": row["end_line"],
            }
            for row in readme_rows
            if row["file_path"] == first_file
        ]
        readme = {
            "file_path": first_file,
            "sections": sections,
            "truncated": len(readme_rows) >= max_items,
        }

    return json_result(
        {
            "project": runtime.name,
            "doc_kinds": doc_kinds,
            "readme": readme,
            "adrs": _file_listings(adr_rows),
            "guides": _file_listings(guide_rows),
            "notes": _file_listings(note_rows),
            "hint": "Use search_docs / get_readme / search_adrs for content-level lookup.",
        }
    )
