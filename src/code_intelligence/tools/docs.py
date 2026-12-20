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
) -> str:
    """Search indexed documentation and configuration content.

    ``kind`` optionally restricts results to one chunk kind:
    "readme", "api-spec", "adr", "guide" or "note".

    Each result returns the useful location fields: ``symbol_name``,
    ``symbol_kind``, ``language``, ``file_path``, ``start_line``,
    ``end_line`` and ``preview``. Pass ``verbose=True`` to also include
    ``symbol_id``.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 30)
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

        with runtime.index_lock:
            results = runtime.retriever.search(
                query=query,
                project=runtime.name,
                limit=fetch_count,
                candidate_limit=max(40, fetch_count * 4),
                lexical_weight=state.lexical_weight,
                kinds=kind_set,
            )

    output = []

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

        output.append(row)

    page = paginate(output, offset, limit)
    total_available = len(output) if len(output) < fetch_count else None

    return json_result({
        "query": query,
        "project": runtime.name,
        "kind": kind,
        **envelope(page, total_available, results=list(page.items)),
    })


@register
def get_readme(
    ctx: Context[AppContext],
    project: str | None = None,
    section: str | None = None,
    full: bool = False,
) -> str:
    """Read the project README from the indexed documentation chunks.

    The README is indexed as one chunk per Markdown section (heading). To
    keep responses small, the default call returns a section index —
    heading names with their line ranges — without any content.

    Pass ``section`` to fetch a single section's content. The heading is
    matched case-insensitively; a partial match is accepted when it is
    unique, otherwise the ambiguous candidates are reported. Repeated
    headings return all their chunks in file order. Pass ``full=True``
    for the entire README.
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
            FROM code_chunks_fts
            WHERE project = ? AND symbol_kind = 'readme'
            ORDER BY file_path ASC, start_line ASC
            """,
            (runtime.name,),
        )

    if not rows:
        return json_result({
            "project": runtime.name,
            "error": "No README found in the index.",
        })

    first_file = rows[0]["file_path"]
    sections = [dict(row) for row in rows if row["file_path"] == first_file]

    if full:
        content_parts = [
            f"<!-- {row['symbol_name']} (lines {row['start_line']}-{row['end_line']}) -->\n{row['source']}"
            for row in sections
        ]
        return json_result({
            "project": runtime.name,
            "file_path": first_file,
            "sections": len(sections),
            "content": "\n\n".join(content_parts)[:50_000],
        })

    if section:
        wanted = section.strip().lower()
        matched = [
            row for row in sections
            if str(row["symbol_name"]).strip().lower() == wanted
        ]
        if not matched:
            matched = [
                row for row in sections
                if wanted in str(row["symbol_name"]).strip().lower()
            ]
        if not matched:
            available = sorted({str(row["symbol_name"]) for row in sections})
            return json_result({
                "project": runtime.name,
                "file_path": first_file,
                "error": f"Section {section!r} not found.",
                "available_sections": available,
            })
        names = sorted({str(row["symbol_name"]) for row in matched})
        if len(names) > 1:
            return json_result({
                "project": runtime.name,
                "file_path": first_file,
                "error": f"Section {section!r} is ambiguous.",
                "available_sections": names,
            })
        content = "\n\n".join(str(row["source"]) for row in matched)[:50_000]
        return json_result({
            "project": runtime.name,
            "file_path": first_file,
            "section": names[0],
            "start_line": matched[0]["start_line"],
            "end_line": matched[-1]["end_line"],
            "content": content,
        })

    index = [
        {
            "name": str(row["symbol_name"]),
            "start_line": row["start_line"],
            "end_line": row["end_line"],
        }
        for row in sections
    ]
    return json_result({
        "project": runtime.name,
        "file_path": first_file,
        "sections": index,
        "count": len(index),
        "hint": "Pass section='...' to fetch a single section, or full=true for the whole README.",
    })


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
        return json_result({
            "project": runtime.name,
            "config": {
                "path": str(runtime.root),
                "index_path": str(runtime.index_path),
                "enabled": True,
            },
        })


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
    top-level keys. Provide ``name`` (a file path or key) to return
    its full content.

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

        rows = runtime.lexical_store.fetchall(
            """
            SELECT
                file_path,
                symbol_name,
                symbol_kind,
                start_line,
                end_line,
                source
            FROM code_chunks_fts
            WHERE project = ?
                AND language IN ('yaml', 'json')
                AND symbol_kind <> 'api-spec'
            ORDER BY file_path ASC, start_line ASC
            """,
            (runtime.name,),
        )

    if not rows:
        return json_result({
            "project": runtime.name,
            "error": "No configuration files found in the index.",
        })

    if name:
        matched = [
            row for row in rows
            if row["file_path"] == name or row["symbol_name"].lower() == name.lower()
        ]

        if not matched:
            matched = [row for row in rows if name in row["file_path"]]

        if not matched:
            return json_result({
                "project": runtime.name,
                "error": f"Configuration file or key '{name}' not found.",
            })

        return json_result({
            "project": runtime.name,
            "file_path": matched[0]["file_path"],
            "key": matched[0]["symbol_name"],
            "content": matched[0]["source"][:50_000],
        })

    files: dict[str, dict] = {}
    for row in rows:
        fp = row["file_path"]
        if fp not in files:
            files[fp] = {"file_path": fp, "keys": []}
        files[fp]["keys"].append(row["symbol_name"])

    all_files = list(files.values())
    page = paginate(all_files, offset, limit)
    total_available = len(all_files)

    return json_result({
        "project": runtime.name,
        **envelope(page, total_available, files=list(page.items)),
    })


@register
def search_adrs(
    query: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 10,
    offset: int = 0,
    verbose: bool = False,
) -> str:
    """Search indexed Architecture Decision Records (ADRs).

    Each result returns the useful location fields: ``symbol_name``,
    ``file_path``, ``start_line``, ``end_line`` and ``preview``. Pass
    ``verbose=True`` to also include ``symbol_id``.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 30)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        with runtime.index_lock:
            results = runtime.retriever.search(
                query=query,
                project=runtime.name,
                limit=fetch_count,
                candidate_limit=max(40, fetch_count * 4),
                lexical_weight=state.lexical_weight,
                kinds={"adr"},
            )

    output = []

    for result in results:
        source = result.get("source", "")

        row = {
            "symbol_name": result.get("symbol_name"),
            "file_path": result.get("file_path"),
            "start_line": result.get("start_line"),
            "end_line": result.get("end_line"),
            "preview": source[:1200],
        }

        if verbose:
            row["symbol_id"] = result.get("symbol_id")

        output.append(row)

    page = paginate(output, offset, limit)
    total_available = len(output) if len(output) < fetch_count else None

    return json_result({
        "query": query,
        "project": runtime.name,
        **envelope(page, total_available, results=list(page.items)),
    })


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
                FROM code_chunks_fts
                {where}
                GROUP BY file_path, symbol_kind, language
            )
            """,
            params,
        )
        total_available = count_row["total"] if count_row else 0

        rows = runtime.lexical_store.fetchall(
            f"""
            SELECT
                file_path,
                symbol_kind,
                language,
                COUNT(*) AS chunk_count,
                MIN(start_line) AS first_line,
                MAX(end_line) AS last_line
            FROM code_chunks_fts
            {where}
            GROUP BY file_path, symbol_kind, language
            ORDER BY file_path ASC
            LIMIT ?
            OFFSET ?
            """,
            (*params, fetch_count, offset),
        )

    page = paginate([dict(row) for row in rows], offset, limit)

    return json_result({
        "project": runtime.name,
        "kind": kind,
        **envelope(page, total_available, files=list(page.items)),
    })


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
            FROM code_chunks_fts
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
                FROM code_chunks_fts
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
        return json_result({
            "project": runtime.name,
            "error": "No documentation found in the index.",
        })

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

    return json_result({
        "project": runtime.name,
        "doc_kinds": doc_kinds,
        "readme": readme,
        "adrs": _file_listings(adr_rows),
        "guides": _file_listings(guide_rows),
        "notes": _file_listings(note_rows),
        "hint": "Use search_docs / get_readme / search_adrs for content-level lookup.",
    })


def _adr_status(source: str) -> str | None:
    """Extract the value of a MADR-style Status section, if present.

    Recognizes a ``Status`` heading (with optional inline value) and
    returns the first non-empty line of its content, bounded to 300 chars.
    """
    lines = source.splitlines()
    for index, line in enumerate(lines):
        heading = line.strip().lstrip("#").strip()
        if not (heading.lower() == "status" or heading.lower().startswith("status:")):
            continue
        if ":" in heading:
            inline = heading.split(":", 1)[1].strip()
            if inline:
                return inline[:300]
        for follow in lines[index + 1:]:
            value = follow.strip()
            if value:
                return value[:300]
        return None
    return None


def adr_record_rows(
    runtime: ProjectRuntime,
    adr_results: list[dict],
    verbose: bool = False,
) -> list[dict]:
    """Group hybrid-search ADR hits by record file into bounded rows.

    Shared by :func:`find_related_decisions` and :func:`investigate_symbol`.
    Each row carries the record ``title`` (its first section heading), the
    best-matching section ``preview`` (bounded), the record's section count
    and, when the record has a MADR-style Status section, its ``status``.
    ``verbose`` adds the first hit's ``symbol_id``. The lexical sibling read
    is performed under ``runtime.index_lock``.
    """

    rows: list[dict[str, Any]] = []
    seen_files: set = set()

    for result in adr_results:
        file_path = result.get("file_path")
        if file_path in seen_files:
            continue
        seen_files.add(file_path)

        with runtime.index_lock:
            siblings = runtime.lexical_store.fetchall(
                """
                SELECT
                    symbol_name,
                    source
                FROM code_chunks_fts
                WHERE project = ? AND file_path = ? AND symbol_kind = 'adr'
                ORDER BY start_line ASC
                """,
                (runtime.name, file_path),
            )

        status = None
        title = None
        for sibling in siblings:
            if title is None:
                # The record's first section heading is its title.
                title = str(sibling["symbol_name"])
            if status is None:
                status = _adr_status(str(sibling["source"]))

        row = {
            "title": title or result.get("symbol_name"),
            "file_path": file_path,
            "start_line": result.get("start_line"),
            "end_line": result.get("end_line"),
            "sections_in_record": len(siblings),
            "status": status,
            "preview": result.get("source", "")[:1200],
        }

        if verbose:
            row["symbol_id"] = result.get("symbol_id")

        rows.append(row)

    return rows


@register
def find_related_decisions(
    query: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 10,
    offset: int = 0,
    verbose: bool = False,
) -> str:
    """Find Architecture Decision Records related to a topic or component.

    Hybrid-searches indexed ADR chunks for ``query`` and groups hits by
    record file: each ``decisions`` row carries the record ``title`` (its
    first section heading), the best-matching section ``preview``, the
    record's section count and, when the record has a MADR-style Status
    section, its ``status``. ``related_docs`` adds the top non-ADR
    documentation sections matching the same query (guides, notes, README,
    API specs). Pass ``verbose=True`` to include ``symbol_id``.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 30)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        with runtime.index_lock:
            adr_results = runtime.retriever.search(
                query=query,
                project=runtime.name,
                limit=fetch_count,
                candidate_limit=max(40, fetch_count * 4),
                lexical_weight=state.lexical_weight,
                kinds={"adr"},
            )
            other_results = runtime.retriever.search(
                query=query,
                project=runtime.name,
                limit=5,
                candidate_limit=20,
                lexical_weight=state.lexical_weight,
                kinds=set(DOC_CHUNK_KINDS) - {"adr"},
            )

    decisions = adr_record_rows(runtime, adr_results, verbose=verbose)

    related_docs = []

    for result in other_results:
        row = {
            "symbol_name": result.get("symbol_name"),
            "symbol_kind": result.get("symbol_kind"),
            "file_path": result.get("file_path"),
            "start_line": result.get("start_line"),
            "end_line": result.get("end_line"),
            "preview": result.get("source", "")[:1200],
        }

        if verbose:
            row["symbol_id"] = result.get("symbol_id")

        related_docs.append(row)

    page = paginate(decisions, offset, limit)
    total_available = len(decisions) if len(decisions) < fetch_count else None

    return json_result({
        "query": query,
        "project": runtime.name,
        **envelope(
            page,
            total_available,
            decisions=list(page.items),
            related_docs=related_docs,
        ),
    })
