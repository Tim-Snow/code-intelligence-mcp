"""Symbol inspection and rename MCP tool handlers.

Symbol lookup, file-structure and rename tools over the chunk index: find
symbols by name, query their edges, list a file's symbols, fetch a symbol's
complete source and rename a symbol across the index with preview.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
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
from code_intelligence.discovery import MAX_FILE_SIZE
from code_intelligence.pagination import clamp, envelope, paginate
from code_intelligence.storage.lexical import normalize_identifiers
from code_intelligence.tools._shared import local_annotations, register
from code_intelligence.tools.filesystem import _index_written_file


@register
def find_symbol(
    name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    exact: bool = False,
    limit: int = 20,
    offset: int = 0,
    verbose: bool = False,
    all_projects: bool = False,
) -> str:
    """Find indexed symbols by exact or partial symbol name.

    Each result returns the useful location fields: ``symbol_name``,
    ``qualified_name``, ``symbol_kind``, ``language``, ``file_path``,
    ``start_line`` and ``end_line``. Pass ``verbose=True`` to also
    include the ``symbol_id``.

    Partial mode prefers index-backed prefix matches on the symbol-name
    columns; a project without any prefix match falls back to substring
    matching on all name columns, so substring results are preserved for
    compatibility.

    ``results`` is paged with ``limit``/``offset`` and the response carries
    ``count``, ``offset``, ``total_available`` and ``truncated``.

    When ``all_projects=True`` the lookup runs against every loaded project
    and ``results`` is the merged list (each row carries a ``project``
    field).
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 100)
    fetch_count = offset + limit

    normalized = normalize_identifiers(name)
    # Escape LIKE wildcards so a name containing '%' or '_' matches
    # literally instead of acting as a pattern.
    escaped = name.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    normalized_escaped = normalized.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    pattern = f"%{escaped}%"
    normalized_pattern = f"%{normalized_escaped}%"
    # Prefix patterns (no leading wildcard) can seek the btree indexes on
    # (project, symbol_name) and (project, normalized_symbol); a leading-%
    # substring LIKE cannot.
    prefix_pattern = f"{escaped}%"
    normalized_prefix = f"{normalized_escaped}%"

    # Build the WHERE clauses (shared between main queries and count queries)
    where = "WHERE project = ?"

    where_params: list[Any] = []

    if exact:
        where += """
            AND (
                normalized_symbol = ?
                OR normalized_qualified = ?
            )
        """
        where_params.extend([normalized, normalized])
    else:
        prefix_where = (
            where
            + """
            AND (
                normalized_symbol LIKE ? ESCAPE '\\'
                OR symbol_name LIKE ? ESCAPE '\\'
            )
        """
        )
        prefix_where_params = [normalized_prefix, prefix_pattern]

        contains_where = (
            where
            + """
            AND (
                normalized_symbol LIKE ? ESCAPE '\\'
                OR normalized_qualified LIKE ? ESCAPE '\\'
                OR symbol_name LIKE ? ESCAPE '\\'
                OR qualified_name LIKE ? ESCAPE '\\'
            )
        """
        )
        contains_where_params = [
            normalized_pattern,
            normalized_pattern,
            pattern,
            pattern,
        ]

    def main_sql(where_clause: str) -> str:
        return f"""
            SELECT
                symbol_id,
                symbol_name,
                qualified_name,
                symbol_kind,
                language,
                file_path,
                start_line,
                end_line
            FROM code_chunks
            {where_clause}
            ORDER BY
                CASE
                    WHEN normalized_symbol = ? THEN 0
                    WHEN normalized_qualified = ? THEN 1
                    ELSE 2
                END,
                start_line
            LIMIT ?
        """

    results: list[dict[str, Any]] = []
    first_runtime: ProjectRuntime | None = None
    total_available: int | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        total_sum = 0
        count_reached_cap = False

        for runtime in selected:
            if first_runtime is None:
                first_runtime = runtime

            if exact:
                # Count query: [project, *where_params]
                count_params = [runtime.name] + where_params
                row = runtime.lexical_store.fetchone(
                    f"SELECT COUNT(*) AS total FROM code_chunks {where}",
                    count_params,
                )
                project_total = row["total"] if row else 0
                # Main query: [project, *where_params, normalized,
                #              normalized, fetch_count]
                main_params = (
                    [runtime.name]
                    + where_params
                    + [
                        normalized,
                        normalized,
                        fetch_count,
                    ]
                )
                rows = runtime.lexical_store.fetchall(main_sql(where), main_params)
            else:
                # Prefix pass first: the LIKE patterns have no leading
                # wildcard, so the (project, symbol_name) and
                # (project, normalized_symbol) indexes are seekable.
                count_row = runtime.lexical_store.fetchone(
                    f"SELECT COUNT(*) AS total FROM code_chunks {prefix_where}",
                    [runtime.name] + prefix_where_params,
                )
                prefix_total = count_row["total"] if count_row else 0
                prefix_rows = runtime.lexical_store.fetchall(
                    main_sql(prefix_where),
                    [runtime.name]
                    + prefix_where_params
                    + [
                        normalized,
                        normalized,
                        fetch_count,
                    ],
                )
                if prefix_rows or prefix_total:
                    project_total = prefix_total
                    rows = prefix_rows
                else:
                    # Compatibility fallback: substring matching on all
                    # name columns for projects with no prefix matches.
                    count_row = runtime.lexical_store.fetchone(
                        f"SELECT COUNT(*) AS total FROM code_chunks {contains_where}",
                        [runtime.name] + contains_where_params,
                    )
                    project_total = count_row["total"] if count_row else 0
                    rows = runtime.lexical_store.fetchall(
                        main_sql(contains_where),
                        [runtime.name]
                        + contains_where_params
                        + [
                            normalized,
                            normalized,
                            fetch_count,
                        ],
                    )

            total_sum += project_total
            # A project whose match count reaches the fetch window can hide
            # further matches, so the summed total is no longer exact.
            if total_sum >= fetch_count:
                count_reached_cap = True

            for row in rows:
                record = {
                    "symbol_name": row["symbol_name"],
                    "qualified_name": row["qualified_name"],
                    "symbol_kind": row["symbol_kind"],
                    "language": row["language"],
                    "file_path": row["file_path"],
                    "start_line": row["start_line"],
                    "end_line": row["end_line"],
                }

                if verbose:
                    record["symbol_id"] = row["symbol_id"]

                if all_projects:
                    record["project"] = runtime.name

                results.append(record)

    # Exact total if we saw all rows; None if capped
    if not count_reached_cap:
        total_available = total_sum

    page = paginate(results, offset, limit)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "query": name,
                **envelope(page, total_available, results=list(page.items)),
            }
        )

    return json_result(
        {
            "project": first_runtime.name,
            "query": name,
            **envelope(page, total_available, results=list(page.items)),
        }
    )


@register
def query_symbol_edges(
    symbol_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    edge_type: str | None = None,
    limit: int = 50,
    offset: int = 0,
    file_path: str | None = None,
    all_projects: bool = False,
) -> str:
    """Find call, reference and import edges that point at a symbol name.

    Answers "where is this symbol used": call sites, identifier references
    and imports across the project, alongside ``definitions`` — every indexed
    code definition of the name (file, qualifier, kind and line range) with
    an ``ambiguous`` flag when more than one definition shares the name, so
    name-based edge results can be disambiguated per file before a rename.
    ``edge_type`` optionally filters to ``call``, ``reference`` or ``import``;
    ``file_path`` restricts the edges to those originating in one file (a
    relative path). ``results`` is paged with ``limit``/``offset``;
    ``total_available`` is ``None`` when the fetch cap cut the edge list
    short. ``definitions`` is bounded (capped at 200) and not paged.

    When ``all_projects=True`` the lookup runs against every loaded project
    and ``results`` and ``definitions`` are the merged lists (each row
    carries a ``project`` field).
    """
    state = ctx.request_context.lifespan_context

    source_file = None
    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    rows: list[dict] = []
    definitions: list[dict] = []
    first_runtime: ProjectRuntime | None = None
    capped = False

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        # Validation errors carry ``project`` like every other failure; in
        # aggregated mode the error is not tied to one runtime, so it is None.
        error_project = None if all_projects else selected[0].name

        if edge_type is not None and edge_type not in ("call", "reference", "import"):
            return json_result(
                {
                    "error": "edge_type must be 'call', 'reference' or 'import'",
                    "project": error_project,
                }
            )

        if file_path is not None:
            relative = Path(file_path.replace("\\", "/"))
            if relative.is_absolute() or ".." in relative.parts:
                return json_result(
                    {
                        "error": "File path must be relative to the project root.",
                        "project": error_project,
                    }
                )
            source_file = relative.as_posix()

        for runtime in selected:
            if first_runtime is None:
                first_runtime = runtime
            edge_rows = runtime.lexical_store.edges_for_name(
                runtime.name,
                symbol_name,
                edge_type=edge_type,
                limit=fetch_count,
                src_file=source_file,
            )
            if len(edge_rows) >= fetch_count:
                capped = True
            for row in edge_rows:
                if all_projects:
                    row["project"] = runtime.name
                rows.append(row)
            for definition in runtime.lexical_store.definitions_for_name(runtime.name, symbol_name):
                if all_projects:
                    definition["project"] = runtime.name
                definitions.append(definition)

    rows.sort(
        key=lambda r: (
            # Unknown edge types sort last instead of raising: a new stored
            # edge type must not break the whole listing.
            {"call": 0, "reference": 1, "import": 2}.get(r["edge_type"], 3),
            r["src_file"],
            r.get("src_line") or 0,
        )
    )

    page = paginate(rows, offset, limit)
    total_available = None if capped else len(rows)

    if all_projects:
        result: dict[str, Any] = {"all_projects": True}
    else:
        result = {"project": first_runtime.name}
    result.update(
        {
            "symbol_name": symbol_name,
            "edge_type": edge_type,
            "ambiguous": len(definitions) > 1,
            "definitions": definitions,
        }
    )
    if source_file is not None:
        result["file_path"] = source_file
    result.update(envelope(page, total_available, results=list(page.items)))

    return json_result(result)


@register
def get_file_structure(
    file_path: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 50,
    offset: int = 0,
    all_projects: bool = False,
) -> str:
    """List indexed symbols and their line ranges in a source file.

    ``symbols`` is paged with ``limit``/``offset``; ``total_available`` is the
    exact symbol count for the file, or ``None`` when the fetch cap cut the
    listing short.

    When ``all_projects=True`` the lookup runs against every loaded project
    and ``symbols`` is the merged list (each symbol carries a ``project``
    field).
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset, 200)
    fetch_count = offset + limit

    relative = Path(file_path.replace("\\", "/"))
    relative_path = relative.as_posix()

    symbols: list[dict[str, Any]] = []
    first_runtime: ProjectRuntime | None = None
    total_available: int | None = None

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        # Validation errors carry ``project`` like every other failure; in
        # aggregated mode the error is not tied to one runtime, so it is None.
        error_project = None if all_projects else selected[0].name

        if relative.is_absolute() or ".." in relative.parts:
            return json_result(
                {
                    "error": "File path must be relative to the project root.",
                    "project": error_project,
                }
            )

        total_sum = 0
        count_reached_cap = False

        for runtime in selected:
            if first_runtime is None:
                first_runtime = runtime

            # Count query
            count_row = runtime.lexical_store.fetchone(
                """
                SELECT COUNT(*) AS total
                FROM code_chunks
                WHERE project = ? AND file_path = ?
                """,
                (runtime.name, relative_path),
            )
            project_total = count_row["total"] if count_row else 0
            total_sum += project_total
            if project_total >= fetch_count:
                count_reached_cap = True

            # Main query
            rows = runtime.lexical_store.fetchall(
                """
                SELECT
                    symbol_id,
                    symbol_name,
                    qualified_name,
                    symbol_kind,
                    language,
                    start_line,
                    end_line
                FROM code_chunks
                WHERE project = ? AND file_path = ?
                ORDER BY start_line ASC, end_line DESC
                LIMIT ?
                """,
                (runtime.name, relative_path, fetch_count),
            )

            for row in rows:
                if all_projects:
                    symbols.append({**dict(row), "project": runtime.name})
                else:
                    symbols.append(dict(row))

    if not count_reached_cap:
        total_available = total_sum

    page = paginate(symbols, offset, limit)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "file_path": relative_path,
                **envelope(page, total_available, symbols=list(page.items)),
            }
        )

    return json_result(
        {
            "project": first_runtime.name,
            "file_path": relative_path,
            **envelope(page, total_available, symbols=list(page.items)),
        }
    )


@register
def get_symbol(
    symbol_id: str,
    ctx: Context[AppContext],
    project: str | None = None,
    all_projects: bool = False,
) -> str:
    """Retrieve the complete source code for an indexed symbol ID.

    Obtain the ``symbol_id`` from ``find_symbol(verbose=True)`` or
    ``search_code(verbose=True)``.

    When ``all_projects=True`` the lookup runs against every loaded project
    and ``matches`` lists every project carrying the id (each entry carries a
    ``project`` field): a ``symbol_id`` is only unique within its project, so
    more than one project can match the same id.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))

        matches: list[dict[str, Any]] = []
        for runtime in selected:
            row = runtime.lexical_store.fetchone(
                """
                SELECT
                    symbol_id,
                    symbol_name,
                    qualified_name,
                    symbol_kind,
                    language,
                    file_path,
                    start_line,
                    end_line,
                    source
                FROM code_chunks
                WHERE project = ? AND symbol_id = ?
                LIMIT 1
                """,
                (runtime.name, symbol_id),
            )
            if row is None:
                continue
            record = dict(row)
            if all_projects:
                record["project"] = runtime.name
            matches.append(record)

    if not matches:
        payload: dict[str, Any] = {
            "error": "Symbol not found.",
            "symbol_id": symbol_id,
        }
        if all_projects:
            payload["all_projects"] = True
        else:
            payload["project"] = selected[0].name
        return json_result(payload)

    if all_projects:
        return json_result(
            {
                "all_projects": True,
                "symbol_id": symbol_id,
                "matches": matches,
            }
        )

    return json_result(matches[0])


# --- rename_symbol: ambiguity-aware rename across the index --------

_MAX_RENAME_EDGES = 1000  # edge scan cap; reported through ``edges.capped``
_MAX_REPORTED_FILES = 200  # reported file list cap (edits still cover all)
_IDENTIFIER = re.compile(r"[^\W\d]\w*")


def _execute_rename(
    state,
    runtime: ProjectRuntime,
    project: str,
    targets: list[str],
    symbol_name: str,
    new_name: str,
    *,
    apply: bool,
    wait: bool,
    timeout: float,
):
    """Scan the rename targets and, in apply mode, edit and reindex them.

    Runs in a worker thread (disk reads, writes and the bounded project-lock
    wait must not block the event loop). Returns ``(files, skipped, indexed)``
    where ``files`` entries are ``{file_path, replacements}`` plus ``changed``,
    ``reindexed`` and ``index_note`` in apply mode, ``skipped`` entries are
    ``{file_path, reason}`` and ``indexed`` lists ``(relative_path, chunks)``
    for the ``on_indexed`` callback.
    """
    pattern = re.compile(rf"\b{re.escape(symbol_name)}\b")
    files: list[dict] = []
    skipped: list[dict] = []
    indexed: list[tuple[str, int]] = []

    for relative in targets:
        path = runtime.root / relative
        if not path.is_file():
            skipped.append({"file_path": relative, "reason": "missing on disk"})
            continue
        try:
            if path.stat().st_size > MAX_FILE_SIZE:
                skipped.append(
                    {
                        "file_path": relative,
                        "reason": "exceeds the maximum file size",
                    }
                )
                continue
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            skipped.append(
                {
                    "file_path": relative,
                    "reason": "not readable as UTF-8 text",
                }
            )
            continue

        count = len(pattern.findall(text))
        entry: dict[str, Any] = {"file_path": relative, "replacements": count}
        if apply and count > 0:
            new_text, count = pattern.subn(new_name, text)
            path.write_text(new_text, encoding="utf-8")
            entry["replacements"] = count
            entry["changed"] = True
            _source, chunks, index_note = _index_written_file(
                state, runtime, project, relative, wait=wait, timeout=timeout
            )
            entry["reindexed"] = chunks is not None
            if index_note:
                entry["index_note"] = index_note
            if chunks:
                indexed.append((relative, chunks))
        files.append(entry)

    return files, skipped, indexed


@register(annotations=local_annotations(destructive=True, idempotent=True))
async def rename_symbol(
    symbol_name: str,
    new_name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    apply: bool = False,
    wait: bool = True,
    timeout: float = 30.0,
) -> str:
    """Ambiguity-aware rename of a symbol across the project index.

    Defaults to preview (``apply=False``): collects every code definition of
    ``symbol_name`` (with an ``ambiguous`` flag when more than one definition
    shares the name), the call/reference/import edges that point at it, and
    the word-boundary replacement count per affected source file — without
    touching disk. With ``apply=True`` every whole-word occurrence of the old
    name in the affected files is replaced with ``new_name`` and each changed
    file is reindexed through both stores under the shared project lock; when
    a whole-project writer holds the exclusive project lock the handler waits
    up to ``timeout`` seconds (default 30, ignored when ``wait=False``), and a
    per-file ``index_note`` reports the deferral. Re-running the same rename
    is a no-op (idempotent).

    Ambiguity note: when ``ambiguous`` is true, several files define the same
    name; the rename replaces the name in every affected file, so review the
    preview before applying. The rename is name-based (definitions, call
    sites, references and import bindings) and operates on one project at a
    time; there is no ``all_projects`` aggregation.
    """
    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name

        if not symbol_name.strip() or not new_name.strip():
            return json_result(
                {
                    "error": "symbol_name and new_name must not be empty.",
                    "project": name,
                }
            )
        if not _IDENTIFIER.fullmatch(symbol_name) or not _IDENTIFIER.fullmatch(new_name):
            return json_result(
                {
                    "error": (
                        "symbol_name and new_name must be identifier-like: a "
                        "letter or underscore first, then letters, digits or "
                        "underscores."
                    ),
                    "project": name,
                }
            )
        if symbol_name == new_name:
            return json_result(
                {
                    "error": "new_name must differ from symbol_name.",
                    "project": name,
                }
            )

        definitions = runtime.lexical_store.definitions_for_name(name, symbol_name)
        edge_rows = runtime.lexical_store.edges_for_name(name, symbol_name, limit=_MAX_RENAME_EDGES)

    edges_capped = len(edge_rows) >= _MAX_RENAME_EDGES
    if not definitions and not edge_rows:
        return json_result(
            {
                "error": f"Symbol '{symbol_name}' has no definitions or edges in the index.",
                "project": name,
            }
        )

    counts = {"call": 0, "reference": 0, "import": 0}
    for row in edge_rows:
        counts[row["edge_type"]] = counts.get(row["edge_type"], 0) + 1

    targets = sorted({d["file_path"] for d in definitions} | {r["src_file"] for r in edge_rows})
    files, skipped, indexed = await asyncio.to_thread(
        _execute_rename,
        state,
        runtime,
        name,
        targets,
        symbol_name,
        new_name,
        apply=apply,
        wait=wait,
        timeout=timeout,
    )

    if apply:
        on_indexed = getattr(runtime, "on_indexed", None)
        if on_indexed is not None:
            for relative, chunk_count in indexed:
                on_indexed(relative, chunk_count)

    payload: dict[str, Any] = {
        "project": name,
        "symbol_name": symbol_name,
        "new_name": new_name,
        "apply": bool(apply),
        "ambiguous": len(definitions) > 1,
        "definitions": definitions,
        "edges": {
            "total": len(edge_rows),
            "counts": counts,
            "capped": edges_capped,
        },
        "files": files[:_MAX_REPORTED_FILES],
        "skipped_files": skipped,
        "total_replacements": sum(f["replacements"] for f in files),
    }
    if len(files) > _MAX_REPORTED_FILES:
        payload["files_truncated"] = True
    if apply:
        payload["changed_files"] = sum(1 for f in files if f.get("changed"))
        payload["reindexed"] = sum(1 for f in files if f.get("reindexed"))
    return json_result(payload)
