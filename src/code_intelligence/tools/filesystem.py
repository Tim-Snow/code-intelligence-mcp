"""filesystem MCP tool handlers."""
from __future__ import annotations

import asyncio
from typing import Any

from mcp.server.mcpserver import Context

from code_intelligence import filesystem_tools as fstools
from code_intelligence.app import (
    AppContext,
    _project_error_payload,
    _selected_runtimes,
    json_result,
    resolve_project,
)
from code_intelligence.chunking.docs import lint_adr_document
from code_intelligence.discovery import discover_file
from code_intelligence.dispatch import _filesystem_call, _filesystem_call_paged
from code_intelligence.indexing import index_file, remove_file
from code_intelligence.locking import IndexBusy, project_lock
from code_intelligence.pagination import clamp, envelope, paginate
from code_intelligence.tools._shared import local_annotations, register


def _adr_lint_warnings(source) -> list:
    """MADR template issues for a freshly written ADR document.

    ``source`` is the ``discover_file`` result for the written file. Empty
    when the file is not indexable or not classified as an ADR.
    """
    if source is None or source.language not in ("markdown", "mdx"):
        return []
    text = source.path.read_bytes().decode("utf-8", errors="replace")
    return lint_adr_document(source.relative_path, source.language, text)


def _deferral_note(wait: bool, timeout: float) -> str:
    """Index note reported when a whole-project writer holds the lock."""
    if wait:
        return (
            "deferred: a whole-project writer holds the project lock "
            f"(still locked after waiting {timeout:g}s)"
        )
    return "deferred: a whole-project writer holds the project lock"


def _index_written_file(
    state, runtime, name: str, relative_path: str, *, wait: bool, timeout: float
):
    """Index one freshly written file under the shared project lock.

    With ``wait`` the exclusive lock held by a whole-project writer is
    awaited up to ``timeout`` seconds so the write is indexed before the
    tool responds. Returns ``(source, chunks, index_note)``; ``chunks`` is
    ``None`` when the file was not indexed immediately (not indexable, or
    the lock stayed held past the wait). Runs in a worker thread so the
    bounded wait does not block the event loop.
    """
    source = discover_file(
        runtime.root, runtime.root / relative_path, runtime.excluded_dirs
    )
    if source is None:
        return source, None, "file is not indexable (extension, size, exclusions or git ignore)"
    try:
        with project_lock(
            runtime.index_path,
            exclusive=False,
            blocking=wait,
            timeout=timeout if wait else None,
        ):
            chunks = index_file(
                project=name,
                file_path=source.path,
                relative_path=source.relative_path,
                language=source.language,
                embedder=state.embedder,
                vector_store=runtime.vector_store,
                lexical_store=runtime.lexical_store,
                commit_lock=runtime.index_lock,
            )
        return source, chunks, None
    except IndexBusy:
        return source, None, _deferral_note(wait, timeout)


def _deindex_deleted_file(
    runtime, name: str, relative_path: str, *, wait: bool, timeout: float
):
    """Remove one deleted file's records under the shared project lock.

    Returns an index note when a whole-project writer holds the lock and
    the bounded wait (when requested) expired; ``None`` when removed. Runs
    in a worker thread so the bounded wait does not block the event loop.
    """
    try:
        with project_lock(
            runtime.index_path,
            exclusive=False,
            blocking=wait,
            timeout=timeout if wait else None,
        ):
            remove_file(
                project=name,
                relative_path=relative_path,
                vector_store=runtime.vector_store,
                lexical_store=runtime.lexical_store,
                commit_lock=runtime.index_lock,
            )
        return None
    except IndexBusy:
        return _deferral_note(wait, timeout)


@register
async def list_directory(
    ctx: Context[AppContext],
    path: str = ".",
    recursive: bool = False,
    max_depth: int = 3,
    limit: int = 500,
    offset: int = 0,
    project: str | None = None,
) -> str:
    """List directory contents, optionally recursive with a depth bound.

    ``entries`` is paged with ``limit``/``offset``; ``total_available`` is the
    exact entry count when the listing completed, or ``None`` when the depth
    or result cap cut it short.
    """

    state = ctx.request_context.lifespan_context
    return await _filesystem_call_paged(
        state,
        project,
        fstools.list_directory,
        list_key="entries",
        limit=limit,
        offset=offset,
        total_key="total",
        path=path,
        recursive=recursive,
        max_depth=max_depth,
    )


@register
async def read_file(
    ctx: Context[AppContext],
    path: str,
    start_line: int | None = None,
    end_line: int | None = None,
    project: str | None = None,
) -> str:
    """Read a text file, optionally a 1-based inclusive line range.

    ``truncated`` is true only when the requested ``end_line`` was clamped
    to the end of the file; a fully satisfied sub-range is not truncated.
    ``more_after`` is true when the file has content beyond the returned
    range.
    """

    state = ctx.request_context.lifespan_context
    return await _filesystem_call(
        state,
        project,
        fstools.read_file,
        path=path,
        start_line=start_line,
        end_line=end_line,
    )


@register
async def read_files(
    ctx: Context[AppContext],
    files: list,
    project: str | None = None,
) -> str:
    """Read several files in one request; each entry is {path, start_line?, end_line?}.

    Bounded batches: at most 50 entries (an oversized batch is rejected) and
    512 KB of returned content in total. When the byte budget runs out
    mid-file, content is trimmed to whole lines and remaining entries are
    reported as skipped with the batch marked ``truncated``.

    ``truncated`` marks a range clamped to EOF and ``more_after`` marks
    content beyond the returned range, per entry and aggregated at the
    batch level.
    """

    state = ctx.request_context.lifespan_context
    return await _filesystem_call(
        state,
        project,
        fstools.read_files,
        files=files,
    )


@register
async def get_file_info(
    ctx: Context[AppContext],
    path: str,
    project: str | None = None,
) -> str:
    """Size, type, timestamps and word/line/character counts for a file.

    ``wc`` (line/word/character counts) is ``null`` for binary files, files
    over the maximum size or unreadable ones. Paths that escape the project
    root are rejected.
    """

    state = ctx.request_context.lifespan_context
    return await _filesystem_call(state, project, fstools.get_file_info, path=path)


@register
async def find_files(
    ctx: Context[AppContext],
    pattern: str,
    limit: int = 200,
    offset: int = 0,
    recursive: bool = True,
    project: str | None = None,
    all_projects: bool = False,
) -> str:
    """Find files matching a glob pattern, skipping excluded directories.

    Wildcards match at any depth by default (``recursive=True``): ``*.py``
    is expanded to ``**/*.py``. Set ``recursive=False`` to limit matches
    to the exact directory level of the pattern. Patterns containing ``**``
    are used as written. ``expanded_pattern`` reports the pattern actually
    globbed.

    ``files`` is paged with ``limit``/``offset``; ``total_available`` is
    the number of matching files, or ``None`` when the fetch cap cut the
    match list short (the true total is then unknown). When ``all_projects=True``
    the search runs against every loaded project and ``files`` is the merged
    list (each entry carries a ``project`` field).
    """

    state = ctx.request_context.lifespan_context

    if not all_projects:
        return await _filesystem_call_paged(
            state,
            project,
            fstools.find_files,
            list_key="files",
            limit=limit,
            offset=offset,
            pattern=pattern,
            recursive=recursive,
        )

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit
    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects=True)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        runs = [(runtime.name, runtime.root) for runtime in selected]

    files: list[dict[str, Any]] = []
    capped = False
    for name, root in runs:
        try:
            result = await asyncio.to_thread(
                fstools.find_files,
                root,
                pattern=pattern,
                limit=fetch_count,
                recursive=recursive,
            )
        except fstools.FilesystemError as exc:
            return json_result({"error": str(exc), "project": name})
        capped = capped or bool(result.get("truncated"))
        for entry in result["files"]:
            files.append({**entry, "project": name})

    page = paginate(files, offset, limit)
    total_available = None if capped else len(files)
    return json_result(
        {
            "all_projects": True,
            "pattern": pattern,
            **envelope(page, total_available, files=list(page.items)),
        }
    )


@register
async def search_text(
    ctx: Context[AppContext],
    query: str,
    regex: bool = False,
    case_sensitive: bool = False,
    path: str | None = None,
    limit: int = 100,
    offset: int = 0,
    project: str | None = None,
    all_projects: bool = False,
    context_before: int = 0,
    context_after: int = 0,
) -> str:
    """Search file lines for a literal string or a validated regular expression.

    ``results`` is paged with ``limit``/``offset``. At most the configured
    ``filesystem.max_scan_files`` files are opened per scan. When
    ``all_projects=True`` the search runs against every loaded project and
    ``results`` is the merged list (each entry carries a ``project`` field).
    With ``context_before``/``context_after`` set, each match additionally
    returns the surrounding source lines as ``context_before``/``context_after``
    lists (capped at 50 lines each), so no follow-up ``read_file`` is needed.
    """

    state = ctx.request_context.lifespan_context

    if not all_projects:
        return await _filesystem_call_paged(
            state,
            project,
            fstools.search_text,
            list_key="results",
            limit=limit,
            offset=offset,
            query=query,
            regex=regex,
            case_sensitive=case_sensitive,
            path=path,
            max_scan_files=state.filesystem_max_scan_files,
            context_before=context_before,
            context_after=context_after,
        )

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit
    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects=True)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        runs = [(runtime.name, runtime.root) for runtime in selected]

    results: list[dict[str, Any]] = []
    capped = False
    for name, root in runs:
        try:
            result = await asyncio.to_thread(
                fstools.search_text,
                root,
                query=query,
                regex=regex,
                case_sensitive=case_sensitive,
                path=path,
                limit=fetch_count,
                max_scan_files=state.filesystem_max_scan_files,
                context_before=context_before,
                context_after=context_after,
            )
        except fstools.FilesystemError as exc:
            return json_result({"error": str(exc), "project": name})
        # scan_truncated means the scan stopped before seeing all files, so
        # the true match count is unknown even if the result list never filled.
        capped = capped or bool(result.get("truncated")) or bool(result.get("scan_truncated"))
        for entry in result["results"]:
            results.append({**entry, "project": name})

    page = paginate(results, offset, limit)
    total_available = None if capped else len(results)
    return json_result(
        {
            "all_projects": True,
            "query": query,
            "regex": regex,
            **envelope(page, total_available, results=list(page.items)),
        }
    )


@register
async def get_directory_tree(
    ctx: Context[AppContext],
    path: str = ".",
    max_depth: int = 3,
    max_entries: int = 500,
    project: str | None = None,
    all_projects: bool = False,
) -> str:
    """A bounded nested directory tree, skipping excluded directories.

    When ``all_projects=True`` the tree is built for every loaded project and
    returned as a ``projects`` list (each entry carries the project name and
    its own tree).
    """

    state = ctx.request_context.lifespan_context

    if not all_projects:
        return await _filesystem_call(
            state,
            project,
            fstools.get_directory_tree,
            path=path,
            max_depth=max_depth,
            max_entries=max_entries,
        )

    with state.lock:
        try:
            selected = _selected_runtimes(state, project, all_projects=True)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        runs = [(runtime.name, runtime.root) for runtime in selected]

    projects: list[dict[str, Any]] = []

    for name, root in runs:
        try:
            result = await asyncio.to_thread(
                fstools.get_directory_tree,
                root,
                path=path,
                max_depth=max_depth,
                max_entries=max_entries,
            )
        except fstools.FilesystemError as exc:
            return json_result({"error": str(exc), "project": name})
        projects.append({**result, "project": name})

    return json_result({
        "all_projects": True,
        "path": path,
        "projects": projects,
        "count": len(projects),
    })


@register
async def file_exists(
    ctx: Context[AppContext],
    path: str,
    project: str | None = None,
) -> str:
    """Check whether a path exists inside the project root.

    Returns ``exists`` (plus ``type`` and, for files, ``size``) when it does.
    Paths that escape the root — including symlinks pointing outside — are
    reported as ``exists: false`` rather than rejected, so this cannot probe
    outside the root.
    """

    state = ctx.request_context.lifespan_context
    return await _filesystem_call(state, project, fstools.file_exists, path=path)


@register
async def get_project_roots(
    ctx: Context[AppContext],
) -> str:
    """List configured projects with their source roots, index paths, enabled
    state and whether each is currently loaded. Service-level tool: takes no
    ``project`` argument.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        configured = {
            name: dict(config or {}) for name, config in state.configured_projects.items()
        }
        loaded = set(state.projects)

    roots = fstools.project_roots(configured, loaded)
    return json_result({"project_count": len(roots), "projects": roots})


@register(
    annotations=local_annotations(destructive=False, idempotent=False)
)
async def append_file(
    ctx: Context[AppContext],
    path: str,
    content: str,
    anchor: str | None = None,
    newline: bool = True,
    project: str | None = None,
    wait: bool = True,
    timeout: float = 30.0,
) -> str:
    """Append text to the end of an existing file inside the project root.

    ``anchor`` is optional text the current end of the file (trailing newlines
    ignored) must end with; a mismatch refuses the append, which makes
    chunked file construction order-verifiable. ``newline`` (default true)
    writes a newline before the content when the file does not already end
    with one, so the appended text starts on its own line. After a successful
    append the file is reindexed through the shared indexing pipeline when it
    is indexable; ``reindexed`` reports whether that happened. When a
    whole-project writer holds the exclusive project lock, the handler waits
    up to ``timeout`` seconds (default 30, ignored when ``wait=False``) for
    it to release so the append is indexed before the tool responds; a
    timeout reports ``reindexed: false`` with an ``index_note`` explaining
    the deferral. When the written file is an indexed ADR record,
    ``adr_warnings`` lists MADR template issues (missing or empty sections,
    unrecognized Status).
    """

    state = ctx.request_context.lifespan_context
    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name

    try:
        result = await asyncio.to_thread(
            fstools.append_file, runtime.root, path, content, anchor, newline
        )
    except fstools.FilesystemError as exc:
        return json_result({"error": str(exc), "project": name})

    source, chunks, index_note = await asyncio.to_thread(
        _index_written_file,
        state,
        runtime,
        name,
        result["path"],
        wait=wait,
        timeout=timeout,
    )
    reindexed = chunks is not None

    on_indexed = getattr(runtime, "on_indexed", None)
    if on_indexed is not None and chunks:
        on_indexed(result["path"], chunks)

    payload = {
        "project": name,
        **result,
        "reindexed": reindexed,
    }
    if chunks is not None:
        payload["chunks"] = chunks
    if index_note:
        payload["index_note"] = index_note
    adr_warnings = _adr_lint_warnings(source)
    if adr_warnings:
        payload["adr_warnings"] = adr_warnings
    return json_result(payload)


@register(
    annotations=local_annotations(
        destructive=True, idempotent=False
    )
)
async def write_file(
    ctx: Context[AppContext],
    path: str,
    content: str,
    overwrite: bool = False,
    project: str | None = None,
    wait: bool = True,
    timeout: float = 30.0,
) -> str:
    """Create or replace a text file inside the project root.

    ``overwrite`` defaults to false: an existing file refuses the write, so
    an accidental replacement is not silent. Parent directories are created;
    an empty ``content`` truncates the file. After a successful write the
    file is reindexed through the shared indexing pipeline when it is
    indexable; ``reindexed`` reports whether that happened. When a
    whole-project writer holds the exclusive project lock, the handler waits
    up to ``timeout`` seconds (default 30, ignored when ``wait=False``) for
    it to release so the write is indexed before the tool responds; a
    timeout reports ``reindexed: false`` with an ``index_note`` explaining
    the deferral. When the written file is an indexed ADR record,
    ``adr_warnings`` lists MADR template issues (missing or empty sections,
    unrecognized Status).
    """

    state = ctx.request_context.lifespan_context
    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name

    try:
        result = await asyncio.to_thread(
            fstools.write_file, runtime.root, path, content, overwrite
        )
    except fstools.FilesystemError as exc:
        return json_result({"error": str(exc), "project": name})

    source, chunks, index_note = await asyncio.to_thread(
        _index_written_file,
        state,
        runtime,
        name,
        result["path"],
        wait=wait,
        timeout=timeout,
    )
    reindexed = chunks is not None

    on_indexed = getattr(runtime, "on_indexed", None)
    if on_indexed is not None and chunks:
        on_indexed(result["path"], chunks)

    payload = {
        "project": name,
        **result,
        "reindexed": reindexed,
    }
    if chunks is not None:
        payload["chunks"] = chunks
    if index_note:
        payload["index_note"] = index_note
    adr_warnings = _adr_lint_warnings(source)
    if adr_warnings:
        payload["adr_warnings"] = adr_warnings
    return json_result(payload)


@register(
    annotations=local_annotations(
        destructive=True, idempotent=True
    )
)
async def delete_file(
    ctx: Context[AppContext],
    path: str,
    project: str | None = None,
    wait: bool = True,
    timeout: float = 30.0,
) -> str:
    """Delete one file or symlink inside the project root.

    Directories are refused. After a successful delete the file's records
    are removed from both indexes (vector and lexical); ``deindexed``
    reports whether that happened. When a whole-project writer holds the
    exclusive project lock, the handler waits up to ``timeout`` seconds
    (default 30, ignored when ``wait=False``) for it to release so the
    removal happens before the tool responds; a timeout reports
    ``deindexed: false`` with an ``index_note`` explaining the deferral.
    Removal is idempotent, so a file that was never indexed is still a safe
    no-op.
    """

    state = ctx.request_context.lifespan_context
    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name

    try:
        result = await asyncio.to_thread(fstools.delete_file, runtime.root, path)
    except fstools.FilesystemError as exc:
        return json_result({"error": str(exc), "project": name})

    index_note = await asyncio.to_thread(
        _deindex_deleted_file,
        runtime,
        name,
        result["path"],
        wait=wait,
        timeout=timeout,
    )
    deindexed = index_note is None

    return json_result(
        {
            "project": name,
            **result,
            "deindexed": deindexed,
            **({"index_note": index_note} if index_note else {}),
        }
    )
