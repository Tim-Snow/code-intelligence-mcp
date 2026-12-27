"""git MCP tool handlers."""

from __future__ import annotations

import asyncio

from mcp.server.mcpserver import Context

from code_intelligence import commit_message as commitmsg
from code_intelligence import git as gitops
from code_intelligence.app import (
    AppContext,
    _project_error_payload,
    json_result,
    resolve_project,
)
from code_intelligence.git import GitError
from code_intelligence.pagination import clamp, envelope, paginate
from code_intelligence.tools._shared import local_annotations, register


@register
async def git_status(
    ctx: Context[AppContext],
    limit: int = 200,
    offset: int = 0,
    untracked: bool = True,
    project: str | None = None,
) -> str:
    """Show working-tree status: branch, upstream tracking and changed files.

    ``files`` is paged with ``limit``/``offset``; ``total_available`` is the
    number of changed files the working tree reports.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
        root = runtime.root

    try:
        result = await asyncio.to_thread(
            gitops.status,
            root,
            untracked=untracked,
            limit=fetch_count,
            timeout=state.git_timeout,
        )
    except GitError as exc:
        return json_result({"error": str(exc), "project": name})

    files = result["files"]
    page = paginate(files, offset, limit)
    return json_result(
        {
            "project": name,
            "branch": result["branch"],
            "upstream": result["upstream"],
            "ahead": result["ahead"],
            "behind": result["behind"],
            "counts": result["counts"],
            **envelope(page, result["total"], files=list(page.items)),
        }
    )


@register
async def git_diff(
    ctx: Context[AppContext],
    file_path: str | None = None,
    staged: bool = False,
    base: str | None = None,
    max_chars: int = gitops.MAX_DIFF_CHARS,
    project: str | None = None,
) -> str:
    """Show a unified diff of the worktree, the index, or against a revision.

    Default (no arguments) shows the unstaged worktree diff. ``staged=True``
    shows the diff of the index (staged changes). ``base`` compares against
    a revision (mutually exclusive with ``staged``); an optional ``file_path``
    (relative to the project root) scopes the diff to one file. Refs and paths
    are validated and the invocation runs under the configured git timeout.
    The diff text is bounded to ``max_chars`` characters; ``truncated`` is
    true when the cap cut the diff short.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
        root = runtime.root

    try:
        result = await asyncio.to_thread(
            gitops.diff,
            root,
            file_path=file_path,
            staged=staged,
            base=base,
            max_chars=max_chars,
            timeout=state.git_timeout,
        )
    except GitError as exc:
        return json_result({"error": str(exc), "project": name})

    return json_result({"project": name, **result})


@register
async def git_log(
    ctx: Context[AppContext],
    limit: int = 20,
    offset: int = 0,
    file_path: str | None = None,
    since: str | None = None,
    project: str | None = None,
) -> str:
    """List recent commits, optionally restricted to one file path, paged.

    ``commits`` is paged with ``limit``/``offset`` (newest first);
    ``total_available`` is the number of commits returned by git.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
        root = runtime.root

    try:
        result = await asyncio.to_thread(
            gitops.log,
            root,
            n=fetch_count,
            file_path=file_path,
            since=since,
            timeout=state.git_timeout,
        )
    except GitError as exc:
        return json_result({"error": str(exc), "project": name})

    commits = result["commits"]
    page = paginate(commits, offset, limit)
    return json_result(
        {
            "project": name,
            **envelope(page, result["total"], commits=list(page.items)),
        }
    )


@register
async def git_blame(
    ctx: Context[AppContext],
    file_path: str,
    revision: str = "HEAD",
    start_line: int | None = None,
    end_line: int | None = None,
    limit: int = 200,
    offset: int = 0,
    project: str | None = None,
) -> str:
    """Show per-line commit attribution for a file, collapsed into runs, paged.

    ``runs`` is paged with ``limit``/``offset``; ``total_available`` is the
    number of blame runs returned for the line range.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
        root = runtime.root

    try:
        result = await asyncio.to_thread(
            gitops.blame,
            root,
            file_path=file_path,
            revision=revision,
            start_line=start_line,
            end_line=end_line,
            limit=fetch_count,
            timeout=state.git_timeout,
        )
    except GitError as exc:
        return json_result({"error": str(exc), "project": name})

    runs = result["runs"]
    page = paginate(runs, offset, limit)
    return json_result(
        {
            "project": name,
            "path": result["path"],
            "revision": result["revision"],
            **envelope(page, result["total"], runs=list(page.items)),
        }
    )


@register
async def git_show(
    ctx: Context[AppContext],
    file_path: str,
    revision: str = "HEAD",
    start_line: int | None = None,
    end_line: int | None = None,
    max_chars: int = gitops.MAX_DIFF_CHARS,
    project: str | None = None,
) -> str:
    """Read the content of a file at a git revision.

    ``file_path`` is relative to the project root; ``revision`` defaults to
    HEAD and must be a valid commit ref. Optional ``start_line``/``end_line``
    (provided together) restrict the returned range. The text is bounded to
    ``max_chars`` characters; ``truncated`` is true when the cap cuts the
    output short. Binary blobs are reported with ``binary: true`` and no
    content.
    """

    state = ctx.request_context.lifespan_context

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
        root = runtime.root

    try:
        result = await asyncio.to_thread(
            gitops.show,
            root,
            file_path=file_path,
            revision=revision,
            start_line=start_line,
            end_line=end_line,
            max_chars=max_chars,
            timeout=state.git_timeout,
        )
    except GitError as exc:
        return json_result({"error": str(exc), "project": name})

    return json_result({"project": name, **result})


@register
async def git_changed_files(
    ctx: Context[AppContext],
    base: str,
    head: str | None = None,
    limit: int = 500,
    offset: int = 0,
    project: str | None = None,
) -> str:
    """List files changed between two revisions, or a revision and the worktree.

    ``files`` is paged with ``limit``/``offset`` (rename-aware);
    ``total_available`` is the number of changed paths git reports.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
        root = runtime.root

    try:
        result = await asyncio.to_thread(
            gitops.changed_files,
            root,
            base=base,
            head=head,
            limit=fetch_count,
            timeout=state.git_timeout,
        )
    except GitError as exc:
        return json_result({"error": str(exc), "project": name})

    files = result["files"]
    page = paginate(files, offset, limit)
    return json_result(
        {
            "project": name,
            "base": result["base"],
            "head": result["head"],
            **envelope(page, result["total"], files=list(page.items)),
        }
    )


@register
async def git_commit_summary(
    ctx: Context[AppContext],
    revision: str = "HEAD",
    limit: int = 100,
    offset: int = 0,
    project: str | None = None,
) -> str:
    """Summarize a commit: author, date, message and per-file change statistics.

    ``files`` is paged with ``limit``/``offset``; ``total_available`` is the
    number of files changed in the commit.
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
        root = runtime.root

    try:
        result = await asyncio.to_thread(
            gitops.commit_summary,
            root,
            revision=revision,
            max_files=fetch_count,
            timeout=state.git_timeout,
        )
    except GitError as exc:
        return json_result({"error": str(exc), "project": name})

    files = result["files"]
    page = paginate(files, offset, limit)
    return json_result(
        {
            "project": name,
            "commit": result["commit"],
            "author": result["author"],
            "email": result["email"],
            "date": result["date"],
            "subject": result["subject"],
            "body": result["body"],
            "files_changed": result["files_changed"],
            "insertions": result["insertions"],
            "deletions": result["deletions"],
            **envelope(page, result["total"], files=list(page.items)),
        }
    )


@register
async def git_branch_context(
    ctx: Context[AppContext],
    limit: int = 20,
    offset: int = 0,
    project: str | None = None,
) -> str:
    """Show current branch, upstream, ahead/behind, all branches and recent commits.

    ``recent_commits`` is paged with ``limit``/``offset`` (newest first);
    ``total_available`` is the number of commits returned by git.
    ``branches`` is the complete local-branch list (not paged).
    """

    state = ctx.request_context.lifespan_context

    limit, offset = clamp(limit, offset)
    fetch_count = offset + limit

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
        root = runtime.root

    try:
        result = await asyncio.to_thread(
            gitops.branch_context,
            root,
            limit=fetch_count,
            timeout=state.git_timeout,
        )
    except GitError as exc:
        return json_result({"error": str(exc), "project": name})

    commits = result["recent_commits"]
    page = paginate(commits, offset, limit)
    return json_result(
        {
            "project": name,
            "branch": result["branch"],
            "upstream": result["upstream"],
            "ahead": result["ahead"],
            "behind": result["behind"],
            "branches": result["branches"],
            **envelope(page, result["total"], recent_commits=list(page.items)),
        }
    )


_WRITE_DISABLED = (
    "Write-side git operations are disabled; set git.write.enabled: true "
    "in config/indexing.yaml and restart the server."
)


def _write_gate(state: AppContext) -> dict | None:
    """Return the disabled-operation error payload, or None when enabled."""
    if not getattr(state, "git_write_enabled", False):
        return {"error": _WRITE_DISABLED}
    return None


@register(annotations=local_annotations(destructive=False, idempotent=True))
async def git_stage(
    ctx: Context[AppContext],
    paths: list[str] | None = None,
    all: bool = False,
    project: str | None = None,
) -> str:
    """Stage files into the index and report the resulting status.

    Requires either ``paths`` (relative to the project root) or
    ``all: true`` (stage every change, including tracked deletions).
    Disabled unless ``git.write.enabled`` is set in ``indexing.yaml``.
    ``files`` mirrors ``git_status`` output so the staged state can be
    verified before committing.
    """

    state = ctx.request_context.lifespan_context
    disabled = _write_gate(state)
    if disabled:
        return json_result(disabled)

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
        root = runtime.root

    try:
        result = await asyncio.to_thread(
            gitops.stage,
            root,
            paths=paths,
            all=all,
            timeout=state.git_timeout,
        )
    except GitError as exc:
        return json_result({"error": str(exc), "project": name})

    return json_result({"project": name, **result})


@register(annotations=local_annotations(destructive=True, idempotent=False))
async def git_commit(
    ctx: Context[AppContext],
    message: str,
    project: str | None = None,
) -> str:
    """Commit the staged changes with ``message``.

    Refuses when nothing is staged; unstaged and untracked changes are
    left untouched. Returns the new commit's summary (hash, author, date,
    message, per-file statistics). Disabled unless ``git.write.enabled``
    is set in ``indexing.yaml``.
    """

    state = ctx.request_context.lifespan_context
    disabled = _write_gate(state)
    if disabled:
        return json_result(disabled)

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
        root = runtime.root

    try:
        result = await asyncio.to_thread(
            gitops.commit,
            root,
            message,
            timeout=state.git_timeout,
        )
    except GitError as exc:
        return json_result({"error": str(exc), "project": name})

    return json_result({"project": name, **result})


@register(annotations=local_annotations(destructive=True, idempotent=True))
async def git_restore(
    ctx: Context[AppContext],
    paths: list[str],
    project: str | None = None,
) -> str:
    """Discard worktree changes for ``paths`` and report the resulting status.

    Restores each path (relative to the project root) to its staged
    (index) version (``git checkout -- <paths>``). Staged changes stay in
    the index and untracked files are untouched. Disabled unless
    ``git.write.enabled`` is set in ``indexing.yaml``.
    """

    state = ctx.request_context.lifespan_context
    disabled = _write_gate(state)
    if disabled:
        return json_result(disabled)

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
        root = runtime.root

    try:
        result = await asyncio.to_thread(
            gitops.restore,
            root,
            paths,
            timeout=state.git_timeout,
        )
    except GitError as exc:
        return json_result({"error": str(exc), "project": name})

    return json_result({"project": name, **result})


@register(annotations=local_annotations(destructive=True, idempotent=True))
async def git_checkout(
    ctx: Context[AppContext],
    ref: str,
    create: bool = False,
    project: str | None = None,
) -> str:
    """Switch branches; ``create: true`` creates a new branch at HEAD.

    ``ref`` must be an existing branch or revision unless ``create`` is
    set. Returns the new current branch and HEAD commit; the filesystem
    watcher reconciles the index with the new worktree contents. Disabled
    unless ``git.write.enabled`` is set in ``indexing.yaml``.
    """

    state = ctx.request_context.lifespan_context
    disabled = _write_gate(state)
    if disabled:
        return json_result(disabled)

    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
        root = runtime.root

    try:
        result = await asyncio.to_thread(
            gitops.checkout,
            root,
            ref,
            create=create,
            timeout=state.git_timeout,
        )
    except GitError as exc:
        return json_result({"error": str(exc), "project": name})

    return json_result({"project": name, **result})


@register
async def generate_conventional_commit_message(
    ctx: Context[AppContext],
    staged: bool = True,
    base: str | None = None,
    project: str | None = None,
) -> str:
    """Draft a Conventional Commits message from the pending changes.

    Asks the Ollama chat model configured under ``commit_message:`` in
    ``indexing.yaml`` to read the diff and write the message; when no
    model is configured, the model is unreachable, or its reply fails
    validation, falls back to a deterministic heuristic over the
    changeset (type from what changed, scope from the common directory,
    description from the per-file actions). ``fallback_reason`` is null
    when the model drafted the message. Summarizes staged changes by
    default; pass staged=False for the worktree or base for a revision.
    Nothing is committed.
    """
    state = ctx.request_context.lifespan_context
    with state.lock:
        try:
            runtime = resolve_project(state, project)
        except ValueError as exc:
            return json_result(_project_error_payload(exc))
        name = runtime.name
        root = runtime.root

    try:
        result = await asyncio.to_thread(
            commitmsg.draft,
            root,
            staged=staged,
            base=base,
            model=state.commit_message_model,
            base_url=state.commit_message_base_url,
            timeout=state.commit_message_timeout,
            max_diff_chars=state.commit_message_max_diff_chars,
            git_timeout=state.git_timeout,
        )
    except GitError as exc:
        return json_result({"error": str(exc), "project": name})

    return json_result({"project": name, **result})
