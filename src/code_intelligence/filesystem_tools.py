"""Filesystem inspection tools constrained to a project root, plus write
tools.

Every tool resolves its paths relative to the project root and rejects
anything that escapes it, including ``..`` traversal and symlinks pointing
outside the root. Walks skip the same directories the indexer skips. Line
reads distinguish two flags: ``truncated`` is true only when the requested
``end_line`` was clamped to the end of the file, and ``more_after`` is true
when the file has content beyond the returned range. No shell commands.
``append_file`` appends to an existing file, optionally verifying an anchor
against the current end of the file first; ``write_file`` creates or
replaces a file and ``delete_file`` removes one. Index updates for written
or deleted files are performed by the caller.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from code_intelligence.constants import resolve_index_path
from code_intelligence.discovery import EXCLUDED_DIRS, MAX_FILE_SIZE

MAX_SCAN_FILES = 2000

MAX_BATCH_FILES = 50
MAX_BATCH_BYTES = 512 * 1024  # total returned content across a read_files batch

MAX_CONTEXT_LINES = 50  # cap for search_text context_before/context_after

_BINARY_PROBE_SIZE = 8192


class FilesystemError(Exception):
    """A filesystem query failed; the message is safe to surface."""


def _clamp(value: int, cap: int) -> int:
    return max(1, min(int(value), cap))


def _iso_timestamp(unix: float) -> str:
    """Render a unix timestamp as an ISO-8601 UTC string."""
    return datetime.fromtimestamp(unix, tz=timezone.utc).isoformat(timespec="seconds")


def _relative(root_resolved: Path, target: Path) -> str:
    return target.relative_to(root_resolved).as_posix()


def _kind(item: Path) -> str:
    if item.is_symlink():
        # Report the type of the target so symlinked files stay readable.
        try:
            if item.is_file():
                return "file"
            if item.is_dir():
                return "dir"
        except OSError:
            pass
        return "symlink"
    if item.is_dir():
        return "dir"
    if item.is_file():
        return "file"
    return "other"


def _file_size(item: Path) -> int | None:
    try:
        return item.stat().st_size
    except OSError:
        return None


def _is_excluded(rel: str) -> bool:
    return any(part in EXCLUDED_DIRS for part in Path(rel).parts)


def _is_binary(data: bytes) -> bool:
    return b"\0" in data[:_BINARY_PROBE_SIZE]


def resolve_within_root(root: Path, path: str) -> Path:
    """Resolve ``path`` against the project root, refusing to escape it.

    Relative paths are resolved under the root; absolute paths are accepted
    only if they point inside it. Symlinks are followed, so a link pointing
    outside the root is rejected as well.
    """
    raw = str(path).replace("\\", "/")
    if not raw:
        raise FilesystemError("Path must not be empty.")
    root_resolved = root.resolve()
    candidate = Path(raw)
    target = candidate if candidate.is_absolute() else root_resolved / candidate
    try:
        resolved = target.resolve()
        resolved.relative_to(root_resolved)
    except ValueError:
        raise FilesystemError(f"Path escapes the project root: {raw}") from None
    return resolved


def list_directory(
    root: Path,
    path: str = ".",
    recursive: bool = False,
    max_depth: int = 3,
    limit: int = 500,
) -> dict:
    """List directory contents, optionally recursive with a depth bound."""
    base = resolve_within_root(root, path)
    root_resolved = root.resolve()
    if not base.is_dir():
        raise FilesystemError(f"Not a directory: {_relative(root_resolved, base)}")

    limit = _clamp(limit, 2000)
    entries: list[dict] = []
    truncated = False
    total: int | None = None

    if not recursive:
        for item in sorted(base.iterdir(), key=lambda p: p.name.lower()):
            entries.append(
                {
                    "name": item.name,
                    "path": _relative(root_resolved, item),
                    "type": _kind(item),
                    "size": _file_size(item) if _kind(item) == "file" else None,
                }
            )
        total = len(entries)
        if len(entries) > limit:
            entries = entries[:limit]
            truncated = True
    else:
        max_depth = max(1, min(int(max_depth), 10))
        stack = [(base, 0)]
        while stack:
            directory, depth = stack.pop()
            try:
                items = sorted(directory.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                continue
            for item in items:
                rel = _relative(root_resolved, item)
                kind = _kind(item)
                if kind == "dir" and _is_excluded(rel):
                    continue
                entries.append(
                    {
                        "name": item.name,
                        "path": rel,
                        "type": kind,
                        "size": _file_size(item) if kind == "file" else None,
                    }
                )
                if kind == "dir" and not item.is_symlink():
                    if depth + 1 < max_depth:
                        stack.append((item, depth + 1))
                    else:
                        # depth cap reached and this dir has content we couldn't list
                        try:
                            if any(True for _ in item.iterdir()):
                                truncated = True
                        except OSError:
                            pass
                if len(entries) >= limit:
                    truncated = True
                    break
            if len(entries) >= limit:
                break
        if stack:
            truncated = True
        total = None if truncated else len(entries)

    return {
        "path": _relative(root_resolved, base),
        "recursive": recursive,
        "entries": entries,
        "count": len(entries),
        "total": total,
        "truncated": truncated,
    }


def read_file(
    root: Path,
    path: str,
    start_line: int | None = None,
    end_line: int | None = None,
) -> dict:
    """Read a text file, optionally a 1-based inclusive line range.

    ``truncated`` is true only when the requested ``end_line`` extended past
    the end of the file and was clamped to it; a sub-range request that is
    fully satisfied is never truncated. ``more_after`` is true when the file
    has content beyond the returned range (use it to page).
    """
    target = resolve_within_root(root, path)
    root_resolved = root.resolve()
    rel = _relative(root_resolved, target)

    if not target.is_file():
        raise FilesystemError(f"Not a file: {rel}")

    try:
        size = target.stat().st_size
    except OSError:
        raise FilesystemError(f"Cannot stat file: {rel}") from None
    if size > MAX_FILE_SIZE:
        raise FilesystemError(
            f"File exceeds maximum size of {MAX_FILE_SIZE} bytes: {rel}"
        )

    try:
        data = target.read_bytes()
    except OSError as exc:
        raise FilesystemError(f"Cannot read file: {rel}") from None
    if _is_binary(data):
        raise FilesystemError(f"Binary file: {rel}")

    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    total_lines = len(lines)

    if start_line is None and end_line is None:
        start, end = 1, total_lines
    elif start_line is not None and end_line is None:
        if start_line < 1:
            raise FilesystemError("Invalid line range: start_line must be >= 1.")
        if start_line > total_lines:
            raise FilesystemError(
                f"start_line {start_line} exceeds file length ({total_lines} lines)."
            )
        start, end = start_line, total_lines
    elif start_line is None:
        raise FilesystemError("start_line and end_line must be provided together.")
    else:
        if start_line < 1 or end_line < start_line:
            raise FilesystemError(
                "Invalid line range: require 1 <= start_line <= end_line."
            )
        start = start_line
        end = min(end_line, total_lines)

    content = "\n".join(lines[start - 1 : end])
    truncated = end_line is not None and end_line > total_lines
    more_after = end < total_lines

    return {
        "path": rel,
        "total_lines": total_lines,
        "start_line": start,
        "end_line": end,
        "content": content,
        "truncated": truncated,
        "more_after": more_after,
    }


def _trim_to_byte_budget(text: str, budget: int) -> tuple[str, int] | None:
    """Trim ``text`` to at most ``budget`` UTF-8 bytes on line boundaries.

    Returns the trimmed text and the number of kept lines, or ``None`` when
    not even the first line fits within the budget.
    """
    kept: list[str] = []
    used = 0
    for line in text.split("\n"):
        extra = len(line.encode("utf-8")) + (1 if kept else 0)
        if used + extra > budget:
            break
        kept.append(line)
        used += extra
    if not kept:
        return None
    return "\n".join(kept), len(kept)


def read_files(root: Path, files: list) -> dict:
    """Read several files; each entry is ``{path, start_line?, end_line?}``.

    The batch is bounded: at most ``MAX_BATCH_FILES`` entries (an oversized
    batch is rejected) and ``MAX_BATCH_BYTES`` of returned content in total.
    When the byte budget runs out mid-file, the content is trimmed to whole
    lines and the entry is marked ``more_after``; remaining entries are
    reported as skipped and the batch is marked ``truncated``.

    Failures on individual files do not abort the batch: each result
    carries either file content or an ``error`` key. Batch-level
    ``truncated`` and ``more_after`` aggregate the per-file flags with the
    same meanings as ``read_file``.
    """
    if not isinstance(files, list) or not files:
        raise FilesystemError("files must be a non-empty list.")
    if len(files) > MAX_BATCH_FILES:
        raise FilesystemError(
            f"Batch exceeds maximum of {MAX_BATCH_FILES} files: {len(files)} given."
        )

    results: list[dict] = []
    budget = MAX_BATCH_BYTES
    skipped = False
    for spec in files:
        if not isinstance(spec, dict) or "path" not in spec:
            results.append({"path": str(spec), "error": "Each entry needs a 'path'."})
            continue
        path = str(spec["path"])
        if skipped:
            results.append(
                {"path": path, "error": f"Batch byte limit ({MAX_BATCH_BYTES} bytes) exhausted; file skipped."}
            )
            continue
        try:
            result = read_file(
                root,
                path,
                start_line=spec.get("start_line"),
                end_line=spec.get("end_line"),
            )
        except FilesystemError as exc:
            results.append({"path": path, "error": str(exc)})
            continue
        content = result["content"]
        content_bytes = len(content.encode("utf-8"))
        if content_bytes > budget:
            trimmed = _trim_to_byte_budget(content, budget)
            if trimmed is None:
                results.append(
                    {"path": path, "error": f"Batch byte limit ({MAX_BATCH_BYTES} bytes) exhausted; file skipped."}
                )
                skipped = True
                continue
            kept_text, kept_lines = trimmed
            result["content"] = kept_text
            result["end_line"] = result["start_line"] + kept_lines - 1
            result["more_after"] = True
            skipped = True
            results.append(result)
            continue
        budget -= content_bytes
        results.append(result)

    return {
        "files": results,
        "count": len(results),
        "truncated": any(r.get("truncated") for r in results) or skipped,
        "more_after": any(r.get("more_after") for r in results),
    }


def _expand_recursive_pattern(pattern: str) -> str:
    """Expand a non-recursive glob so wildcards match at any depth.

    ``Path.glob`` treats ``*`` as non-recursive, so a bare ``*.py`` only
    matches root-level files. With a trailing wildcard component the
    pattern is prefixed with ``**/`` (``*.py`` -> ``**/*.py``) and
    wildcard components elsewhere are rewritten to ``**``
    (``a/*/b.py`` -> ``a/**/b.py``). Patterns already containing ``**``
    or with no wildcards are returned unchanged.
    """
    if "**" in pattern or "*" not in pattern:
        return pattern
    parts = [part for part in pattern.split("/") if part]
    expanded: list[str] = []
    for index, part in enumerate(parts):
        if index == len(parts) - 1:
            expanded.append(f"**/{part}" if "*" in part else part)
        else:
            expanded.append("**" if "*" in part else part)
    return "/".join(expanded)


def find_files(root: Path, pattern: str, limit: int = 200, recursive: bool = True) -> dict:
    """Find files matching a glob pattern, skipping excluded directories.

    With ``recursive=True`` (the default) wildcard components match at any
    depth: ``*.py`` is expanded to ``**/*.py``. ``recursive=False`` limits
    matches to the exact directory level (plain ``Path.glob`` semantics).
    Patterns already containing ``**`` are used as written.
    """
    normalized = str(pattern).replace("\\", "/").strip()
    parts = Path(normalized).parts
    if not normalized or Path(normalized).is_absolute() or ".." in parts:
        raise FilesystemError(
            "Pattern must be a relative glob and must not contain '..'."
        )

    root_resolved = root.resolve()
    limit = _clamp(limit, 1000)
    expanded = _expand_recursive_pattern(normalized) if recursive else normalized

    try:
        candidates = sorted(root_resolved.glob(expanded))
    except (OSError, ValueError) as exc:
        raise FilesystemError(f"Invalid glob pattern: {exc}") from None

    matches: list[dict] = []
    truncated = False
    for item in candidates:
        rel = _relative(root_resolved, item)
        if not item.is_file() or _is_excluded(rel):
            continue
        matches.append({"path": rel, "size": _file_size(item)})
        if len(matches) > limit:
            truncated = True
            break

    return {
        "pattern": normalized,
        "recursive": recursive,
        "expanded_pattern": expanded,
        "files": matches[:limit],
        "count": len(matches[:limit]),
        "truncated": truncated,
    }


def search_text(
    root: Path,
    query: str,
    regex: bool = False,
    case_sensitive: bool = False,
    path: str | None = None,
    limit: int = 100,
    max_scan_files: int = MAX_SCAN_FILES,
    context_before: int = 0,
    context_after: int = 0,
) -> dict:
    """Search file lines for a literal string or a validated regular expression.

    Scans are bounded: excluded directories are skipped, symlinks are not
    followed, files larger than the indexer cap or binary files are ignored,
    and at most ``max_scan_files`` files are opened (capped by the caller,
    default :data:`MAX_SCAN_FILES`).

    When ``context_before``/``context_after`` are positive (capped at
    ``MAX_CONTEXT_LINES``), each match additionally carries ``context_before``
    and ``context_after`` lists of surrounding source lines (stripped and
    truncated to ``max_line_chars``); the keys are omitted when no context is
    requested.
    """
    query = str(query)
    if not query:
        raise FilesystemError("query must not be empty.")
    max_scan_files = max(1, int(max_scan_files))
    context_before = max(0, min(int(context_before), MAX_CONTEXT_LINES))
    context_after = max(0, min(int(context_after), MAX_CONTEXT_LINES))

    flags = 0 if case_sensitive else re.IGNORECASE
    if regex:
        try:
            pattern = re.compile(query, flags)
        except re.error as exc:
            raise FilesystemError(f"Invalid regular expression: {exc}") from None
    else:
        pattern = re.compile(re.escape(query), flags)

    root_resolved = root.resolve()
    if path:
        base = resolve_within_root(root, path)
    else:
        base = root_resolved

    if base.is_file():
        candidates: list[Path] | None = [base]
    elif base.is_dir():
        candidates = None
    else:
        raise FilesystemError(f"Path does not exist: {path}")

    limit = _clamp(limit, 500)
    max_line_chars = 500

    results: list[dict] = []
    files_scanned = 0
    truncated = False
    scan_truncated = False

    def scan(item: Path) -> bool:
        """Scan one file line by line; return False once the limit is hit."""
        nonlocal truncated
        try:
            data = item.read_bytes()
        except OSError:
            return True
        if _is_binary(data):
            return True
        rel = _relative(root_resolved, item)
        lines = data.decode("utf-8", errors="replace").splitlines()
        want_context = bool(context_before or context_after)
        for lineno, line in enumerate(lines, start=1):
            if pattern.search(line):
                entry = {
                    "file": rel,
                    "line": lineno,
                    "text": line.strip()[:max_line_chars],
                }
                if want_context:
                    if context_before:
                        start = max(0, lineno - 1 - context_before)
                        entry["context_before"] = [
                            ctx[:max_line_chars] for ctx in lines[start:lineno - 1]
                        ]
                    if context_after:
                        end = min(len(lines), lineno + context_after)
                        entry["context_after"] = [
                            ctx[:max_line_chars] for ctx in lines[lineno:end]
                        ]
                results.append(entry)
                if len(results) >= limit:
                    truncated = True
                    return False
        return True

    if candidates is not None:
        for item in candidates:
            if _is_excluded(_relative(root_resolved, item)):
                continue
            files_scanned += 1
            if not scan(item):
                break
    else:
        for item in base.rglob("*"):
            if len(results) >= limit:
                truncated = True
                break
            if item.is_symlink() or not item.is_file():
                continue
            rel = _relative(root_resolved, item)
            if _is_excluded(rel):
                continue
            if (_file_size(item) or 0) > MAX_FILE_SIZE:
                continue
            files_scanned += 1
            if files_scanned > max_scan_files:
                scan_truncated = True
                break
            if not scan(item):
                break

    results.sort(key=lambda r: (r["file"], r["line"]))

    return {
        "query": query,
        "regex": regex,
        "path": path,
        "results": results,
        "count": len(results),
        "files_scanned": files_scanned,
        "truncated": truncated,
        "scan_truncated": scan_truncated,
    }


def get_file_info(root: Path, path: str) -> dict:
    """Size, type, timestamps and word/line/character counts for a file."""
    raw = str(path).replace("\\", "/")
    root_resolved = root.resolve()
    unresolved = Path(raw)
    unresolved = unresolved if unresolved.is_absolute() else root_resolved / unresolved
    is_symlink = unresolved.is_symlink()
    target = resolve_within_root(root, path)
    rel = _relative(root_resolved, target)

    if not target.exists():
        raise FilesystemError(f"No such file or directory: {rel}")

    kind = _kind(target)
    try:
        st = target.stat()
    except OSError:
        st = target.lstat()

    info: dict = {
        "path": rel,
        "type": kind,
        "is_symlink": is_symlink,
        "size": st.st_size,
        "modified": _iso_timestamp(st.st_mtime),
        "accessed": _iso_timestamp(st.st_atime),
        "created": _iso_timestamp(st.st_ctime),
        "wc": None,
    }

    if kind == "file" and st.st_size <= MAX_FILE_SIZE:
        try:
            data = target.read_bytes()
        except OSError:
            data = None
        if data is not None and not _is_binary(data):
            text = data.decode("utf-8", errors="replace")
            info["wc"] = {
                "lines": len(text.splitlines()),
                "words": len(text.split()),
                "chars": len(text),
            }

    return info


def _build_tree(
    directory: Path,
    rel: str,
    depth: int,
    max_depth: int,
    cap: int,
    state: dict,
) -> dict:
    node: dict = {
        "name": Path(rel).name if rel else "",
        "path": rel,
        "type": "dir",
        "children": [],
    }
    if depth >= max_depth or state["truncated"]:
        if depth >= max_depth and not state["truncated"]:
            # Depth cap: flag that deeper contents were not expanded.
            try:
                if any(True for _ in directory.iterdir()):
                    state["truncated"] = True
            except OSError:
                pass
        return node
    try:
        items = sorted(directory.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return node
    for item in items:
        child_rel = f"{rel}/{item.name}" if rel else item.name
        kind = _kind(item)
        if kind == "dir":
            if _is_excluded(child_rel) or item.is_symlink():
                continue
            state["count"] += 1
            if state["count"] > cap:
                state["truncated"] = True
                break
            node["children"].append(
                _build_tree(item, child_rel, depth + 1, max_depth, cap, state)
            )
        else:
            state["count"] += 1
            if state["count"] > cap:
                state["truncated"] = True
                break
            node["children"].append(
                {"name": item.name, "path": child_rel, "type": kind}
            )
    return node


def get_directory_tree(
    root: Path,
    path: str = ".",
    max_depth: int = 3,
    max_entries: int = 500,
) -> dict:
    """A bounded nested directory tree, skipping excluded directories."""
    base = resolve_within_root(root, path)
    root_resolved = root.resolve()
    if not base.is_dir():
        raise FilesystemError(f"Not a directory: {_relative(root_resolved, base)}")

    max_depth = max(1, min(int(max_depth), 10))
    cap = _clamp(max_entries, 2000)
    state = {"count": 0, "truncated": False}
    tree = _build_tree(base, "", 0, max_depth, cap, state)
    tree["name"] = _relative(root_resolved, base)

    return {
        "path": _relative(root_resolved, base),
        "tree": tree,
        "entries": state["count"],
        "truncated": state["truncated"],
    }


def file_exists(root: Path, path: str) -> dict:
    """Check whether a path exists inside the project root.

    Paths that escape the root are reported as non-existent rather than
    raising, so this cannot be used to probe outside the root.
    """
    raw = str(path).replace("\\", "/")
    if not raw:
        raise FilesystemError("Path must not be empty.")
    root_resolved = root.resolve()
    candidate = Path(raw)
    target = candidate if candidate.is_absolute() else root_resolved / candidate
    try:
        resolved = target.resolve()
        resolved.relative_to(root_resolved)
    except (ValueError, OSError):
        return {"path": raw, "exists": False}

    exists = target.is_symlink() or target.exists()
    result: dict = {"path": _relative(root_resolved, resolved), "exists": exists}
    if exists:
        kind = _kind(target)
        result["type"] = kind
        if kind == "file":
            result["size"] = _file_size(target)
    return result


def project_roots(configured_projects: dict, loaded_projects: set) -> list[dict]:
    """Summarize configured projects and whether each one is loaded."""
    output = []
    for name in sorted(configured_projects):
        config = configured_projects[name] or {}
        raw_root = str(config.get("path", ""))
        try:
            root = Path(raw_root).resolve()
        except OSError:
            root = Path(raw_root)
        index_path = str(resolve_index_path(name, config))
        output.append(
            {
                "name": name,
                "root": str(root),
                "index_path": index_path,
                "enabled": bool(config.get("enabled", True)),
                "loaded": name in loaded_projects,
            }
        )
    return output


def append_file(
    root: Path,
    path: str,
    content: str,
    anchor: str | None = None,
    newline: bool = True,
) -> dict:
    """Append ``content`` to the end of an existing text file inside the root.

    When ``anchor`` is given, the current end of the file must end with
    ``anchor`` (trailing newlines on both are ignored) or the append is
    refused, which makes chunked construction order-verifiable. When
    ``newline`` is true and the file does not already end with a newline, one
    is written before the appended content so it starts on its own line.
    """
    target = resolve_within_root(root, path)
    root_resolved = root.resolve()
    relative = _relative(root_resolved, target)

    if not target.exists():
        raise FilesystemError(f"No such file: {relative}")
    if not target.is_file():
        raise FilesystemError(f"Not a file: {relative}")

    existing = target.read_bytes()
    if _is_binary(existing):
        raise FilesystemError(f"Binary file: {relative}")
    if not content:
        raise FilesystemError("Content must not be empty.")
    if anchor:
        # Decode leniently: the anchor check must not fail on unrelated
        # invalid bytes elsewhere in the file. Trailing newlines on both the
        # file and the anchor are ignored so callers can pass either form.
        text = existing.decode("utf-8", errors="replace").rstrip("\n")
        expected = anchor.rstrip("\n")
        if expected and not text.endswith(expected):
            tail = text[-80:]
            raise FilesystemError(
                f"Anchor does not match the end of {relative}; "
                f"file ends with ...{tail}"
            )

    payload = content.encode("utf-8")
    separator = bool(newline) and bool(existing) and not existing.endswith(b"\n")
    with target.open("ab") as handle:
        if separator:
            handle.write(b"\n")
        handle.write(payload)

    return {
        "path": relative,
        "bytes_appended": len(payload),
        "separator_added": separator,
        "bytes_total": target.stat().st_size,
    }


def write_file(
    root: Path,
    path: str,
    content: str,
    overwrite: bool = False,
) -> dict:
    """Create or replace a text file inside the project root.

    When ``overwrite`` is false an existing file refuses the write, so an
    accidental replacement is not silent. Parent directories are created.
    An empty ``content`` is allowed and truncates the file.
    """
    target = resolve_within_root(root, path)
    root_resolved = root.resolve()
    relative = _relative(root_resolved, target)

    created = True
    if target.exists():
        if not target.is_file():
            raise FilesystemError(f"Not a file: {relative}")
        if _is_binary(target.read_bytes()):
            raise FilesystemError(f"Binary file: {relative}")
        if not overwrite:
            raise FilesystemError(f"File already exists: {relative}")
        created = False

    payload = content.encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        handle.write(payload)

    return {
        "path": relative,
        "created": created,
        "bytes_written": len(payload),
        "bytes_total": target.stat().st_size,
    }


def delete_file(root: Path, path: str) -> dict:
    """Delete one file or symlink inside the project root.

    Directories are refused; use a shell if recursive removal is needed.
    """
    target = resolve_within_root(root, path)
    root_resolved = root.resolve()
    relative = _relative(root_resolved, target)

    if not target.is_symlink() and not target.exists():
        raise FilesystemError(f"No such file: {relative}")
    if target.is_dir() and not target.is_symlink():
        raise FilesystemError(f"Not a file: {relative}")

    target.unlink()
    return {"path": relative, "deleted": True}

