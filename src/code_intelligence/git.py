"""Git intelligence queries over a project's repository.

Every query runs the ``git`` binary in a subprocess constrained to the
project root. Only a fixed set of subcommands is ever invoked and
user-supplied refs and paths are validated before use, so no arbitrary
git arguments or shell strings can reach the process. The read-only
queries are always available; the write operations (``stage``, ``commit``,
``checkout``, ``restore``) are exposed to MCP callers only when
``git.write.enabled`` is set in ``indexing.yaml``.
"""

from __future__ import annotations

import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_TIMEOUT = 30

#: Default cap on the diff text returned by ``diff`` (character budget).
MAX_DIFF_CHARS = 50_000


_COMMIT_FIELDS = "%H%x1f%an%x1f%ae%x1f%ad%x1f%P%x1f%s"
_BRANCH_FIELDS = (
    "%(refname:short)%1f%(objectname)%1f%(committerdate:iso-strict)"
    "%1f%(upstream:short)%1f%(upstream:track)"
)


class GitError(Exception):
    """A git query failed; the message is safe to surface to the caller."""


def _run_git(root: Path, args: list[str], *, timeout: int) -> tuple[int, str, str]:
    """Run a git command and return ``(returncode, stdout, stderr)``."""
    env = dict(os.environ)
    env.update({"GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"})
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(root),
            env=env,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise GitError(f"git command timed out after {timeout}s") from None
    except FileNotFoundError:
        raise GitError("The git binary is not available on this system.") from None
    stderr = proc.stderr.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0 and "not a git repository" in stderr:
        raise GitError("Project directory is not a git repository.")
    return proc.returncode, proc.stdout.decode("utf-8", errors="replace"), stderr


def _git(
    root: Path,
    args: list[str],
    *,
    timeout: int = DEFAULT_TIMEOUT,
) -> str:
    """Run a git command and return stdout on success."""
    returncode, stdout, stderr = _run_git(root, args, timeout=timeout)
    if returncode != 0:
        raise GitError(stderr or f"git exited with status {returncode}")
    return stdout


def _clamp(value: int, cap: int) -> int:
    return max(1, min(int(value), cap))


def _iso_timestamp(unix: int) -> str:
    """Render a unix timestamp as an ISO-8601 UTC string."""
    return datetime.fromtimestamp(unix, tz=timezone.utc).isoformat(timespec="seconds")


def validate_relative_path(path: str) -> str:
    relative = Path(str(path).replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise GitError("File path must be relative to the project root.")
    posix = relative.as_posix()
    if not posix or posix == ".":
        raise GitError("File path must not be empty.")
    return posix


def validate_ref(root: Path, ref: str, *, timeout: int) -> str:
    if not ref or ref.startswith("-"):
        raise GitError(f"Invalid git revision: {ref!r}")
    returncode, _, _ = _run_git(
        root,
        ["rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        timeout=timeout,
    )
    if returncode != 0:
        raise GitError(f"Unknown git revision: {ref}")
    return ref




def _tracking_counts(
    root: Path, ref: str, *, timeout: int
) -> tuple[int | None, int | None]:
    """Ahead/behind counts of ``ref`` relative to its upstream.

    Returns ``(None, None)`` when the ref has no upstream; never raises
    in that case.
    """
    returncode, _, _ = _run_git(
        root,
        ["rev-parse", "--verify", "--quiet", f"{ref}@{{upstream}}^{{commit}}"],
        timeout=timeout,
    )
    if returncode != 0:
        return None, None
    output = _git(
        root,
        ["rev-list", "--left-right", "--count", f"{ref}...{ref}@{{upstream}}"],
        timeout=timeout,
    ).strip()
    parts = output.split("\t")
    if len(parts) != 2:
        return None, None
    return int(parts[0]), int(parts[1])


def status(
    root: Path,
    *,
    untracked: bool = True,
    limit: int = 200,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Working-tree status: branch, upstream tracking and changed files."""
    args = ["status", "--porcelain=v1", "--branch"]
    if not untracked:
        args.append("--untracked-files=no")
    output = _git(root, args, timeout=timeout)
    branch = None
    upstream = None
    ahead = None
    behind = None
    files: list[dict] = []
    header_counts = ""
    for line in output.splitlines():
        if line.startswith("## "):
            header = line[3:]
            match = re.match(
                r"^(?P<branch>[^ .]+)(?:\.\.\.(?P<upstream>[^\s\[]+))?"
                r"(?:\s*\[(?P<counts>[^\]]+)\])?(?:\s*\(no branch\))?$",
                header,
            )
            if match:
                branch = match.group("branch")
                upstream = match.group("upstream")
                counts = match.group("counts") or ""
                header_counts = counts
                if "ahead" in counts:
                    ahead = int(re.search(r"ahead (\d+)", counts).group(1))
                if "behind" in counts:
                    behind = int(re.search(r"behind (\d+)", counts).group(1))
        elif line and not line.startswith("\t"):
            code = line[:2].replace("\t", " ")
            rest = line[3:]
            old_path = None
            if " -> " in rest:
                # Porcelain quotes renames as "old" -> "new". Partition on
                # the quoted separator, then strip the leftover quote edge
                # from each side so both arrive unquoted; fall back to the
                # plain split when the line is not fully quoted.
                if rest.startswith('"') and '" -> "' in rest:
                    old_path, _, rest = rest.partition('" -> "')
                    old_path = old_path[1:]  # drop the opening quote
                    if rest.endswith('"'):
                        rest = rest[:-1]  # drop the trailing quote
                else:
                    old_path, rest = rest.rsplit(" -> ", 1)
            if len(rest) >= 2 and rest.startswith('"') and rest.endswith('"'):
                rest = rest[1:-1]
            if old_path is not None and len(old_path) >= 2 \
                    and old_path.startswith('"') and old_path.endswith('"'):
                old_path = old_path[1:-1]
            files.append({"status": code, "path": rest, "old_path": old_path})
    if upstream is not None:
        # Porcelain reports only the nonzero side (e.g. "[ahead 2]" with no
        # "behind 0"), so a single-sided header leaves the other side's count
        # unknown. Confirm with the tracking refs unless the header states
        # both sides or neither.
        stated = ("ahead" in header_counts, "behind" in header_counts)
        if not all(stated):
            h_ahead, h_behind = _tracking_counts(root, "HEAD", timeout=timeout)
            if h_ahead is not None:
                ahead, behind = h_ahead, h_behind
    limit = _clamp(limit, 1000)
    counts = {
        "staged": sum(1 for item in files if item["status"][0] not in " ?"),
        "unstaged": sum(
            1
            for item in files
            if item["status"][1] != " " and not item["status"].startswith("?")
        ),
        "untracked": sum(1 for item in files if item["status"].startswith("?")),
    }
    return {
        "branch": branch,
        "upstream": upstream,
        "ahead": ahead,
        "behind": behind,
        "counts": counts,
        "total": len(files),
        "files": files[:limit],
    }


def diff(
    root: Path,
    *,
    file_path: str | None = None,
    staged: bool = False,
    base: str | None = None,
    max_chars: int = MAX_DIFF_CHARS,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Unified diff of the worktree, the index, or against a revision.

    The diff text is bounded to ``max_chars`` characters; ``truncated`` is
    true when the cap cut the output short.
    """
    if staged and base:
        raise GitError("base and staged are mutually exclusive.")
    args = ["diff", "-U3", "--no-color"]
    if staged:
        args.append("--staged")
    elif base:
        args.append(validate_ref(root, base, timeout=timeout))
    if file_path:
        args.extend(["--", validate_relative_path(file_path)])
    output = _git(root, args, timeout=timeout)
    max_chars = max(1, int(max_chars))
    truncated = len(output) > max_chars
    if truncated:
        output = output[:max_chars]
    return {
        "staged": staged,
        "base": base,
        "path": validate_relative_path(file_path) if file_path else None,
        "diff": output,
        "truncated": truncated,
    }


def log(
    root: Path,
    *,
    n: int = 20,
    file_path: str | None = None,
    since: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Recent commits, optionally restricted to one file path."""
    n = _clamp(n, 100)
    args = [
        "log",
        "-n",
        str(n),
        "--date=iso-strict",
        f"--pretty=format:{_COMMIT_FIELDS}",
    ]
    if since:
        if not str(since).strip():
            raise GitError("since must not be empty.")
        args.append(f"--since={since}")
    path = validate_relative_path(file_path) if file_path else None
    if path:
        args.extend(["--", path])
    output = _git(root, args, timeout=timeout)
    commits = _parse_commit_lines(output)
    count_args = ["rev-list", "--count", "HEAD"]
    if since:
        count_args.append(f"--since={since}")
    if path:
        count_args.extend(["--", path])
    total = int(_git(root, count_args, timeout=timeout).strip() or "0")
    return {
        "commits": commits,
        "total": total,
    }


def _parse_commit_lines(output: str) -> list[dict]:
    commits = []
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = line.split("\x1f")
        if len(fields) != 6:
            continue
        commits.append(
            {
                "commit": fields[0],
                "author": fields[1],
                "email": fields[2],
                "date": fields[3],
                "parents": fields[4].split() if fields[4] else [],
                "subject": fields[5],
            }
        )
    return commits


def blame(
    root: Path,
    *,
    file_path: str,
    revision: str = "HEAD",
    start_line: int | None = None,
    end_line: int | None = None,
    limit: int = 200,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Per-line commit attribution for a file, collapsed into runs."""
    path = validate_relative_path(file_path)
    revision = validate_ref(root, revision, timeout=timeout)
    args = ["blame", "--porcelain", revision]
    if (start_line is None) != (end_line is None):
        raise GitError("start_line and end_line must be provided together.")
    if start_line is not None:
        if start_line < 1 or end_line < start_line:
            raise GitError("Invalid line range: require 1 <= start_line <= end_line.")
        args.extend(["-L", f"{start_line},{end_line}"])
    args.extend(["--", path])
    output = _git(root, args, timeout=timeout)
    entries: list[dict] = []
    current: dict | None = None
    for line in output.splitlines():
        if re.match(r"^[0-9a-f]{40} ", line):
            tokens = line.split(None, 3)
            current = {
                "commit": tokens[0],
                "line": int(tokens[2]),
                "author": None,
                "timestamp": None,
                "summary": None,
            }
            entries.append(current)
        elif current is not None:
            if line.startswith("author "):
                current["author"] = line[len("author ") :]
            elif line.startswith("author-time "):
                current["timestamp"] = int(line[len("author-time ") :])
            elif line.startswith("summary "):
                current["summary"] = line[len("summary ") :]
    # `git blame --porcelain` emits author/author-time/summary only on the
    # first appearance of each commit in the file; later line ranges of the
    # same commit carry no metadata. Carry the attribution forward so every
    # run reports it.
    commit_meta = {e["commit"]: e for e in entries if e["author"] is not None}
    for entry in entries:
        meta = commit_meta.get(entry["commit"])
        if meta is None:
            continue
        if entry["author"] is None:
            entry["author"] = meta["author"]
        if entry["timestamp"] is None:
            entry["timestamp"] = meta["timestamp"]
        if entry["summary"] is None:
            entry["summary"] = meta["summary"]
    runs: list[dict] = []
    for entry in entries:
        if (
            runs
            and runs[-1]["commit"] == entry["commit"]
            and entry["line"] == runs[-1]["end_line"] + 1
        ):
            runs[-1]["end_line"] = entry["line"]
        else:
            runs.append(
                {
                    "start_line": entry["line"],
                    "end_line": entry["line"],
                    "commit": entry["commit"],
                    "author": entry["author"],
                    "date": (
                        _iso_timestamp(entry["timestamp"])
                        if entry["timestamp"] is not None
                        else None
                    ),
                    "summary": entry["summary"],
                }
            )
    limit = _clamp(limit, 1000)
    return {
        "path": path,
        "revision": revision,
        "total": len(runs),
        "runs": runs[:limit],
    }


def show(
    root: Path,
    *,
    file_path: str,
    revision: str = "HEAD",
    start_line: int | None = None,
    end_line: int | None = None,
    max_chars: int = MAX_DIFF_CHARS,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Content of a file at a revision, bounded to ``max_chars`` characters.

    Optional ``start_line``/``end_line`` (provided together) restrict the
    returned range. Binary blobs are reported with ``binary: true`` and no
    content; ``truncated`` is true when the cap cut the output short.
    """
    path = validate_relative_path(file_path)
    revision = validate_ref(root, revision, timeout=timeout)
    if (start_line is None) != (end_line is None):
        raise GitError("start_line and end_line must be provided together.")
    if start_line is not None:
        if start_line < 1 or end_line < start_line:
            raise GitError("Invalid line range: require 1 <= start_line <= end_line.")
    output = _git(root, ["show", f"{revision}:{path}"], timeout=timeout)
    binary = "\x00" in output
    lines = output.splitlines(keepends=True)
    total_lines = len(lines)
    if start_line is not None:
        lines = lines[start_line - 1 : end_line]
    text = "".join(lines)
    max_chars = max(1, int(max_chars))
    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars]
    return {
        "path": path,
        "revision": revision,
        "binary": binary,
        "total_lines": total_lines,
        "start_line": start_line,
        "end_line": end_line,
        "content": "" if binary else text,
        "truncated": truncated,
    }


def changed_files(
    root: Path,
    *,
    base: str,
    head: str | None = None,
    limit: int = 500,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Files changed between two revisions, or a revision and the worktree."""
    base = validate_ref(root, base, timeout=timeout)
    args = ["diff", "--name-status", "-M", "--no-color"]
    if head:
        head = validate_ref(root, head, timeout=timeout)
        args.extend([base, head])
    else:
        args.append(base)
    output = _git(root, args, timeout=timeout)
    entries: list[dict] = []
    for line in output.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        status_code = parts[0]
        entries.append(
            {
                "status": status_code[0],
                "status_code": status_code,
                "path": parts[-1],
                "old_path": parts[-2] if len(parts) >= 3 else None,
            }
        )
    limit = _clamp(limit, 2000)
    return {
        "base": base,
        "head": head,
        "total": len(entries),
        "files": entries[:limit],
    }


def commit_summary(
    root: Path,
    *,
    revision: str = "HEAD",
    max_files: int = 100,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """A single commit: metadata, message and per-file change statistics."""
    revision = validate_ref(root, revision, timeout=timeout)
    meta = _git(
        root,
        [
            "show",
            "-s",
            "--date=iso-strict",
            "--pretty=format:%H%x1f%an%x1f%ae%x1f%ad%x1f%s%x1f%b",
            revision,
        ],
        timeout=timeout,
    )
    fields = meta.split("\x1f")
    if len(fields) < 6:
        raise GitError("Unexpected git show output.")
    body = fields[5]
    if body.endswith("\n"):
        body = body[:-1]
    out = _git(
        root,
        [
            "diff-tree",
            "--root",
            "--no-commit-id",
            "--numstat",
            "--shortstat",
            "-r",
            revision,
        ],
        timeout=timeout,
    )
    files: list[dict] = []
    totals: dict | None = None
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) == 3:
            insertions, deletions, path = parts
            files.append(
                {
                    "path": path,
                    "insertions": None if insertions == "-" else int(insertions),
                    "deletions": None if deletions == "-" else int(deletions),
                }
            )
        else:
            match = re.match(
                r"(\d+) files? changed"
                r"(?:, (\d+) insertions?\(\+\))?"
                r"(?:, (\d+) deletions?\(-\))?",
                line.strip(),
            )
            if match:
                totals = {
                    "files_changed": int(match.group(1)),
                    "insertions": int(match.group(2) or 0),
                    "deletions": int(match.group(3) or 0),
                }
    max_files = _clamp(max_files, 2000)
    return {
        "commit": fields[0],
        "author": fields[1],
        "email": fields[2],
        "date": fields[3],
        "subject": fields[4],
        "body": body,
        "files_changed": (totals or {}).get("files_changed", 0),
        "insertions": (totals or {}).get("insertions", 0),
        "deletions": (totals or {}).get("deletions", 0),
        "total": len(files),
        "files": files[:max_files],
    }


def branch_context(
    root: Path,
    *,
    limit: int = 20,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Current branch, upstream tracking, all branches and recent commits."""
    output = _git(root, ["branch", "--show-current"], timeout=timeout)
    current = output.strip() or None
    branches_out = _git(
        root,
        [
            "for-each-ref",
            "refs/heads",
            "--sort=-committerdate",
            f"--format={_BRANCH_FIELDS}",
        ],
        timeout=timeout,
    )
    branches = []
    for line in branches_out.splitlines():
        if not line.strip():
            continue
        parts = line.split("\x1f")
        if len(parts) != 5:
            continue
        ahead = None
        behind = None
        track_match = re.search(r"ahead (\d+)(?:, behind (\d+))?", parts[4])
        if track_match:
            ahead = int(track_match.group(1))
            behind = int(track_match.group(2) or 0)
        if parts[3]:
            h_ahead, h_behind = _tracking_counts(root, parts[0], timeout=timeout)
            if h_ahead is not None:
                ahead, behind = h_ahead, h_behind
        branches.append(
            {
                "name": parts[0],
                "commit": parts[1],
                "date": parts[2],
                "upstream": parts[3] or None,
                "ahead": ahead,
                "behind": behind,
                "is_current": parts[0] == current,
            }
        )
    upstream = None
    ahead = None
    behind = None
    if current:
        current_branch = next(
            (branch for branch in branches if branch["name"] == current), None
        )
        if current_branch is not None:
            upstream = current_branch["upstream"]
            ahead = current_branch["ahead"]
            behind = current_branch["behind"]
    commits, total = _recent_commits(root, limit=limit, timeout=timeout)
    return {
        "branch": current,
        "upstream": upstream,
        "ahead": ahead,
        "behind": behind,
        "branches": branches,
        "total": total,
        "recent_commits": commits,
    }


def _recent_commits(
    root: Path, *, limit: int, timeout: int
) -> tuple[list[dict], int]:
    limit = _clamp(limit, 100)
    output = _git(
        root,
        [
            "log",
            "-n",
            str(limit),
            "--date=iso-strict",
            f"--pretty=format:{_COMMIT_FIELDS}",
        ],
        timeout=timeout,
    )
    commits = []
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = line.split("\x1f")
        if len(fields) != 6:
            continue
        commits.append(
            {
                "commit": fields[0],
                "author": fields[1],
                "date": fields[3],
                "subject": fields[5],
            }
        )
    total = int(_git(root, ["rev-list", "--count", "HEAD"], timeout=timeout).strip() or "0")
    return commits, total


def stage(
    root: Path,
    paths: list[str] | None = None,
    all: bool = False,
    *,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Stage files into the index and report the resulting status.

    Requires either an explicit ``paths`` list or ``all=True`` (stage every
    change in the repository, including deletions of tracked files).
    """
    validated = [validate_relative_path(path) for path in (paths or [])]
    if not validated and not all:
        raise GitError("Provide paths to stage, or set all=True.")
    args = ["add"]
    if all:
        args.append("-A")
    else:
        args.extend(["--", *validated])
    _git(root, args, timeout=timeout)
    return status(root, limit=1000, timeout=timeout)


def commit(
    root: Path,
    message: str,
    *,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Commit the staged changes with ``message``.

    Refuses to commit when nothing is staged. Returns the new commit's
    summary; unstaged and untracked changes are left untouched.
    """
    message = str(message)
    if not message.strip():
        raise GitError("Commit message must not be empty.")
    returncode, _, _ = _run_git(
        root, ["diff", "--cached", "--quiet"], timeout=timeout
    )
    if returncode == 0:
        raise GitError("No staged changes; stage files first with git_stage.")
    _git(root, ["commit", "-m", message], timeout=timeout)
    return commit_summary(root, revision="HEAD", timeout=timeout)


def restore(
    root: Path,
    paths: list[str],
    *,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Discard worktree changes for ``paths`` and report the resulting status.

    Write-side counterpart of ``stage``: restores each path to its staged
    (index) version via ``git checkout -- <paths>``. Staged changes stay in
    the index and untracked files are untouched.
    """
    validated = [validate_relative_path(path) for path in (paths or [])]
    if not validated:
        raise GitError("Provide paths to restore.")
    _git(root, ["checkout", "--", *validated], timeout=timeout)
    return status(root, limit=1000, timeout=timeout)


def checkout(
    root: Path,
    ref: str,
    create: bool = False,
    *,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Switch branches: ``ref`` must exist unless ``create`` is set.

    Returns the new current branch and its HEAD commit. The filesystem
    watcher reconciles the index with the new worktree contents.
    """
    ref = str(ref).strip()
    if not ref or ref.startswith("-"):
        raise GitError(f"Invalid branch or revision: {ref!r}")
    if create:
        _git(root, ["switch", "-c", ref], timeout=timeout)
    else:
        validate_ref(root, ref, timeout=timeout)
        _git(root, ["switch", ref], timeout=timeout)
    head = _git(root, ["rev-parse", "HEAD"], timeout=timeout).strip()
    return {"branch": ref, "commit": head}