"""Read-only git intelligence queries over a project's repository.

Every query runs the ``git`` binary in a subprocess constrained to the
project root. Only a fixed set of read-only subcommands is ever invoked
and user-supplied refs and paths are validated before use, so no
arbitrary git arguments or shell strings can reach the process.
"""

from __future__ import annotations

import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_TIMEOUT = 30
DEFAULT_MAX_OUTPUT_CHARS = 20000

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
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> tuple[str, bool]:
    """Run a git command and return ``(stdout, truncated)`` on success."""
    returncode, stdout, stderr = _run_git(root, args, timeout=timeout)
    if returncode != 0:
        raise GitError(stderr or f"git exited with status {returncode}")
    truncated = len(stdout) > max_output_chars
    return stdout[:max_output_chars], truncated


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




def status(
    root: Path,
    *,
    untracked: bool = True,
    limit: int = 200,
    timeout: int = DEFAULT_TIMEOUT,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> dict:
    """Working-tree status: branch, upstream tracking and changed files."""
    args = ["status", "--porcelain=v1", "--branch"]
    if not untracked:
        args.append("--untracked-files=no")
    output, truncated = _git(
        root, args, timeout=timeout, max_output_chars=max_output_chars
    )
    branch = None
    upstream = None
    ahead = None
    behind = None
    files: list[dict] = []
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
                if "ahead" in counts:
                    ahead = int(re.search(r"ahead (\d+)", counts).group(1))
                if "behind" in counts:
                    behind = int(re.search(r"behind (\d+)", counts).group(1))
        elif line and not line.startswith("\t"):
            code = line[:2].replace("\t", " ")
            rest = line[3:]
            old_path = None
            if " -> " in rest:
                old_path, rest = rest.rsplit(" -> ", 1)
            if len(rest) >= 2 and rest.startswith('"') and rest.endswith('"'):
                rest = rest[1:-1]
            files.append({"status": code, "path": rest, "old_path": old_path})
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
        "files": files[:limit],
        "truncated": truncated or len(files) > limit,
    }


def diff(
    root: Path,
    *,
    file_path: str | None = None,
    staged: bool = False,
    base: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> dict:
    """Unified diff of the worktree, the index, or against a revision."""
    if staged and base:
        raise GitError("base and staged are mutually exclusive.")
    args = ["diff", "-U3", "--no-color"]
    if staged:
        args.append("--staged")
    elif base:
        args.append(validate_ref(root, base, timeout=timeout))
    if file_path:
        args.extend(["--", validate_relative_path(file_path)])
    output, truncated = _git(
        root, args, timeout=timeout, max_output_chars=max_output_chars
    )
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
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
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
    if file_path:
        args.extend(["--", validate_relative_path(file_path)])
    output, truncated = _git(
        root, args, timeout=timeout, max_output_chars=max_output_chars
    )
    commits = _parse_commit_lines(output)
    return {
        "commits": commits,
        "count": len(commits),
        "requested": n,
        "truncated": truncated,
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
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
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
    output, truncated = _git(
        root, args, timeout=timeout, max_output_chars=max_output_chars
    )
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
        "runs": runs[:limit],
        "truncated": truncated or len(runs) > limit,
    }


def changed_files(
    root: Path,
    *,
    base: str,
    head: str | None = None,
    limit: int = 500,
    timeout: int = DEFAULT_TIMEOUT,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> dict:
    """Files changed between two revisions, or a revision and the worktree."""
    base = validate_ref(root, base, timeout=timeout)
    args = ["diff", "--name-status", "-M", "--no-color"]
    if head:
        head = validate_ref(root, head, timeout=timeout)
        args.extend([base, head])
    else:
        args.append(base)
    output, truncated = _git(
        root, args, timeout=timeout, max_output_chars=max_output_chars
    )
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
        "files": entries[:limit],
        "count": len(entries),
        "truncated": truncated or len(entries) > limit,
    }


def commit_summary(
    root: Path,
    *,
    revision: str = "HEAD",
    max_files: int = 100,
    timeout: int = DEFAULT_TIMEOUT,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> dict:
    """A single commit: metadata, message and per-file change statistics."""
    revision = validate_ref(root, revision, timeout=timeout)
    meta, meta_truncated = _git(
        root,
        [
            "show",
            "-s",
            "--date=iso-strict",
            "--pretty=format:%H%x1f%an%x1f%ae%x1f%ad%x1f%s%x1f%b",
            revision,
        ],
        timeout=timeout,
        max_output_chars=max_output_chars,
    )
    fields = meta.split("\x1f")
    if len(fields) < 6:
        raise GitError("Unexpected git show output.")
    body = fields[5]
    if body.endswith("\n"):
        body = body[:-1]
    out, _ = _git(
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
        max_output_chars=max_output_chars,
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
        "files": files[:max_files],
        "truncated": meta_truncated or len(files) > max_files,
    }


def branch_context(
    root: Path,
    *,
    limit: int = 20,
    timeout: int = DEFAULT_TIMEOUT,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> dict:
    """Current branch, upstream tracking, all branches and recent commits."""
    output, _ = _git(root, ["branch", "--show-current"], timeout=timeout)
    current = output.strip() or None
    branches_out, _ = _git(
        root,
        [
            "for-each-ref",
            "refs/heads",
            "--sort=-committerdate",
            f"--format={_BRANCH_FIELDS}",
        ],
        timeout=timeout,
        max_output_chars=max_output_chars,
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
    commits, truncated = _recent_commits(
        root, limit=limit, timeout=timeout, max_output_chars=max_output_chars
    )
    return {
        "branch": current,
        "upstream": upstream,
        "ahead": ahead,
        "behind": behind,
        "branches": branches,
        "recent_commits": commits,
        "truncated": truncated,
    }


def _recent_commits(
    root: Path, *, limit: int, timeout: int, max_output_chars: int
) -> tuple[list[dict], bool]:
    limit = _clamp(limit, 100)
    output, truncated = _git(
        root,
        [
            "log",
            "-n",
            str(limit),
            "--date=iso-strict",
            f"--pretty=format:{_COMMIT_FIELDS}",
        ],
        timeout=timeout,
        max_output_chars=max_output_chars,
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
    return commits, truncated