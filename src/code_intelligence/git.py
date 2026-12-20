"""Read-only git intelligence queries over a project's repository.

Every query runs the ``git`` binary in a subprocess constrained to the
project root. Only a fixed set of read-only subcommands is ever invoked
and user-supplied refs and paths are validated before use, so no
arbitrary git arguments or shell strings can reach the process.
"""

from __future__ import annotations

import os
import posixpath
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_TIMEOUT = 30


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
    if upstream is not None:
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
    timeout: int = DEFAULT_TIMEOUT,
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
    output = _git(root, args, timeout=timeout)
    return {
        "staged": staged,
        "base": base,
        "path": validate_relative_path(file_path) if file_path else None,
        "diff": output,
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


_ACTION_VERBS = {
    "A": "add",
    "M": "update",
    "D": "remove",
    "R": "rename",
    "C": "copy",
    "T": "update",
}

_TEST_PATH = re.compile(
    r"(^|/)(tests?|__tests__)/|(^|/)test_|[._](test|spec)\.|Tests?\.java"
)
_CI_PATH = re.compile(
    r"(^|/)\.github/workflows/|(^|/)\.circleci/|(^|/)\.gitlab/"
    r"|^\.gitlab-ci\.(yml|yaml)$|^Jenkinsfile$|(^|/)azure-pipelines\.(yml|yaml)$"
)
_DOC_SUFFIXES = (".md", ".rst")
_DOC_NAMES = {
    "readme",
    "changelog",
    "contributing",
    "license",
    "authors",
    "code_of_conduct",
}
_BUILD_FILES = {
    "build.gradle",
    "build.gradle.kts",
    "cmakelists.txt",
    "docker-compose.yml",
    "docker-compose.yaml",
    "dockerfile",
    "justfile",
    "makefile",
    "settings.gradle",
    "settings.gradle.kts",
}
_CONFIG_FILES = {
    "cargo.lock",
    "cargo.toml",
    "composer.json",
    "composer.lock",
    "go.mod",
    "go.sum",
    "mypy.ini",
    "package-lock.json",
    "package.json",
    "pnpm-lock.yaml",
    "pom.xml",
    "procfile",
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "tox.ini",
    "yarn.lock",
}
_GENERIC_SCOPES = {
    "app",
    "apps",
    "assets",
    "bin",
    "common",
    "core",
    "doc",
    "docs",
    "include",
    "internal",
    "lib",
    "libs",
    "main",
    "pkg",
    "packages",
    "resources",
    "root",
    "source",
    "src",
    "static",
    "test",
    "tests",
}


def _classify_file(path: str) -> str:
    """Map a changed file to the category used to pick the commit type."""
    name = path.rsplit("/", 1)[-1].lower()
    if _TEST_PATH.search(path):
        return "test"
    if _CI_PATH.search(path):
        return "ci"
    if name in _BUILD_FILES:
        return "build"
    parts = path.lower().rsplit("/", 1)
    if (
        name.endswith(_DOC_SUFFIXES)
        or name.split(".", 1)[0] in _DOC_NAMES
        or (len(parts) > 1 and parts[0].rsplit("/", 1)[-1] in ("doc", "docs"))
    ):
        return "docs"
    if (
        name in _CONFIG_FILES
        or name.startswith("requirements")
        or name.endswith((".yml", ".yaml", ".toml", ".ini", ".cfg", ".lock"))
        or name.startswith(".")
    ):
        return "config"
    return "source"


def _resolve_type(entries: list[dict]) -> str:
    """Pick the conventional commit type from the changed files."""
    categories = {entry["category"] for entry in entries}
    if "source" in categories:
        actions = {
            entry["action"] for entry in entries if entry["category"] == "source"
        }
        if "add" in actions:
            return "feat"
        if "update" in actions:
            return "fix"
        return "refactor"
    for category, commit_type in (
        ("test", "test"),
        ("docs", "docs"),
        ("ci", "ci"),
        ("build", "build"),
        ("config", "chore"),
    ):
        if category in categories:
            return commit_type
    return "chore"


def _resolve_scope(entries: list[dict]) -> str | None:
    """Use the changed files' common directory as the scope, when meaningful."""
    common = posixpath.commonpath([entry["path"] for entry in entries])
    if common in {entry["path"] for entry in entries}:
        common = posixpath.dirname(common)
    if not common:
        return None
    name = common.rsplit("/", 1)[-1]
    if name.lower() in _GENERIC_SCOPES:
        return None
    return name


def _entry_phrase(entry: dict) -> str:
    if entry["action"] == "rename" and entry["old_path"]:
        return f"rename {entry['old_path']} to {entry['path']}"
    return f"{entry['action']} {entry['path']}"


def _join_and(phrases: list[str]) -> str:
    if len(phrases) == 1:
        return phrases[0]
    if len(phrases) == 2:
        return f"{phrases[0]} and {phrases[1]}"
    return ", ".join(phrases[:-1]) + f", and {phrases[-1]}"


def _description(entries: list[dict]) -> str:
    """Build the description part of the subject line from the actions."""
    verbs = {entry["action"] for entry in entries}
    if len(entries) > 3:
        if len(verbs) == 1:
            return f"{next(iter(verbs))} {len(entries)} files"
        counts: dict[str, int] = {}
        for entry in entries:
            counts[entry["action"]] = counts.get(entry["action"], 0) + 1
        return _join_and(
            [
                f"{verb} {count} {'file' if count == 1 else 'files'}"
                for verb, count in counts.items()
            ]
        )
    return _join_and([_entry_phrase(entry) for entry in entries])


def _parse_changeset(output: str) -> list[dict]:
    """Parse `git diff --name-status` output into per-file change entries."""
    entries = []
    for line in output.splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        code = parts[0][0]
        action = _ACTION_VERBS.get(code)
        if action is None:
            continue
        entries.append(
            {
                "action": action,
                "status": code,
                "path": parts[-1],
                "old_path": (
                    parts[-2] if code in ("R", "C") and len(parts) >= 3 else None
                ),
                "category": _classify_file(parts[-1]),
            }
        )
    return entries


def commit_message(
    root: Path,
    *,
    staged: bool = True,
    base: str | None = None,
    limit: int = 50,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Generate a Conventional Commits message from a changeset.

    Summarizes the index (staged changes) by default, the worktree when
    ``staged`` is False, or the diff against ``base`` when that is given.
    The type comes from what changed (added source is feat, modified
    source is fix, deleted or renamed source is refactor; test, doc, CI,
    build and config files map to test, docs, ci, build and chore), the
    scope from the files' common directory, and the description from the
    per-file actions. The result is deterministic and needs no external
    service.
    """
    if staged and base is not None:
        raise GitError("staged and base are mutually exclusive.")
    if base is not None:
        base = validate_ref(root, base, timeout=timeout)
        args = ["diff", "--name-status", "-M", base]
    else:
        args = ["diff", "--name-status", "-M"]
        if staged:
            args.insert(1, "--cached")
    output = _git(root, args, timeout=timeout)
    entries = _parse_changeset(output)
    if not entries:
        if staged:
            raise GitError(
                "No staged changes to summarize. Stage files first, or call "
                "with staged=False or a base revision."
            )
        if base is not None:
            raise GitError(f"No changes against {base}.")
        raise GitError(
            "No unstaged changes to summarize. Modify files first, or call "
            "with a base revision."
        )
    ctype = _resolve_type(entries)
    scope = _resolve_scope(entries)
    prefix = f"{ctype}({scope})" if scope else ctype
    description = _description(entries)
    subject = f"{prefix}: {description}"
    if len(subject) > 72:
        actions = {entry["action"] for entry in entries}
        if len(actions) == 1:
            description = f"{next(iter(actions))} {len(entries)} files"
        else:
            description = f"change {len(entries)} files"
        subject = f"{prefix}: {description}"
    limit = _clamp(limit, 500)
    listed = entries[:limit]
    body = ""
    if len(entries) > 1:
        body = "\n".join(f"- {_entry_phrase(entry)}" for entry in listed)
    message = f"{subject}\n\n{body}" if body else subject
    return {
        "type": ctype,
        "scope": scope,
        "subject": subject,
        "body": body,
        "message": message,
        "files": [
            {
                "action": entry["action"],
                "status": entry["status"],
                "path": entry["path"],
                "old_path": entry["old_path"],
            }
            for entry in listed
        ],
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