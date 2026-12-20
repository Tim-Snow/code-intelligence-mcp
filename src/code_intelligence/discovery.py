"""Discover indexable source files under a project root.

A file is indexable when it has a known language extension, is under the
maximum size and sits outside the excluded directories. When the root is
inside a git repository, git's ignore rules apply as well: untracked files
matching a ``.gitignore`` pattern (or ``.git/info/exclude`` / global
excludes) are skipped, while tracked files are always indexed because git
keeps tracking them. Roots outside a repository fall back to the
excluded-dirs list only.
"""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path


# Source-code languages indexed as AST chunks.
LANGUAGES = {
    ".ts": "typescript",
    ".tsx": "tsx",
    ".mts": "typescript",
    ".cts": "typescript",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".py": "python",
    ".pyi": "python",
}

# Documentation and configuration languages indexed as structured text chunks.
DOC_LANGUAGES = {
    ".md": "markdown",
    ".mdx": "mdx",
    ".txt": "text",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
}

# Languages whose chunks are documentation or configuration, not source code.
DOC_LANGUAGE_SET = frozenset(DOC_LANGUAGES.values())

# Every language the server is willing to index.
ALL_LANGUAGES = {**LANGUAGES, **DOC_LANGUAGES}

EXCLUDED_DIRS = {
    ".git",
    ".gradle",
    ".idea",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "eval",
    "evaluation",
    "node_modules",
    "target",
    "vendor",
}

MAX_FILE_SIZE = 2 * 1024 * 1024  # 2 MB


@dataclass
class SourceFile:
    path: Path
    relative_path: str
    language: str
    size: int


def validate_excluded_dirs(raw) -> frozenset[str]:
    """Validate a project's optional ``excluded_dirs`` configuration."""
    if raw is None:
        return frozenset()
    if not isinstance(raw, (list, tuple)) or not all(
        isinstance(entry, str) for entry in raw
    ):
        raise ValueError("'excluded_dirs' must be a list of directory names")
    names = set()
    for entry in raw:
        name = entry.strip()
        if not name or name in {".", ".."} or "/" in name or "\\" in name:
            raise ValueError(
                f"Invalid 'excluded_dirs' entry: {entry!r} "
                "(expected a plain directory name)"
            )
        names.add(name)
    return frozenset(names)


# Timeout (seconds) for git lookups used for .gitignore filtering.
_GIT_TIMEOUT = 10


def _run_git(root: Path, args: list[str]) -> tuple[int, bytes] | None:
    """Run git with ``root`` as working directory; return (returncode, stdout).

    Returns ``None`` when git cannot be run (missing binary, timeout, or the
    directory is not inside a repository) so callers can fall back to no
    ignore filtering.
    """
    env = dict(os.environ)
    env.update({"GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"})
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(root),
            env=env,
            capture_output=True,
            timeout=_GIT_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.returncode, proc.stdout


@dataclass(frozen=True)
class _GitIgnoreFilter:
    """Files that the git repository rooted at ``toplevel`` does not ignore.

    Mirrors git's own semantics: tracked files plus untracked files that
    match no ignore pattern. A tracked file matching a pattern is kept,
    because git keeps tracking it.
    """

    toplevel: Path
    paths: frozenset[str]

    def keeps(self, path: Path) -> bool:
        try:
            relative = path.relative_to(self.toplevel)
        except ValueError:
            # Outside the repository; let the other filters decide.
            return True
        parts = relative.parts
        while parts:
            # A prefix hit also covers directory entries, e.g. a nested
            # repository listed as a single path by ``git ls-files``.
            if "/".join(parts) in self.paths:
                return True
            parts = parts[:-1]
        return False


def _git_ignore_filter(project_root: Path) -> _GitIgnoreFilter | None:
    """Build a .gitignore filter for ``project_root``.

    Returns ``None`` when the root is not inside a git repository (or git
    fails), in which case discovery falls back to excluded-dirs filtering
    only.
    """
    toplevel = _run_git(project_root, ["rev-parse", "--show-toplevel"])
    if toplevel is None or toplevel[0] != 0:
        return None
    toplevel_path = Path(toplevel[1].decode("utf-8", errors="replace").strip())
    # List from the toplevel: run from a subdirectory, ``ls-files`` scopes
    # the output to that directory and prints cwd-relative paths.
    listed = _run_git(
        toplevel_path,
        ["ls-files", "--cached", "--others", "--exclude-standard", "-z"],
    )
    if listed is None or listed[0] != 0:
        return None
    paths = frozenset(
        entry.decode("utf-8", errors="replace")
        for entry in listed[1].split(b"\0")
        if entry
    )
    return _GitIgnoreFilter(toplevel_path, paths)


def _git_ignored(project_root: Path, path: Path) -> bool:
    """True if ``path`` is untracked and matches git's ignore rules."""
    result = _run_git(project_root, ["check-ignore", "-q", "--", str(path)])
    if result is None:
        return False
    returncode, _ = result
    # 0 = ignored, 1 = not ignored. Any other code (not a repository, git
    # missing) falls back to treating the file as indexable.
    return returncode == 0


def discover_file(
    project_root: Path,
    path: Path,
    excluded_dirs: frozenset[str] = frozenset(),
) -> SourceFile | None:
    project_root = project_root.resolve()
    path = path.absolute()

    try:
        relative = path.relative_to(project_root)
    except ValueError:
        return None

    if not path.is_file() or path.is_symlink():
        return None

    if any(part in EXCLUDED_DIRS | excluded_dirs for part in relative.parts[:-1]):
        return None

    language = ALL_LANGUAGES.get(path.suffix.lower())
    if language is None:
        return None

    if _git_ignored(project_root, path):
        return None

    size = path.stat().st_size
    if size > MAX_FILE_SIZE:
        return None

    return SourceFile(
        path=path,
        relative_path=relative.as_posix(),
        language=language,
        size=size,
    )


def discover_files(
    project_root: Path,
    excluded_dirs: frozenset[str] = frozenset(),
) -> list[SourceFile]:
    project_root = project_root.resolve()

    if not project_root.is_dir():
        raise RuntimeError(f"Project directory does not exist: {project_root}")

    files = []
    git_filter = _git_ignore_filter(project_root)

    for path in project_root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue

        relative = path.relative_to(project_root)

        if any(part in EXCLUDED_DIRS | excluded_dirs for part in relative.parts[:-1]):
            continue

        if git_filter is not None and not git_filter.keeps(path):
            continue

        language = ALL_LANGUAGES.get(path.suffix.lower())

        if language is None:
            continue

        size = path.stat().st_size

        if size > MAX_FILE_SIZE:
            continue

        files.append(
            SourceFile(
                path=path,
                relative_path=relative.as_posix(),
                language=language,
                size=size,
            )
        )

    return sorted(files, key=lambda f: f.relative_path)
