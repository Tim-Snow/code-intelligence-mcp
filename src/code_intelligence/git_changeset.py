"""Deterministic Conventional Commits heuristics over a git changeset.

Holds the change classification, type/scope resolution and changeset
parsing that back ``commit_message``; ``git.py`` stays focused on the
read-only query layer. ``commit_message.py`` builds the LLM drafting
layer on top of this module.
"""

from __future__ import annotations

import posixpath
import re
from pathlib import Path

from code_intelligence.discovery import LANGUAGES
from code_intelligence.git import (
    DEFAULT_TIMEOUT,
    GitError,
    _clamp,
    _git,
    validate_ref,
)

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
    doc_suffix = name.endswith(_DOC_SUFFIXES)
    doc_name = name.split(".", 1)[0] in _DOC_NAMES and (
        "." not in name or doc_suffix or name.endswith(".txt")
    )
    if doc_suffix or doc_name:
        return "docs"
    parent = path.lower().rsplit("/", 1)[0].rsplit("/", 1)[-1] if "/" in path else ""
    # A doc/ or docs/ directory only marks non-code files as documentation;
    # code files under it (docs/conf.py, code samples) keep their category.
    if parent in ("doc", "docs"):
        suffix = posixpath.splitext(name)[1]
        if "." not in name or suffix not in LANGUAGES:
            return "docs"
    if (
        name in _CONFIG_FILES
        or name.startswith("requirements")
        or name.endswith((".yml", ".yaml", ".toml", ".ini", ".cfg", ".lock"))
        or name.startswith(".")
    ):
        return "config"
    return "source"


_CATEGORY_PRIORITY = ("test", "docs", "ci", "build", "config")
_TYPE_BY_CATEGORY = {
    "test": "test",
    "docs": "docs",
    "ci": "ci",
    "build": "build",
    "config": "chore",
}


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
    # Without source files, the majority of the remaining categories decides
    # the type; ties keep the behavioural-first precedence order.
    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry["category"]] = counts.get(entry["category"], 0) + 1
    category = max(_CATEGORY_PRIORITY, key=lambda c: counts.get(c, 0))
    return _TYPE_BY_CATEGORY[category]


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
    source is fix, deleted or renamed source is refactor; when no source
    files changed, the majority of test, doc, CI, build and config files
    maps to test, docs, ci, build and chore, with ties broken
    test-first), the scope from the files' common directory, and the
    description from the per-file actions. The result is deterministic
    and needs no external service.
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
