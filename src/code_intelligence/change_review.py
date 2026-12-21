"""Deterministic change-impact review over a git changeset.

Combines the changed-file listing and unified diff of a changeset with the
lexical index to scope a code review: for every indexed code definition a
changed line range touches, the module composes a bounded digest of the
symbol's transitive dependents (impact) and its direct call sites
(callers). ``git.py`` stays the read-only git query layer and
``navigation`` stays the lexical query layer; this module only composes
them. Everything is read-only and needs no external service.
"""

from __future__ import annotations

import re
from pathlib import Path

from code_intelligence.chunking.docs import DOC_CHUNK_KINDS
from code_intelligence.git import DEFAULT_TIMEOUT, _git, changed_files
from code_intelligence.navigation import callers, impact
from code_intelligence.storage.lexical import LexicalStore

#: Ceiling on the file listing carried in the report.
_FILE_LIST_LIMIT = 200
#: Ceiling on the number of changed symbols digested per call.
_SYMBOL_LIMIT = 100
#: Per-symbol section bounds, kept small like the investigate_symbol report;
#: the dedicated impact/callers tools remain available for deeper queries.
_IMPACT_NODE_LIMIT = 20
_CALLER_SITE_LIMIT = 50

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def changed_line_ranges(output: str) -> dict[str, list[tuple[int, int]]]:
    """Parse a unified diff into new-side changed line ranges per file.

    Each hunk header ``@@ -a,b +c,d @@`` yields the new-side range
    ``[c, c + d - 1]``; a hunk with ``d == 0`` is a pure deletion and
    carries no new-side lines. ``+++``-prefixed lines inside a hunk body
    (an added line whose text starts with ``++ ``) are ignored, so only
    file markers outside a hunk are treated as path headers.
    """
    ranges: dict[str, list[tuple[int, int]]] = {}
    current: str | None = None
    in_hunk = False
    for line in output.splitlines():
        if line.startswith("diff --git "):
            current = None
            in_hunk = False
            continue
        if not in_hunk and line.startswith("+++ "):
            target = line[4:].strip()
            # `/dev/null` (a deleted file) carries no new-side content.
            current = target[2:] if target.startswith("b/") else None
            if current:
                ranges.setdefault(current, [])
            continue
        if line.startswith("@@"):
            in_hunk = True
            match = _HUNK_RE.match(line)
            if match and current is not None:
                start = int(match.group(1))
                count = int(match.group(2)) if match.group(2) is not None else 1
                if count > 0:
                    ranges[current].append((start, start + count - 1))
    return {path: spans for path, spans in ranges.items() if spans}


def _digest(
    store: LexicalStore,
    project: str,
    definition: tuple,
    max_depth: int,
) -> dict:
    """Bounded impact-and-callers digest for one changed definition."""
    file_path, name, kind, start, end = definition
    impact_result = impact(
        store, project, name, max_depth=max_depth, limit=_IMPACT_NODE_LIMIT
    )
    call_rows = callers(store, project, name, limit=_CALLER_SITE_LIMIT)
    return {
        "file_path": file_path,
        "symbol_name": name,
        "symbol_kind": kind,
        "start_line": start,
        "end_line": end,
        "impact": {
            "count": impact_result["count"],
            "truncated": impact_result["truncated"],
            "ambiguous": impact_result["ambiguous"],
            "nodes": impact_result["nodes"],
        },
        "callers": {
            "count": len(call_rows),
            "truncated": len(call_rows) >= _CALLER_SITE_LIMIT,
            "files": sorted({row["src_file"] for row in call_rows}),
        },
    }


def review(
    store: LexicalStore,
    project: str,
    root: Path,
    *,
    base: str,
    head: str | None = None,
    max_symbols: int = 20,
    max_depth: int = 2,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Per-changed-symbol review digest for a changeset.

    Lists the files changed between ``base`` and ``head`` (or the worktree
    when ``head`` is None), then matches each changed file's new-side diff
    line ranges against the indexed code definitions of that file. Every
    definition a changed line range touches is digested with its transitive
    dependents (``impact``, name-based and ambiguous-aware) and its direct
    call sites (collapsed to the calling files). Deleted files carry no
    reviewable new-side definitions and are listed but not digested; files
    with no indexed definitions are listed only. ``max_symbols`` (1 to 100)
    caps the digested definitions and sets ``truncated`` when more
    candidates existed; ``max_depth`` (1 to 10) bounds the impact walk. The
    file listing is capped at 200 entries with ``files_truncated``.
    """
    max_symbols = max(1, min(int(max_symbols), _SYMBOL_LIMIT))
    max_depth = max(1, min(int(max_depth), 10))
    listing = changed_files(
        root, base=base, head=head, limit=_FILE_LIST_LIMIT, timeout=timeout
    )
    diff_args = ["diff", "-U0", "--no-color", "-M", listing["base"]]
    if listing["head"]:
        diff_args.append(listing["head"])
    ranges = changed_line_ranges(_git(root, diff_args, timeout=timeout))

    candidates: set[tuple] = set()
    for entry in listing["files"]:
        if entry["status"] == "D":
            # A deleted file has no new-side definitions to review.
            continue
        spans = ranges.get(entry["path"])
        if not spans:
            continue
        for row in store.symbols_in_file(project, entry["path"]):
            if row["symbol_kind"] in DOC_CHUNK_KINDS:
                continue
            if row["start_line"] is None or row["end_line"] is None:
                continue
            start, end = int(row["start_line"]), int(row["end_line"])
            if any(s <= end and start <= e for s, e in spans):
                candidates.add(
                    (entry["path"], row["symbol_name"], row["symbol_kind"], start, end)
                )

    # Deduplicate (one definition can overlap several hunks) and keep a
    # deterministic order: by file, then by definition start line.
    unique = sorted(candidates)
    truncated = len(unique) > max_symbols
    digest = [
        _digest(store, project, definition, max_depth)
        for definition in unique[:max_symbols]
    ]
    files = listing["files"][:_FILE_LIST_LIMIT]
    return {
        "base": listing["base"],
        "head": listing["head"],
        "counts": {
            "files": listing["total"],
            "candidates": len(unique),
            "changed_symbols": len(digest),
        },
        "truncated": truncated,
        "files_truncated": listing["total"] > len(files),
        "files": [
            {
                "path": entry["path"],
                "status": entry["status_code"],
                "old_path": entry["old_path"],
            }
            for entry in files
        ],
        "changed_symbols": digest,
    }