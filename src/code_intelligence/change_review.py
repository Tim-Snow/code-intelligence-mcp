"""Deterministic change-impact review over a git changeset.

Combines the changed-file listing and unified diff of a changeset with the
lexical index to scope a code review: for every indexed code definition a
changed line range touches, the module composes a bounded digest of the
symbol's transitive dependents (impact) and its direct call sites
(callers). The same changeset matching feeds :func:`affected_tests`, which
maps a changeset to the test files that transitively exercise the changed
symbols via the edge graph. ``git.py`` stays the read-only git query layer
and ``navigation`` stays the lexical query layer; this module only composes
them. Everything is read-only and needs no external service.
"""

from __future__ import annotations

import re
from pathlib import Path

from code_intelligence.chunking.docs import DOC_CHUNK_KINDS
from code_intelligence.git import DEFAULT_TIMEOUT, _git, changed_files
from code_intelligence.navigation import callers, impact, references_in
from code_intelligence.retrieval.hybrid import is_test_chunk
from code_intelligence.storage.lexical import LexicalStore

#: Ceiling on the file listing carried in the report.
_FILE_LIST_LIMIT = 200
#: Ceiling on the number of changed symbols digested per call.
_SYMBOL_LIMIT = 100
#: Per-symbol section bounds, kept small like the investigate_symbol report;
#: the dedicated impact/callers tools remain available for deeper queries.
_IMPACT_NODE_LIMIT = 20
_CALLER_SITE_LIMIT = 50
#: Bounds for the affected_tests mapping walk: the transitive impact walk per
#: changed symbol and the direct call/reference site scan feeding it.
_TEST_IMPACT_LIMIT = 100
_TEST_DIRECT_LIMIT = 200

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


def _changed_definitions(
    store: LexicalStore,
    project: str,
    root: Path,
    *,
    base: str,
    head: str | None,
    timeout: int,
) -> tuple[dict, list[tuple]]:
    """Changed files and the indexed definitions their hunks touch.

    Shared by :func:`review` and :func:`affected_tests`. Lists the files
    changed between ``base`` and ``head`` (or the worktree when ``head`` is
    None), runs a ``git diff -U0`` and matches each changed file's new-side
    line ranges against the indexed code definitions of that file. Returns
    the changeset listing and the deduplicated, deterministic list of
    touched definitions ``[(file_path, symbol_name, symbol_kind, start,
    end)]`` sorted by file and start line. Deleted files carry no
    new-side definitions and contribute nothing.
    """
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
    return listing, sorted(candidates)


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
    listing, unique = _changed_definitions(
        store, project, root, base=base, head=head, timeout=timeout
    )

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


def affected_tests(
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
    """Map a changeset to the test files that exercise its changed symbols.

    Uses the same changed-definition matching as :func:`review`, then, for
    every touched changed symbol (``max_symbols`` (1 to 100) caps the seeds
    and sets ``truncated`` when more existed), follows incoming call edges
    transitively (the same name-based, ambiguous-aware walk as ``impact``,
    bounded by ``max_depth`` (1 to 10) and the node limit) plus its direct
    call and reference sites, and keeps every reached file that matches the
    ``is_test_chunk`` test-file convention. Changed test files are always
    included, even when their hunks touched no indexed definition or the
    file is deleted; ``exists`` reflects the file on disk, so deleted test
    files are listed but not runnable. Coupling is name-based: a test file
    that only reaches the change through imports, without any call or
    reference edge naming the symbol, is not reported, and the impact walk
    needs attributed caller symbols like ``impact``. Returns ``{base, head,
    counts, truncated, files_truncated, files, test_files}`` with each test
    file as ``{file_path, changed, exists, symbols}`` (``symbols``: the
    changed symbol names that reach it). The file listing is capped at 200
    entries with ``files_truncated``, like :func:`review`.
    """
    max_symbols = max(1, min(int(max_symbols), _SYMBOL_LIMIT))
    max_depth = max(1, min(int(max_depth), 10))
    listing, unique = _changed_definitions(
        store, project, root, base=base, head=head, timeout=timeout
    )

    changed_paths = {entry["path"] for entry in listing["files"]}
    seeds = sorted({(path, name) for path, name, *_rest in unique})
    truncated = len(seeds) > max_symbols
    digested = seeds[:max_symbols]

    mapping: dict[str, set[str]] = {}

    def add_test_file(file_path: str, symbol_name: str) -> None:
        if not is_test_chunk(file_path):
            return
        mapping.setdefault(file_path, set()).add(symbol_name)

    # Changed test files are affected by definition, even when their hunks
    # touched no indexed definition or the file is deleted.
    for path in sorted(changed_paths):
        if is_test_chunk(path):
            mapping.setdefault(path, set())

    for file_path, name in digested:
        add_test_file(file_path, name)
        impact_result = impact(
            store, project, name, max_depth=max_depth, limit=_TEST_IMPACT_LIMIT
        )
        truncated = truncated or impact_result["truncated"]
        for node in impact_result["nodes"]:
            for reached_file in node["files"]:
                add_test_file(reached_file, name)
        call_rows = callers(store, project, name, limit=_TEST_DIRECT_LIMIT)
        reference_rows = references_in(store, project, name, limit=_TEST_DIRECT_LIMIT)
        truncated = (
            truncated
            or len(call_rows) >= _TEST_DIRECT_LIMIT
            or len(reference_rows) >= _TEST_DIRECT_LIMIT
        )
        for row in (*call_rows, *reference_rows):
            add_test_file(row["src_file"], name)

    test_files = [
        {
            "file_path": path,
            "changed": path in changed_paths,
            "exists": (root / path).is_file(),
            "symbols": sorted(symbols),
        }
        for path, symbols in sorted(mapping.items())
    ]
    files = listing["files"][:_FILE_LIST_LIMIT]
    return {
        "base": listing["base"],
        "head": listing["head"],
        "counts": {
            "files": listing["total"],
            "changed_symbols": len(unique),
            "digested_symbols": len(digested),
            "test_files": len(test_files),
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
        "test_files": test_files,
    }