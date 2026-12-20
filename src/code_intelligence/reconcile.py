"""Bring one project's Qdrant and SQLite indexes in line with its sources.

Shared by server startup and manual indexing. The caller must hold the
project's exclusive lock (see ``locking.project_lock``).
"""

import hashlib
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from code_intelligence.discovery import discover_files
from code_intelligence.indexing import index_file, remove_file, update_file_edges
from code_intelligence.storage.lexical import EXTRACTION_VERSION
from code_intelligence.storage.manifest import (
    compare_files,
    load_manifest,
    save_manifest,
)
from code_intelligence.storage.metadata import save_index_metadata


logger = logging.getLogger("code-intelligence.reconcile")

MANIFEST_FILENAME = "file_manifest.json"


class IndexingStopped(Exception):
    """Raised when reconciliation is asked to stop before it has finished.

    Files already indexed are kept; files not yet reached stay pending in
    ``file_state`` and are repaired by the next reconciliation.
    """


@dataclass
class ConsistencyReport:
    """Differences between the two stores and the source tree."""

    source_files: int
    # Qdrant and SQLite hold different chunks for these files.
    diverged: set[str] = field(default_factory=set)
    # New, modified, or interrupted files whose index needs replacing.
    stale: set[str] = field(default_factory=set)
    # Recorded or indexed files that are no longer source files.
    orphaned: set[str] = field(default_factory=set)
    # Indexed files whose edge extraction has not run yet (e.g. indexes that
    # predate the edge index). Backfilled by ``reconcile_project``.
    missing_edges: set[str] = field(default_factory=set)
    # Indexed files whose edges were extracted before the current schema
    # version (e.g. v1 rows without ``src_symbol``). Re-extracted, not
    # re-embedded.
    stale_edges: set[str] = field(default_factory=set)
    # Indexed files whose chunks carry ids from before the readable id
    # scheme (legacy 64-hex digests). Re-indexed, not merely re-extracted,
    # because the ids live in both stores' payloads.
    legacy_ids: set[str] = field(default_factory=set)

    @property
    def consistent(self) -> bool:
        return not (
            self.diverged
            or self.stale
            or self.orphaned
            or self.missing_edges
            or self.stale_edges
            or self.legacy_ids
        )


def _records(rows) -> dict[str, Counter]:
    """Group (file_path, symbol_id, source) rows into comparable multisets."""
    grouped: dict[str, Counter] = {}
    for file_path, symbol_id, source in rows:
        digest = hashlib.sha256((source or "").encode("utf-8")).digest()
        grouped.setdefault(file_path, Counter())[(symbol_id, digest)] += 1
    return grouped


def check_project(
    project,
    root,
    index_path,
    vector_store,
    lexical_store,
    excluded_dirs: frozenset[str] = frozenset(),
):
    """Compare stores, recorded state and sources without changing them.

    Returns ``(report, files, current_hashes)``.
    """
    files = discover_files(root, excluded_dirs)
    states = lexical_store.file_states(project)
    manifest = load_manifest(Path(index_path) / MANIFEST_FILENAME)
    lexical = _records(lexical_store.file_records(project))
    vector = _records(vector_store.file_records(project))

    # Indexes written before per-file state existed only have a manifest.
    # Do not trust it if both stores are empty (e.g. an interrupted rebuild).
    if not states and not lexical and not vector:
        manifest = {}

    # SQLite state is newer than the manifest: the watcher updates it.
    previous = {**manifest, **states}

    current, changed, deleted, _unchanged = compare_files(root, files, previous)
    diverged = {
        path
        for path in set(lexical) | set(vector)
        if lexical.get(path) != vector.get(path)
    }
    orphaned = (deleted | set(lexical) | set(vector)) - set(current)
    stale = set(changed) | (diverged & set(current))

    # Indexed (has chunk records) and still present in the source tree, but
    # with no edge extraction recorded yet. Excludes files being re-indexed.
    with_edge_state = lexical_store.files_with_edge_state(project)
    missing_edges = (set(lexical) & set(current)) - with_edge_state - stale

    # Indexed files whose edges were extracted before the current schema
    # version: re-extraction is required, re-embedding is not.
    stale_edges = lexical_store.files_below_extraction_version(
        project, EXTRACTION_VERSION
    )
    stale_edges &= set(current) & set(lexical)
    stale_edges -= stale  # stale files are re-indexed fully, edges included

    # Files still carrying ids from before the readable id scheme: legacy
    # 64-hex digests that do not start with the file's relative path. Both
    # stores agree on them, so divergence cannot detect them; they are
    # re-indexed so ``get_file_structure``/``find_symbol`` emit the current
    # ``<path>:<line>:<column>`` ids that ``data_flow``/``get_symbol`` expect.
    legacy_ids = lexical_store.files_with_legacy_symbol_ids(project)
    legacy_ids &= set(current) & set(lexical)
    legacy_ids -= set(changed)  # changed files are re-indexed anyway
    stale |= legacy_ids

    report = ConsistencyReport(
        source_files=len(files),
        diverged=diverged,
        stale=stale,
        orphaned=orphaned,
        missing_edges=missing_edges,
        stale_edges=stale_edges,
        legacy_ids=legacy_ids,
    )
    return report, files, current


def reconcile_project(
    project: str,
    root: Path,
    index_path: Path,
    vector_store,
    lexical_store,
    embedder,
    dimensions: int,
    on_indexed: Callable[[str, int], None] | None = None,
    excluded_dirs: frozenset[str] = frozenset(),
    stop_check: Callable[[], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> ConsistencyReport:
    """Repair the index file by file and persist metadata and manifest.

    ``stop_check`` may raise ``IndexingStopped`` between files to abort an
    in-flight reconciliation; already-indexed files are kept.
    ``on_progress(done, total)`` is called after each repaired file.

    Returns the report describing what was wrong before the repair.
    """
    def stopped():
        if stop_check is not None:
            stop_check()

    index_path = Path(index_path)
    report, files, current = check_project(
        project, root, index_path, vector_store, lexical_store, excluded_dirs
    )

    if report.diverged:
        logger.warning(
            "Qdrant and SQLite disagree for %d file(s) in %s; repairing them",
            len(report.diverged),
            project,
        )
    if report.legacy_ids:
        logger.info(
            "Re-indexing %d file(s) in %s carrying legacy symbol ids",
            len(report.legacy_ids),
            project,
        )

    def index(source_file):
        try:
            count = index_file(
                project=project,
                file_path=source_file.path,
                relative_path=source_file.relative_path,
                language=source_file.language,
                embedder=embedder,
                vector_store=vector_store,
                lexical_store=lexical_store,
            )
        except FileNotFoundError:
            # Deleted after discovery.
            remove_file(
                project, source_file.relative_path, vector_store, lexical_store
            )
            current.pop(source_file.relative_path, None)
            return
        if on_indexed:
            on_indexed(source_file.relative_path, count)

    for relative_path in sorted(report.orphaned):
        stopped()
        remove_file(project, relative_path, vector_store, lexical_store)

    total = len(report.stale)
    done = 0
    for source_file in files:
        if source_file.relative_path in report.stale:
            stopped()
            index(source_file)
            done += 1
            if on_progress is not None:
                on_progress(done, total)

    # Safety net for differences the per-file repair cannot reach, such as
    # points without a usable file path: rebuild the whole project.
    vector_count = vector_store.count()
    lexical_count = lexical_store.count(project)
    if vector_count != lexical_count:
        logger.warning(
            "Index count mismatch for %s (Qdrant=%d, SQLite=%d); "
            "rebuilding project index",
            project,
            vector_count,
            lexical_count,
        )
        (index_path / MANIFEST_FILENAME).unlink(missing_ok=True)
        vector_store.reset()
        lexical_store.delete_project(project)
        for source_file in files:
            if source_file.relative_path in current:
                stopped()
                index(source_file)

    # Backfill or refresh edge extraction for files that need it: those that
    # predate the edge index (missing_edges) or were extracted with an older
    # schema (stale_edges). Uses the edge-only path so no embeddings are
    # recomputed; the edge_state marker written by replace_file_edges stops
    # this from repeating.
    edge_work = (report.missing_edges | report.stale_edges) & set(current)
    if edge_work:
        if report.stale_edges:
            logger.info(
                "Re-extracting symbol edges for %d stale file(s) in %s",
                len(report.stale_edges),
                project,
            )
        for source_file in files:
            if source_file.relative_path not in edge_work:
                continue
            stopped()
            try:
                update_file_edges(
                    project,
                    source_file.path,
                    source_file.relative_path,
                    source_file.language,
                    lexical_store,
                )
            except FileNotFoundError:
                # Deleted after discovery; drop it from both stores.
                remove_file(
                    project, source_file.relative_path, vector_store, lexical_store
                )
                current.pop(source_file.relative_path, None)
        if report.missing_edges:
            logger.info(
                "Backfilled symbol edges for %d file(s) in %s",
                len(report.missing_edges),
                project,
            )

    # Record state for unchanged files carried over from a manifest.
    states = lexical_store.file_states(project)
    lexical_store.set_file_states(
        project,
        {path: digest for path, digest in current.items() if path not in states},
    )

    save_index_metadata(
        index_path,
        embedder.model,
        dimensions,
        project,
        vector_store.count(),
    )
    save_manifest(
        index_path / MANIFEST_FILENAME,
        lexical_store.file_states(project),
    )
    return report
