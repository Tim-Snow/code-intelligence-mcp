import threading
import re
import sqlite3

from datetime import datetime, timezone
from pathlib import Path

from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.chunking.docs import DOC_CHUNK_KINDS
from code_intelligence.discovery import ALL_LANGUAGES

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by",
    "code", "do", "does", "find", "for", "from",
    "how", "i", "in", "implementations", "is", "it",
    "of", "on", "or", "that", "the", "to", "using",
    "what", "where", "which", "with",
}

def normalize_identifiers(text: str) -> str:
    # Split camelCase and PascalCase.
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)

    # Split acronym boundaries, e.g. HTTPClient -> HTTP Client.
    text = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", text)

    # Treat underscores and punctuation as separators.
    text = re.sub(r"[^a-zA-Z0-9]+", " ", text)

    return text.lower()


def _import_path_variants(file_path: str) -> list[str]:
    """Import path forms that may point at an indexed file.

    A file path with a known extension (``src/pkg/app.py``) may be imported
    as ``src/pkg/app.py``, ``src/pkg/app``, ``pkg.app`` or, when imported
    relatively, simply ``app``. A dotted target with no extension
    (``pkg.app``) is a module path, not a file name: it matches its exact
    path and its final segment, never a truncated parent, so files importing
    the parent package are not reported for the submodule. This is a
    heuristic: several files may match, so callers must treat matches as
    candidates and report the basis of the match.
    """
    parts = file_path.replace("\\", "/")
    base = parts.rsplit("/", 1)[-1]
    variants = [parts]
    if "." not in base:
        return variants
    if "/" in parts:
        stem = parts.rsplit(".", 1)[0]
        variants.append(stem)
        segments = stem.split("/")
        variants.extend(".".join(segments[i:]) for i in range(len(segments)))
        if base != parts:
            variants.append(base.rsplit(".", 1)[0])
    elif "." + base.rsplit(".", 1)[-1] in ALL_LANGUAGES:
        # Bare file name with a known extension: module form without it.
        variants.append(base.rsplit(".", 1)[0])
    else:
        # Dotted module path with no file extension: final segment only.
        variants.append(base.rsplit(".", 1)[1])
    return list(dict.fromkeys(variants))


def _parent_import_forms(file_path: str) -> tuple[list[str], str]:
    """(import_path forms, import_name) for ``from <parent> import <name>``.

    A module can be bound through ``from <parent> import <name>`` where the
    parent is a dotted contiguous slice of the file's module path minus its
    last segment. Returns the candidate parent import paths and the bound
    final-segment name; empty parents when the target has no segments to
    pair (a bare name or single-segment stem).
    """
    parts = file_path.replace("\\", "/")
    base = parts.rsplit("/", 1)[-1]
    if "." not in base:
        return [], ""
    if "/" in parts:
        segments = parts.rsplit(".", 1)[0].split("/")
    else:
        segments = parts.split(".")
    if len(segments) < 2:
        return [], ""
    parents = [
        ".".join(segments[i : len(segments) - 1]) for i in range(len(segments) - 1)
    ]
    return list(dict.fromkeys(parents)), segments[-1]


#: Version of the edge extraction persisted per file in ``edge_state``.
#: Bumped when ``extract_edges`` output gains meaning (v2 adds the
#: ``src_symbol`` attribution); reconciliation re-extracts edges of files
#: stored at an older version without re-embedding.
EXTRACTION_VERSION = 2


class LexicalStore:
    """SQLite FTS5 lexical index for one project.

    Concurrency note: ``self._lock`` only serializes access within this
    process. Indexing processes coordinate through
    ``locking.project_lock``; below that, SQLite's own file locking
    applies: a second writer blocks until the first
    transaction commits, or raises ``sqlite3.OperationalError`` after
    the busy timeout set on the connection. File replacement
    (delete + insert) runs in a single transaction, so readers never
    observe a partially replaced file.
    """

    def __init__(self, database_path: Path):
        database_path = Path(database_path)
        database_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()

        self.connection = sqlite3.connect(
            database_path,
            check_same_thread=False,
            # Wait for writers from other processes (e.g. the MCP
            # server vs. manual indexing) instead of failing
            # immediately with "database is locked".
            timeout=30,
        )
        self.connection.row_factory = sqlite3.Row

        self._initialize()

    def _initialize(self):
        self.connection.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS code_chunks_fts
            USING fts5(
                symbol_id UNINDEXED,
                project UNINDEXED,
                file_path,
                language UNINDEXED,
                symbol_name,
                qualified_name,
                symbol_kind UNINDEXED,
                start_line UNINDEXED,
                end_line UNINDEXED,
                normalized_symbol UNINDEXED,
                normalized_qualified UNINDEXED,
                source,
                normalized_text
            )
        """)

        # Content hash of each indexed file. An empty hash marks an update
        # that has not finished writing both stores.
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS file_state (
                project TEXT NOT NULL,
                file_path TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                PRIMARY KEY (project, file_path)
            )
        """)

        # Precomputed symbol edges: call and reference relationships from a
        # file to a symbol name. Rebuilt per file alongside the lexical store.
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS symbol_edges (
                project TEXT NOT NULL,
                src_file TEXT NOT NULL,
                src_line INTEGER NOT NULL,
                dst_name TEXT NOT NULL,
                edge_type TEXT NOT NULL,
                PRIMARY KEY (project, src_file, src_line, dst_name, edge_type)
            )
        """)

        self.connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_symbol_edges_name
            ON symbol_edges (project, dst_name)
        """)
        self.connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_symbol_edges_file
            ON symbol_edges (project, src_file)
        """)

        # Imports captured per file, so callers can answer "who imports X".
        # ``import_name`` is "" for side-effect or star imports.
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS symbol_imports (
                project TEXT NOT NULL,
                src_file TEXT NOT NULL,
                import_path TEXT NOT NULL,
                import_name TEXT NOT NULL,
                language TEXT NOT NULL,
                PRIMARY KEY (project, src_file, import_path, import_name)
            )
        """)

        self.connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_symbol_imports_name
            ON symbol_imports (project, import_name)
        """)
        self.connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_symbol_imports_path
            ON symbol_imports (project, import_path)
        """)

        # Files for which edge extraction ran, even when the file produced
        # zero edges. Distinguishes "no edges found" from "not yet extracted"
        # (e.g. an index that predates the edge index) so reconciliation can
        # backfill only the missing files.
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS edge_state (
                project TEXT NOT NULL,
                file_path TEXT NOT NULL,
                extracted_at TEXT NOT NULL,
                extraction_version INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (project, file_path)
            )
        """)

        # Migration for indexes created before the v2 edge schema: those
        # databases lack the new columns entirely. ALTER ADD COLUMN accepts
        # a NOT NULL column only with a constant default, which is valid
        # here (SQLite backfills the constant for existing rows).
        edge_state_cols = {
            row[1]
            for row in self.connection.execute(
                "PRAGMA table_info(edge_state)"
            ).fetchall()
        }
        if "extraction_version" not in edge_state_cols:
            self.connection.execute(
                "ALTER TABLE edge_state ADD COLUMN extraction_version "
                "INTEGER NOT NULL DEFAULT 1"
            )

        symbol_edge_cols = {
            row[1]
            for row in self.connection.execute(
                "PRAGMA table_info(symbol_edges)"
            ).fetchall()
        }
        if "src_symbol" not in symbol_edge_cols:
            self.connection.execute(
                "ALTER TABLE symbol_edges ADD COLUMN src_symbol TEXT"
            )

        self.connection.commit()

    def _set_states(self, project: str, states: dict[str, str]):
        self.connection.executemany(
            "INSERT OR REPLACE INTO file_state VALUES (?, ?, ?)",
            [(project, path, digest) for path, digest in states.items()],
        )

    def set_file_states(self, project: str, states: dict[str, str]):
        with self._lock:
            with self.connection:
                self._set_states(project, states)

    def mark_pending(self, project: str, file_path: str):
        self.set_file_states(project, {file_path: ""})

    def file_hash(self, project: str, file_path: str) -> str | None:
        row = self.fetchone(
            "SELECT content_hash FROM file_state "
            "WHERE project = ? AND file_path = ?",
            (project, file_path),
        )
        return row[0] if row else None

    def file_states(self, project: str) -> dict[str, str]:
        return dict(self.fetchall(
            "SELECT file_path, content_hash FROM file_state WHERE project = ?",
            (project,),
        ))

    def has_records_under(self, project: str, prefix: str) -> bool:
        """Whether any recorded file lies under ``prefix`` (a directory path).

        Bounded probe used by the watcher to decide whether events under an
        excluded directory can still matter (records exist there and must be
        reconciled away) or are pure churn from the server's own writes.
        """
        escaped = (
            prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        )
        row = self.fetchone(
            "SELECT 1 FROM file_state WHERE project = ? "
            "AND file_path LIKE ? ESCAPE '\\' LIMIT 1",
            (project, escaped + "%"),
        )
        return row is not None

    def file_records(self, project: str) -> list[tuple[str, str, str]]:
        """(file_path, symbol_id, source) of every chunk, for verification."""
        return [
            tuple(row)
            for row in self.fetchall(
                "SELECT file_path, symbol_id, source FROM code_chunks_fts "
                "WHERE project = ?",
                (project,),
            )
        ]

    def rebuild(self, chunks: list[CodeChunk]):
        with self._lock:
            with self.connection:
                self.connection.execute("DELETE FROM code_chunks_fts")
                self.connection.execute("DELETE FROM file_state")
                self.connection.execute("DELETE FROM symbol_edges")
                self.connection.execute("DELETE FROM symbol_imports")
                self.connection.execute("DELETE FROM edge_state")
                rows = []

                for chunk in chunks:
                    searchable = " ".join([
                        chunk.symbol_name,
                        chunk.qualified_name,
                        chunk.file_path,
                        chunk.source,
                    ])
                    rows.append((
                        chunk.symbol_id,
                        chunk.project,
                        chunk.file_path,
                        chunk.language,
                        chunk.symbol_name,
                        chunk.qualified_name,
                        chunk.symbol_kind,
                        chunk.start_line,
                        chunk.end_line,
                        normalize_identifiers(chunk.symbol_name),
                        normalize_identifiers(chunk.qualified_name),
                        chunk.source,
                        normalize_identifiers(searchable),
                    ))

                self.connection.executemany("""
                    INSERT INTO code_chunks_fts (
                        symbol_id, project, file_path, language,
                        symbol_name, qualified_name, symbol_kind,
                        start_line, end_line, normalized_symbol,
                        normalized_qualified, source, normalized_text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, rows)

    def delete_file(self, project: str, file_path: str):
        with self._lock:
            with self.connection:
                self.connection.execute(
                    """
                    DELETE FROM code_chunks_fts
                    WHERE project = ? AND file_path = ?
                    """,
                    (project, file_path),
                )
                self.connection.execute(
                    "DELETE FROM file_state "
                    "WHERE project = ? AND file_path = ?",
                    (project, file_path),
                )
                # Edge and import records for the removed file.
                self.connection.execute(
                    "DELETE FROM symbol_edges WHERE project = ? AND src_file = ?",
                    (project, file_path),
                )
                self.connection.execute(
                    "DELETE FROM symbol_imports WHERE project = ? AND src_file = ?",
                    (project, file_path),
                )
                self.connection.execute(
                    "DELETE FROM edge_state WHERE project = ? AND file_path = ?",
                    (project, file_path),
                )


    def replace_file_edges(self, project: str, file_path: str, edges, imports):
        """Replace one file's call/reference edges and imports.

        Runs in a single transaction so a reader never sees a half-replaced
        file. ``edges`` and ``imports`` are the dataclasses from
        ``code_intelligence.chunking.edges``.
        """
        with self._lock:
            with self.connection:
                self.connection.execute(
                    "DELETE FROM symbol_edges WHERE project = ? AND src_file = ?",
                    (project, file_path),
                )
                self.connection.execute(
                    "DELETE FROM symbol_imports WHERE project = ? AND src_file = ?",
                    (project, file_path),
                )

                if edges:
                    rows = [
                        (
                            project,
                            edge.src_file,
                            edge.src_line,
                            edge.dst_name,
                            edge.edge_type,
                            # getattr keeps plain-stub edges (tests) working.
                            getattr(edge, "src_symbol", None),
                        )
                        for edge in edges
                    ]
                    # Extraction can report one (line, name, type) several times
                    # for a file, e.g. ``self.add(self)`` or ``x + x``; the table
                    # is keyed on exactly that tuple, so collapse duplicates.
                    self.connection.executemany(
                        """
                        INSERT INTO symbol_edges (
                            project, src_file, src_line, dst_name, edge_type,
                            src_symbol
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        list(dict.fromkeys(rows)),
                    )

                if imports:
                    rows = [
                        (
                            project,
                            imp.src_file,
                            imp.import_path,
                            imp.import_name or "",
                            imp.language,
                        )
                        for imp in imports
                    ]
                    # Same file importing one name twice yields the same
                    # (path, name) pair; the table is keyed on it.
                    self.connection.executemany(
                        """
                        INSERT INTO symbol_imports (
                            project, src_file, import_path, import_name, language
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        list(dict.fromkeys(rows)),
                    )

                # Extraction ran for this file, even if it produced no edges.
                # Record the extraction version so reconciliation can tell a
                # v1 (unattributed) extraction from the current one.
                self.connection.execute(
                    """
                    INSERT INTO edge_state(
                        project, file_path, extracted_at, extraction_version
                    )
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(project, file_path)
                    DO UPDATE SET
                        extracted_at = excluded.extracted_at,
                        extraction_version = excluded.extraction_version
                    """,
                    (
                        project,
                        file_path,
                        datetime.now(timezone.utc).isoformat(),
                        EXTRACTION_VERSION,
                    ),
                )

    def remove_file_edges(self, project: str, file_path: str):
        with self._lock:
            with self.connection:
                self.connection.execute(
                    "DELETE FROM symbol_edges WHERE project = ? AND src_file = ?",
                    (project, file_path),
                )
                self.connection.execute(
                    "DELETE FROM symbol_imports WHERE project = ? AND src_file = ?",
                    (project, file_path),
                )
                self.connection.execute(
                    "DELETE FROM edge_state WHERE project = ? AND file_path = ?",
                    (project, file_path),
                )

    def edges_for_name(
        self,
        project: str,
        name: str,
        edge_type: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        """Call, reference and import edges that point at ``name``.

        Call and reference rows carry ``{edge_type, src_file, src_line,
        src_symbol, detail}`` with ``detail`` None. Import rows carry
        ``{edge_type, src_file, detail}`` where ``detail`` is the import
        path; imports are not attributed to a source line, so they carry
        no ``src_line`` key.
        """
        limit = max(1, min(limit, 1000))
        call_sql = (
            "SELECT src_file, src_line, dst_name, src_symbol FROM symbol_edges "
            "WHERE project = ? AND dst_name = ? AND edge_type = 'call'"
        )
        ref_sql = (
            "SELECT src_file, src_line, dst_name, src_symbol FROM symbol_edges "
            "WHERE project = ? AND dst_name = ? AND edge_type = 'reference'"
        )
        imp_sql = (
            "SELECT src_file, import_path, import_name FROM symbol_imports "
            "WHERE project = ? AND (import_name = ? OR import_path = ?)"
        )

        results: list[dict] = []

        if edge_type in (None, "call"):
            for row in self.fetchall(call_sql, (project, name)):
                results.append({
                    "edge_type": "call",
                    "src_file": row["src_file"],
                    "src_line": row["src_line"],
                    "src_symbol": row["src_symbol"],
                    "detail": None,
                })
        if edge_type in (None, "reference"):
            for row in self.fetchall(ref_sql, (project, name)):
                results.append({
                    "edge_type": "reference",
                    "src_file": row["src_file"],
                    "src_line": row["src_line"],
                    "src_symbol": row["src_symbol"],
                    "detail": None,
                })
        if edge_type in (None, "import"):
            for row in self.fetchall(imp_sql, (project, name, name)):
                results.append({
                    "edge_type": "import",
                    "src_file": row["src_file"],
                    "detail": row["import_path"],
                })

        results.sort(
            key=lambda r: (
                {"call": 0, "reference": 1, "import": 2}[r["edge_type"]],
                r["src_file"],
                r.get("src_line") or 0,
            )
        )
        return results[:limit]

    def edge_count(self, project: str) -> int:
        with self._lock:
            return self.connection.execute(
                "SELECT COUNT(*) FROM symbol_edges WHERE project = ?",
                (project,),
            ).fetchone()[0]

    def edge_file_count(self, project: str) -> int:
        """Files for which edge extraction has run (see ``edge_state``)."""
        with self._lock:
            return self.connection.execute(
                "SELECT COUNT(*) FROM edge_state WHERE project = ?",
                (project,),
            ).fetchone()[0]

    def files_with_edge_state(self, project: str) -> set[str]:
        return {
            row[0]
            for row in self.fetchall(
                "SELECT file_path FROM edge_state WHERE project = ?",
                (project,),
            )
        }

    def files_below_extraction_version(
        self, project: str, version: int
    ) -> set[str]:
        """Files whose edges were extracted before ``version``.

        Only meaningful for files that already have an ``edge_state`` row;
        files with no row at all are reported as missing edges instead.
        """
        return {
            row[0]
            for row in self.fetchall(
                "SELECT file_path FROM edge_state "
                "WHERE project = ? AND extraction_version < ?",
                (project, version),
            )
        }

    def files_with_legacy_symbol_ids(self, project: str) -> set[str]:
        """Files whose chunks carry ids from before the readable id scheme.

        The current scheme derives ``symbol_id`` from the file's relative
        path (``<relative_path>:<line>:<column>`` for code chunks,
        ``<relative_path>:<start_line>:<end_line>`` for doc/config chunks),
        so a legacy 64-hex digest id fails this prefix check. Both stores
        agree on legacy ids, so divergence cannot detect them; reconciliation
        re-indexes the reported files to emit the current ids.
        """
        with self._lock:
            rows = self.fetchall(
                "SELECT file_path, symbol_id FROM code_chunks_fts "
                "WHERE project = ?",
                (project,),
            )
        return {
            row["file_path"]
            for row in rows
            if not row["symbol_id"].startswith(row["file_path"] + ":")
        }

    def entry_point_symbols(self, project: str, limit: int = 50) -> list[dict]:
        """Defined code symbols that no call edge in the project targets.

        Entry points of the call graph: anything that can only be reached
        from outside the index (module entry, CLI, tests, ...). Documentation
        chunks (readme, api-spec, adr, guide, note) are excluded: their
        sections are never call targets, so they would otherwise be reported
        as spurious entry points.
        """
        limit = max(1, min(limit, 1000))
        placeholders = ",".join("?" for _ in DOC_CHUNK_KINDS)
        rows = self.fetchall(
            "SELECT c.file_path, c.symbol_name, c.symbol_kind "
            "FROM code_chunks_fts c "
            "WHERE c.project = ? "
            f"AND c.symbol_kind NOT IN ({placeholders}) "
            "AND NOT EXISTS ("
            "    SELECT 1 FROM symbol_edges e "
            "    WHERE e.project = c.project "
            "      AND e.edge_type = 'call' "
            "      AND e.dst_name = c.symbol_name"
            ") "
            "ORDER BY c.file_path, c.symbol_name",
            (project, *sorted(DOC_CHUNK_KINDS)),
        )
        return [dict(row) for row in rows][:limit]

    def symbol_fan_in(self, project: str, limit: int = 20) -> list[dict]:
        """Symbols with the most incoming call/reference edges.

        Only names defined in the project are ranked; edge targets without a
        local definition (builtins like ``len``/``print``, library calls) are
        excluded so the ranking reflects project symbols.
        """
        limit = max(1, min(limit, 1000))
        rows = self.fetchall(
            "SELECT e.dst_name AS dst_name, "
            "    SUM(CASE WHEN e.edge_type = 'call' THEN 1 ELSE 0 END) AS calls, "
            "    SUM(CASE WHEN e.edge_type = 'reference' THEN 1 ELSE 0 END) AS refs "
            "FROM symbol_edges e "
            "JOIN (SELECT DISTINCT symbol_name FROM code_chunks_fts WHERE project = ?) d "
            "    ON d.symbol_name = e.dst_name "
            "WHERE e.project = ? "
            "GROUP BY e.dst_name "
            "ORDER BY calls DESC, refs DESC, e.dst_name",
            (project, project),
        )
        return [
            {
                "symbol_name": row["dst_name"],
                "incoming_calls": row["calls"],
                "incoming_references": row["refs"],
            }
            for row in rows[:limit]
        ]

    def file_edge_totals(self, project: str, limit: int = 20) -> list[dict]:
        """Files with the most edge involvement (incoming + outgoing)."""
        limit = max(1, min(limit, 1000))
        rows = self.fetchall(
            "SELECT src_file, "
            "    SUM(edge_type = 'call') AS outgoing, "
            "    0 AS incoming "
            "FROM symbol_edges WHERE project = ? GROUP BY src_file "
            "UNION ALL "
            "SELECT dst_name AS src_file, 0, COUNT(*) "
            "FROM symbol_edges WHERE project = ? AND edge_type = 'call' "
            "GROUP BY dst_name",
            (project, project),
        )
        merged: dict[str, dict] = {}
        for row in rows:
            entry = merged.setdefault(
                row["src_file"], {"file_path": row["src_file"], "incoming": 0, "outgoing": 0}
            )
            entry["incoming"] += row["incoming"]
            entry["outgoing"] += row["outgoing"]

        return sorted(
            merged.values(),
            key=lambda e: (-(e["incoming"] + e["outgoing"]), e["file_path"]),
        )[:limit]

    def symbol_call_pairs(self, project: str) -> list[tuple[str, str, str]]:
        """Attributed (caller symbol, callee name, caller file) triples.

        Deduplicated. The caller file lets callers resolve same-name
        collisions against definitions instead of merging distinct symbols
        into one graph node.
        """
        rows = self.fetchall(
            "SELECT DISTINCT src_symbol, dst_name, src_file FROM symbol_edges "
            "WHERE project = ? AND edge_type = 'call' AND src_symbol IS NOT NULL",
            (project,),
        )
        return [(row[0], row[1], row[2]) for row in rows]

    def symbol_definition_files(self, project: str) -> list[tuple[str, str]]:
        """Distinct (symbol name, defining file) pairs for code chunks.

        Documentation sections are excluded: they are never attributed
        callers or meaningful call targets, so counting them would only add
        false name ambiguity.
        """
        placeholders = ",".join("?" for _ in DOC_CHUNK_KINDS)
        rows = self.fetchall(
            "SELECT DISTINCT symbol_name, file_path FROM code_chunks_fts "
            "WHERE project = ? "
            f"AND symbol_kind NOT IN ({placeholders})",
            (project, *sorted(DOC_CHUNK_KINDS)),
        )
        return [(row[0], row[1]) for row in rows]

    def imports_for_file(
        self, project: str, file_path: str, limit: int = 100
    ) -> list[dict]:
        """Import records for one file: ``{import_path, import_name, language}``."""
        limit = max(1, min(limit, 1000))
        rows = self.fetchall(
            "SELECT import_path, import_name, language FROM symbol_imports "
            "WHERE project = ? AND src_file = ? "
            "ORDER BY import_path, import_name",
            (project, file_path),
        )
        return [dict(row) for row in rows][:limit]

    def outgoing_edges(
        self,
        project: str,
        file_path: str,
        edge_type: str | None = None,
        limit: int = 200,
    ) -> list[dict]:
        """Call/reference edges originating in one file, in line order."""
        limit = max(1, min(limit, 1000))
        sql = (
            "SELECT edge_type, dst_name, src_line FROM symbol_edges "
            "WHERE project = ? AND src_file = ?"
        )
        parameters: list = [project, file_path]
        if edge_type:
            sql += " AND edge_type = ?"
            parameters.append(edge_type)
        sql += " ORDER BY src_line, dst_name"
        return [dict(row) for row in self.fetchall(sql, tuple(parameters))][:limit]

    def symbols_in_file(self, project: str, file_path: str) -> list[dict]:
        """Symbols defined in one file, in line order."""
        rows = self.fetchall(
            "SELECT symbol_name, qualified_name, symbol_kind, start_line, end_line "
            "FROM code_chunks_fts WHERE project = ? AND file_path = ? "
            "ORDER BY start_line, symbol_name",
            (project, file_path),
        )
        return [dict(row) for row in rows]

    def files_importing(
        self, project: str, file_path: str, limit: int = 100
    ) -> list[dict]:
        """Files whose import paths may point at ``file_path`` (heuristic).

        Matching covers dotted module forms of the file (``pkg.mod`` for
        ``src/pkg/mod.py``) via exact comparison, plus ``from <parent> import
        <name>`` bindings paired on the final segment, so a parent-package
        import only counts when it binds the module's own name. Parent forms
        are never matched on their own.
        """
        variants = _import_path_variants(file_path)
        parents, final = _parent_import_forms(file_path)
        conditions = [
            f"import_path IN ({', '.join('?' for _ in variants)})"
        ]
        parameters: list = [project, *variants]
        if parents:
            conditions.append(
                f"(import_path IN ({', '.join('?' for _ in parents)}) "
                "AND import_name = ?)"
            )
            parameters.extend([*parents, final])
        rows = self.fetchall(
            "SELECT DISTINCT src_file, import_path, import_name "
            "FROM symbol_imports "
            f"WHERE project = ? AND ({' OR '.join(conditions)}) "
            "ORDER BY src_file, import_path",
            parameters,
        )
        return [dict(row) for row in rows][:limit]

    def delete_project(self, project: str):
        with self._lock:
            with self.connection:
                self.connection.execute(
                    "DELETE FROM code_chunks_fts WHERE project = ?",
                    (project,),
                )
                self.connection.execute(
                    "DELETE FROM file_state WHERE project = ?",
                    (project,),
                )
                self.connection.execute(
                    "DELETE FROM symbol_edges WHERE project = ?",
                    (project,),
                )
                self.connection.execute(
                    "DELETE FROM symbol_imports WHERE project = ?",
                    (project,),
                )
                self.connection.execute(
                    "DELETE FROM edge_state WHERE project = ?",
                    (project,),
                )


    def replace_file(
        self,
        project: str,
        file_path: str,
        chunks: list[CodeChunk],
        content_hash: str | None = None,
    ):
        rows = [
            (
                chunk.symbol_id,
                project,
                file_path,
                chunk.language,
                chunk.symbol_name,
                chunk.qualified_name,
                chunk.symbol_kind,
                chunk.start_line,
                chunk.end_line,
                normalize_identifiers(chunk.symbol_name),
                normalize_identifiers(chunk.qualified_name),
                chunk.source,
                normalize_identifiers(
                    " ".join([
                        chunk.symbol_name,
                        chunk.qualified_name,
                        chunk.file_path,
                        chunk.source,
                    ])
                ),
            )
            for chunk in chunks
        ]

        with self._lock:
            with self.connection:
                self.connection.execute(
                    """
                    DELETE FROM code_chunks_fts
                    WHERE project = ? AND file_path = ?
                    """,
                    (project, file_path),
                )

                self.connection.executemany(
                    """
                    INSERT INTO code_chunks_fts (
                        symbol_id, project, file_path, language,
                        symbol_name, qualified_name, symbol_kind,
                        start_line, end_line, normalized_symbol,
                        normalized_qualified, source, normalized_text
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )

                if content_hash is not None:
                    self._set_states(project, {file_path: content_hash})


    def search(self, query, project=None, limit=10, kinds=None):
        normalized_query = normalize_identifiers(query)
        all_terms = list(dict.fromkeys(normalized_query.split()))

        exact_query = normalized_query

        terms = [
            term for term in all_terms
            if term not in STOPWORDS
        ]

        if not terms:
            terms = all_terms

        if not terms:
            return []

        # Search broadly, then rank by how many terms match.
        match_expression = " OR ".join(
            f'"{term}"' for term in terms
        )
        match_expression = f"normalized_text : ({match_expression})"

        def hit_expression(column):
            return " + ".join(
                f"""
                CASE WHEN instr(
                    ' ' || {column} || ' ',
                    ' ' || ? || ' '
                ) > 0 THEN 1 ELSE 0 END
                """
                for _ in terms
            )

        symbol_hits = hit_expression("normalized_symbol")
        qualified_hits = hit_expression("normalized_qualified")
        total_hits = hit_expression("normalized_text")

        # For multi-term queries, require at least two matching terms.
        minimum_matches = 1 if len(terms) == 1 else 2

        sql = f"""
            SELECT *,
                bm25(code_chunks_fts) AS rank
            FROM code_chunks_fts
            WHERE code_chunks_fts MATCH ?
                AND ({total_hits}) >= ?
        """

        parameters = [
            match_expression,
            *terms,
            minimum_matches,
        ]

        if project:
            sql += " AND project = ?"
            parameters.append(project)

        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            sql += f" AND symbol_kind IN ({placeholders})"
            parameters.extend(sorted(kinds))

        sql += f"""
            ORDER BY
                CASE
                    WHEN normalized_symbol = ? THEN 0
                    WHEN normalized_qualified = ? THEN 1
                    ELSE 2
                END,
                ({symbol_hits}) DESC,
                ({qualified_hits}) DESC,
                ({total_hits}) DESC,
                rank
            LIMIT ?
        """

        parameters.extend([
            exact_query,
            exact_query,
            *terms,
            *terms,
            *terms,
            limit,
        ])

        with self._lock:
            rows = self.connection.execute(
                sql, parameters
            ).fetchall()

        return [dict(row) for row in rows]

    def count(self, project: str) -> int:
        with self._lock:
            return self.connection.execute(
                "SELECT COUNT(*) FROM code_chunks_fts WHERE project = ?",
                (project,),
            ).fetchone()[0]

    def fetchall(self, sql: str, parameters=()):
        with self._lock:
            return self.connection.execute(sql, parameters).fetchall()

    def fetchone(self, sql: str, parameters=()):
        with self._lock:
            return self.connection.execute(sql, parameters).fetchone()

    def close(self):
        with self._lock:
            self.connection.close()
