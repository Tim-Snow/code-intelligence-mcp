import threading
import re
import sqlite3

from pathlib import Path

from code_intelligence.chunking.ast import CodeChunk
from code_intelligence.storage.lexical_graph import LexicalGraphQueries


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


class LexicalStore(LexicalGraphQueries):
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
        # Chunk content lives in a plain, indexed table; the FTS5 table is
        # external-content over it, so lookups filtered by project, file or
        # symbol use indexes instead of scanning the FTS index. Rowids are
        # kept in sync explicitly by the write methods below.
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS code_chunks (
                symbol_id TEXT NOT NULL,
                project TEXT NOT NULL,
                file_path TEXT NOT NULL,
                language TEXT NOT NULL,
                symbol_name TEXT NOT NULL,
                qualified_name TEXT NOT NULL,
                symbol_kind TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                normalized_symbol TEXT NOT NULL,
                normalized_qualified TEXT NOT NULL,
                source TEXT NOT NULL,
                normalized_text TEXT NOT NULL
            )
        """)
        self.connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_code_chunks_project_file
            ON code_chunks (project, file_path)
        """)
        self.connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_code_chunks_project_symbol_id
            ON code_chunks (project, symbol_id)
        """)
        self.connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_code_chunks_project_symbol_name
            ON code_chunks (project, symbol_name)
        """)
        # Index-backed prefix lookups for ``find_symbol`` partial mode: a
        # leading-% substring LIKE cannot seek any btree index, so the tool
        # prefers prefix matches on this column and falls back to substring
        # search only when a project has no prefix matches.
        self.connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_code_chunks_project_normalized_symbol
            ON code_chunks (project, normalized_symbol)
        """)

        row = self.fetchone(
            "SELECT sql FROM sqlite_master WHERE name = 'code_chunks_fts'"
        )
        legacy = row is not None and "content=" not in row[0].lower()
        if legacy:
            # Migration: databases created before the external-content
            # layout carry their content inside the FTS table. Copy the
            # rows (keeping rowids) into the plain table, recreate the
            # FTS table as external-content and rebuild its index.
            columns = ", ".join(self.CHUNK_COLUMNS)
            self.connection.execute(
                f"INSERT INTO code_chunks (rowid, {columns}) "
                f"SELECT rowid, {columns} FROM code_chunks_fts"
            )
            self.connection.execute("DROP TABLE code_chunks_fts")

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
                normalized_text,
                content='code_chunks',
                content_rowid='rowid'
            )
        """)
        if legacy:
            self.connection.execute(
                "INSERT INTO code_chunks_fts (code_chunks_fts) VALUES ('rebuild')"
            )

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
                src_symbol TEXT,
                receiver TEXT,
                PRIMARY KEY (project, src_file, src_line, dst_name, edge_type)
            )
        """)

        # Migration: databases created before the receiver column gain it
        # here; existing rows keep NULL (treated as an unresolved receiver).
        columns = {
            row[1]
            for row in self.connection.execute(
                "PRAGMA table_info(symbol_edges)"
            )
        }
        if "receiver" not in columns:
            self.connection.execute(
                "ALTER TABLE symbol_edges ADD COLUMN receiver TEXT"
            )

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
        # backfill only the missing files. ``receivers`` marks extraction that
        # recorded call-site receivers: rows written before the receiver column
        # stay 0, so reconciliation re-extracts those files edge-only and
        # completes receiver-aware cycle attribution.
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS edge_state (
                project TEXT NOT NULL,
                file_path TEXT NOT NULL,
                extracted_at TEXT NOT NULL,
                receivers INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (project, file_path)
            )
        """)

        # Migration: databases created before the receivers flag gain it here;
        # existing rows default to 0 and are re-extracted by reconciliation.
        columns = {
            row[1]
            for row in self.connection.execute(
                "PRAGMA table_info(edge_state)"
            )
        }
        if "receivers" not in columns:
            self.connection.execute(
                "ALTER TABLE edge_state ADD COLUMN receivers INTEGER NOT NULL DEFAULT 0"
            )

        self.connection.commit()

    CHUNK_COLUMNS = (
        "symbol_id",
        "project",
        "file_path",
        "language",
        "symbol_name",
        "qualified_name",
        "symbol_kind",
        "start_line",
        "end_line",
        "normalized_symbol",
        "normalized_qualified",
        "source",
        "normalized_text",
    )

    def _insert_chunks(self, rows: list[tuple]):
        """Insert chunk rows into both tables with synced rowids.

        ``rows`` carry the thirteen content columns in ``CHUNK_COLUMNS``
        order. Callers hold ``self._lock`` and run inside one transaction;
        rowids continue from the current maximum so the external-content
        FTS table stays aligned with ``code_chunks``.
        """
        base = self.connection.execute(
            "SELECT COALESCE(MAX(rowid), 0) FROM code_chunks"
        ).fetchone()[0]
        columns = "rowid, " + ", ".join(self.CHUNK_COLUMNS)
        placeholders = ", ".join("?" for _ in range(len(self.CHUNK_COLUMNS) + 1))
        payload = [(base + 1 + i, *row) for i, row in enumerate(rows)]
        self.connection.executemany(
            f"INSERT INTO code_chunks ({columns}) VALUES ({placeholders})", payload
        )
        self.connection.executemany(
            f"INSERT INTO code_chunks_fts ({columns}) VALUES ({placeholders})",
            payload,
        )

    def _delete_chunks(self, where: str, parameters: tuple):
        """Remove chunk rows (and their FTS entries) matching ``where``.

        Callers hold ``self._lock`` and run inside one transaction. The FTS
        rows are deleted first while ``code_chunks`` still carries their
        content.
        """
        self.connection.execute(
            f"DELETE FROM code_chunks_fts WHERE rowid IN ("
            f"SELECT rowid FROM code_chunks WHERE {where})",
            parameters,
        )
        self.connection.execute(
            f"DELETE FROM code_chunks WHERE {where}", parameters
        )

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
                "SELECT file_path, symbol_id, source FROM code_chunks "
                "WHERE project = ?",
                (project,),
            )
        ]

    def rebuild(self, chunks: list[CodeChunk]):
        with self._lock:
            with self.connection:
                self.connection.execute("DELETE FROM code_chunks_fts")
                self.connection.execute("DELETE FROM code_chunks")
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

                self._insert_chunks(rows)

    def delete_file(self, project: str, file_path: str):
        with self._lock:
            with self.connection:
                self._delete_chunks(
                    "project = ? AND file_path = ?", (project, file_path)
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


    def delete_project(self, project: str):
        with self._lock:
            with self.connection:
                self._delete_chunks("project = ?", (project,))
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
                self._delete_chunks(
                    "project = ? AND file_path = ?", (project, file_path)
                )
                self._insert_chunks(rows)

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

        columns = ", ".join(self.CHUNK_COLUMNS)
        sql = f"""
            SELECT {columns},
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
                "SELECT COUNT(*) FROM code_chunks WHERE project = ?",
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
