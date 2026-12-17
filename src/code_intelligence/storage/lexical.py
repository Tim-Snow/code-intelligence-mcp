import threading
import re
import sqlite3

from pathlib import Path

from code_intelligence.chunking.ast import CodeChunk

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


    def search(self, query, project=None, limit=10):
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
