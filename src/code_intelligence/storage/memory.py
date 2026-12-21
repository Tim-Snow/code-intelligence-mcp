"""SQLite-backed agent memory scratchpad for one project.

A small per-project store of facts and progress notes so multi-session
work can resume state without a separate harness store. Notes live in
``memory.db`` inside the project's index directory, separate from the
lexical index: they are never parsed, embedded or reconciled with the
code index, so memory writes do not take ``project_lock`` and never
affect retrieval.

Concurrency note: ``self._lock`` only serializes access within this
process. Other processes (e.g. the MCP server vs. manual tooling) rely
on SQLite's own file locking: a second writer blocks until the first
transaction commits, or raises ``sqlite3.OperationalError`` after the
busy timeout set on the connection.
"""

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

#: Allowed note kinds. ``note`` is the generic default.
MEMORY_KINDS = ("fact", "progress", "decision", "note")

#: Hard cap on a single note's content length.
DEFAULT_MAX_CONTENT_CHARS = 8000

#: Total notes retained per project; the oldest are pruned on insert.
DEFAULT_MAX_NOTES = 1000


class MemoryError(ValueError):
    """An invalid memory argument or operation."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _escape_like(query: str) -> str:
    """Escape LIKE wildcard characters so a search query matches literally."""
    return query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class MemoryStore:
    """Scratchpad of notes for one project, stored in its index directory."""

    def __init__(
        self,
        database_path: Path,
        *,
        max_notes: int = DEFAULT_MAX_NOTES,
        max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
    ):
        database_path = Path(database_path)
        database_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._max_notes = max_notes
        self._max_content_chars = max_content_chars

        self.connection = sqlite3.connect(
            database_path,
            check_same_thread=False,
            # Wait for writers from other processes instead of failing
            # immediately with "database is locked".
            timeout=30,
        )
        self.connection.row_factory = sqlite3.Row

        self._initialize()

    def _initialize(self):
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS memory_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        self.connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_notes_kind
            ON memory_notes (kind)
        """)
        self.connection.commit()

    @staticmethod
    def _as_dict(row: sqlite3.Row) -> dict:
        return {key: row[key] for key in row.keys()}

    def add(self, kind: str, content: str) -> dict:
        """Insert one note and return it (with its ``id`` and timestamps).

        After the insert, the oldest notes beyond ``max_notes`` are pruned
        in the same transaction, so the scratchpad stays small.
        """
        kind = str(kind).strip().lower()
        if kind not in MEMORY_KINDS:
            raise MemoryError(f"kind must be one of: {', '.join(MEMORY_KINDS)}")

        content = str(content).strip()
        if not content:
            raise MemoryError("content must not be empty")
        if len(content) > self._max_content_chars:
            raise MemoryError(f"content exceeds {self._max_content_chars} characters")

        with self._lock:
            now = _now()
            cursor = self.connection.execute(
                "INSERT INTO memory_notes (kind, content, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (kind, content, now, now),
            )
            note_id = cursor.lastrowid
            self.connection.execute(
                "DELETE FROM memory_notes WHERE id NOT IN ("
                "SELECT id FROM memory_notes ORDER BY id DESC LIMIT ?)",
                (self._max_notes,),
            )
            self.connection.commit()
            row = self.connection.execute(
                "SELECT id, kind, content, created_at, updated_at "
                "FROM memory_notes WHERE id = ?",
                (note_id,),
            ).fetchone()
        return self._as_dict(row)

    def list_notes(self, kind: str | None = None, offset: int = 0,
                   limit: int = 50) -> tuple[list[dict], int]:
        """Return ``(rows, total)`` with newest notes first.

        ``total`` is the exact number of notes (filtered by ``kind`` when
        given), so callers can report an exact ``total_available``.
        """
        with self._lock:
            where, params = self._kind_clause(kind)
            total = self.connection.execute(
                f"SELECT COUNT(*) FROM memory_notes{where}", params
            ).fetchone()[0]
            rows = self.connection.execute(
                f"SELECT id, kind, content, created_at, updated_at "
                f"FROM memory_notes{where} ORDER BY id DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        return [self._as_dict(row) for row in rows], total

    def search(self, query: str, offset: int = 0,
               limit: int = 50) -> tuple[list[dict], int]:
        """Case-insensitive literal substring search over note content.

        Returns ``(rows, total)`` with newest matches first; ``total`` is
        the exact number of matching notes. LIKE wildcards in ``query``
        are escaped, so the query matches literally.
        """
        query = str(query).strip()
        if not query:
            raise MemoryError("query must not be empty")
        pattern = f"%{_escape_like(query)}%"
        with self._lock:
            total = self.connection.execute(
                "SELECT COUNT(*) FROM memory_notes WHERE content LIKE ? ESCAPE '\\'",
                (pattern,),
            ).fetchone()[0]
            rows = self.connection.execute(
                "SELECT id, kind, content, created_at, updated_at FROM memory_notes "
                "WHERE content LIKE ? ESCAPE '\\' ORDER BY id DESC LIMIT ? OFFSET ?",
                (pattern, limit, offset),
            ).fetchall()
        return [self._as_dict(row) for row in rows], total

    def update(self, note_id: int, content: str) -> dict:
        """Replace one note's content in place and return the updated note.

        The note keeps its ``id`` and position in the scratchpad; only
        ``content`` changes and ``updated_at`` is stamped. Raises
        ``MemoryError`` when the content is invalid or no note carries
        ``note_id``.
        """
        content = str(content).strip()
        if not content:
            raise MemoryError("content must not be empty")
        if len(content) > self._max_content_chars:
            raise MemoryError(f"content exceeds {self._max_content_chars} characters")

        with self._lock:
            cursor = self.connection.execute(
                "UPDATE memory_notes SET content = ?, updated_at = ? WHERE id = ?",
                (content, _now(), note_id),
            )
            if cursor.rowcount == 0:
                raise MemoryError(f"no note with id {note_id}")
            self.connection.commit()
            row = self.connection.execute(
                "SELECT id, kind, content, created_at, updated_at "
                "FROM memory_notes WHERE id = ?",
                (note_id,),
            ).fetchone()
        return self._as_dict(row)

    def remove(self, note_id: int) -> bool:
        """Delete one note by ``id``; return whether it existed."""
        with self._lock:
            cursor = self.connection.execute(
                "DELETE FROM memory_notes WHERE id = ?", (note_id,)
            )
            self.connection.commit()
            return cursor.rowcount > 0

    def count(self) -> int:
        with self._lock:
            return self.connection.execute(
                "SELECT COUNT(*) FROM memory_notes"
            ).fetchone()[0]

    def close(self):
        with self._lock:
            self.connection.close()

    def _kind_clause(self, kind: str | None) -> tuple[str, list]:
        """Build the WHERE clause and params for an optional kind filter."""
        if kind is None:
            return "", []
        kind = str(kind).strip().lower()
        if kind not in MEMORY_KINDS:
            raise MemoryError(f"kind must be one of: {', '.join(MEMORY_KINDS)}")
        return " WHERE kind = ?", [kind]