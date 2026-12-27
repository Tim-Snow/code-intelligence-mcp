"""Read-only SQLite database intelligence over a project's source tree.

SQLite database files are discovered under the project root (skipping the
excluded directories and the project's index directory) and validated by
their magic header. Every query opens a short-lived read-only connection
(``mode=ro`` URI) and enforces read-only access twice: the connection
refuses writes, and the caller's SQL must be a single statement starting
with an allowlisted keyword (SELECT, WITH, EXPLAIN); a ``WITH``
statement must resolve to a read-only main verb (SELECT/VALUES), so a
data-modifying CTE cannot slip past the first-word check. Query
execution is bounded by a progress-handler deadline, and every returned
list carries explicit caps with ``truncated`` flags.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from pathlib import Path
from urllib.parse import quote

from code_intelligence.discovery import EXCLUDED_DIRS

DEFAULT_TIMEOUT = 30
DEFAULT_MAX_QUERY_ROWS = 200

DB_EXTENSIONS = {".db", ".sqlite", ".sqlite3", ".db3"}
_SQLITE_MAGIC = b"SQLite format 3\x00"

#: Display name of the project's own lexical index store. The file lives in
#: the index directory (outside the project root), so it is not discovered
#: by the walk; it is offered as a synthetic entry marked ``index_store``.
INDEX_DATABASE_NAME = "lexical.db"

MAX_DISCOVERED = 500
MAX_TABLES = 200
MAX_VIEWS = 200
MAX_RELATIONSHIPS = 500
MAX_MIGRATIONS = 500
MAX_SCAN_FILES = 2000
MAX_SQL_FILE_BYTES = 1024 * 1024
MAX_STATEMENT_CHARS = 1000
MAX_QUERY_PLAN_ROWS = 200

#: SQL files and migration-script extensions scanned by ``search_sql``.
_SQL_EXTENSIONS = {".sql"}
_MIGRATION_EXTENSIONS = {".sql", ".py", ".rb", ".js", ".ts", ".go", ".kt", ".kts"}

#: Leading keywords a read-only statement may start with. PRAGMA is
#: deliberately absent: caller queries get SELECT/WITH/EXPLAIN only
#: (internal schema inspection uses PRAGMA directly, not this path).
_READONLY_PREFIXES = {"SELECT", "WITH", "EXPLAIN"}

#: Parent directory names treated as migration directories.
_MIGRATION_PARENT_DIRS = {"migrations", "migration", "alembic"}

_FLYWAY_RE = re.compile(r"^V\d+(?:__.+)?\.sql$", re.IGNORECASE)
_NUMBERED_SQL_RE = re.compile(r"^\d{2,}[_\-].+\.sql$", re.IGNORECASE)
_UPDOWN_RE = re.compile(r"\.(?:up|down)\.sql$", re.IGNORECASE)
_DJANGO_RE = re.compile(r"^\d{4}.+\.py$", re.IGNORECASE)


class DatabaseError(Exception):
    """A database query failed; the message is safe to surface to the caller."""


def _is_excluded(relative_parts: tuple[str, ...], excluded_dirs: frozenset[str]) -> bool:
    blocked = EXCLUDED_DIRS | excluded_dirs
    return any(part in blocked for part in relative_parts)


def _walk_candidate_files(
    root: Path,
    excluded_dirs: frozenset[str],
    index_path: Path | None,
    accept,
    max_scan_files: int = MAX_SCAN_FILES,
):
    """Walk ``root`` pruning excluded directories, yielding accepted files.

    ``accept`` is a callable ``(path, relative_parts) -> bool``. Yields
    ``(path, relative_parts)`` pairs in sorted directory order, bounded by
    ``max_scan_files`` (default :data:`MAX_SCAN_FILES`).
    """
    root = Path(root).resolve()
    index_root = Path(index_path).resolve() if index_path else None
    max_scan_files = max(1, int(max_scan_files))
    seen = 0
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        relative = current.relative_to(root)
        relative_parts = relative.parts
        if index_root is not None and (
            current == index_root or index_root in current.parents or current in index_root.parents
        ):
            dirnames[:] = []
            continue
        dirnames[:] = sorted(
            name for name in dirnames if not _is_excluded(relative_parts + (name,), excluded_dirs)
        )
        for name in sorted(filenames):
            if seen >= max_scan_files:
                return
            path = current / name
            parts = relative_parts + (name,)
            if accept(path, parts):
                seen += 1
                yield path, parts


def _is_sqlite_file(path: Path) -> bool:
    """True when ``path`` starts with the SQLite file-format magic header."""
    try:
        with path.open("rb") as handle:
            return handle.read(len(_SQLITE_MAGIC)) == _SQLITE_MAGIC
    except OSError:
        return False


def _index_lexical_path(index_path: Path | None) -> Path | None:
    """Path of the project's own lexical index database, or None."""
    if index_path is None:
        return None
    candidate = Path(index_path) / INDEX_DATABASE_NAME
    return candidate if candidate.is_file() else None


def _display_path(root: Path, path: Path, index_path: Path | None) -> str:
    """Report a database path relative to the root.

    The index lexical store lives outside the root and is reported under
    its stable synthetic name instead.
    """
    idx = _index_lexical_path(index_path)
    if idx is not None and path == idx:
        return INDEX_DATABASE_NAME
    try:
        return path.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def discover_databases(
    root: Path,
    excluded_dirs: frozenset[str] = frozenset(),
    index_path: Path | None = None,
) -> dict:
    """List SQLite database files under the project root.

    Returns ``{"databases": [...], "truncated": bool}`` where each entry
    carries ``path`` (relative to the root), ``size_bytes`` and
    ``index_store``. Files with a database extension that do not carry the
    SQLite magic header are ignored, as are files under the project's index
    directory. The index's own ``lexical.db`` is appended as a synthetic
    entry (``path`` ``lexical.db``, ``index_store`` true) when it exists,
    after the discovered files and subject to the same discovery cap.
    """
    databases: list[dict] = []
    truncated = False

    def accept(path: Path, parts) -> bool:
        return path.suffix.lower() in DB_EXTENSIONS

    for path, _parts in _walk_candidate_files(root, excluded_dirs, index_path, accept):
        if not _is_sqlite_file(path):
            continue
        if len(databases) >= MAX_DISCOVERED:
            truncated = True
            break
        try:
            size = path.stat().st_size
        except OSError:
            size = None
        databases.append(
            {
                "path": path.relative_to(Path(root).resolve()).as_posix(),
                "size_bytes": size,
                "index_store": False,
            }
        )

    idx = _index_lexical_path(index_path)
    if idx is not None and len(databases) < MAX_DISCOVERED:
        try:
            size = idx.stat().st_size
        except OSError:
            size = None
        databases.append(
            {
                "path": INDEX_DATABASE_NAME,
                "size_bytes": size,
                "index_store": True,
            }
        )
    return {"databases": databases, "truncated": truncated}


def resolve_database(
    root: Path,
    database: str | None,
    excluded_dirs: frozenset[str] = frozenset(),
    index_path: Path | None = None,
) -> Path:
    """Resolve the ``database`` argument to one discovered file path.

    With ``database`` set it must match a discovered relative path exactly
    (the index lexical store is matched by its synthetic name
    ``lexical.db``); otherwise the single discovered database is used.
    Ambiguity and missing matches raise :class:`DatabaseError` naming the
    available candidates.
    """
    found = discover_databases(root, excluded_dirs, index_path)["databases"]
    if not found:
        raise DatabaseError(
            "No SQLite database files found under the project root "
            "(looked for .db, .sqlite, .sqlite3 and .db3 files with a SQLite header)."
        )
    idx = _index_lexical_path(index_path)

    def _abs(entry: dict) -> Path:
        if entry.get("index_store") and idx is not None:
            return idx
        return Path(root).resolve() / entry["path"]

    if database:
        requested = Path(str(database).replace("\\", "/")).as_posix()
        for entry in found:
            if entry["path"] == requested:
                return _abs(entry)
        available = ", ".join(entry["path"] for entry in found)
        raise DatabaseError(f"Unknown database '{database}'. Available databases: {available}")
    if len(found) > 1:
        available = ", ".join(entry["path"] for entry in found)
        raise DatabaseError(f"Project has multiple databases; specify one. Available: {available}")
    return _abs(found[0])


def _connect(path: Path, timeout: int) -> sqlite3.Connection:
    """Open a short-lived read-only connection with a progress deadline."""
    uri = f"file:{quote(str(path))}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=min(timeout, 10))
    except sqlite3.Error as exc:
        raise DatabaseError(f"Cannot open database: {exc}") from None
    deadline = time.monotonic() + timeout

    def _guard() -> int:
        if time.monotonic() > deadline:
            raise DatabaseError(f"Query timed out after {timeout}s")
        return 0

    conn.set_progress_handler(_guard, 1000)
    return conn


def _quoted(name: str) -> str:
    """Quote an identifier for use inside a PRAGMA statement."""
    return '"' + name.replace('"', '""') + '"'


def inspect_schema(
    root: Path,
    database: str | None = None,
    excluded_dirs: frozenset[str] = frozenset(),
    index_path: Path | None = None,
) -> dict:
    """Inspect tables (with columns and indexes) and views of one database."""
    path = resolve_database(root, database, excluded_dirs, index_path)
    conn = _connect(path, DEFAULT_TIMEOUT)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        tables_truncated = len(rows) > MAX_TABLES
        tables: list[dict] = []
        for (name,) in rows[:MAX_TABLES]:
            columns = [
                {
                    "name": row[1],
                    "type": row[2],
                    "notnull": bool(row[3]),
                    "primary_key": bool(row[5]),
                }
                for row in conn.execute(f"PRAGMA table_info({_quoted(name)})")
            ]
            indexes = []
            for index in conn.execute(f"PRAGMA index_list({_quoted(name)})"):
                index_name = index[1]
                index_columns = [
                    row[2] for row in conn.execute(f"PRAGMA index_info({_quoted(index_name)})")
                ]
                indexes.append(
                    {"name": index_name, "unique": bool(index[2]), "columns": index_columns}
                )
            tables.append({"name": name, "columns": columns, "indexes": indexes})

        view_rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'view' ORDER BY name"
        ).fetchall()
        views_truncated = len(view_rows) > MAX_VIEWS
        views = [row[0] for row in view_rows[:MAX_VIEWS]]

        return {
            "database": _display_path(root, path, index_path),
            "tables": tables,
            "views": views,
            "truncated": tables_truncated or views_truncated,
        }
    finally:
        conn.close()


def relationships(
    root: Path,
    database: str | None = None,
    excluded_dirs: frozenset[str] = frozenset(),
    index_path: Path | None = None,
) -> dict:
    """List foreign-key relationships declared between tables."""
    path = resolve_database(root, database, excluded_dirs, index_path)
    conn = _connect(path, DEFAULT_TIMEOUT)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        found: list[dict] = []
        truncated = False
        for (name,) in rows:
            for fk in conn.execute(f"PRAGMA foreign_key_list({_quoted(name)})"):
                # fk: id, seq, table, from, to, on_update, on_delete, match
                if len(found) >= MAX_RELATIONSHIPS:
                    truncated = True
                    break
                found.append(
                    {
                        "table": name,
                        "column": fk[3],
                        "references_table": fk[2],
                        "references_column": fk[4],
                        "on_update": fk[5],
                        "on_delete": fk[6],
                    }
                )
            if truncated:
                break
        return {
            "database": _display_path(root, path, index_path),
            "relationships": found,
            "truncated": truncated,
        }
    finally:
        conn.close()


def _framework_for(parts: tuple[str, ...]) -> str:
    """Best-effort migration-framework label from path/name conventions."""
    lowered = [part.lower() for part in parts]
    name = parts[-1]
    if "alembic" in lowered:
        return "alembic"
    if _FLYWAY_RE.match(name):
        return "flyway"
    if _UPDOWN_RE.search(name):
        return "golang-migrate"
    if _NUMBERED_SQL_RE.match(name):
        return "numbered-sql"
    parent = lowered[-2] if len(lowered) > 1 else ""
    if parent in {"migrations", "migration"}:
        if _DJANGO_RE.match(name):
            return "django"
        return "migration-script"
    return "unknown"


def find_migrations(
    root: Path,
    excluded_dirs: frozenset[str] = frozenset(),
    index_path: Path | None = None,
) -> dict:
    """List migration scripts by directory and naming conventions.

    Recognises files under ``migrations``/``migration``/``alembic``
    directories, Flyway ``V<n>__*.sql`` names, numbered ``NNN_name.sql``
    files and golang-migrate ``*.up.sql``/``*.down.sql`` pairs, and labels
    each with a best-effort ``framework``.
    """
    resolved_root = Path(root).resolve()

    def accept(path: Path, parts) -> bool:
        suffix = path.suffix.lower()
        if suffix not in _MIGRATION_EXTENSIONS:
            return False
        name = parts[-1]
        parents = {part.lower() for part in parts[:-1]}
        in_migration_dir = bool(parents & _MIGRATION_PARENT_DIRS)
        return (
            in_migration_dir
            or bool(_FLYWAY_RE.match(name))
            or bool(_NUMBERED_SQL_RE.match(name))
            or bool(_UPDOWN_RE.search(name))
        )

    found: list[dict] = []
    truncated = False
    for path, parts in _walk_candidate_files(resolved_root, excluded_dirs, index_path, accept):
        if len(found) >= MAX_MIGRATIONS:
            truncated = True
            break
        try:
            size = path.stat().st_size
        except OSError:
            size = None
        found.append(
            {
                "path": path.relative_to(resolved_root).as_posix(),
                "size_bytes": size,
                "framework": _framework_for(parts),
            }
        )
    found.sort(key=lambda entry: entry["path"])
    return {"migrations": found, "truncated": truncated}


def _strip_comments(text: str) -> str:
    """Blank ``--`` and ``/* */`` comments while preserving line structure."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_string: str | None = None
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == in_string:
                in_string = None
            i += 1
            continue
        if ch in ("'", '"', "`"):
            in_string = ch
            out.append(ch)
            i += 1
            continue
        if text.startswith("--", i):
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if text.startswith("/*", i):
            i += 2
            while i < n and not text.startswith("*/", i):
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _statement_kind(statement: str) -> str:
    first = statement.split(None, 1)[0].upper() if statement else ""
    if first in {"SELECT", "WITH"}:
        return "SELECT"
    if first in {"INSERT", "UPDATE", "DELETE", "CREATE", "DROP", "ALTER", "PRAGMA", "EXPLAIN"}:
        return first
    return "OTHER"


def _split_statements(text: str) -> list[tuple[int, int, str]]:
    """Split comment-free SQL text into ``(start_line, end_line, statement)``."""
    cleaned = _strip_comments(text)
    statements: list[tuple[int, int, str]] = []
    line = 1
    for segment in cleaned.split(";"):
        segment_lines = segment.count("\n")
        start_line = line + segment[: len(segment) - len(segment.lstrip())].count("\n")
        statement = segment.strip()
        if statement:
            end_line = start_line + statement.count("\n")
            statements.append((start_line, end_line, statement))
        line += segment_lines + 1
    return statements


def search_sql(
    root: Path,
    query: str,
    regex: bool = False,
    excluded_dirs: frozenset[str] = frozenset(),
    index_path: Path | None = None,
    max_results: int = 50,
    max_scan_files: int = MAX_SCAN_FILES,
) -> dict:
    """Search SQL statements in ``.sql`` files and migration scripts.

    Files are split into statements on ``;`` (comments stripped) and matched
    against ``query`` — a case-insensitive literal substring, or a regular
    expression when ``regex=True``. At most ``max_scan_files`` candidate
    files are scanned (default :data:`MAX_SCAN_FILES`). Returns at most
    ``max_results`` matches, each with file, line range, statement kind and
    the statement text (capped).
    """
    if not query:
        raise DatabaseError("Search query must not be empty.")
    pattern = None
    if regex:
        try:
            pattern = re.compile(query, re.IGNORECASE | re.DOTALL)
        except re.error as exc:
            raise DatabaseError(f"Invalid regular expression: {exc}") from None
    needle = query.lower()
    resolved_root = Path(root).resolve()

    def accept(path: Path, parts) -> bool:
        suffix = path.suffix.lower()
        if suffix in _SQL_EXTENSIONS:
            return True
        if suffix not in _MIGRATION_EXTENSIONS:
            return False
        parents = {part.lower() for part in parts[:-1]}
        return bool(parents & _MIGRATION_PARENT_DIRS)

    matches: list[dict] = []
    capped = False
    for path, _parts in _walk_candidate_files(
        resolved_root, excluded_dirs, index_path, accept, max_scan_files
    ):
        if len(matches) >= max_results:
            capped = True
            break
        try:
            if path.stat().st_size > MAX_SQL_FILE_BYTES:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for start_line, end_line, statement in _split_statements(text):
            haystack = statement if regex else statement.lower()
            if pattern is not None:
                matched = pattern.search(haystack) is not None
            else:
                matched = needle in haystack
            if not matched:
                continue
            if len(matches) >= max_results:
                capped = True
                break
            matches.append(
                {
                    "file": path.relative_to(resolved_root).as_posix(),
                    "start_line": start_line,
                    "end_line": end_line,
                    "kind": _statement_kind(statement),
                    "statement": statement[:MAX_STATEMENT_CHARS],
                }
            )
    return {"matches": matches, "truncated": capped}


def _has_unquoted_semicolon(text: str) -> bool:
    """True when ``text`` contains ``;`` outside quotes/identifiers."""
    in_string: str | None = None
    i = 0
    while i < len(text):
        ch = text[i]
        if in_string:
            if ch == "\\" and i + 1 < len(text):
                i += 2
                continue
            if ch == in_string:
                if i + 1 < len(text) and text[i + 1] == in_string:
                    i += 2  # doubled quote escape
                    continue
                in_string = None
            i += 1
            continue
        if ch in ("'", '"', "`"):
            in_string = ch
        elif ch == ";":
            return True
        i += 1
    return False


def _main_verb(cleaned: str) -> str:
    """Main verb of a statement: first depth-0 word for ``WITH``.

    CTE bodies live inside parentheses, so the first SELECT/INSERT/
    UPDATE/DELETE/VALUES word at paren depth 0 is the statement's
    actual operation (``WITH x AS (SELECT ...) INSERT ...`` -> INSERT).
    """
    first = cleaned.split(None, 1)[0].upper() if cleaned.split() else ""
    if first != "WITH":
        return first
    depth = 0
    i = 0
    while i < len(cleaned):
        ch = cleaned[i]
        if ch in ("'", '"', "`"):
            quote = ch
            i += 1
            while i < len(cleaned) and cleaned[i] != quote:
                i += 1
            i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and (ch.isalpha() or ch == "_"):
            start = i
            while i < len(cleaned) and (cleaned[i].isalnum() or cleaned[i] == "_"):
                i += 1
            word = cleaned[start:i].upper()
            if word in {"SELECT", "INSERT", "UPDATE", "DELETE", "VALUES"}:
                return word
            continue
        i += 1
    return ""


def validate_readonly_sql(sql: str) -> str:
    """Validate a single read-only statement and return its trimmed text.

    Trailing semicolons and surrounding whitespace are stripped; leading
    comments are removed. The statement must start with an allowlisted
    keyword (SELECT, WITH, EXPLAIN), resolve to a read-only main verb
    and contain no further statement separator outside quotes.
    """
    if not sql or not sql.strip():
        raise DatabaseError("SQL must not be empty.")
    cleaned = _strip_comments(sql.strip())
    if cleaned.rstrip().endswith(";"):
        cleaned = cleaned.rstrip()[:-1]
    cleaned = cleaned.strip()
    if not cleaned:
        raise DatabaseError("SQL must not be empty.")
    if _has_unquoted_semicolon(cleaned):
        raise DatabaseError("Exactly one statement is required.")
    first = cleaned.split(None, 1)[0].upper()
    if first not in _READONLY_PREFIXES:
        raise DatabaseError(
            f"Read-only query required: statement must start with "
            f"{'/'.join(sorted(_READONLY_PREFIXES))} (got {first})."
        )
    verb = _main_verb(cleaned)
    if verb not in {"SELECT", "VALUES", "EXPLAIN"}:
        raise DatabaseError(
            f"Read-only query required: statement must not modify data "
            f"(main verb {verb or 'unknown'})."
        )
    return cleaned


def _json_safe(value):
    """Convert a SQLite cell value into something ``json_result`` accepts."""
    if value is None or isinstance(value, (int, float, str, bool)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} bytes>"
    return str(value)


def run_query(
    root: Path,
    sql: str,
    database: str | None = None,
    max_rows: int = DEFAULT_MAX_QUERY_ROWS,
    excluded_dirs: frozenset[str] = frozenset(),
    index_path: Path | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Run one read-only SQL statement against a database file.

    Returns ``columns`` and at most ``max_rows`` rows, with ``truncated``
    true when more rows existed. The connection is read-only (``mode=ro``)
    and the statement runs under a progress-handler deadline.
    """
    statement = validate_readonly_sql(sql)
    path = resolve_database(root, database, excluded_dirs, index_path)
    conn = _connect(path, timeout)
    try:
        cursor = conn.execute(statement)
        columns = (
            [description[0] for description in cursor.description] if cursor.description else []
        )
        cap = max(1, int(max_rows))
        rows_raw = cursor.fetchmany(cap + 1)
        truncated = len(rows_raw) > cap
        rows = [[_json_safe(cell) for cell in row] for row in rows_raw[:cap]]
        return {
            "database": _display_path(root, path, index_path),
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
        }
    except DatabaseError:
        raise
    except sqlite3.Error as exc:
        raise DatabaseError(f"Query failed: {exc}") from None
    finally:
        conn.close()


def explain_query(
    root: Path,
    sql: str,
    database: str | None = None,
    excluded_dirs: frozenset[str] = frozenset(),
    index_path: Path | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Return the ``EXPLAIN QUERY PLAN`` rows for one read-only statement."""
    statement = validate_readonly_sql(sql)
    path = resolve_database(root, database, excluded_dirs, index_path)
    conn = _connect(path, timeout)
    try:
        planned = (
            statement
            if statement.upper().startswith("EXPLAIN")
            else f"EXPLAIN QUERY PLAN {statement}"
        )
        cursor = conn.execute(planned)
        rows = cursor.fetchmany(MAX_QUERY_PLAN_ROWS + 1)
        truncated = len(rows) > MAX_QUERY_PLAN_ROWS
        plan = [
            {"id": row[0], "parent": row[1], "notused": row[2], "detail": row[3]}
            for row in rows[:MAX_QUERY_PLAN_ROWS]
        ]
        return {
            "database": _display_path(root, path, index_path),
            "plan": plan,
            "truncated": truncated,
        }
    except DatabaseError:
        raise
    except sqlite3.Error as exc:
        raise DatabaseError(f"EXPLAIN failed: {exc}") from None
    finally:
        conn.close()
