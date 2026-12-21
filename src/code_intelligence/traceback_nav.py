"""Stack-trace navigation: map exception tracebacks onto the symbol index.

Turns a Python traceback (as produced by the interpreter or pytest's
``--tb=long`` output) into structured frames, resolves each frame onto the
smallest indexed code definition containing its line, attaches a bounded
static caller trace above every resolved symbol and orders the resolved
symbols into the traceback's call chain (outermost caller first).

Frame files are relativised against the project root when they are absolute
paths inside it, so frames written by a test run launched in the project
directory match the indexed ``file_path`` values. Frames whose file is not
indexed, or whose line lies outside every definition, are still reported
(with ``indexed``/``symbol`` reflecting that) so a traceback is never
silently shortened.

Everything here is pure over a :class:`LexicalStore`: no MCP server, no
network, no mutation of the index.
"""
from __future__ import annotations

import re
from pathlib import Path

from code_intelligence import navigation as nav
from code_intelligence.chunking.docs import DOC_CHUNK_KINDS
from code_intelligence.storage.lexical import LexicalStore

#: Cap on frames mapped from one traceback. Deep traces are reported with a
#: ``truncated`` flag rather than growing without bound.
MAX_FRAMES = 100

#: Cap on how many test failures the handler navigates when chaining from
#: ``get_test_failures``; the response's ``total_available`` still carries
#: the exact failure count.
MAX_FAILURES_TO_NAVIGATE = 10

#: Standard CPython traceback frame: ``File "path", line N, in function``.
_FRAME_RE = re.compile(r'File "([^"]+)", line (\d+)(?:, in (.+?))?\s*$', re.MULTILINE)

#: pytest short-form frame: ``app.py:3: in main`` or ``> pkg/mod.py:42: in
#: test_x``. Only used when no standard frames are found.
_PYTEST_FRAME_RE = re.compile(
    r"^\s*(?:>)?\s*([\w./\\-]+\.\w+):(\d+):\s+in\s+(\S+)\s*$",
    re.MULTILINE,
)

#: Best-effort exception line, e.g. ``ValueError: bad input``.
_EXCEPTION_RE = re.compile(
    r"^((?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*"
    r"(?:Error|Exception|Exit|Interrupt|Warning|Failure|Fatal|Abort|Panic))"
    r"\s*(?::\s*(.*))?$"
)

#: Frame markers that are traceback plumbing, never the exception line.
_NON_EXCEPTION_PREFIXES = ("File ", ">", "...", "#")


def _extract_exception(text: str) -> str | None:
    """Best-effort exception line: the last meaningful line naming an error class."""
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if not stripped or stripped.startswith(_NON_EXCEPTION_PREFIXES):
            continue
        # pytest prefixes traceback lines with an ``E`` gutter marker.
        candidate = re.sub(r"^E\s+", "", stripped)
        if _EXCEPTION_RE.match(candidate):
            return candidate
    return None


def parse_traceback(text: str) -> dict:
    """Parse traceback text into ``{"exception", "frames", "truncated"}``.

    Frames keep the traceback's order (outermost caller first, the raising
    frame last) as ``{"file", "line", "function"}``; ``function`` may be
    None. Standard CPython ``File "...", line N`` frames are preferred; when
    none are present, pytest short-form frames are parsed instead. The
    exception is the last line naming an error class, or None when the text
    does not carry one.
    """

    frames: list[dict] = []
    for match in _FRAME_RE.finditer(text):
        frames.append(
            {
                "file": match.group(1),
                "line": int(match.group(2)),
                "function": match.group(3),
            }
        )
    if not frames:
        for match in _PYTEST_FRAME_RE.finditer(text):
            frames.append(
                {
                    "file": match.group(1),
                    "line": int(match.group(2)),
                    "function": match.group(3),
                }
            )

    truncated = len(frames) > MAX_FRAMES
    return {
        "exception": _extract_exception(text),
        "frames": frames[:MAX_FRAMES],
        "truncated": truncated,
    }


def _relative_path(file: str, root: Path | str | None) -> str:
    """Relativise an absolute traceback path against the project root."""
    path = Path(file.replace("\\", "/"))
    if root is not None and path.is_absolute():
        try:
            return path.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            # Outside the project root: keep the path as written so the
            # frame stays visible even though it cannot be indexed here.
            return path.as_posix()
    return path.as_posix()


def _file_is_indexed(store: LexicalStore, project: str, file_path: str) -> bool:
    row = store.fetchone(
        "SELECT 1 FROM code_chunks_fts WHERE project = ? AND file_path = ? LIMIT 1",
        (project, file_path),
    )
    return row is not None


def _enclosing_definition(
    store: LexicalStore, project: str, file_path: str, line: int
) -> dict | None:
    """Smallest code definition containing ``line``, or None."""
    placeholders = ", ".join("?" for _ in DOC_CHUNK_KINDS)
    row = store.fetchone(
        "SELECT symbol_id, symbol_name, qualified_name, symbol_kind, "
        "start_line, end_line FROM code_chunks_fts "
        f"WHERE project = ? AND file_path = ? AND symbol_kind NOT IN ({placeholders}) "
        "AND start_line IS NOT NULL AND end_line IS NOT NULL "
        "AND start_line <= ? AND end_line >= ? "
        "ORDER BY (end_line - start_line) ASC, symbol_name ASC LIMIT 1",
        (project, file_path, *sorted(DOC_CHUNK_KINDS), line, line),
    )
    return dict(row) if row is not None else None


def navigate(
    store: LexicalStore,
    project: str,
    traceback_text: str,
    root: Path | str | None = None,
    max_depth: int = 2,
    limit: int = 20,
) -> dict:
    """Map one traceback onto indexed symbols and their caller chains.

    Returns ``{"exception", "frame_count", "truncated", "frames",
    "call_chain"}``. Each frame entry carries ``file`` (project-relative
    when it lies inside the root), ``line``, ``function``, ``indexed`` (the
    file has chunks in the project), ``symbol`` (the smallest enclosing code
    definition, with ``symbol_id``/``symbol_name``/``qualified_name``/
    ``symbol_kind``/``start_line``/``end_line``) and, when a symbol resolved,
    ``callers``: the bounded static caller trace from
    :func:`code_intelligence.navigation.trace_symbol` above that symbol
    (``{"hops", "truncated"}``, cached per symbol name). ``call_chain`` lists
    the resolved symbol names in traceback order (outermost caller first,
    consecutive duplicates collapsed). Resolution is best-effort and
    name-based; unresolved frames keep their file and line for inspection.
    """
    parsed = parse_traceback(traceback_text)

    indexed_cache: dict[str, bool] = {}
    caller_cache: dict[str, dict] = {}
    frames: list[dict] = []
    call_chain: list[str] = []

    for frame in parsed["frames"]:
        file_rel = _relative_path(frame["file"], root)
        if file_rel not in indexed_cache:
            indexed_cache[file_rel] = _file_is_indexed(store, project, file_rel)
        indexed = indexed_cache[file_rel]

        symbol = (
            _enclosing_definition(store, project, file_rel, frame["line"])
            if indexed
            else None
        )

        entry: dict = {
            "file": file_rel,
            "line": frame["line"],
            "function": frame["function"],
            "indexed": indexed,
            "symbol": symbol,
        }

        if symbol is not None:
            name = symbol["symbol_name"]
            if name not in caller_cache:
                trace = nav.trace_symbol(
                    store, project, name, max_depth=max_depth, limit=limit
                )
                caller_cache[name] = {
                    "hops": trace["hops"],
                    "truncated": trace["truncated"],
                }
            entry["callers"] = caller_cache[name]
            if not call_chain or call_chain[-1] != name:
                call_chain.append(name)

        frames.append(entry)

    return {
        "exception": parsed["exception"],
        "frame_count": len(parsed["frames"]),
        "truncated": parsed["truncated"],
        "frames": frames,
        "call_chain": call_chain,
    }