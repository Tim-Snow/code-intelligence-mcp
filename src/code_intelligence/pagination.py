"""Shared pagination helpers for MCP list tools.

Every list-returning MCP tool pages its results through a common
envelope so callers can page inside the tool instead of the harness
truncating or spilling a large result:

- ``clamp`` normalises a ``(limit, offset)`` pair to a safe window:
  ``limit`` in ``1..cap``, ``offset >= 0`` and ``offset + limit <= cap``.
- ``paginate`` slices a materialised sequence by that window.
- ``envelope`` builds the result dict with ``count``, the echoed
  ``offset``, ``total_available`` and ``truncated``, plus any extra
  keys the handler carries (e.g. the page rows themselves).

``truncated`` is exact when ``total_available`` is known: the page is
not at the end of the result set. When no total can be computed
(``total_available`` is ``None``), it falls back to the historical
heuristic: the page is full (``count == limit``).
"""

from __future__ import annotations

from dataclasses import dataclass

#: Default hard cap on rows per page (memory guard).
DEFAULT_CAP = 1000


@dataclass(frozen=True)
class Page:
    """One page of a result sequence, with the window it was read with."""

    items: tuple
    offset: int
    limit: int


def clamp(limit: int, offset: int = 0, cap: int = DEFAULT_CAP) -> tuple[int, int]:
    """Normalise a ``(limit, offset)`` pair into a safe paging window.

    ``limit`` is clamped to ``1..cap`` (after the offset guard), ``offset``
    to ``>= 0``, and the window is bounded so ``offset + limit <= cap``.
    An offset at or past ``cap`` yields an empty window (``limit == 0``)
    rather than erroring: paging past the end is a valid, empty result.
    """
    limit = max(1, int(limit))
    offset = max(0, int(offset))
    if offset >= cap:
        return 0, offset
    return min(limit, cap - offset), offset


def paginate(items: list | tuple, offset: int, limit: int) -> Page:
    """Slice ``items`` by a clamped ``(offset, limit)`` window.

    Slicing past the end of ``items`` is safe: the page is simply
    shorter, or empty when the offset is past the last item.
    """
    limit, offset = clamp(limit, offset)
    return Page(items=tuple(items[offset : offset + limit]), offset=offset, limit=limit)


def envelope(page: Page, total_available: int | None = None, **extra) -> dict:
    """Build the pagination envelope for a list tool result.

    ``total_available`` is the size of the full result set when the
    backing store can state it (exact SQLite/Qdrant count, or a
    candidate-bounded lower bound for hybrid search). When it is
    ``None`` the ``truncated`` flag falls back to the ``count == limit``
    heuristic. ``extra`` carries the handler's other result keys, e.g.
    ``results=page.items``.

    Contract: ``total_available`` is always the exact total item count,
    or ``None`` when it cannot be determined. It is never the length of
    a truncated or capped list. Handlers must source it from an exact
    count (store count, pre-cap ``len()`` of the full result, or the
    op's own ``total`` field) and pass ``None`` rather than a
    lower-bound ``len()`` when the backing data was bounded.
    """
    count = len(page.items)
    if total_available is not None:
        truncated = page.offset + count < total_available
    else:
        truncated = count == page.limit
    return {
        "count": count,
        "offset": page.offset,
        "total_available": total_available,
        "truncated": truncated,
        **extra,
    }
