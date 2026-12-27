"""Unit tests for the shared pagination helpers (clamp / paginate / envelope)."""

import pytest

from code_intelligence.pagination import DEFAULT_CAP, Page, clamp, envelope, paginate

# --- clamp -----------------------------------------------------------------


def test_clamp_defaults():
    assert clamp(50) == (50, 0)


def test_clamp_limits_below_one():
    assert clamp(0) == (1, 0)
    assert clamp(-5) == (1, 0)


def test_clamp_limits_above_cap():
    assert clamp(1000) == (1000, 0)
    assert clamp(5000) == (1000, 0)
    assert clamp(5000, cap=100) == (100, 0)


def test_clamp_negative_offset():
    assert clamp(10, offset=-3) == (10, 0)


def test_clamp_offset_plus_limit_cap():
    # The window must stay within the cap: limit shrinks, offset keeps.
    assert clamp(800, offset=300) == (700, 300)
    assert clamp(2000, offset=900) == (100, 900)


def test_clamp_offset_at_or_past_cap():
    assert clamp(10, offset=DEFAULT_CAP) == (0, DEFAULT_CAP)
    assert clamp(10, offset=DEFAULT_CAP + 500) == (0, DEFAULT_CAP + 500)


def test_clamp_coerces_int_like_values():
    assert clamp("10", offset="2") == (10, 2)


def test_clamp_rejects_non_numeric():
    with pytest.raises((TypeError, ValueError)):
        clamp("ten")


# --- paginate --------------------------------------------------------------


def _items(n: int) -> list[int]:
    return list(range(n))


def test_paginate_first_page():
    page = paginate(_items(10), offset=0, limit=3)
    assert page.items == (0, 1, 2)
    assert page.offset == 0
    assert page.limit == 3


def test_paginate_middle_page():
    page = paginate(_items(10), offset=3, limit=3)
    assert page.items == (3, 4, 5)


def test_paginate_short_tail_page():
    page = paginate(_items(10), offset=8, limit=3)
    assert page.items == (8, 9)


def test_paginate_offset_past_end():
    page = paginate(_items(10), offset=20, limit=3)
    assert page.items == ()
    assert page.offset == 20


def test_paginate_limit_larger_than_sequence():
    page = paginate(_items(2), offset=0, limit=50)
    assert page.items == (0, 1)


def test_paginate_accepts_tuples():
    assert paginate((7, 8, 9), 1, 5).items == (8, 9)


def test_paginate_honours_cap():
    page = paginate(_items(2000), offset=900, limit=2000)
    assert page.limit == 100
    assert len(page.items) == 100
    assert page.items[0] == 900


# --- envelope --------------------------------------------------------------


def _page(items: tuple, offset: int, limit: int) -> Page:
    return Page(items=items, offset=offset, limit=limit)


def test_envelope_exact_total_first_page():
    env = envelope(_page((1, 2, 3), 0, 3), total_available=10, results="rows")
    assert env == {
        "count": 3,
        "offset": 0,
        "total_available": 10,
        "truncated": True,
        "results": "rows",
    }


def test_envelope_exact_total_last_page():
    env = envelope(_page((8, 9), 8, 3), total_available=10)
    assert env["count"] == 2
    assert env["truncated"] is False


def test_envelope_exact_total_offset_past_end():
    env = envelope(_page((), 20, 3), total_available=10)
    assert env["count"] == 0
    assert env["offset"] == 20
    assert env["truncated"] is False


def test_envelope_exact_total_zero_hits():
    env = envelope(_page((), 0, 10), total_available=0)
    assert env["count"] == 0
    assert env["truncated"] is False


def test_envelope_unknown_total_full_page():
    # Heuristic fallback: full page with no total means "maybe more".
    env = envelope(_page((1, 2, 3), 0, 3), total_available=None)
    assert env["total_available"] is None
    assert env["truncated"] is True


def test_envelope_unknown_total_short_page():
    env = envelope(_page((1, 2), 0, 3), total_available=None)
    assert env["truncated"] is False
