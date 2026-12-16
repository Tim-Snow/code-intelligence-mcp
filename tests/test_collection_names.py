"""Pure-unit tests for the per-project Qdrant collection naming scheme."""

import pytest

from code_intelligence.storage.qdrant import (
    MAX_COLLECTION_NAME_LENGTH,
    collection_name_for,
    legacy_collection_name_for,
)


def test_name_is_deterministic():
    assert (
        collection_name_for("advent-of-code")
        == collection_name_for("advent-of-code")
    )


def test_collision_pair_maps_to_distinct_collections():
    first = collection_name_for("my-project")
    second = collection_name_for("my_project")

    # Both sanitize to the same base, so the disambiguating hash
    # suffix is what must keep them apart.
    assert first.startswith("code_chunks__my_project_")
    assert second.startswith("code_chunks__my_project_")
    assert first != second


def test_names_contain_only_allowed_characters():
    name = collection_name_for("My Project v2.1!")

    assert name[0].isalnum()
    assert all(ch.isalnum() or ch == "_" for ch in name)


@pytest.mark.parametrize(
    "project",
    ["", "___", "!!!", "..."],
)
def test_non_derivable_project_names_rejected(project):
    with pytest.raises(ValueError):
        collection_name_for(project)


def test_unicode_project_name():
    name = collection_name_for("proj-été-项目")

    # Non-ASCII characters are dropped by sanitization.
    assert name.startswith("code_chunks__proj_t_")
    assert all(ch.isascii() for ch in name)

    # Same sanitized base, different original -> distinct collections.
    assert name != collection_name_for("proj-t")


def test_very_long_names_stay_within_qdrant_limit():
    short = collection_name_for("a" * 500)
    long = collection_name_for("a" * 501)

    assert len(short) <= MAX_COLLECTION_NAME_LENGTH
    assert len(long) <= MAX_COLLECTION_NAME_LENGTH
    # The hash is derived from the full original name, so truncating
    # the sanitized prefix must not collapse distinct projects.
    assert short != long


def test_legacy_name_differs_from_current_name():
    project = "my-project"

    legacy = legacy_collection_name_for(project)
    current = collection_name_for(project)

    assert legacy == "code_chunks__my_project"
    assert legacy != current
