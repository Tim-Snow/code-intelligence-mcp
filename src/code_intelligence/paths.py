"""Shared relative-path normalization.

One implementation for the rule every caller-supplied project-relative
path must satisfy: no absolute paths, no ``..`` components, no empty
or ``.`` result. Callers wrap :class:`ValueError` in their own error
type (``GitError``, ``ExecutionError`` or a tool error payload).
"""

from __future__ import annotations

from pathlib import Path


def relative_posix_path(path: str) -> str:
    """Normalize a caller-supplied project-relative path to POSIX form.

    Backslashes are treated as separators. Raises :class:`ValueError`
    for absolute paths, ``..`` components, empty input and ``.``.
    """
    relative = Path(str(path).replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Path must be relative to the project root.")
    posix = relative.as_posix()
    if not posix or posix == ".":
        raise ValueError("Path must not be empty.")
    return posix
