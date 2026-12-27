"""Shared command-line helpers for the diagnostic scripts in this directory.

The scripts here are development-time inspection tools; they are not part
of the installed package and are not collected by pytest. Run them as
``python scripts/<name>.py --root <project-source-directory>`` from the
repository root with the virtual environment active.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def root_parser(description: str) -> argparse.ArgumentParser:
    """Build a parser whose only required argument is the project source root."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="absolute path of the project source directory to inspect",
    )
    return parser


def project_name(root: Path) -> str:
    """Derive the project name used by chunk metadata from the source root."""
    return root.resolve().name
