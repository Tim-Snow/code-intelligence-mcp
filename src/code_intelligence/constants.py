"""Shared default values for local service endpoints and connection settings.

Centralising these keeps the server, the indexing CLI, the evaluation scripts
and the stores from drifting apart on the same literal defaults.
"""

from pathlib import Path

DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_QDRANT_TIMEOUT = 60

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"

DEFAULT_EMBEDDING_MODEL = "qwen3-embedding:4b"

BASE_DIR = Path(__file__).resolve().parents[2]


def resolve_index_path(name: str, config: dict) -> Path:
    """Resolve a project's index directory from its configuration entry.

    ``index_path`` is optional in ``projects.yaml``; when unset the project
    defaults to ``<repo>/data/indexes/<name>`` so each project keeps its own
    deterministic index directory.
    """
    raw = (config or {}).get("index_path")
    return Path(raw if raw else BASE_DIR / "data" / "indexes" / name).resolve()
