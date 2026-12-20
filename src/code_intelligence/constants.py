"""Shared default values for local service endpoints and connection settings.

Centralising these keeps the server, the indexing CLI, the evaluation scripts
and the stores from drifting apart on the same literal defaults.
"""

DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_QDRANT_TIMEOUT = 60

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"

DEFAULT_EMBEDDING_MODEL = "qwen3-embedding:4b"