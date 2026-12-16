
import json
from pathlib import Path


def save_index_metadata(
    storage_path: Path,
    model: str,
    dimensions: int,
    project: str,
    chunk_count: int,
):
    storage_path = Path(storage_path)
    storage_path.mkdir(parents=True, exist_ok=True)

    metadata = {
        "project": project,
        "embedding_model": model,
        "embedding_dimensions": dimensions,
        "chunk_count": chunk_count,
    }

    target = storage_path / "index_metadata.json"
    temporary = target.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    temporary.replace(target)


def load_index_metadata(storage_path: Path):
    target = Path(storage_path) / "index_metadata.json"

    if not target.exists():
        return None

    return json.loads(target.read_text(encoding="utf-8"))
