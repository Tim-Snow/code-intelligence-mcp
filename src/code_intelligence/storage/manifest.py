
import hashlib
import json

from pathlib import Path


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def load_manifest(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}

    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(path: Path, manifest: dict[str, str]):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)

def compare_files(root: Path, files, previous: dict[str, str]):
    current = {
        file.relative_path: file_hash(file.path)
        for file in files
    }

    changed = {
        relative_path: digest
        for relative_path, digest in current.items()
        if previous.get(relative_path) != digest
    }

    deleted = set(previous) - set(current)

    unchanged = set(current) & set(previous) - set(changed)

    return current, changed, deleted, unchanged