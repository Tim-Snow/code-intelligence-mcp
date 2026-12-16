
from dataclasses import dataclass
from pathlib import Path


LANGUAGES = {
    ".ts": "typescript",
    ".tsx": "tsx",
    ".mts": "typescript",
    ".cts": "typescript",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".py": "python",
    ".pyi": "python",
}

EXCLUDED_DIRS = {
    ".git",
    ".gradle",
    ".idea",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "target",
    "vendor",
}

MAX_FILE_SIZE = 2 * 1024 * 1024  # 2 MB


@dataclass
class SourceFile:
    path: Path
    relative_path: str
    language: str
    size: int


def discover_file(project_root: Path, path: Path) -> SourceFile | None:
    project_root = project_root.resolve()
    path = path.absolute()

    try:
        relative = path.relative_to(project_root)
    except ValueError:
        return None

    if not path.is_file() or path.is_symlink():
        return None

    if any(part in EXCLUDED_DIRS for part in relative.parts[:-1]):
        return None

    language = LANGUAGES.get(path.suffix.lower())
    if language is None:
        return None

    size = path.stat().st_size
    if size > MAX_FILE_SIZE:
        return None

    return SourceFile(
        path=path,
        relative_path=relative.as_posix(),
        language=language,
        size=size,
    )


def discover_files(project_root: Path) -> list[SourceFile]:
    project_root = project_root.resolve()

    if not project_root.is_dir():
        raise RuntimeError(f"Project directory does not exist: {project_root}")

    files = []

    for path in project_root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue

        relative = path.relative_to(project_root)

        if any(part in EXCLUDED_DIRS for part in relative.parts[:-1]):
            continue

        language = LANGUAGES.get(path.suffix.lower())

        if language is None:
            continue

        size = path.stat().st_size

        if size > MAX_FILE_SIZE:
            continue

        files.append(
            SourceFile(
                path=path,
                relative_path=relative.as_posix(),
                language=language,
                size=size,
            )
        )

    return sorted(files, key=lambda f: f.relative_path)
