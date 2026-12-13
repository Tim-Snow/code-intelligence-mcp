from dataclasses import dataclass
from pathlib import Path
import subprocess


LANGUAGES = {
    ".ts": "typescript",
    ".tsx": "tsx",
    ".mts": "typescript",
    ".cts": "typescript",
    ".rs": "rust",
    ".go": "go",
}

MAX_FILE_SIZE = 2 * 1024 * 1024  # 2 MB


@dataclass
class SourceFile:
    path: Path
    relative_path: str
    language: str
    size: int


def discover_files(project_root: Path) -> list[SourceFile]:
    project_root = project_root.resolve()

    if not (project_root / ".git").exists():
        raise RuntimeError(f"Not a Git repository: {project_root}")

    result = subprocess.run(
        [
            "git",
            "-C",
            str(project_root),
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ],
        capture_output=True,
        check=True,
    )

    files = []

    for entry in result.stdout.decode("utf-8", errors="replace").split("\0"):
        if not entry:
            continue

        relative = Path(entry)
        extension = relative.suffix.lower()
        language = LANGUAGES.get(extension)

        if language is None:
            continue

        path = project_root / relative

        if not path.is_file() or path.is_symlink():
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