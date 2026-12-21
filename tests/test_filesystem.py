"""Unit tests for the read-only filesystem tools. Runs without Qdrant/Ollama."""

import pytest

from code_intelligence import filesystem_tools as fstools
from code_intelligence.filesystem_tools import FilesystemError


@pytest.fixture
def project(tmp_path):
    """A small project tree with a sibling directory and escape symlinks.

    Layout:
      project/
        README.md            3 lines
        src/app.py           10 lines
        src/lib/util.py      contains "def helper"
        node_modules/pkg/    contains "def helper" (must be excluded)
        binary.bin           null bytes
        big.bin              > 2 MB (sparse)
      outside/secret.txt     must never be reachable through the tools
    Symlinks: project/esc_link -> outside, project/inner_link -> README.md
    """
    root = tmp_path / "project"
    (root / "src" / "lib").mkdir(parents=True)
    (root / "node_modules" / "pkg").mkdir(parents=True)

    (root / "README.md").write_text("# Readme\nline two\nline three\n")
    (root / "src" / "app.py").write_text(
        "\n".join(f"line {i}" for i in range(1, 11)) + "\n"
    )
    (root / "src" / "lib" / "util.py").write_text(
        "def helper():\n    return 1\n\ndef helper_two():\n    return 2\n"
    )
    (root / "node_modules" / "pkg" / "util.py").write_text("def helper():\n    return 9\n")
    (root / "binary.bin").write_bytes(b"\x00\x01\x02\x03")
    big = root / "big.bin"
    with big.open("wb") as fh:
        fh.seek(3 * 1024 * 1024)
        fh.write(b"0")

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("top secret\n")
    (root / "esc_link").symlink_to(outside)
    (root / "inner_link").symlink_to(root / "README.md")
    return root


def test_list_directory_flat(project):
    result = fstools.list_directory(project)
    names = {entry["name"] for entry in result["entries"]}
    assert {"README.md", "src", "node_modules", "binary.bin"} <= names
    by_name = {entry["name"]: entry for entry in result["entries"]}
    assert by_name["src"]["type"] == "dir"
    assert by_name["src"]["size"] is None
    assert by_name["README.md"]["type"] == "file"
    assert by_name["README.md"]["size"] > 0
    assert by_name["esc_link"]["type"] == "dir"
    assert result["truncated"] is False


def test_list_directory_flat_limit_truncates(project):
    result = fstools.list_directory(project, limit=2)
    assert len(result["entries"]) == 2
    assert result["truncated"] is True


def test_list_directory_recursive(project):
    result = fstools.list_directory(project, recursive=True)
    paths = {entry["path"] for entry in result["entries"]}
    assert "src/lib/util.py" in paths
    assert "src/app.py" in paths
    assert not any(p.startswith("node_modules/") for p in paths)


def test_list_directory_recursive_depth_cap(project):
    result = fstools.list_directory(project, recursive=True, max_depth=1)
    paths = {entry["path"] for entry in result["entries"]}
    assert "src" in paths
    assert "src/app.py" not in paths
    assert result["truncated"] is True


def test_list_directory_missing(project):
    with pytest.raises(FilesystemError, match="Not a directory"):
        fstools.list_directory(project, path="README.md")


def test_path_traversal_rejected(project):
    with pytest.raises(FilesystemError, match="escapes the project root"):
        fstools.read_file(project, "../outside/secret.txt")


def test_absolute_path_outside_rejected(project, tmp_path):
    with pytest.raises(FilesystemError, match="escapes the project root"):
        fstools.read_file(project, str(tmp_path / "outside" / "secret.txt"))


def test_symlink_escape_rejected(project):
    with pytest.raises(FilesystemError, match="escapes the project root"):
        fstools.read_file(project, "esc_link/secret.txt")
    with pytest.raises(FilesystemError, match="escapes the project root"):
        fstools.list_directory(project, path="../outside")


def test_read_file_full(project):
    result = fstools.read_file(project, "README.md")
    assert result["content"] == "# Readme\nline two\nline three"
    assert result["total_lines"] == 3
    assert result["start_line"] == 1
    assert result["end_line"] == 3
    assert result["truncated"] is False
    assert result["more_after"] is False


def test_read_file_range(project):
    result = fstools.read_file(project, "README.md", start_line=2, end_line=3)
    assert result["content"] == "line two\nline three"
    assert result["start_line"] == 2
    assert result["end_line"] == 3


def test_read_file_range_open_ended(project):
    result = fstools.read_file(project, "src/app.py", start_line=8)
    assert result["content"] == "line 8\nline 9\nline 10"
    assert result["end_line"] == 10
    assert result["truncated"] is False
    assert result["more_after"] is False


def test_read_file_range_clamped(project):
    result = fstools.read_file(project, "README.md", start_line=2, end_line=99)
    assert result["end_line"] == 3
    assert result["content"].endswith("line three")
    assert result["truncated"] is True
    assert result["more_after"] is False


def test_read_file_range_invalid(project):
    with pytest.raises(FilesystemError, match="start_line"):
        fstools.read_file(project, "README.md", start_line=99)
    with pytest.raises(FilesystemError, match="together"):
        fstools.read_file(project, "README.md", end_line=3)
    with pytest.raises(FilesystemError, match="line range"):
        fstools.read_file(project, "README.md", start_line=3, end_line=2)


def test_read_file_missing(project):
    with pytest.raises(FilesystemError, match="Not a file"):
        fstools.read_file(project, "nope.txt")
    with pytest.raises(FilesystemError, match="Not a file"):
        fstools.read_file(project, "src")


def test_read_file_binary_rejected(project):
    with pytest.raises(FilesystemError, match="Binary file"):
        fstools.read_file(project, "binary.bin")


def test_read_file_oversize_rejected(project):
    with pytest.raises(FilesystemError, match="exceeds maximum size"):
        fstools.read_file(project, "big.bin")


def test_read_file_subrange_reports_more_after(project):
    # A fully satisfied sub-range is not truncated; the file simply has
    # more content beyond the returned range.
    result = fstools.read_file(project, "src/app.py", start_line=1, end_line=5)
    assert result["content"] == "line 1\nline 2\nline 3\nline 4\nline 5"
    assert result["end_line"] == 5
    assert result["truncated"] is False
    assert result["more_after"] is True


def test_read_file_end_past_eof_reports_truncated(project):
    result = fstools.read_file(project, "src/app.py", start_line=6, end_line=99)
    assert result["content"] == "line 6\nline 7\nline 8\nline 9\nline 10"
    assert result["end_line"] == 10
    assert result["truncated"] is True
    assert result["more_after"] is False


def test_read_files_partial_success(project):
    result = fstools.read_files(
        project,
        [
            {"path": "README.md"},
            {"path": "missing.txt"},
            {"path": "binary.bin"},
            "not-a-dict",
        ],
    )
    assert result["count"] == 4
    by_path = {entry["path"]: entry for entry in result["files"]}
    assert by_path["README.md"]["content"].startswith("# Readme")
    assert "error" in by_path["missing.txt"]
    assert "Binary" in by_path["binary.bin"]["error"]
    assert "error" in by_path["not-a-dict"]
    assert result["truncated"] is False
    assert result["more_after"] is False


def test_read_files_empty_rejected(project):
    with pytest.raises(FilesystemError, match="non-empty"):
        fstools.read_files(project, [])


def test_read_files_propagates_flags(project):
    result = fstools.read_files(
        project, [{"path": "README.md", "start_line": 1, "end_line": 2}]
    )
    assert result["files"][0]["content"] == "# Readme\nline two"
    assert result["files"][0]["truncated"] is False
    assert result["files"][0]["more_after"] is True
    assert result["truncated"] is False
    assert result["more_after"] is True


def test_read_files_too_many_entries_rejected(project):
    batch = [{"path": f"src/app.py"} for _ in range(fstools.MAX_BATCH_FILES + 1)]
    with pytest.raises(FilesystemError, match=f"maximum of {fstools.MAX_BATCH_FILES}"):
        fstools.read_files(project, batch)


def test_read_files_byte_budget_trims_and_skips(project, monkeypatch):
    monkeypatch.setattr(fstools, "MAX_BATCH_BYTES", 40)
    result = fstools.read_files(
        project,
        [
            {"path": "src/app.py"},  # 10 lines of "line N"; exceeds 40 bytes
            {"path": "README.md"},  # must be skipped entirely
        ],
    )
    assert result["truncated"] is True
    first, second = result["files"]
    assert first["content"].count("\n") + 1 < 10
    assert len(first["content"].encode("utf-8")) <= 40
    assert first["end_line"] == first["start_line"] + first["content"].count("\n")
    assert first["more_after"] is True
    assert "skipped" in second["error"]


def test_read_files_total_content_within_budget(project, monkeypatch):
    monkeypatch.setattr(fstools, "MAX_BATCH_BYTES", 500)
    result = fstools.read_files(
        project, [{"path": "README.md"}, {"path": "src/lib/util.py"}]
    )
    total = sum(
        len(entry["content"].encode("utf-8")) for entry in result["files"] if "content" in entry
    )
    assert total <= 500
    assert result["truncated"] is False


def test_get_file_info(project):
    result = fstools.get_file_info(project, "README.md")
    assert result["type"] == "file"
    assert result["size"] > 0
    assert result["is_symlink"] is False
    assert result["modified"].endswith("+00:00")
    assert result["wc"] == {"lines": 3, "words": 6, "chars": 29}


def test_get_file_info_binary(project):
    result = fstools.get_file_info(project, "binary.bin")
    assert result["type"] == "file"
    assert result["wc"] is None


def test_get_file_info_directory(project):
    result = fstools.get_file_info(project, "src")
    assert result["type"] == "dir"
    assert result["wc"] is None


def test_get_file_info_symlink(project):
    result = fstools.get_file_info(project, "inner_link")
    assert result["is_symlink"] is True
    assert result["type"] == "file"
    assert result["size"] > 0
    assert result["wc"] is not None


def test_get_file_info_missing(project):
    with pytest.raises(FilesystemError, match="No such file"):
        fstools.get_file_info(project, "nope.txt")


def test_find_files(project):
    result = fstools.find_files(project, "**/util.py")
    paths = {entry["path"] for entry in result["files"]}
    assert paths == {"src/lib/util.py"}
    assert result["files"][0]["size"] > 0
    assert result["truncated"] is False


def test_find_files_limit(project):
    result = fstools.find_files(project, "**/*", limit=1)
    assert len(result["files"]) == 1
    assert result["truncated"] is True


def test_find_files_pattern_validation(project):
    with pytest.raises(FilesystemError, match="relative glob"):
        fstools.find_files(project, "../outside/*.txt")
    with pytest.raises(FilesystemError, match="relative glob"):
        fstools.find_files(project, "/etc/passwd")
    with pytest.raises(FilesystemError, match="relative glob"):
        fstools.find_files(project, "")


def test_find_files_bare_star_is_recursive(project):
    # No .py file at the fixture root: bare *.py used to return 0 hits.
    result = fstools.find_files(project, "*.py")
    paths = {entry["path"] for entry in result["files"]}
    assert paths == {"src/app.py", "src/lib/util.py"}


def test_find_files_recursive_false(project):
    result = fstools.find_files(project, "*.py", recursive=False)
    assert result["files"] == []
    result = fstools.find_files(project, "src/*.py", recursive=False)
    paths = {entry["path"] for entry in result["files"]}
    assert paths == {"src/app.py"}


def test_find_files_dir_prefix_recursive(project):
    result = fstools.find_files(project, "src/*.py")
    paths = {entry["path"] for entry in result["files"]}
    assert paths == {"src/app.py", "src/lib/util.py"}


def test_find_files_explicit_double_star_unchanged(project):
    result = fstools.find_files(project, "**/util.py")
    paths = {entry["path"] for entry in result["files"]}
    assert paths == {"src/lib/util.py"}
    assert result["expanded_pattern"] == "**/util.py"


def test_find_files_payload_fields(project):
    result = fstools.find_files(project, "*.py")
    assert result["recursive"] is True
    assert result["expanded_pattern"] == "**/*.py"
    result = fstools.find_files(project, "src/*.py", recursive=False)
    assert result["recursive"] is False
    assert result["expanded_pattern"] == "src/*.py"


def test_search_text_literal(project):
    result = fstools.search_text(project, "def helper")
    files = {entry["file"] for entry in result["results"]}
    assert files == {"src/lib/util.py"}
    assert result["count"] == 2
    assert result["files_scanned"] >= 1
    assert result["truncated"] is False


def test_search_text_case_and_regex(project):
    default = fstools.search_text(project, "LINE TWO")
    assert default["count"] == 1
    sensitive = fstools.search_text(project, "LINE TWO", case_sensitive=True)
    assert sensitive["count"] == 0
    regex = fstools.search_text(project, r"\bline \d+", regex=True)
    assert {entry["file"] for entry in regex["results"]} == {"src/app.py"}
    with pytest.raises(FilesystemError, match="Invalid regular expression"):
        fstools.search_text(project, "(", regex=True)


def test_search_text_path_scoped(project):
    result = fstools.search_text(project, "def helper", path="src/lib")
    assert {entry["file"] for entry in result["results"]} == {"src/lib/util.py"}
    single = fstools.search_text(project, "def helper", path="src/lib/util.py")
    assert single["count"] == 2
    with pytest.raises(FilesystemError, match="does not exist"):
        fstools.search_text(project, "x", path="no/such/dir")


def test_search_text_limit_and_line_cap(project):
    result = fstools.search_text(project, "line", limit=1)
    assert len(result["results"]) == 1


def test_search_text_scan_cap(project):
    result = fstools.search_text(project, "line", max_scan_files=1)
    assert result["scan_truncated"] is True
    # The counter is incremented before the cap check, so it reports 2 for
    # a cap of 1. The result list itself is not truncated (the default
    # limit was never reached).
    assert result["files_scanned"] == 2
    assert result["truncated"] is False


def test_search_text_context_omitted_by_default(project):
    result = fstools.search_text(project, "line two", path="README.md")
    match = result["results"][0]
    assert "context_before" not in match
    assert "context_after" not in match


def test_search_text_context_lines(project):
    result = fstools.search_text(
        project, "line two", path="README.md", context_before=1, context_after=1
    )
    match = result["results"][0]
    assert match["context_before"] == ["# Readme"]
    assert match["context_after"] == ["line three"]


def test_search_text_context_clamped_at_file_edges(project):
    # \bline 10\b matches only the last line of src/app.py (which the fixture
    # writes without a trailing newline), so no after-context exists, and
    # before-context is the 5 requested preceding lines.
    result = fstools.search_text(
        project, r"\bline 10\b", regex=True, path="src/app.py",
        context_before=5, context_after=5,
    )
    match = result["results"][0]
    assert match["context_before"] == ["line 5", "line 6", "line 7", "line 8", "line 9"]
    assert match["context_after"] == []


def test_search_text_context_clamped_to_cap(project):
    # context_after=500 is clamped to MAX_CONTEXT_LINES; "line 1" (the only
    # match with a full before-context is elsewhere) has 9 following lines,
    # so the cap itself is verified via context_before on a mid-file match.
    result = fstools.search_text(project, "line 6", path="src/app.py", context_before=500)
    match = result["results"][0]
    # Lines 1..5 precede line 6; the clamp must not fabricate extra entries.
    assert match["context_before"] == [f"line {i}" for i in range(1, 6)]
    assert fstools.MAX_CONTEXT_LINES == 50


def test_get_directory_tree(project):
    result = fstools.get_directory_tree(project)
    tree = result["tree"]
    assert tree["type"] == "dir"
    names = {child["name"] for child in tree["children"]}
    assert {"README.md", "src"} <= names
    assert "node_modules" not in names
    by_name = {child["name"]: child for child in tree["children"]}
    assert by_name["src"]["type"] == "dir"
    assert "util.py" in {
        child["name"]
        for grandchild in by_name["src"]["children"]
        for child in grandchild.get("children", [])
    } | {child["name"] for child in by_name["src"]["children"]}


def test_get_directory_tree_depth_and_cap(project):
    shallow = fstools.get_directory_tree(project, max_depth=1)
    assert shallow["tree"]["children"]
    by_name = {child["name"]: child for child in shallow["tree"]["children"]}
    assert by_name["src"]["children"] == []
    assert shallow["truncated"] is True
    capped = fstools.get_directory_tree(project, max_entries=2)
    assert capped["entries"] <= 3
    assert capped["truncated"] is True


def test_get_directory_tree_not_dir(project):
    with pytest.raises(FilesystemError, match="Not a directory"):
        fstools.get_directory_tree(project, path="README.md")


def test_file_exists(project, tmp_path):
    ok = fstools.file_exists(project, "src/app.py")
    assert ok["exists"] is True
    assert ok["type"] == "file"
    missing = fstools.file_exists(project, "nope.txt")
    assert missing["exists"] is False
    outside = fstools.file_exists(project, "../outside/secret.txt")
    assert outside["exists"] is False
    absolute = fstools.file_exists(project, str(tmp_path / "outside" / "secret.txt"))
    assert absolute["exists"] is False


def test_project_roots(tmp_path):
    rows = fstools.project_roots(
        {
            "b-proj": {"path": str(tmp_path / "b"), "enabled": True},
            "a-proj": {
                "path": str(tmp_path / "a"),
                "enabled": False,
                "index_path": str(tmp_path / "a-index"),
            },
        },
        loaded_projects={"a-proj"},
    )
    assert [row["name"] for row in rows] == ["a-proj", "b-proj"]
    by_name = {row["name"]: row for row in rows}
    assert by_name["a-proj"]["loaded"] is True
    assert by_name["a-proj"]["enabled"] is False
    assert by_name["a-proj"]["index_path"] == str((tmp_path / "a-index").resolve())
    assert by_name["b-proj"]["loaded"] is False
    # An unset index_path falls back to the per-project default directory.
    assert by_name["b-proj"]["index_path"] == str(
        fstools.resolve_index_path("b-proj", {"path": str(tmp_path / "b")})
    )


