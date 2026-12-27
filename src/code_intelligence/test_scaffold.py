"""Synthesize a test scaffold for a symbol from the project's test conventions.

This is the core logic behind the ``generate_test_scaffold`` MCP tool. It
resolves a symbol's indexed definitions, finds the test files that already
reference the symbol, learns the project's test conventions from the existing
test files on disk (framework, class-vs-function style, directory and naming
pattern) and then derives a target test path plus ready-to-edit scaffold text
for the symbol. Everything is read-only: no index writes, no file writes.

Like :mod:`code_intelligence.navigation`, every function takes the lexical
store and project name explicitly so it is independent of the MCP server and
easy to test against an in-memory store.
"""

from __future__ import annotations

import re
from pathlib import Path

from code_intelligence.chunking.docs import DOC_CHUNK_KINDS
from code_intelligence.retrieval.hybrid import is_test_chunk
from code_intelligence.storage.lexical import LexicalStore

#: Bounds for the convention-learning pass. Kept small: one scaffold call
#: reads at most ``MAX_SAMPLE_FILES`` test files of at most
#: ``MAX_SAMPLE_CHARS`` characters each, and scans at most
#: ``MAX_INDEXED_PATHS`` indexed file paths for test-file candidates.
MAX_SAMPLE_FILES = 3
MAX_SAMPLE_CHARS = 20_000
MAX_INDEXED_PATHS = 500

#: Cap on the definitions reported for one symbol name.
MAX_DEFINITIONS = 10


def _python_name(symbol: str) -> str:
    """Snake_case identifier for a symbol name (accepts any identifier style)."""
    name = re.sub(r"[^0-9A-Za-z]+", "_", symbol).strip("_")
    if not name:
        return "subject"
    return name.lower()


def _go_name(symbol: str) -> str:
    """Go-style exported identifier: first letter upper-cased, rest kept."""
    name = re.sub(r"[^0-9A-Za-z]+", "", symbol)
    if not name:
        return "Subject"
    return name[0].upper() + name[1:]


def _java_name(symbol: str) -> str:
    """PascalCase class-style identifier for a symbol name."""
    parts = [part for part in re.split(r"[^0-9A-Za-z]+", symbol) if part]
    if not parts:
        return "Subject"
    return "".join(part[0].upper() + part[1:] for part in parts)


def _definition_rows(store: LexicalStore, project: str, symbol_name: str) -> list[dict]:
    placeholders = ", ".join("?" for _ in DOC_CHUNK_KINDS)
    rows = store.fetchall(
        "SELECT symbol_id, symbol_kind, language, file_path, qualified_name, "
        "start_line, end_line FROM code_chunks "
        "WHERE project = ? AND symbol_name = ? "
        f"AND symbol_kind NOT IN ({placeholders}) "
        "ORDER BY file_path, start_line LIMIT ?",
        (project, symbol_name, *sorted(DOC_CHUNK_KINDS), MAX_DEFINITIONS),
    )
    return [dict(row) for row in rows]


def _existing_test_hits(store: LexicalStore, project: str, symbol_name: str) -> list[dict]:
    """Test files that already reference the symbol (edges plus lexical hits)."""
    hits: dict[str, set[str]] = {}
    for row in store.edges_for_name(project, symbol_name, limit=200):
        src_file = row.get("src_file") or ""
        if is_test_chunk(src_file, row.get("src_symbol") or ""):
            hits.setdefault(src_file, set()).add(row.get("src_symbol") or symbol_name)
    for row in store.search(query=symbol_name, project=project, limit=40):
        file_path = row["file_path"]
        if is_test_chunk(file_path, row["symbol_name"]):
            hits.setdefault(file_path, set()).add(row["symbol_name"])
    return [
        {"file_path": path, "test_symbols": sorted(names)} for path, names in sorted(hits.items())
    ]


def _indexed_test_files(store: LexicalStore, project: str) -> list[str]:
    """Distinct indexed file paths that match the test-file convention."""
    rows = store.fetchall(
        "SELECT DISTINCT file_path FROM code_chunks WHERE project = ? ORDER BY file_path LIMIT ?",
        (project, MAX_INDEXED_PATHS),
    )
    return [row[0] for row in rows if is_test_chunk(row[0])][: MAX_SAMPLE_FILES * 2]


def _rank_candidates(candidates: list[str], def_file: str) -> list[str]:
    """Order convention samples: module-matching tests first, then the rest."""
    stem = Path(def_file).stem
    module_matches = [
        path
        for path in candidates
        if stem and re.search(rf"(^|[/_]){re.escape(stem)}([./_]|$)", path)
    ]
    others = [path for path in candidates if path not in module_matches]
    ordered = module_matches + others
    deduped = list(dict.fromkeys(ordered))
    return deduped[:MAX_SAMPLE_FILES]


def _read_sample(root: str, file_path: str) -> str | None:
    try:
        text = (Path(root) / file_path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return text[:MAX_SAMPLE_CHARS]


def _detect_python_conventions(samples: list[str]) -> tuple[str, str]:
    """Return (framework, style) learned from Python test file contents."""
    joined = "\n".join(samples)
    framework = "unittest" if "unittest" in joined else "pytest"
    style = "class" if re.search(r"^class\s+\w*(?:Test|Tests)\w*", joined, re.M) else "function"
    return framework, style


def _detect_jest(samples: list[str]) -> bool:
    joined = "\n".join(samples)
    return "describe(" in joined or "@jest" in joined or "@jest/globals" in joined


def _module_import(root: str, file_path: str) -> str:
    """Dotted module path for a source file.

    Walks up past package directories (those carrying ``__init__.py``) to
    build the dotted module path; a file without a package root is imported
    by its bare stem.
    """
    relative = Path(file_path)
    parts = [relative.stem]
    parent = relative.parent
    while str(parent) not in ("", "."):
        if not (Path(root) / parent / "__init__.py").exists():
            break
        parts.insert(0, parent.name)
        parent = parent.parent
    return ".".join(parts)


def _target_path(def_file: str, language: str, candidates: list[str]) -> str:
    """Derive the project-relative test file path for the definition file.

    Reuses an existing test file for the same module when one exists (so the
    scaffold extends it); otherwise mirrors the convention pattern learned
    from the sample files.
    """
    path = Path(def_file)
    stem = path.stem

    for candidate in candidates:
        candidate_stem = Path(candidate).stem
        if candidate_stem in (
            f"test_{stem}",
            f"{stem}_test",
            f"{stem}.test",
            f"{stem}Test",
            f"{stem}Tests",
        ):
            return candidate

    if language == "python":
        directories = {
            Path(sample).parent.as_posix()
            for sample in candidates
            if Path(sample).parent.as_posix() not in ("", ".")
        }
        directory = sorted(directories)[0] if directories else "tests"
        return f"{directory}/test_{stem}.py"
    if language == "go":
        return (path.parent / f"{stem}_test.go").as_posix()
    if language == "rust":
        return f"tests/{stem}_tests.rs"
    if language in ("typescript", "tsx"):
        return (path.parent / f"{stem}.test{path.suffix}").as_posix()
    if language in ("java", "kotlin"):
        suffix = "Tests" if any(Path(c).stem.endswith("Tests") for c in candidates) else "Test"
        return (path.parent / f"{_java_name(stem)}{suffix}{path.suffix}").as_posix()
    return (path.parent / f"test_{stem}{path.suffix}").as_posix()


def _python_scaffold(
    symbol: str, kind: str, qualified: str, module: str, framework: str, style: str
) -> str:
    name = _python_name(symbol)
    header = f'"""Tests for `{qualified}` (generated by generate_test_scaffold)."""\n'

    if kind == "class" or style == "class":
        class_name = f"Test{_java_name(symbol)}"
        if framework == "unittest":
            return (
                f"{header}\n"
                "import unittest\n\n"
                f"from {module} import {symbol}\n\n\n"
                f"class {class_name}(unittest.TestCase):\n"
                f"    def test_{name}_instantiation(self):\n"
                '        """TODO: describe the construction behaviour under test."""\n'
                f"        instance = {symbol}()\n"
                "        self.assertIsNotNone(instance)\n"
            )
        return (
            f"{header}\n"
            f"from {module} import {symbol}\n\n\n"
            f"class {class_name}:\n"
            f"    def test_{name}_instantiation(self):\n"
            '        """TODO: describe the construction behaviour under test."""\n'
            f"        instance = {symbol}()\n"
            "        assert instance is not None\n"
        )

    if framework == "unittest":
        return (
            f"{header}\n"
            "import unittest\n\n"
            f"from {module} import {symbol}\n\n\n"
            f"class {class_name}(unittest.TestCase):\n"
            f"    def test_{name}(self):\n"
            '        """TODO: describe the behaviour under test."""\n'
            f"        result = {symbol}()\n"
            "        self.assertIsNotNone(result)\n"
        )
    return (
        f"{header}\n"
        f"from {module} import {symbol}\n\n\n"
        f"def test_{name}():\n"
        '    """TODO: describe the behaviour under test."""\n'
        f"    result = {symbol}()\n"
        "    assert result is not None\n"
    )


def _go_scaffold(symbol: str, def_file: str) -> str:
    package = Path(def_file).parent.name or "main"
    if package == ".":
        package = "main"
    return (
        f"package {package}  // generated by generate_test_scaffold\n\n"
        'import "testing"\n\n'
        f"func Test{_go_name(symbol)}(t *testing.T) {{\n"
        f"\t// TODO: exercise {symbol} and assert the expected outcome.\n"
        f"\tresult := {symbol}()\n"
        "\t_ = result\n"
        "}\n"
    )


def _rust_scaffold(symbol: str) -> str:
    name = _python_name(symbol)
    return (
        "// Generated by generate_test_scaffold.\n"
        f"// TODO: import `{symbol}` from the crate under test.\n\n"
        "#[test]\n"
        f"fn test_{name}() {{\n"
        f"    // TODO: exercise {symbol} and assert the expected outcome.\n"
        "}\n"
    )


def _typescript_scaffold(symbol: str, def_file: str, jest: bool) -> str:
    relative = "./" + Path(def_file).with_suffix("").as_posix()
    if jest:
        return (
            "// Generated by generate_test_scaffold.\n"
            f"// TODO: import {{ {symbol} }} from '{relative}';\n\n"
            f"describe('{symbol}', () => {{\n"
            f"    it('TODO: describes the expected behaviour', () => {{\n"
            f"        expect({symbol}()).toBeDefined();\n"
            "    });\n"
            "});\n"
        )
    return (
        "// Generated by generate_test_scaffold.\n"
        f"// TODO: import {{ {symbol} }} from '{relative}';\n\n"
        f"test('{symbol}', () => {{\n"
        f"    expect({symbol}()).toBeDefined();\n"
        "});\n"
    )


def _java_scaffold(symbol: str) -> str:
    name = _java_name(symbol)
    return (
        "// Generated by generate_test_scaffold.\n"
        "// TODO: import the class under test.\n\n"
        "import org.junit.jupiter.api.Test;\n\n"
        f"class {name}Test {{\n"
        "    @Test\n"
        f"    void test_{_python_name(symbol)}() {{\n"
        f"        // TODO: exercise {symbol} and assert the expected outcome.\n"
        "    }\n"
        "}\n"
    )


def _kotlin_scaffold(symbol: str) -> str:
    name = _java_name(symbol)
    return (
        "// Generated by generate_test_scaffold.\n"
        "// TODO: import the class under test.\n\n"
        "import org.junit.jupiter.api.Test\n\n"
        f"class {name}Test {{\n"
        "    @Test\n"
        f"    fun {_go_name(symbol)}() {{\n"
        f"        // TODO: exercise {symbol} and assert the expected outcome.\n"
        "    }\n"
        "}\n"
    )


def _generic_scaffold(symbol: str, language: str) -> str:
    return (
        f"// TODO: generate_test_scaffold has no template for language "
        f"'{language}'; adapt this skeleton for {symbol}.\n"
        f"test_{_python_name(symbol)}()\n"
    )


def scaffold_for_symbol(
    store: LexicalStore,
    project: str,
    root: str,
    symbol_name: str,
) -> dict:
    """Synthesize a bounded test scaffold report for ``symbol_name``.

    Returns a plain dict (carrying an ``error`` key when the symbol has no
    indexed definitions) with the definitions, the test files that already
    reference the symbol, the learned conventions, the target test path and
    the scaffold text. Read-only.
    """
    definitions = _definition_rows(store, project, symbol_name)
    if not definitions:
        return {"error": f"Symbol '{symbol_name}' has no indexed definitions."}

    definition = definitions[0]
    ambiguous = len({row["file_path"] for row in definitions}) > 1
    language = definition["language"]
    def_file = definition["file_path"]

    existing_tests = _existing_test_hits(store, project, symbol_name)
    candidates = _rank_candidates(
        _indexed_test_files(store, project) + [hit["file_path"] for hit in existing_tests],
        def_file,
    )

    notes: list[str] = []
    samples: list[str] = []
    sample_files: list[str] = []
    for candidate in candidates:
        text = _read_sample(root, candidate)
        if text is None:
            notes.append(f"Sample test file '{candidate}' is not readable on disk; skipped.")
            continue
        sample_files.append(candidate)
        samples.append(text)

    framework = "pytest" if language == "python" else ""
    style = "function"
    if language == "python" and samples:
        framework, style = _detect_python_conventions(samples)
    if not samples:
        notes.append(
            "No readable test files found; scaffold uses default "
            f"{framework or language} conventions."
        )

    module = _module_import(root, def_file)
    if language == "python":
        scaffold = _python_scaffold(
            symbol_name,
            definition["symbol_kind"],
            definition["qualified_name"],
            module,
            framework,
            style,
        )
    elif language == "go":
        scaffold = _go_scaffold(symbol_name, def_file)
    elif language == "rust":
        scaffold = _rust_scaffold(symbol_name)
    elif language in ("typescript", "tsx"):
        scaffold = _typescript_scaffold(symbol_name, def_file, _detect_jest(samples))
    elif language == "java":
        scaffold = _java_scaffold(symbol_name)
    elif language == "kotlin":
        scaffold = _kotlin_scaffold(symbol_name)
    else:
        scaffold = _generic_scaffold(symbol_name, language)

    target = _target_path(def_file, language, candidates)
    mode = "extend" if target in {hit["file_path"] for hit in existing_tests} else "create"
    if ambiguous:
        notes.append(
            f"Symbol '{symbol_name}' is defined in multiple files; "
            f"the scaffold targets '{def_file}'."
        )

    return {
        "symbol_name": symbol_name,
        "ambiguous": ambiguous,
        "definitions": [
            {
                "file_path": row["file_path"],
                "symbol_id": row["symbol_id"],
                "qualified_name": row["qualified_name"],
                "symbol_kind": row["symbol_kind"],
                "language": row["language"],
                "start_line": row["start_line"],
                "end_line": row["end_line"],
            }
            for row in definitions
        ],
        "existing_tests": existing_tests,
        "conventions": {
            "sample_files": sample_files,
            "framework": framework,
            "style": style,
        },
        "target_path": target,
        "mode": mode,
        "scaffold": scaffold,
        "notes": notes,
    }
