"""Unit tests for test/build execution tools. Runs without Qdrant/Ollama.

Live pytest/coverage runs reuse this repository's venv via a symlinked
``.venv`` inside the temporary project, so they only require a working
venv at the repository root.
"""

import os
import shutil
import time
from pathlib import Path

import pytest

from code_intelligence import execution as execops
from code_intelligence.execution import ExecutionError

REPO_VENV = Path(__file__).resolve().parents[1] / ".venv"
PYTEST_AVAILABLE = (REPO_VENV / "bin" / "pytest").is_file()


def _link_venv(root: Path) -> None:
    os.symlink(REPO_VENV, root / ".venv")


@pytest.fixture
def python_project(tmp_path):
    """A minimal pytest project with one passing and one failing test."""
    root = tmp_path / "proj"
    (root / "pkg").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "demo"\n')
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "app.py").write_text(
        "def add(a, b):\n    return a + b\n\n"
        "def mul(a, b):\n    return a * b\n\n"
        "def unused():\n    return 42\n"
    )
    (root / "test_app.py").write_text(
        "from pkg.app import add\n\n"
        "def test_ok():\n    assert add(1, 1) == 2\n\n"
        "def test_bad():\n    assert 1 == 2\n"
    )
    return root


# --- Runner detection --------------------------------------------------------


def test_detect_cargo(tmp_path):
    (tmp_path / "Cargo.toml").write_text("")
    (tmp_path / "go.mod").write_text("")
    assert execops.detect_runner(tmp_path) == execops.Runner("cargo", "rust")


def test_detect_go(tmp_path):
    (tmp_path / "go.mod").write_text("")
    assert execops.detect_runner(tmp_path) == execops.Runner("go", "go")


def test_detect_python_markers(tmp_path):
    (tmp_path / "pyproject.toml").write_text("")
    assert execops.detect_runner(tmp_path) == execops.Runner("pytest", "python")


def test_detect_python_subdir(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("")
    assert execops.detect_runner(tmp_path) == execops.Runner("pytest", "python")


def test_detect_npm(tmp_path):
    (tmp_path / "package.json").write_text("{}")
    assert execops.detect_runner(tmp_path) == execops.Runner("npm", "javascript")


def test_detect_maven(tmp_path):
    (tmp_path / "pom.xml").write_text("")
    assert execops.detect_runner(tmp_path) == execops.Runner("maven", "java")


def test_detect_gradle(tmp_path):
    (tmp_path / "build.gradle.kts").write_text("")
    assert execops.detect_runner(tmp_path) == execops.Runner("gradle", "java")


def test_detect_none(tmp_path):
    assert execops.detect_runner(tmp_path) == execops.Runner("none", "")


def test_no_runner_raises(tmp_path):
    with pytest.raises(ExecutionError):
        execops.run_tests(tmp_path)


# --- Monorepo detection -------------------------------------------------------


def test_detect_npm_subdir_monorepo(tmp_path):
    (tmp_path / "client").mkdir()
    (tmp_path / "client" / "package.json").write_text("{}")
    assert execops.detect_runner(tmp_path) == execops.Runner("npm", "javascript", Path("client"))


def test_detect_ambiguous_monorepo(tmp_path):
    (tmp_path / "client").mkdir()
    (tmp_path / "client" / "package.json").write_text("{}")
    (tmp_path / "server").mkdir()
    (tmp_path / "server" / "go.mod").write_text("")
    assert execops.detect_runner(tmp_path) == execops.Runner("none", "")
    with pytest.raises(ExecutionError, match="package_dir"):
        execops.run_tests(tmp_path)


def test_detect_skips_hidden_and_excluded_dirs(tmp_path):
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "package.json").write_text("{}")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "package.json").write_text("{}")
    assert execops.detect_runner(tmp_path) == execops.Runner("none", "")


def test_package_dir_selects_subpackage(tmp_path):
    (tmp_path / "client").mkdir()
    (tmp_path / "client" / "package.json").write_text("{}")
    (tmp_path / "server").mkdir()
    (tmp_path / "server" / "go.mod").write_text("")
    runner = execops._require_runner(tmp_path, "client")
    assert runner == execops.Runner("npm", "javascript", Path("client"))


@pytest.mark.parametrize("bad", ["/abs", "../x", "a/../b", "", "."])
def test_package_dir_validation(tmp_path, bad):
    with pytest.raises(ExecutionError):
        execops._require_runner(tmp_path, bad)


def test_package_dir_missing_dir_raises(tmp_path):
    with pytest.raises(ExecutionError, match="not found"):
        execops._require_runner(tmp_path, "nope")


def test_package_dir_without_manifest_raises(tmp_path):
    (tmp_path / "docs").mkdir()
    with pytest.raises(ExecutionError, match="manifest"):
        execops._require_runner(tmp_path, "docs")


def test_npm_build_reads_subpackage_manifest(tmp_path):
    (tmp_path / "client").mkdir()
    (tmp_path / "client" / "package.json").write_text(
        '{"name": "c", "scripts": {"build": "vite build"}}'
    )
    runner = execops.Runner("npm", "javascript", Path("client"))
    assert execops._build_command(tmp_path, runner) == ["npm", "run", "build", "--silent"]


def test_npm_build_missing_script_in_package_dir(tmp_path):
    (tmp_path / "client").mkdir()
    (tmp_path / "client" / "package.json").write_text('{"name": "c"}')
    runner = execops.Runner("npm", "javascript", Path("client"))
    with pytest.raises(ExecutionError):
        execops._build_command(tmp_path, runner)


def test_workdir_path_rebases_root_relative(tmp_path):
    workdir = Path("client")
    assert execops._workdir_path("client/src/a.test.js", workdir) == "src/a.test.js"
    assert execops._workdir_path("server/x_test.go", workdir) == "../server/x_test.go"
    assert execops._workdir_path("test_app.py", Path(".")) == "test_app.py"


# --- Path validation ---------------------------------------------------------


def test_validate_file_path_ok():
    assert execops.validate_file_path("src/main.py") == "src/main.py"
    assert execops.validate_file_path("a\\b.py") == "a/b.py"


@pytest.mark.parametrize("bad", ["/abs.py", "a/../b.py", "..", ".", "", "-q", "--help"])
def test_validate_file_path_rejects(bad):
    with pytest.raises(ExecutionError):
        execops.validate_file_path(bad)


def test_missing_test_file_rejected(python_project):
    with pytest.raises(ExecutionError):
        execops.run_tests(python_project, file_path="nope.py")


@pytest.mark.parametrize("bad", ["", "   ", "a\x00b", "-k", "--run"])
def test_empty_test_name_rejected(python_project, bad):
    with pytest.raises(ExecutionError):
        execops.run_tests(python_project, test_name=bad)


def test_subprocess_env_is_allowlisted(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("SECRET_TOKEN", "do-not-leak")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-x")
    env = execops._subprocess_env()
    assert env["PATH"] == "/usr/bin"
    assert "SECRET_TOKEN" not in env
    assert "PYTEST_ADDOPTS" not in env
    assert env["CI"] == "1"


def test_execution_lock_is_per_workdir(tmp_path):
    assert execops._execution_lock(tmp_path) is execops._execution_lock(tmp_path)
    assert execops._execution_lock(tmp_path) is not execops._execution_lock(tmp_path / "sub")


# --- Command construction ----------------------------------------------------


def test_pytest_command(python_project):
    runner = execops.Runner("pytest", "python")
    cmd = execops._test_command(python_project, runner, "test_app.py")
    assert "pytest" in cmd and "test_app.py" in cmd


def test_pytest_command_with_test_name(python_project):
    runner = execops.Runner("pytest", "python")
    cmd = execops._test_command(python_project, runner, None, "test_ok")
    assert "-k" in cmd and cmd[cmd.index("-k") + 1] == "test_ok"
    assert not any(part.endswith(".py") for part in cmd[cmd.index("-k") + 1 :])


def test_cargo_command_with_test_name(tmp_path):
    cmd = execops._test_command(tmp_path, execops.Runner("cargo", "rust"), None, "parses_input")
    assert cmd[-1] == "parses_input"


def test_go_command_with_test_name(tmp_path):
    cmd = execops._test_command(tmp_path, execops.Runner("go", "go"), None, "TestAdd")
    assert cmd[cmd.index("-run") + 1] == "TestAdd"
    assert cmd[-1] == "./..."


def test_npm_command_with_test_name(tmp_path):
    cmd = execops._test_command(tmp_path, execops.Runner("npm", "javascript"), None, "parses input")
    assert cmd[:3] == ["npm", "test", "--silent"]
    assert "--" in cmd and "-t" in cmd
    assert cmd[cmd.index("-t") + 1] == "parses input"


def test_maven_command_with_test_name(tmp_path):
    cmd = execops._test_command(tmp_path, execops.Runner("maven", "java"), None, "testAdd")
    assert "-Dtest=*testAdd*" in cmd


def test_maven_command_file_plus_test_name(tmp_path):
    cmd = execops._test_command(
        tmp_path, execops.Runner("maven", "java"), "src/test/java/AddTest.java", "testAdd"
    )
    assert "-Dtest=AddTest#*testAdd*" in cmd


def test_gradle_command_with_test_name(tmp_path):
    cmd = execops._test_command(tmp_path, execops.Runner("gradle", "java"), None, "testAdd")
    assert cmd[cmd.index("--tests") + 1] == "*testAdd*"


def test_npm_build_requires_script(tmp_path):
    (tmp_path / "package.json").write_text('{"name": "x"}')
    runner = execops.Runner("npm", "javascript")
    with pytest.raises(ExecutionError):
        execops._build_command(tmp_path, runner)


# --- run_check: lint/format plans -------------------------------------------


def test_check_mode_rejected(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n')
    with pytest.raises(ExecutionError):
        execops.run_check(tmp_path, mode="styles")


def test_check_plan_python_ruff_commands(python_project):
    plan = execops._check_plan(python_project, execops.Runner("pytest", "python"), "all")
    assert [item["name"] for item in plan] == ["lint", "format"]
    assert plan[0]["cmd"][-1] == "check"
    assert plan[1]["cmd"][-2:] == ["format", "--check"]
    assert all("-m" in item["cmd"] and "ruff" in item["cmd"] for item in plan)


def test_check_plan_python_lint_only(python_project):
    plan = execops._check_plan(python_project, execops.Runner("pytest", "python"), "lint")
    assert [item["name"] for item in plan] == ["lint"]


def test_check_plan_cargo_commands(tmp_path):
    plan = execops._check_plan(tmp_path, execops.Runner("cargo", "rust"), "all")
    assert [item["name"] for item in plan] == ["lint", "format"]
    assert plan[0]["cmd"][:3] == ["cargo", "clippy", "--color"]
    assert "--" in plan[1]["cmd"] and plan[1]["cmd"][-1] == "--check"


def test_check_plan_go_format_flags_unformatted(tmp_path):
    plan = execops._check_plan(tmp_path, execops.Runner("go", "go"), "all")
    fmt = next(item for item in plan if item["name"] == "format")
    assert fmt["empty_output_is_success"] is True


def test_check_plan_npm_requires_lint_and_prettier(tmp_path):
    (tmp_path / "package.json").write_text('{"name": "x"}')
    plan = execops._check_plan(tmp_path, execops.Runner("npm", "javascript"), "all")
    assert all(not item["cmd"] and item.get("reason") for item in plan)
    with pytest.raises(ExecutionError, match="No lint/format checks"):
        execops.run_check(tmp_path, mode="all")


def test_check_plan_npm_lint_script(tmp_path):
    (tmp_path / "package.json").write_text('{"name": "x", "scripts": {"lint": "eslint ."}}')
    plan = execops._check_plan(tmp_path, execops.Runner("npm", "javascript"), "lint")
    assert plan[0]["cmd"][:4] == ["npm", "run", "lint", "--silent"]


def test_check_plan_npm_typecheck_script(tmp_path):
    (tmp_path / "package.json").write_text(
        '{"name": "x", "scripts": {"typecheck": "tsc --noEmit"}}'
    )
    plan = execops._check_plan(tmp_path, execops.Runner("npm", "javascript"), "lint")
    typecheck = next(item for item in plan if item["name"] == "typecheck")
    assert typecheck["cmd"][:4] == ["npm", "run", "typecheck", "--silent"]
    lint = next(item for item in plan if item["name"] == "lint")
    assert not lint["cmd"] and lint.get("reason")


def test_check_plan_npm_typecheck_omitted_in_format_mode(tmp_path):
    (tmp_path / "package.json").write_text(
        '{"name": "x", "scripts": {"typecheck": "tsc --noEmit"}}'
    )
    plan = execops._check_plan(tmp_path, execops.Runner("npm", "javascript"), "format")
    assert all(item["name"] != "typecheck" for item in plan)


def test_check_plan_unsupported_runner(tmp_path):
    with pytest.raises(ExecutionError):
        execops._check_plan(tmp_path, execops.Runner("maven", "java"), "all")
    with pytest.raises(ExecutionError):
        execops._check_plan(tmp_path, execops.Runner("gradle", "java"), "all")


# --- Parsers (pure) ----------------------------------------------------------


def test_parse_cargo():
    text = (
        "running 3 tests\n\n"
        "test utils::tests::test_ok ... ok\n"
        "test utils::tests::test_bad ... FAILED\n\n"
        "failures:\n\n"
        "---- utils::tests::test_bad stdout ----\n"
        "thread 'utils::tests::test_bad' panicked at src/utils.rs:12:5:\n"
        "assertion `left == right` failed\n"
        "note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace\n\n"
        "failures:\n    utils::tests::test_bad\n\n"
        "test result: FAILED. 1 passed; 1 failed; 1 ignored; 0 measured; "
        "0 filtered out; finished in 0.01s\n"
    )
    summary, failures = execops.parse_cargo(text)
    assert summary["passed"] == 1
    assert summary["failed"] == 1
    assert summary["skipped"] == 1
    assert summary["total"] == 2
    assert len(failures) == 1
    assert failures[0]["test"] == "utils::tests::test_bad"
    assert failures[0]["file"] == "src/utils.rs"
    assert failures[0]["line"] == 12


def test_parse_jest():
    text = (
        "  FAIL src/calc.test.js\n"
        "  \u25cf calc \u203a add works\n\n"
        "    expect(received).toBe(expected)\n"
        "    at Object.<anonymous> (src/calc.test.js:10:5)\n"
        "Tests:       1 failed, 1 passed, 2 total\n"
    )
    summary, failures = execops.parse_jest(text)
    assert summary["total"] == 2
    assert summary["failed"] == 1
    assert summary["passed"] == 1
    assert len(failures) == 1
    assert failures[0]["file"] == "src/calc.test.js"
    assert failures[0]["line"] == 10


def test_parse_surefire():
    text = (
        "Tests run: 4, Failures: 2, Errors: 1, Skipped: 0\n\n"
        "Failed tests:\n"
        "  com.example.CalcTest.testAdd: expected 3 but was 4\n"
        "  com.example.CalcTest.testMul\n"
        "Tests in error:\n"
        "  com.example.CalcTest.testDiv \u00bb NullPointer\n"
    )
    summary, failures = execops.parse_surefire(text)
    assert summary["total"] == 4
    assert summary["failed"] == 2
    assert summary["errors"] == 1
    assert summary["passed"] == 1
    assert [f["test"] for f in failures] == [
        "com.example.CalcTest.testAdd",
        "com.example.CalcTest.testMul",
        "com.example.CalcTest.testDiv",
    ]
    assert failures[0]["message"] == "expected 3 but was 4"
    assert failures[1]["message"] is None
    assert failures[2]["type"] == "error"


def test_parse_surefire_modern():
    text = (
        "[INFO] Results:\n"
        "[INFO] \n"
        "[ERROR] Failures:\n"
        "[ERROR]   com.example.CalcTest.testAdd:expected 3 but was 4\n"
        "[ERROR] Errors:\n"
        "[ERROR]   com.example.CalcTest.testDiv \u00bb NullPointer\n"
        "[INFO] \n"
        "[INFO] Tests run: 4, Failures: 1, Errors: 1, Skipped: 0\n"
    )
    summary, failures = execops.parse_surefire(text)
    assert summary["total"] == 4
    assert summary["failed"] == 1
    assert summary["errors"] == 1
    assert [f["test"] for f in failures] == [
        "com.example.CalcTest.testAdd",
        "com.example.CalcTest.testDiv",
    ]
    assert failures[0]["type"] == "failure"
    assert failures[1]["type"] == "error"


def test_parse_gradle():
    text = (
        "> Task :test FAILED\n\n"
        "com.example.CalcTest > add works FAILED\n"
        "    java.lang.AssertionError at CalcTest.java:20\n"
        "        at com.example.CalcTest.addWorks(CalcTest.java:20)\n"
        "\n"
        "2 tests completed, 1 failed\n"
    )
    summary, failures = execops.parse_gradle(text)
    assert summary["total"] == 2
    assert summary["failed"] == 1
    assert len(failures) == 1
    assert failures[0]["test"] == "com.example.CalcTest > add works"
    assert failures[0]["file"] == "CalcTest.java"
    assert failures[0]["line"] == 20


def test_parse_go_json():
    text = (
        '{"Action":"run","Package":"example.com/proj","Test":"TestAdd"}\n'
        '{"Action":"output","Test":"TestAdd",'
        '"Output":"    calc_test.go:12: expected 3 got 4\\n"}\n'
        '{"Action":"fail","Package":"example.com/proj","Test":"TestAdd"}\n'
        '{"Action":"run","Package":"example.com/proj","Test":"TestOk"}\n'
        '{"Action":"pass","Package":"example.com/proj","Test":"TestOk"}\n'
    )
    summary, failures = execops.parse_go_json(text)
    assert summary["total"] == 2
    assert summary["passed"] == 1
    assert summary["failed"] == 1
    assert failures[0]["test"] == "example.com/proj.TestAdd"
    assert failures[0]["file"] == "calc_test.go"
    assert failures[0]["line"] == 12


def test_parse_junit():
    xml = (
        '<testsuite name="pytest" tests="2" failures="1" errors="0" skipped="0">'
        '<testcase classname="test_app" name="test_ok" time="0.01"/>'
        '<testcase classname="test_app" name="test_bad" time="0.01" '
        'file="test_app.py" line="2">'
        '<failure message="AssertionError">\n'
        "  assert 1 == 2\n"
        "  test_app.py:2: AssertionError\n"
        "</failure></testcase></testsuite>"
    )
    summary, failures = execops.parse_junit(xml)
    assert summary == {
        "total": 2,
        "passed": 1,
        "failed": 1,
        "errors": 0,
        "skipped": 0,
    }
    assert failures[0]["test"] == "test_app::test_bad"
    assert failures[0]["file"] == "test_app.py"
    assert failures[0]["line"] == 2
    assert failures[0]["type"] == "failure"
    assert failures[0]["message"] == "AssertionError"


def test_parse_junit_file_from_traceback():
    xml = (
        '<testsuite tests="1" failures="1" errors="0" skipped="0">'
        '<testcase classname="pkg.test_app" name="test_bad" time="0.01">'
        "<failure>"
        "\n/tmp/p/pkg/test_app.py:5: AssertionError"
        "\n    assert 1 == 2\n"
        "</failure></testcase></testsuite>"
    )
    _, failures = execops.parse_junit(xml)
    assert failures[0]["file"] == "/tmp/p/pkg/test_app.py"
    assert failures[0]["line"] == 5


# --- Live pytest runs --------------------------------------------------------


@pytest.mark.skipif(not PYTEST_AVAILABLE, reason="no venv pytest")
def test_run_tests_live(python_project):
    _link_venv(python_project)
    result = execops.run_tests(python_project)
    assert result["runner"] == "pytest"
    assert result["exit_code"] == 1
    assert result["success"] is False
    assert "FAILED" in result["stdout"]
    assert result["duration_s"] >= 0


@pytest.mark.skipif(not PYTEST_AVAILABLE, reason="no venv pytest")
def test_run_test_for_file_live(python_project):
    _link_venv(python_project)
    (python_project / "test_only_ok.py").write_text("def test_ok():\n    assert 1\n")
    result = execops.run_tests(python_project, file_path="test_only_ok.py")
    assert result["success"] is True
    assert "test_bad" not in result["stdout"]


@pytest.mark.skipif(not PYTEST_AVAILABLE, reason="no venv pytest")
def test_run_tests_test_name_live(python_project):
    _link_venv(python_project)
    result = execops.run_tests(python_project, test_name="test_ok")
    assert result["runner"] == "pytest"
    assert result["success"] is True
    assert "test_bad" not in result["stdout"]
    assert "1 passed" in result["stdout"]


@pytest.mark.skipif(not PYTEST_AVAILABLE, reason="no venv pytest")
def test_run_build_python(python_project):
    _link_venv(python_project)
    result = execops.run_build(python_project)
    assert result["success"] is True
    assert result["runner"] == "compileall"


def test_build_scope_excludes_test_dirs(tmp_path):
    root = tmp_path / "proj"
    (root / "pkg").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "demo"\n')
    (root / "pkg" / "app.py").write_text("def add(a, b):\n    return a + b\n")
    (root / "tests" / "test_app.py").write_text("def test_ok():\n    assert 1\n")
    dirs = execops._python_source_dirs(root)
    assert str(root / "pkg") in dirs
    assert str(root / "tests") not in dirs
    cmd = execops._build_command(root, execops.Runner("pytest", "python"))
    assert str(root / "tests") not in cmd
    assert any("pkg" in part for part in cmd)


# --- Output bounding ---------------------------------------------------------


def test_cap_output_passes_short_text_through():
    capped, truncated = execops._cap_output("short output")
    assert capped == "short output"
    assert truncated is False


def test_cap_output_keeps_head_and_tail():
    text = "x" * (execops.MAX_OUTPUT_CHARS * 2)
    capped, truncated = execops._cap_output(text)
    assert truncated is True
    assert capped.startswith("x")
    assert capped.endswith("x")
    assert "chars truncated" in capped
    assert len(capped) <= execops.MAX_OUTPUT_CHARS + 64


@pytest.mark.skipif(not PYTEST_AVAILABLE, reason="no venv pytest")
def test_run_tests_output_capped(python_project):
    _link_venv(python_project)
    # Failing test so pytest emits the captured stdout for it.
    (python_project / "test_big.py").write_text(
        "def test_big():\n    print('x' * 60000)\n    print('y' * 60000)\n    assert False\n"
    )
    result = execops.run_tests(python_project, file_path="test_big.py")
    assert result["truncated"] is True
    assert "chars truncated" in result["stdout"]
    assert len(result["stdout"]) <= execops.MAX_OUTPUT_CHARS + 64


@pytest.mark.skipif(not PYTEST_AVAILABLE, reason="no venv pytest")
def test_get_test_failures_live(python_project):
    _link_venv(python_project)
    result = execops.get_test_failures(python_project)
    assert result["success"] is False
    assert result["failure_count"] == 1
    failure = result["failures"][0]
    assert failure["test"] == "test_app::test_bad"
    assert failure["file"].endswith("test_app.py")
    assert failure["line"] == 7
    assert failure["type"] == "failure"
    assert result["summary"]["failed"] == 1


@pytest.mark.skipif(not PYTEST_AVAILABLE, reason="no venv pytest")
def test_get_test_failures_passed_project(tmp_path):
    root = tmp_path / "ok"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "ok"\n')
    (root / "test_one.py").write_text("def test_one():\n    assert 1\n")
    _link_venv(root)
    result = execops.get_test_failures(root)
    assert result["success"] is True
    assert result["failure_count"] == 0
    assert result["failures"] == []
    assert result["summary"]["passed"] == 1


def _skip_if_no_coverage():
    import importlib.util

    if importlib.util.find_spec("coverage") is None:
        pytest.skip("coverage package not installed")


@pytest.mark.skipif(not PYTEST_AVAILABLE, reason="no venv pytest")
def test_get_coverage_live(python_project):
    _link_venv(python_project)
    _skip_if_no_coverage()
    result = execops.get_coverage(python_project)
    assert result["language"] == "python"
    assert result["scope"] == "project"
    assert result["tests_success"] is False  # the failing test still runs
    assert 0 < result["summary"]["percent"] < 100
    files = {Path(f["file"]).name: f for f in result["files"]}
    app = files["app.py"]
    assert 0 < app["percent"] < 100
    assert app["missing_lines"]


def test_get_coverage_rejects_non_python(tmp_path):
    (tmp_path / "go.mod").write_text("")
    with pytest.raises(ExecutionError):
        execops.get_coverage(tmp_path)


@pytest.mark.skipif(not PYTEST_AVAILABLE, reason="no venv pytest")
def test_get_coverage_file_scoping(python_project):
    _link_venv(python_project)
    _skip_if_no_coverage()
    # A sibling source file in the same package must not leak into the
    # scoped report (the old directory-prefix match included it).
    (python_project / "pkg" / "util.py").write_text("def helper():\n    return 0\n")
    result = execops.get_coverage(python_project, file_path="pkg/app.py")
    assert result["scope"] == "pkg/app.py"
    assert {entry["file"] for entry in result["files"]} == {"pkg/app.py"}


@pytest.mark.skipif(not PYTEST_AVAILABLE, reason="no venv pytest")
def test_timeout_kills_process(tmp_path):
    root = tmp_path / "slow"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "slow"\n')
    (root / "test_slow.py").write_text("import time\n\ndef test_slow():\n    time.sleep(30)\n")
    _link_venv(root)
    started = time.monotonic()
    with pytest.raises(ExecutionError) as exc:
        execops.run_tests(root, timeout=2)
    elapsed = time.monotonic() - started
    assert "timed out" in str(exc.value)
    assert elapsed < 15, f"timeout kill took too long ({elapsed:.1f}s)"


# --- Live ruff checks ---------------------------------------------------------


def _skip_if_no_ruff():
    venv_ruff = REPO_VENV / "bin" / "ruff"
    if venv_ruff.is_file():
        return
    import importlib.util

    if importlib.util.find_spec("ruff") is None:
        pytest.skip("ruff package not installed")


@pytest.mark.skipif(not PYTEST_AVAILABLE, reason="no venv pytest")
def test_run_check_python_live(tmp_path):
    root = tmp_path / "clean"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "clean"\n')
    (root / "app.py").write_text("def add(a, b):\n    return a + b\n")
    _link_venv(root)
    _skip_if_no_ruff()
    result = execops.run_check(root)
    assert result["mode"] == "all"
    assert result["success"] is True
    assert [check["name"] for check in result["checks"]] == ["lint", "format"]
    assert all(check["skipped"] is False for check in result["checks"])
    assert all(check["exit_code"] == 0 for check in result["checks"])


@pytest.mark.skipif(not PYTEST_AVAILABLE, reason="no venv pytest")
def test_run_check_reports_findings(tmp_path):
    root = tmp_path / "dirty"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "dirty"\n')
    # F401 (unused import) fails the lint check; the file is formatted fine.
    (root / "app.py").write_text("import os\n\n\ndef add(a, b):\n    return a + b\n")
    _link_venv(root)
    _skip_if_no_ruff()
    result = execops.run_check(root, mode="lint")
    assert result["success"] is False
    lint = result["checks"][0]
    assert lint["name"] == "lint"
    assert lint["skipped"] is False
    assert lint["exit_code"] != 0
    assert "F401" in lint["stdout"]


@pytest.mark.skipif(not PYTEST_AVAILABLE, reason="no venv pytest")
def test_run_check_requires_ruff(tmp_path):
    root = tmp_path / "no_ruff"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "no_ruff"\n')
    (root / "app.py").write_text("def add(a, b):\n    return a + b\n")
    _link_venv(root)
    import importlib.util

    if importlib.util.find_spec("ruff") is not None:
        pytest.skip("ruff is importable; cannot test the missing-ruff path")
    # Force the project python to a bare interpreter without ruff: the venv
    # symlink already lacks the ruff binary; python -m ruff must fail.
    with pytest.raises(ExecutionError, match="ruff"):
        execops.run_check(root, mode="lint")


# --- Live monorepo runs -------------------------------------------------------


def _skip_if_no_npm():
    if shutil.which("npm") is None:
        pytest.skip("npm not on PATH")


@pytest.mark.skipif(not PYTEST_AVAILABLE, reason="no venv pytest")
def test_run_build_package_dir_live(tmp_path):
    root = tmp_path / "mono"
    (root / "client").mkdir(parents=True)
    (root / "client" / "package.json").write_text(
        '{"name": "c", "scripts": {"build": "echo built"}}'
    )
    _skip_if_no_npm()
    result = execops.run_build(root, package_dir="client")
    assert result["runner"] == "npm"
    assert result["workdir"] == "client"
    assert result["success"] is True
    assert "built" in result["stdout"]
