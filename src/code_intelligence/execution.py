"""Test and build execution over a project's source directory.

Runner commands are selected from a fixed set of templates based on the
manifests present at the project root (``Cargo.toml``, ``go.mod``, Python
markers, ``package.json``, ``pom.xml``, ``build.gradle``); when the root
carries no manifest, a single subdirectory package is used so monorepos
work, and ``package_dir`` selects a package directory explicitly. Commands
run in a subprocess in the package working directory (the project root, or
the selected package directory) with a hard timeout (the whole process group
is killed) and output bounded per stream (``MAX_OUTPUT_CHARS``; ``truncated``
is set when the cap cut the output). Only a relative file path, test-name
fragment or package directory can be supplied by the caller, so no shell
strings or arbitrary arguments can reach the process.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from code_intelligence.discovery import EXCLUDED_DIRS
from code_intelligence.execution_parsers import (
    parse_cargo,
    parse_go_json,
    parse_gradle,
    parse_jest,
    parse_junit,
    parse_surefire,
)
from code_intelligence.paths import relative_posix_path

DEFAULT_TIMEOUT = 600

MAX_FAILURES = 100
MAX_COVERAGE_FILES = 200
# Per-stream cap on captured subprocess output, so one large suite cannot
# return megabytes in a single MCP response. When exceeded, the head and
# tail are kept with a truncation marker between them.
MAX_OUTPUT_CHARS = 100_000


class ExecutionError(Exception):
    """Test/build execution failed; the message is safe for the caller."""


@dataclass(frozen=True)
class Runner:
    """A detected project test/build runner."""

    kind: str  # pytest | cargo | go | npm | maven | gradle | none
    language: str
    workdir: Path = Path(".")  # package directory, relative to the project root


_PYTHON_MARKERS = ("pyproject.toml", "setup.py", "setup.cfg", "pytest.ini", "tox.ini")
_GRADLE_MARKERS = (
    "build.gradle",
    "build.gradle.kts",
    "settings.gradle",
    "settings.gradle.kts",
)


def _looks_like_python(root: Path) -> bool:
    if any((root / marker).is_file() for marker in _PYTHON_MARKERS):
        return True
    try:
        entries = list(root.iterdir())
    except OSError:
        return False
    if any(entry.suffix == ".py" and entry.is_file() for entry in entries):
        return True
    for entry in entries:
        if not entry.is_dir() or entry.name in EXCLUDED_DIRS:
            continue
        try:
            if any(
                path.suffix in (".py", ".pyi") and path.is_file() for path in entry.glob("*.py*")
            ):
                return True
        except OSError:
            continue
    return False


def _manifest_runner(directory: Path) -> Runner | None:
    """Detect a runner from the manifests directly inside ``directory``."""
    if (directory / "Cargo.toml").is_file():
        return Runner("cargo", "rust")
    if (directory / "go.mod").is_file():
        return Runner("go", "go")
    if _looks_like_python(directory):
        return Runner("pytest", "python")
    if (directory / "package.json").is_file():
        return Runner("npm", "javascript")
    if (directory / "pom.xml").is_file():
        return Runner("maven", "java")
    if any((directory / marker).is_file() for marker in _GRADLE_MARKERS):
        return Runner("gradle", "java")
    return None


def _subpackage_candidates(root: Path) -> list[tuple[str, Runner]]:
    """Scan immediate subdirectories for package manifests (monorepos).

    Hidden and excluded directories are skipped; the listing order is
    deterministic (alphabetical) so detection is reproducible.
    """
    candidates: list[tuple[str, Runner]] = []
    try:
        children = sorted(root.iterdir())
    except OSError:
        return candidates
    for child in children:
        if not child.is_dir() or child.name in EXCLUDED_DIRS:
            continue
        if child.name.startswith("."):
            continue
        runner = _manifest_runner(child)
        if runner is not None:
            candidates.append((child.name, runner))
    return candidates


def detect_runner(root: Path) -> Runner:
    """Detect the runner from root manifests, falling back to a single
    subdirectory package so monorepos without a root manifest work.

    When several subdirectories carry manifests the choice is ambiguous and
    ``Runner("none", "")`` is returned; ``_require_runner`` then reports the
    candidates and asks for ``package_dir``.
    """
    runner = _manifest_runner(root)
    if runner is not None:
        return runner
    candidates = _subpackage_candidates(root)
    if len(candidates) == 1:
        name, runner = candidates[0]
        return Runner(runner.kind, runner.language, Path(name))
    return Runner("none", "")


def validate_package_dir(package_dir: str) -> Path:
    """Validate a caller-supplied package directory (relative to the root)."""
    try:
        return Path(relative_posix_path(package_dir))
    except ValueError as exc:
        raise ExecutionError(str(exc).replace("Path", "Package directory")) from None


def _require_runner(root: Path, package_dir: str | None = None) -> Runner:
    if package_dir is not None:
        relative = validate_package_dir(package_dir)
        directory = root / relative
        if not directory.is_dir():
            raise ExecutionError(f"Package directory not found: {relative.as_posix()}")
        runner = _manifest_runner(directory)
        if runner is None:
            raise ExecutionError(
                f"No test/build manifest found in '{relative.as_posix()}' "
                "(looked for Cargo.toml, go.mod, Python project files, "
                "package.json, pom.xml or build.gradle)."
            )
        return Runner(runner.kind, runner.language, relative)
    runner = detect_runner(root)
    if runner.kind != "none":
        return runner
    candidates = _subpackage_candidates(root)
    if len(candidates) > 1:
        listed = ", ".join(f"{name} ({cand.kind})" for name, cand in candidates)
        raise ExecutionError(
            "No runner at the project root; several packages were found in "
            f"subdirectories ({listed}). Pass package_dir to choose one."
        )
    raise ExecutionError(
        "No recognised test/build runner found at the project root or in "
        "its immediate subdirectories (looked for Cargo.toml, go.mod, "
        "Python project files, package.json, pom.xml or build.gradle)."
    )


def validate_file_path(path: str) -> str:
    try:
        posix = relative_posix_path(path)
    except ValueError as exc:
        raise ExecutionError(str(exc)) from None
    # A leading "-" would be parsed as a runner option, not a path.
    if posix.startswith("-"):
        raise ExecutionError("File path must not start with '-'.")
    return posix


def validate_test_name(name: str) -> str:
    """Validate a test-name filter (substring; regex/wildcard per runner)."""
    text = str(name).strip()
    if not text:
        raise ExecutionError("Test name filter must not be empty.")
    if "\x00" in text:
        raise ExecutionError("Test name filter must not contain NUL bytes.")
    # A leading "-" would be parsed as a runner option in several
    # templates (cargo positional filter, go -run value, ...).
    if text.startswith("-"):
        raise ExecutionError("Test name filter must not start with '-'.")
    return text


def _workdir_path(file_path: str, workdir: Path) -> str:
    """Re-express a project-root-relative path relative to the package dir.

    Runner commands execute in ``root/workdir`` while ``file_path`` is
    validated against the project root, so paths handed to the runner must
    be re-based; ``os.path.relpath`` yields ``..``-prefixed paths for files
    outside the working directory, which pytest and jest resolve fine.
    """
    return Path(os.path.relpath(file_path, workdir)).as_posix()


# Only these variables reach runner subprocesses: the server's own
# environment can hold credentials (tokens, API keys) that test/build
# code must not inherit. Toolchain homes are kept so cargo/npm keep
# working; option-injection vectors such as PYTEST_ADDOPTS,
# PYTHONPATH and *_OPTS are deliberately excluded.
_SUBPROCESS_ENV_ALLOWLIST = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "TERM",
        "TMPDIR",
        "XDG_CACHE_HOME",
        "XDG_DATA_HOME",
        "XDG_CONFIG_HOME",
        "CARGO_HOME",
        "RUSTUP_HOME",
        "NPM_CONFIG_PREFIX",
        "NODE_PATH",
        "VIRTUAL_ENV",
    }
)


def _subprocess_env() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key in _SUBPROCESS_ENV_ALLOWLIST}
    env.update({"LC_ALL": "C", "NO_COLOR": "1", "CI": "1"})
    return env


def _run(
    cwd: Path,
    cmd: list[str],
    *,
    timeout: int,
) -> tuple[int, str, str]:
    """Run a command in the package working directory; kill the group on timeout."""
    full_env = _subprocess_env()
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=full_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except FileNotFoundError:
        raise ExecutionError(f"'{cmd[0]}' is not available on this system.") from None
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()
        raise ExecutionError(f"Command timed out after {timeout}s and was terminated.")
    return (
        proc.returncode,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )


def _python_prefix(root: Path) -> list[str]:
    venv_python = root / ".venv" / "bin" / "python"
    if venv_python.is_file():
        return [str(venv_python)]
    for name in ("python3", "python"):
        exe = shutil.which(name)
        if exe:
            return [exe]
    raise ExecutionError("No Python interpreter found on this system.")


def _mvn_prefix(root: Path) -> list[str]:
    wrapper = root / "mvnw"
    return [str(wrapper)] if wrapper.is_file() else ["mvn"]


def _gradle_prefix(root: Path) -> list[str]:
    wrapper = root / "gradlew"
    return [str(wrapper)] if wrapper.is_file() else ["gradle"]


def _test_command(
    root: Path,
    runner: Runner,
    file_path: str | None,
    test_name: str | None = None,
) -> list[str]:
    if runner.kind == "pytest":
        cmd = [
            *_python_prefix(root),
            "-m",
            "pytest",
            "-q",
            "--tb=long",
            "-p",
            "no:cacheprovider",
        ]
        if file_path:
            cmd.append(_workdir_path(file_path, runner.workdir))
        if test_name:
            cmd.extend(["-k", test_name])
    elif runner.kind == "cargo":
        cmd = ["cargo", "test", "--color", "never"]
        if file_path:
            cmd.append(Path(file_path).stem)
        if test_name:
            cmd.append(test_name)
    elif runner.kind == "go":
        cmd = ["go", "test", "-count", "1"]
        if test_name:
            cmd.extend(["-run", test_name])
        directory = str(Path(_workdir_path(file_path, runner.workdir)).parent) if file_path else ""
        cmd.append(directory if directory else "./...")
    elif runner.kind == "npm":
        cmd = ["npm", "test", "--silent"]
        passthrough = ["--"] if file_path or test_name else []
        if file_path:
            passthrough.append(_workdir_path(file_path, runner.workdir))
        if test_name:
            passthrough.extend(["-t", test_name])
        if passthrough:
            cmd.extend(passthrough)
    elif runner.kind == "maven":
        cmd = [_mvn_prefix(root), "-q", "test"]
        if file_path and test_name:
            cmd.append(f"-Dtest={Path(file_path).stem}#*{test_name}*")
        elif file_path:
            cmd.append(f"-Dtest={Path(file_path).stem}")
        elif test_name:
            cmd.append(f"-Dtest=*{test_name}*")
    elif runner.kind == "gradle":
        cmd = [_gradle_prefix(root), "test", "--console", "plain"]
        if file_path:
            cmd.extend(["--tests", f"*{Path(file_path).stem}*"])
        if test_name:
            cmd.extend(["--tests", f"*{test_name}*"])
    else:
        raise ExecutionError("Unknown test runner.")
    return cmd


# Test directories are not source code; builds and coverage target sources.
_TEST_SOURCE_DIRS = frozenset({"test", "tests"})


def _python_source_dirs(root: Path) -> list[str]:
    dirs = []
    try:
        children = sorted(root.iterdir())
    except OSError:
        return [str(root)]
    for child in children:
        if not child.is_dir() or child.name in EXCLUDED_DIRS:
            continue
        if child.name in _TEST_SOURCE_DIRS:
            continue
        try:
            if any(path.suffix in (".py", ".pyi") for path in child.rglob("*.py*")):
                dirs.append(str(child))
        except OSError:
            continue
    return dirs or [str(root)]


def _build_command(root: Path, runner: Runner) -> list[str]:
    if runner.kind == "pytest":
        return [
            *_python_prefix(root),
            "-m",
            "compileall",
            "-q",
            *_python_source_dirs(root),
        ]
    if runner.kind == "cargo":
        return ["cargo", "check", "--color", "never"]
    if runner.kind == "go":
        return ["go", "build", "./..."]
    if runner.kind == "npm":
        manifest = root / runner.workdir / "package.json"
        try:
            scripts = json.loads(manifest.read_text(encoding="utf-8"))["scripts"]
        except (OSError, ValueError, KeyError):
            scripts = {}
        if "build" not in scripts:
            raise ExecutionError("package.json does not define a build script; nothing to build.")
        return ["npm", "run", "build", "--silent"]
    if runner.kind == "maven":
        return [_mvn_prefix(root), "-q", "compile"]
    if runner.kind == "gradle":
        return [_gradle_prefix(root), "assemble", "--console", "plain"]
    raise ExecutionError("Unknown build runner.")


def _cap_output(text: str) -> tuple[str, bool]:
    """Bound captured output to ``MAX_OUTPUT_CHARS``, keeping head and tail.

    Returns ``(text, truncated)``; when the cap cut the output, a marker
    noting the dropped character count replaces the middle.
    """
    if len(text) <= MAX_OUTPUT_CHARS:
        return text, False
    keep = MAX_OUTPUT_CHARS // 2
    dropped = len(text) - 2 * keep
    return (
        text[:keep] + f"\n...[{dropped} chars truncated]...\n" + text[-keep:],
        True,
    )


# One re-entrant lock per package workdir: concurrent MCP callers
# (e.g. affected_tests fanning out over files) must not run two
# test/build subprocesses in the same directory at once — they would
# race on build artefacts and coverage data. Re-entrant because
# get_test_failures / get_coverage nest _execute calls.
_execution_locks: dict[str, threading.RLock] = {}
_execution_locks_guard = threading.Lock()


def _execution_lock(cwd: Path) -> threading.RLock:
    key = str(cwd)
    with _execution_locks_guard:
        return _execution_locks.setdefault(key, threading.RLock())


def _execute(
    root: Path,
    cmd: list[str],
    *,
    runner: Runner,
    timeout: int,
) -> dict:
    started = time.monotonic()
    with _execution_lock(root / runner.workdir):
        returncode, stdout, stderr = _run(root / runner.workdir, cmd, timeout=timeout)
    duration = time.monotonic() - started
    stdout, stdout_truncated = _cap_output(stdout)
    stderr, stderr_truncated = _cap_output(stderr)
    return {
        "runner": runner.kind,
        "workdir": runner.workdir.as_posix(),
        "command": cmd,
        "exit_code": returncode,
        "success": returncode == 0,
        "duration_s": round(duration, 2),
        "stdout": stdout,
        "stderr": stderr,
        "truncated": stdout_truncated or stderr_truncated,
    }


def run_tests(
    root: Path,
    *,
    file_path: str | None = None,
    test_name: str | None = None,
    package_dir: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Run the project's test suite, optionally scoped to one file or name.

    ``test_name`` is a name-substring filter applied by the detected runner
    (pytest ``-k``, cargo filter, go ``-run``, jest ``-t``; wildcard for
    maven/gradle), so tests can be selected without naming a test file.
    ``package_dir`` runs the suite inside one package directory of a
    monorepo instead of the auto-detected location.
    """
    runner = _require_runner(root, package_dir)
    if file_path:
        file_path = validate_file_path(file_path)
        if not (root / file_path).is_file():
            raise ExecutionError(f"File not found in project: {file_path}")
    if test_name is not None:
        test_name = validate_test_name(test_name)
    cmd = _test_command(root, runner, file_path, test_name)
    return _execute(root, cmd, runner=runner, timeout=timeout)


def run_build(
    root: Path,
    *,
    package_dir: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Compile/build the project without running its tests."""
    runner = _require_runner(root, package_dir)
    cmd = _build_command(root, runner)
    result = _execute(root, cmd, runner=runner, timeout=timeout)
    if runner.kind == "pytest":
        # Python projects build with compileall, not pytest; report what ran.
        result["runner"] = "compileall"
    return result


CHECK_MODES = ("lint", "format", "all")


def _validate_check_mode(mode: str) -> str:
    text = str(mode).strip().lower()
    if text not in CHECK_MODES:
        raise ExecutionError(f"Unknown check mode '{mode}'. Use one of: {', '.join(CHECK_MODES)}.")
    return text


def _npm_scripts(root: Path, runner: Runner) -> dict:
    try:
        scripts = json.loads((root / runner.workdir / "package.json").read_text(encoding="utf-8"))[
            "scripts"
        ]
    except (OSError, ValueError, KeyError):
        return {}
    return scripts if isinstance(scripts, dict) else {}


def _check_plan(root: Path, runner: Runner, mode: str) -> list[dict]:
    """Build the read-only lint/format check plan for the detected runner.

    Each entry carries ``name`` (lint|typecheck|format) and ``cmd`` (empty when the
    check is statically unavailable, with ``reason``); ``probe`` optionally
    verifies the tool exists before running (a failed probe either skips the
    check with ``probe_skip_reason`` or raises ``probe_fail_message``);
    ``empty_output_is_success`` marks tools that report findings by printing
    them while exiting zero (``gofmt -l``).
    """
    if runner.kind == "pytest":
        py = _python_prefix(root)
        probe = [*py, "-m", "ruff", "--version"]
        fail_message = (
            "The 'ruff' package is not installed in the project's Python "
            "environment. Install it with e.g. `.venv/bin/pip install ruff`."
        )
        plan = []
        if mode in ("lint", "all"):
            plan.append(
                {
                    "name": "lint",
                    "cmd": [*py, "-m", "ruff", "check"],
                    "probe": probe,
                    "probe_fail_message": fail_message,
                }
            )
        if mode in ("format", "all"):
            plan.append(
                {
                    "name": "format",
                    "cmd": [*py, "-m", "ruff", "format", "--check"],
                    "probe": probe,
                    "probe_fail_message": fail_message,
                }
            )
        return plan
    if runner.kind == "cargo":
        plan = []
        if mode in ("lint", "all"):
            plan.append(
                {
                    "name": "lint",
                    "cmd": ["cargo", "clippy", "--color", "never"],
                    "probe": ["cargo", "clippy", "--version"],
                    "probe_skip_reason": "clippy is not installed for this toolchain",
                }
            )
        if mode in ("format", "all"):
            plan.append({"name": "format", "cmd": ["cargo", "fmt", "--", "--check"]})
        return plan
    if runner.kind == "go":
        plan = []
        if mode in ("lint", "all"):
            plan.append({"name": "lint", "cmd": ["go", "vet", "./..."]})
        if mode in ("format", "all"):
            plan.append(
                {
                    "name": "format",
                    "cmd": ["gofmt", "-l", "."],
                    "empty_output_is_success": True,
                }
            )
        return plan
    if runner.kind == "npm":
        scripts = _npm_scripts(root, runner)
        prettier = root / runner.workdir / "node_modules" / ".bin" / "prettier"
        plan = []
        if mode in ("lint", "all"):
            if "lint" in scripts:
                plan.append({"name": "lint", "cmd": ["npm", "run", "lint", "--silent"]})
            else:
                plan.append(
                    {
                        "name": "lint",
                        "cmd": [],
                        "reason": "package.json does not define a lint script",
                    }
                )
            if "typecheck" in scripts:
                plan.append({"name": "typecheck", "cmd": ["npm", "run", "typecheck", "--silent"]})
        if mode in ("format", "all"):
            if prettier.is_file():
                plan.append({"name": "format", "cmd": [str(prettier), "--check", "."]})
            else:
                plan.append(
                    {
                        "name": "format",
                        "cmd": [],
                        "reason": "no local prettier binary (node_modules/.bin/prettier)",
                    }
                )
        return plan
    raise ExecutionError("No lint/format checks are defined for maven or gradle projects yet.")


def run_check(
    root: Path,
    *,
    mode: str = "all",
    package_dir: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Run the project's lint and format checks without modifying files.

    Checks are fixed per-runner command templates (ruff, cargo clippy and
    fmt, go vet and gofmt, npm lint and typecheck scripts when defined plus
    local prettier), run as
    separate bounded subprocesses in the package working directory, each
    under the same hard timeout. ``mode`` selects ``lint``, ``format`` or
    ``all`` (default); the aggregate ``success`` is the conjunction of all
    non-skipped checks.
    """
    runner = _require_runner(root, package_dir)
    mode = _validate_check_mode(mode)
    plan = _check_plan(root, runner, mode)
    runnable = [item for item in plan if item["cmd"] and not item.get("reason")]
    if not runnable:
        reasons = "; ".join(item["reason"] for item in plan if item.get("reason"))
        raise ExecutionError(f"No lint/format checks are available: {reasons}.")

    started = time.monotonic()
    checks = []
    success = True
    truncated_any = False
    for item in plan:
        if not item["cmd"] or item.get("reason"):
            checks.append(
                {
                    "name": item["name"],
                    "command": item["cmd"],
                    "skipped": True,
                    "reason": item.get("reason"),
                    "exit_code": None,
                    "success": None,
                    "duration_s": 0.0,
                    "stdout": "",
                    "stderr": "",
                    "truncated": False,
                }
            )
            continue
        if item.get("probe"):
            probe = _execute(root, item["probe"], runner=runner, timeout=timeout)
            if not probe["success"]:
                if item.get("probe_skip_reason"):
                    checks.append(
                        {
                            "name": item["name"],
                            "command": item["cmd"],
                            "skipped": True,
                            "reason": item["probe_skip_reason"],
                            "exit_code": None,
                            "success": None,
                            "duration_s": 0.0,
                            "stdout": "",
                            "stderr": "",
                            "truncated": False,
                        }
                    )
                    continue
                raise ExecutionError(item["probe_fail_message"])
        result = _execute(root, item["cmd"], runner=runner, timeout=timeout)
        check_success = result["success"]
        if item.get("empty_output_is_success"):
            # gofmt -l lists unformatted files and still exits zero.
            check_success = check_success and not result["stdout"].strip()
        success = success and check_success
        truncated_any = truncated_any or result["truncated"]
        checks.append(
            {
                "name": item["name"],
                "command": item["cmd"],
                "skipped": False,
                "reason": None,
                "exit_code": result["exit_code"],
                "success": check_success,
                "duration_s": result["duration_s"],
                "stdout": result["stdout"],
                "stderr": result["stderr"],
                "truncated": result["truncated"],
            }
        )

    return {
        "runner": runner.kind,
        "workdir": runner.workdir.as_posix(),
        "mode": mode,
        "success": success,
        "duration_s": round(time.monotonic() - started, 2),
        "checks": checks,
        "truncated": truncated_any,
    }


def get_test_failures(
    root: Path,
    *,
    file_path: str | None = None,
    package_dir: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Run the tests and parse failing tests into structured entries.

    pytest failures come from JUnit XML; go from ``go test -json``; cargo,
    jest, surefire and gradle are parsed from their text output (best
    effort).
    """
    runner = _require_runner(root, package_dir)
    if file_path:
        file_path = validate_file_path(file_path)
        if not (root / file_path).is_file():
            raise ExecutionError(f"File not found in project: {file_path}")

    if runner.kind == "pytest":
        cmd = _test_command(root, runner, file_path)
        report_fd, report_path = tempfile.mkstemp(suffix=".xml")
        os.close(report_fd)
        cmd = [*cmd, "--junitxml", report_path]
        try:
            result = _execute(root, cmd, runner=runner, timeout=timeout)
            try:
                summary, failures = parse_junit(Path(report_path).read_text(encoding="utf-8"))
            except (OSError, ET.ParseError):
                summary, failures = {}, []
        finally:
            try:
                os.unlink(report_path)
            except OSError:
                pass
    elif runner.kind == "go":
        directory = str(Path(_workdir_path(file_path, runner.workdir)).parent) if file_path else ""
        cmd = ["go", "test", "-count", "1", "-json"]
        cmd.append(directory if directory else "./...")
        result = _execute(root, cmd, runner=runner, timeout=timeout)
        summary, failures = parse_go_json(result["stdout"] + result["stderr"])
    else:
        result = run_tests(root, file_path=file_path, package_dir=package_dir, timeout=timeout)
        combined = (
            result["stdout"]
            + ("\n" if result["stdout"] and result["stderr"] else "")
            + result["stderr"]
        )
        summary, failures = _PARSERS[runner.kind](combined)

    failure_count = len(failures)
    failures = failures[:MAX_FAILURES]
    return {
        "runner": runner.kind,
        "workdir": runner.workdir.as_posix(),
        "exit_code": result["exit_code"],
        "success": result["success"],
        "duration_s": result["duration_s"],
        "summary": summary,
        "failure_count": failure_count,
        "failures": failures,
        "output": result["stdout"] + "\n" + result["stderr"],
        "truncated": result["truncated"],
    }


_PARSERS = {
    "cargo": parse_cargo,
    "npm": parse_jest,
    "maven": parse_surefire,
    "gradle": parse_gradle,
}


def get_coverage(
    root: Path,
    *,
    file_path: str | None = None,
    package_dir: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """Run the tests under ``coverage`` and report per-file coverage.

    Python (pytest) projects only. Requires the ``coverage`` package in the
    project's Python environment.
    """
    runner = _require_runner(root, package_dir)
    if runner.kind != "pytest":
        raise ExecutionError(
            "Coverage is only supported for Python (pytest) projects; "
            f"this project uses the {runner.kind} runner."
        )
    if file_path:
        file_path = validate_file_path(file_path)
        if not (root / file_path).is_file():
            raise ExecutionError(f"File not found in project: {file_path}")

    prefix = _python_prefix(root)
    check = subprocess.run(
        [*prefix, "-c", "import coverage"],
        capture_output=True,
        env=_subprocess_env(),
    )
    if check.returncode != 0:
        raise ExecutionError(
            "The 'coverage' package is not installed in the project's Python "
            "environment. Install it with e.g. `.venv/bin/pip install coverage`."
        )
    pytest_args = ["-m", "pytest", "-q", "-p", "no:cacheprovider"]
    if file_path:
        pytest_args.append(_workdir_path(file_path, runner.workdir))
    source = ",".join(_python_source_dirs(root))
    run_cmd = [
        *prefix,
        "-m",
        "coverage",
        "run",
        f"--source={source}",
        *pytest_args,
    ]
    json_fd, json_out = tempfile.mkstemp(suffix=".json")
    os.close(json_fd)
    try:
        run_result = _execute(root, run_cmd, runner=runner, timeout=timeout)
        json_result = _execute(
            root,
            [*prefix, "-m", "coverage", "json", "-o", json_out],
            runner=runner,
            timeout=timeout,
        )
        data = json.loads(Path(json_out).read_text(encoding="utf-8"))
    finally:
        try:
            os.unlink(json_out)
        except OSError:
            pass

    files_data = data.get("files")
    if files_data is None and "totals" in data:  # legacy coverage format
        files_data = {}
    if files_data is None:
        raise ExecutionError("Coverage report could not be produced.")

    workdir = runner.workdir
    entries = []
    for reported in sorted(files_data):
        # Coverage paths are relative to the run directory (the package
        # workdir); report them project-root-relative so ``file_path``
        # scoping matches. Scope to the exact file; a directory-prefix
        # match would wrongly include sibling files.
        path = reported if workdir == Path(".") else Path(workdir, reported).as_posix()
        if file_path and path != file_path:
            continue
        info = files_data[reported]
        stats = info.get("summary", info)
        statements = int(stats.get("num_statements", 0) or 0)
        covered = int(stats.get("covered_lines", 0) or 0)
        percent = round(100.0 * covered / statements, 1) if statements else 0.0
        missing = list(info.get("missing_lines", []) or [])
        entries.append(
            {
                "file": path,
                "statements": statements,
                "covered": covered,
                "missing": statements - covered,
                "percent": percent,
                "missing_lines": missing[:50],
            }
        )

    total_statements = sum(e["statements"] for e in entries)
    total_covered = sum(e["covered"] for e in entries)
    return {
        "language": "python",
        "workdir": workdir.as_posix(),
        "scope": file_path or "project",
        "tests_success": run_result["success"],
        "summary": {
            "files": len(entries),
            "statements": total_statements,
            "covered": total_covered,
            "missing": total_statements - total_covered,
            "percent": (
                round(100.0 * total_covered / total_statements, 1) if total_statements else 0.0
            ),
        },
        "files": entries[:MAX_COVERAGE_FILES],
        "total_files": len(entries),
        "truncated_files": len(entries) > MAX_COVERAGE_FILES,
        "output": (
            (run_result["stdout"] + "\n" + run_result["stderr"])
            + ("\n" if run_result["stdout"] or run_result["stderr"] else "")
            + (json_result["stdout"] + json_result["stderr"])
        ),
        "truncated": run_result["truncated"] or json_result["truncated"],
    }
