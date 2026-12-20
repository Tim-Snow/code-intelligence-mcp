"""Test and build execution over a project's source directory.

Runner commands are selected from a fixed set of templates based on the
manifests present at the project root (``Cargo.toml``, ``go.mod``, Python
markers, ``package.json``, ``pom.xml``, ``build.gradle``). Commands run in
a subprocess constrained to the project root with a hard timeout (the whole
process group is killed) and bounded captured output. Only a relative file
path or test-name fragment can be supplied by the caller, so no shell
strings or arbitrary arguments can reach the process.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from code_intelligence.discovery import EXCLUDED_DIRS

DEFAULT_TIMEOUT = 600
DEFAULT_MAX_OUTPUT_BYTES = 100_000

MAX_FAILURE_DETAILS_CHARS = 2000
MAX_FAILURES = 100
MAX_COVERAGE_FILES = 200


class ExecutionError(Exception):
    """Test/build execution failed; the message is safe for the caller."""


@dataclass(frozen=True)
class Runner:
    """A detected project test/build runner."""

    kind: str  # pytest | cargo | go | npm | maven | gradle | none
    language: str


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
                path.suffix in (".py", ".pyi") and path.is_file()
                for path in entry.glob("*.py*")
            ):
                return True
        except OSError:
            continue
    return False


def detect_runner(root: Path) -> Runner:
    """Detect the test/build runner from manifests at the project root."""
    if (root / "Cargo.toml").is_file():
        return Runner("cargo", "rust")
    if (root / "go.mod").is_file():
        return Runner("go", "go")
    if _looks_like_python(root):
        return Runner("pytest", "python")
    if (root / "package.json").is_file():
        return Runner("npm", "javascript")
    if (root / "pom.xml").is_file():
        return Runner("maven", "java")
    if any((root / marker).is_file() for marker in _GRADLE_MARKERS):
        return Runner("gradle", "java")
    return Runner("none", "")


def _require_runner(root: Path) -> Runner:
    runner = detect_runner(root)
    if runner.kind == "none":
        raise ExecutionError(
            "No recognised test/build runner found at the project root "
            "(looked for Cargo.toml, go.mod, Python project files, "
            "package.json, pom.xml or build.gradle)."
        )
    return runner


def validate_file_path(path: str) -> str:
    relative = Path(str(path).replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise ExecutionError("File path must be relative to the project root.")
    posix = relative.as_posix()
    if not posix or posix == ".":
        raise ExecutionError("File path must not be empty.")
    return posix


def _bound(text: str, max_chars: int) -> tuple[str, bool]:
    return (text[:max_chars], len(text) > max_chars)


def _run(
    root: Path,
    cmd: list[str],
    *,
    timeout: int,
) -> tuple[int, str, str]:
    """Run a command in the project root; kill the whole group on timeout."""
    full_env = dict(os.environ)
    full_env.update({"LC_ALL": "C", "NO_COLOR": "1", "CI": "1"})
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(root),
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


def _test_command(root: Path, runner: Runner, file_path: str | None) -> list[str]:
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
            cmd.append(file_path)
    elif runner.kind == "cargo":
        cmd = ["cargo", "test", "--color", "never"]
        if file_path:
            cmd.append(Path(file_path).stem)
    elif runner.kind == "go":
        cmd = ["go", "test", "-count", "1"]
        directory = str(Path(file_path).parent) if file_path else ""
        cmd.append(directory if directory else "./...")
    elif runner.kind == "npm":
        cmd = ["npm", "test", "--silent"]
        if file_path:
            cmd.extend(["--", file_path])
    elif runner.kind == "maven":
        cmd = [_mvn_prefix(root), "-q", "test"]
        if file_path:
            cmd.append(f"-Dtest={Path(file_path).stem}")
    elif runner.kind == "gradle":
        cmd = [_gradle_prefix(root), "test", "--console", "plain"]
        if file_path:
            cmd.extend(["--tests", f"*{Path(file_path).stem}*"])
    else:
        raise ExecutionError("Unknown test runner.")
    return cmd


def _python_source_dirs(root: Path) -> list[str]:
    dirs = []
    try:
        children = sorted(root.iterdir())
    except OSError:
        return [str(root)]
    for child in children:
        if not child.is_dir() or child.name in EXCLUDED_DIRS:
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
        try:
            scripts = json.loads((root / "package.json").read_text(encoding="utf-8"))[
                "scripts"
            ]
        except (OSError, ValueError, KeyError):
            scripts = {}
        if "build" not in scripts:
            raise ExecutionError(
                "package.json does not define a build script; nothing to build."
            )
        return ["npm", "run", "build", "--silent"]
    if runner.kind == "maven":
        return [_mvn_prefix(root), "-q", "compile"]
    if runner.kind == "gradle":
        return [_gradle_prefix(root), "assemble", "--console", "plain"]
    raise ExecutionError("Unknown build runner.")


def _execute(
    root: Path,
    cmd: list[str],
    *,
    runner: Runner,
    timeout: int,
    max_output_bytes: int,
) -> dict:
    started = time.monotonic()
    returncode, stdout, stderr = _run(root, cmd, timeout=timeout)
    duration = time.monotonic() - started
    stdout_b, t1 = _bound(stdout, max_output_bytes)
    stderr_b, t2 = _bound(stderr, max_output_bytes)
    return {
        "runner": runner.kind,
        "command": cmd,
        "exit_code": returncode,
        "success": returncode == 0,
        "duration_s": round(duration, 2),
        "stdout": stdout_b,
        "stderr": stderr_b,
        "truncated": t1 or t2,
    }


def run_tests(
    root: Path,
    *,
    file_path: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> dict:
    """Run the project's test suite, optionally scoped to one file."""
    runner = _require_runner(root)
    if file_path:
        file_path = validate_file_path(file_path)
        if not (root / file_path).is_file():
            raise ExecutionError(f"File not found in project: {file_path}")
    cmd = _test_command(root, runner, file_path)
    return _execute(
        root, cmd, runner=runner, timeout=timeout, max_output_bytes=max_output_bytes
    )


def run_build(
    root: Path,
    *,
    timeout: int = DEFAULT_TIMEOUT,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> dict:
    """Compile/build the project without running its tests."""
    runner = _require_runner(root)
    cmd = _build_command(root, runner)
    return _execute(
        root, cmd, runner=runner, timeout=timeout, max_output_bytes=max_output_bytes
    )


# --- Failure parsers (pure, unit-testable) ---------------------------------


def _failure(
    test: str,
    *,
    file: str | None = None,
    line: int | None = None,
    type: str = "failure",
    message: str | None = None,
    details: str | None = None,
) -> dict:
    return {
        "test": test,
        "file": file,
        "line": line,
        "type": type,
        "message": (message or "").strip() or None,
        "details": (details or "").strip()[:MAX_FAILURE_DETAILS_CHARS] or None,
    }


def parse_junit(xml_text: str) -> tuple[dict, list[dict]]:
    """Parse pytest JUnit XML into (summary, failures)."""
    root = ET.fromstring(xml_text)
    suite = root if root.tag == "testsuite" else next(
        (el for el in root.iter("testsuite")), None
    )

    def _count(name: str) -> int | None:
        if suite is None:
            return None
        try:
            return int(suite.get(name, ""))
        except ValueError:
            return None

    summary = {
        "total": _count("tests"),
        "passed": None,
        "failed": _count("failures"),
        "errors": _count("errors"),
        "skipped": _count("skipped"),
    }
    if all(
        isinstance(summary[k], int) for k in ("total", "failed", "errors", "skipped")
    ):
        summary["passed"] = (
            summary["total"] - summary["failed"] - summary["errors"] - summary["skipped"]
        )

    failures: list[dict] = []
    for case in root.iter("testcase"):
        for child in case:
            if child.tag not in ("failure", "error", "skipped"):
                continue
            if child.tag == "skipped":
                continue
            file = case.get("file") or None
            line = int(case.get("line")) if (case.get("line") or "").isdigit() else None
            if file is None and line is None and child.text:
                loc = re.search(
                    r'([^`\n:]+\.(?:py|pyi)):(\d+):', child.text
                )
                if not loc:
                    loc = re.search(r'File "([^"]+)", line (\d+)', child.text or "")
                if loc:
                    file, line = loc.group(1), int(loc.group(2))
            failures.append(
                _failure(
                    f"{case.get('classname', '')}::{case.get('name', '')}".strip("::"),
                    file=file,
                    line=line,
                    type=child.tag,
                    message=child.get("message"),
                    details=child.text,
                )
            )
            break
    return summary, failures[:MAX_FAILURES]


def parse_go_json(text: str) -> tuple[dict, list[dict]]:
    """Parse `go test -json` output into (summary, failures)."""
    outputs: dict[str, list[str]] = {}
    failed: dict[str, dict] = {}
    passed = 0
    build_failed = False

    for raw in text.splitlines():
        try:
            record = json.loads(raw)
        except ValueError:
            continue
        action, test = record.get("Action"), record.get("Test")
        if not test:
            if "build failed" in record.get("Output", ""):
                build_failed = True
            continue
        if action == "output":
            outputs.setdefault(test, []).append(record.get("Output", ""))
        elif action == "pass":
            passed += 1
        elif action == "fail":
            output = "".join(outputs.get(test, [])).strip()
            file_match = re.search(
                r"\t?([^\s:]+\.(?:go|c|h)):(\d+)", output
            )
            failed[test] = _failure(
                (record.get("Package") or record.get("Pkg") or "") + "." + test,
                file=file_match.group(1) if file_match else None,
                line=int(file_match.group(2)) if file_match else None,
                message=output.splitlines()[0] if output else "test failed",
                details=output,
            )

    summary = {
        "total": passed + len(failed),
        "passed": passed,
        "failed": len(failed),
        "errors": None,
        "skipped": None,
    }
    if build_failed:
        summary["errors"] = summary["errors"] or 1
    return summary, list(failed.values())[:MAX_FAILURES]


def parse_cargo(text: str) -> tuple[dict, list[dict]]:
    """Parse cargo test output (best effort)."""
    summary = {"total": None, "passed": None, "failed": None, "errors": None, "skipped": None}
    for match in re.finditer(
        r"test result: \w+\.\s*(\d+) passed;\s*(\d+) failed;\s*(\d+) ignored", text
    ):
        summary["passed"] = (summary["passed"] or 0) + int(match.group(1))
        summary["failed"] = (summary["failed"] or 0) + int(match.group(2))
        summary["skipped"] = (summary["skipped"] or 0) + int(match.group(3))
    if summary["passed"] is not None:
        summary["total"] = summary["passed"] + (summary["failed"] or 0)

    failures = []
    for block in re.finditer(
        r"----\s+(\S+)\s+(?:stdout|stderr)\s+----\n(.*?)(?=\n----\s|\nfailures:|\ntest result:|\Z)",
        text,
        re.DOTALL,
    ):
        name, body = block.group(1), block.group(2)
        panic = re.search(r"panicked at ([^\s:]+):(\d+):\d+:\s*\n?(.*)", body, re.DOTALL)
        if panic:
            failures.append(
                _failure(
                    name,
                    file=panic.group(1),
                    line=int(panic.group(2)),
                    message=panic.group(3).strip().splitlines()[0][:200]
                    if panic.group(3).strip()
                    else None,
                    details=body,
                )
            )
        else:
            first = next((l for l in body.splitlines() if l.strip()), None)
            failures.append(
                _failure(name, message=first, details=body)
            )
    return summary, failures[:MAX_FAILURES]


def parse_jest(text: str) -> tuple[dict, list[dict]]:
    """Parse jest test output (best effort)."""
    summary = {"total": None, "passed": None, "failed": None, "errors": None, "skipped": None}
    line = re.search(
        r"Tests:\s+(?:(\d+) failed, )?(?:(\d+) passed, )?(?:(\d+) skipped, )?(\d+) total",
        text,
    )
    if line:
        summary.update(
            failed=int(line.group(1)) if line.group(1) else 0,
            passed=int(line.group(2)) if line.group(2) else 0,
            skipped=int(line.group(3)) if line.group(3) else 0,
            total=int(line.group(4)),
            errors=0,
        )

    failures = []
    for block in re.finditer(
        r"\n  \u25cf (.+?)(?=\n  \u25cf |\nTest Suites:|\nRan all|\Z)",
        text,
        re.DOTALL,
    ):
        name = " ".join(block.group(1).splitlines()[0].split())
        loc = re.search(
            r"((?:[\w.\-]+/)+[\w.\-]+\.(?:js|ts|jsx|tsx|mjs|cjs|vue)):(\d+):(\d+)",
            block.group(0),
        )
        first_error = next(
            (
                l.strip()
                for l in block.group(0).splitlines()
                if l.strip() and not l.strip().startswith(("at ", "  "))
            ),
            None,
        )
        failures.append(
            _failure(
                name,
                file=loc.group(1) if loc else None,
                line=int(loc.group(2)) if loc else None,
                message=first_error,
                details=block.group(0),
            )
        )
    return summary, failures[:MAX_FAILURES]


def parse_surefire(text: str) -> tuple[dict, list[dict]]:
    """Parse Maven surefire output (best effort)."""
    summary = {"total": None, "passed": None, "failed": None, "errors": None, "skipped": None}
    runs = re.findall(
        r"Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+)", text
    )
    if runs:
        last = runs[-1]
        summary.update(
            total=int(last[0]),
            failed=int(last[1]),
            errors=int(last[2]),
            skipped=int(last[3]),
            passed=int(last[0]) - int(last[1]) - int(last[2]) - int(last[3]),
        )

    _FAILURE_SECTIONS = {"failed tests", "failures"}
    _ERROR_SECTIONS = {"tests in error", "errors"}
    failures = []
    current: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        header = re.match(r"^(?:\[\w+\]\s*)?([A-Za-z ]+):$", stripped)
        name = header.group(1).strip().lower() if header else None
        if name in _FAILURE_SECTIONS:
            current = "failure"
            continue
        if name in _ERROR_SECTIONS:
            current = "error"
            continue
        if current is None:
            continue
        if stripped.endswith(":"):
            current = None
            continue
        match = re.match(
            r"^\s*(?:\[\w+\]\s*)?([\w.$]+\.[\w$]+)(?:\s*(?::|\u00bb)\s*)?(.*)",
            line,
        )
        if not match:
            current = None
            continue
        failures.append(
            _failure(
                match.group(1),
                type=current,
                message=match.group(2).strip() or None,
            )
        )
    return summary, failures[:MAX_FAILURES]


def parse_gradle(text: str) -> tuple[dict, list[dict]]:
    """Parse Gradle test output (best effort)."""
    summary = {"total": None, "passed": None, "failed": None, "errors": None, "skipped": None}
    completed = re.search(r"(\d+) tests completed, (\d+) failed", text)
    if completed:
        summary.update(
            total=int(completed.group(1)),
            failed=int(completed.group(2)),
            passed=int(completed.group(1)) - int(completed.group(2)),
        )
    skipped = re.search(r"(\d+) tests? skipped", text)
    if skipped:
        summary["skipped"] = int(skipped.group(1))

    failures = []
    for block in re.finditer(
        r"^\s*([\w.$]+(?: > [\w ()]+)?) FAILED\s*\n(.*?)(?=\n\s*[\w.$]+(?: > [\w ()]+)? FAILED|\n\d+ tests completed|\Z)",
        text,
        re.DOTALL | re.MULTILINE,
    ):
        name = block.group(1).strip()
        body = block.group(2).strip()
        first = body.splitlines()[0] if body else None
        loc = re.search(r"([\w./\-]+\.(?:java|kt|kts)):(\d+)", body)
        failures.append(
            _failure(
                name,
                file=loc.group(1) if loc else None,
                line=int(loc.group(2)) if loc else None,
                message=first,
                details=body,
            )
        )
    return summary, failures[:MAX_FAILURES]


def get_test_failures(
    root: Path,
    *,
    file_path: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> dict:
    """Run the tests and parse failing tests into structured entries.

    pytest failures come from JUnit XML; go from ``go test -json``; cargo,
    jest, surefire and gradle are parsed from their text output (best
    effort).
    """
    runner = _require_runner(root)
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
            result = _execute(
                root, cmd, runner=runner, timeout=timeout,
                max_output_bytes=max_output_bytes,
            )
            try:
                summary, failures = parse_junit(
                    Path(report_path).read_text(encoding="utf-8")
                )
            except (OSError, ET.ParseError):
                summary, failures = {}, []
        finally:
            try:
                os.unlink(report_path)
            except OSError:
                pass
    elif runner.kind == "go":
        directory = str(Path(file_path).parent) if file_path else ""
        cmd = ["go", "test", "-count", "1", "-json"]
        cmd.append(directory if directory else "./...")
        result = _execute(
            root, cmd, runner=runner, timeout=timeout,
            max_output_bytes=max_output_bytes,
        )
        summary, failures = parse_go_json(result["stdout"] + result["stderr"])
    else:
        result = run_tests(
            root, file_path=file_path, timeout=timeout,
            max_output_bytes=max_output_bytes,
        )
        combined = (
            result["stdout"]
            + (("\n" if result["stdout"] and result["stderr"] else "")
            )
            + result["stderr"]
        )
        summary, failures = _PARSERS[runner.kind](combined)

    return {
        "runner": runner.kind,
        "exit_code": result["exit_code"],
        "success": result["success"],
        "duration_s": result["duration_s"],
        "summary": summary,
        "failure_count": len(failures),
        "failures": failures,
        "output": (result["stdout"] + "\n" + result["stderr"])[:max_output_bytes],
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
    timeout: int = DEFAULT_TIMEOUT,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> dict:
    """Run the tests under ``coverage`` and report per-file coverage.

    Python (pytest) projects only. Requires the ``coverage`` package in the
    project's Python environment.
    """
    runner = _require_runner(root)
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
        [*prefix, "-c", "import coverage"], capture_output=True
    )
    if check.returncode != 0:
        raise ExecutionError(
            "The 'coverage' package is not installed in the project's Python "
            "environment. Install it with e.g. `.venv/bin/pip install coverage`."
        )
    pytest_args = ["-m", "pytest", "-q", "-p", "no:cacheprovider"]
    if file_path:
        pytest_args.append(file_path)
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
        run_result = _execute(
            root, run_cmd, runner=runner, timeout=timeout,
            max_output_bytes=max_output_bytes,
        )
        json_result = _execute(
            root, [*prefix, "-m", "coverage", "json", "-o", json_out],
            runner=runner, timeout=timeout, max_output_bytes=max_output_bytes,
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

    entries = []
    for path in sorted(files_data):
        if file_path and not path.startswith(file_path.rsplit("/", 1)[0] + "/"):
            continue
        info = files_data[path]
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
        "scope": file_path or "project",
        "tests_success": run_result["success"],
        "summary": {
            "files": len(entries),
            "statements": total_statements,
            "covered": total_covered,
            "missing": total_statements - total_covered,
            "percent": (
                round(100.0 * total_covered / total_statements, 1)
                if total_statements
                else 0.0
            ),
        },
        "files": entries[:MAX_COVERAGE_FILES],
        "truncated_files": len(entries) > MAX_COVERAGE_FILES,
        "output": (
            (run_result["stdout"] + "\n" + run_result["stderr"])
            + (("\n" if run_result["stdout"] or run_result["stderr"] else "")
            )
            + (json_result["stdout"] + json_result["stderr"])
        )[:max_output_bytes],
        "truncated": run_result["truncated"] or json_result["truncated"],
    }