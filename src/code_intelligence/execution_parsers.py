"""Failure parsers for test/build runner output (pure, unit-testable).

Extracted from ``execution.py``: each parser turns one runner's output
format into ``(summary, failures)``. ``execution.py`` dispatches to them
via its ``_PARSERS`` table.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET

MAX_FAILURE_DETAILS_CHARS = 2000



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
    return summary, failures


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
    return summary, list(failed.values())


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
    return summary, failures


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
    return summary, failures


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
    return summary, failures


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
    return summary, failures
