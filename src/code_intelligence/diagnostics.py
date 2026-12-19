"""Runtime diagnostics for the code intelligence server.

Provides bounded read-only diagnostics for MCP tools:

- a bounded in-memory log buffer (``RingBufferLogHandler``) that captures
  the server's own log records,
- recent-log / log-search / application-error helpers over that buffer,
- process statistics for the server process, and
- system resource statistics (memory, load, CPU, disk).

Process and system statistics are read directly from ``/proc`` (Linux)
with the standard library, so no shell commands and no extra
dependencies are required. All results are bounded and never include
process environment variables.
"""

from __future__ import annotations

import logging
import os
import platform
import re
import shutil
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import httpx

DEFAULT_MAX_LOG_ENTRIES = 500
DEFAULT_MAX_LOG_MESSAGE_CHARS = 1000
DEFAULT_DEPENDENCY_TIMEOUT = 5.0
MAX_LIMIT = 1000
MAX_ERROR_GROUPS = 20

_LOG_LEVELS = {
    name: getattr(logging, name)
    for name in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
}


class DiagnosticsError(ValueError):
    """Invalid diagnostics arguments or an unsupported platform."""


@dataclass(frozen=True)
class LogEntry:
    """One captured log record, bounded in size."""

    timestamp: float  # epoch seconds
    level: str
    logger: str
    message: str
    exc: str | None = None


class RingBufferLogHandler(logging.Handler):
    """Bounded in-memory ring buffer of log records."""

    def __init__(
        self,
        max_entries: int = DEFAULT_MAX_LOG_ENTRIES,
        max_message_chars: int = DEFAULT_MAX_LOG_MESSAGE_CHARS,
    ) -> None:
        super().__init__(level=logging.DEBUG)
        if max_entries <= 0:
            raise ValueError("max_entries must be positive.")
        if max_message_chars <= 0:
            raise ValueError("max_message_chars must be positive.")
        self._entries: deque[LogEntry] = deque(maxlen=max_entries)
        self._max_message_chars = max_message_chars
        self._lock = threading.Lock()

    def _bound(self, text: str | None) -> str:
        text = text or ""
        if len(text) > self._max_message_chars:
            return text[: self._max_message_chars] + "…"
        return text

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - malformed record args
            message = str(record.msg)
        exc_text = None
        if record.exc_info:
            try:
                exc_text = "".join(
                    traceback.format_exception(*record.exc_info)
                )
            except Exception:  # pragma: no cover - exc_info already a string
                exc_text = str(record.exc_info)
        entry = LogEntry(
            timestamp=record.created,
            level=record.levelname,
            logger=record.name,
            message=self._bound(message),
            exc=self._bound(exc_text) if exc_text else None,
        )
        with self._lock:
            self._entries.append(entry)

    def entries(self) -> list[LogEntry]:
        """Snapshot of buffered entries, oldest first."""
        with self._lock:
            return list(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


def entry_to_dict(entry: LogEntry) -> dict[str, Any]:
    return {
        "timestamp": datetime.fromtimestamp(entry.timestamp, timezone.utc).isoformat(),
        "epoch": entry.timestamp,
        "level": entry.level,
        "logger": entry.logger,
        "message": entry.message,
        "exc": entry.exc,
    }


def _level_value(name: str | None) -> int:
    if name is None:
        return 0
    try:
        return _LOG_LEVELS[str(name).upper()]
    except KeyError:
        valid = ", ".join(sorted(_LOG_LEVELS))
        raise DiagnosticsError(
            f"Unknown log level {str(name)!r}. Valid levels: {valid}."
        ) from None


def _entry_level_value(level: str) -> int:
    return _LOG_LEVELS.get(level, 0)


def filter_entries(
    entries: Iterable[LogEntry],
    *,
    level: str | None = None,
    logger: str | None = None,
    since_minutes: float | None = None,
    query: str | None = None,
    regex: bool = False,
    case_sensitive: bool = False,
    now: float | None = None,
) -> list[LogEntry]:
    """Filter log entries; returns a new list in original (oldest-first) order."""
    minimum = _level_value(level)
    logger_substring = str(logger) if logger else None
    cutoff = None
    if since_minutes is not None:
        try:
            minutes = float(since_minutes)
        except (TypeError, ValueError):
            raise DiagnosticsError("since_minutes must be a number.") from None
        if minutes < 0:
            raise DiagnosticsError("since_minutes must be non-negative.")
        now = time.time() if now is None else now
        cutoff = now - minutes * 60.0

    pattern: re.Pattern | None = None
    literal: str | None = None
    if query is not None and str(query) != "":
        query_text = str(query)
        if regex:
            try:
                flags = 0 if case_sensitive else re.IGNORECASE
                pattern = re.compile(query_text, flags)
            except re.error as exc:
                raise DiagnosticsError(
                    f"Invalid regular expression {query_text!r}: {exc.msg}."
                ) from None
        else:
            literal = query_text if case_sensitive else query_text.lower()

    result: list[LogEntry] = []
    for entry in entries:
        if minimum and _entry_level_value(entry.level) < minimum:
            continue
        if cutoff is not None and entry.timestamp < cutoff:
            continue
        if logger_substring is not None and logger_substring not in entry.logger:
            continue
        if pattern is not None and not pattern.search(entry.message):
            continue
        if literal is not None:
            haystack = entry.message if case_sensitive else entry.message.lower()
            if literal not in haystack:
                continue
        result.append(entry)
    return result


def application_errors(
    entries: Iterable[LogEntry],
    *,
    include_warnings: bool = False,
    since_minutes: float | None = None,
    limit: int = 50,
    now: float | None = None,
) -> dict[str, Any]:
    """Recent ERROR-level entries (WARNING+ when include_warnings) with grouping."""
    minimum_name = "WARNING" if include_warnings else "ERROR"
    matched = filter_entries(
        entries,
        level=minimum_name,
        since_minutes=since_minutes,
        now=now,
    )
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in matched:  # oldest first
        key = (entry.logger, entry.message)
        group = groups.get(key)
        if group is None:
            groups[key] = {
                "level": entry.level,
                "logger": entry.logger,
                "message": entry.message,
                "exc": entry.exc,
                "count": 1,
                "first": entry.timestamp,
                "last": entry.timestamp,
            }
        else:
            group["count"] += 1
            group["last"] = entry.timestamp
            if _entry_level_value(entry.level) > _entry_level_value(group["level"]):
                group["level"] = entry.level
            if entry.exc:
                group["exc"] = entry.exc
    group_list = sorted(
        groups.values(), key=lambda group: group["last"], reverse=True
    )[:MAX_ERROR_GROUPS]
    newest_first = list(reversed(matched))
    truncated = len(newest_first) > limit
    return {
        "count": len(matched),
        "include_warnings": include_warnings,
        "errors": [entry_to_dict(entry) for entry in newest_first[:limit]],
        "groups": group_list,
        "truncated": truncated,
    }


def _read_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _parse_status_fields(text: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            fields[key.strip()] = value.strip()
    return fields


def _kb_bytes(value: str | None) -> int | None:
    match = re.match(r"(\d+)", value or "")
    return int(match.group(1)) * 1024 if match else None


def process_info(proc_base: str | Path = "/proc/self") -> dict[str, Any]:
    """Statistics for the current process from /proc (Linux only)."""
    base = Path(proc_base)
    status_path = base / "status"
    if not status_path.is_file():
        raise DiagnosticsError(
            "Process inspection requires a Linux /proc filesystem."
        )
    fields = _parse_status_fields(_read_file(status_path))

    def _int(name: str) -> int | None:
        match = re.match(r"(\d+)", fields.get(name, ""))
        return int(match.group(1)) if match else None

    cpu_seconds = 0.0
    stat_path = base / "stat"
    if stat_path.is_file():
        stat_text = _read_file(stat_path)
        body = stat_text.rsplit(")", 1)[-1].split()
        if len(body) >= 12:
            try:
                ticks = int(body[10]) + int(body[11])  # utime, stime
            except ValueError:
                ticks = 0
            try:
                hertz = os.sysconf("SC_CLK_TCK")
            except (ValueError, OSError):
                hertz = 100
            cpu_seconds = round(ticks / max(1, hertz), 3)

    fd_count = None
    try:
        fd_count = len(os.listdir(base / "fd"))
    except OSError:
        fd_count = None

    return {
        "pid": os.getpid(),
        "state": fields.get("State"),
        "threads": _int("Threads"),
        "vm_rss_bytes": _kb_bytes(fields.get("VmRSS")),
        "vm_size_bytes": _kb_bytes(fields.get("VmSize")),
        "open_file_descriptors": fd_count,
        "cpu_seconds": cpu_seconds,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }


def _parse_meminfo(path: Path) -> dict[str, int | None]:
    values: dict[str, int | None] = {}
    for line in _read_file(path).splitlines():
        key, sep, value = line.partition(":")
        if not sep:
            continue
        match = re.match(r"\s*(\d+)", value)
        values[key.strip()] = int(match.group(1)) * 1024 if match else None
    return values


def _cpu_times(path: Path) -> tuple[int, int]:
    parts = _read_file(path).splitlines()[0].split()
    ints = [int(part) for part in parts[1:9]]  # user..steal
    idle = ints[3] + ints[4]
    return idle, sum(ints)


def system_resources(
    index_dirs: Iterable[str | Path] = (),
    proc: str | Path = "/proc",
    sample_delay: float = 0.2,
    disk_usage=shutil.disk_usage,
) -> dict[str, Any]:
    """System memory, load, CPU and per-index-directory disk usage (Linux)."""
    base = Path(proc)
    if not (base / "meminfo").is_file():
        raise DiagnosticsError(
            "System resource inspection requires a Linux /proc filesystem."
        )
    mem = _parse_meminfo(base / "meminfo")
    memory: dict[str, Any] = {
        "total_bytes": mem.get("MemTotal"),
        "available_bytes": mem.get("MemAvailable"),
        "free_bytes": mem.get("MemFree"),
        "swap_total_bytes": mem.get("SwapTotal"),
        "swap_free_bytes": mem.get("SwapFree"),
    }
    if memory["total_bytes"] and memory["available_bytes"]:
        memory["used_percent"] = round(
            (memory["total_bytes"] - memory["available_bytes"])
            / memory["total_bytes"]
            * 100,
            1,
        )

    load: dict[str, Any] = {}
    try:
        load_values = _read_file(base / "loadavg").split()[:3]
        load = {
            "load_1m": float(load_values[0]),
            "load_5m": float(load_values[1]),
            "load_15m": float(load_values[2]),
        }
    except (OSError, ValueError):
        load = {"error": "loadavg unavailable"}

    cpu: dict[str, Any] = {"cpu_count": os.cpu_count()}
    stat_path = base / "stat"
    if stat_path.is_file():
        try:
            idle_1, total_1 = _cpu_times(stat_path)
            if sample_delay > 0:
                time.sleep(sample_delay)
            idle_2, total_2 = _cpu_times(stat_path)
            delta_total = total_2 - total_1
            if delta_total > 0:
                cpu["usage_percent"] = round(
                    (1 - (idle_2 - idle_1) / delta_total) * 100, 1
                )
        except (OSError, ValueError, IndexError):
            cpu["usage_percent"] = None

    try:
        cpu["uptime_seconds"] = round(
            float(_read_file(base / "uptime").split()[0]), 1
        )
    except (OSError, ValueError, IndexError):
        pass

    disks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in index_dirs:
        path = Path(raw)
        if str(path) in seen:
            continue
        seen.add(str(path))
        try:
            usage = disk_usage(path)
        except OSError as exc:
            disks.append(
                {"path": str(path), "error": f"{type(exc).__name__}: {exc}"}
            )
            continue
        entry: dict[str, Any] = {
            "path": str(path),
            "total_bytes": usage.total,
            "used_bytes": usage.used,
            "free_bytes": usage.free,
        }
        if usage.total:
            entry["used_percent"] = round(usage.used / usage.total * 100, 1)
        disks.append(entry)

    return {
        "memory": memory,
        "load": load,
        "cpu": cpu,
        "disks": disks,
    }


def dependency_status(
    ollama_base_url: str,
    qdrant_url: str,
    timeout: float = DEFAULT_DEPENDENCY_TIMEOUT,
) -> dict[str, Any]:
    """Probe Ollama and Qdrant; never raises, reports reachability only."""

    def probe(url: str) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.get(url)
                response.raise_for_status()
            try:
                detail = response.json()
            except ValueError:
                detail = None
            return {"reachable": True, "detail": detail}
        except Exception as exc:
            return {"reachable": False, "error": f"{type(exc).__name__}: {exc}"}

    return {
        "ollama": {
            "url": ollama_base_url,
            **probe(ollama_base_url.rstrip("/") + "/api/version"),
        },
        "qdrant": {
            "url": qdrant_url,
            **probe(qdrant_url.rstrip("/") + "/healthz"),
        },
    }