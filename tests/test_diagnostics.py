"""Tests for the runtime diagnostics module (log buffer, filters, /proc readers)."""

import logging
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from code_intelligence import diagnostics as diagops
from code_intelligence.diagnostics import (
    DiagnosticsError,
    LogEntry,
    RingBufferLogHandler,
)


def _record(
    name="code-intelligence",
    level=logging.INFO,
    message="hello",
    exc_info=None,
):
    return logging.LogRecord(name, level, "file.py", 10, message, None, exc_info)


def _entry(
    level="INFO",
    logger="code-intelligence",
    message="msg",
    ts=1000.0,
    exc=None,
):
    return LogEntry(timestamp=ts, level=level, logger=logger, message=message, exc=exc)


def _run(handler: RingBufferLogHandler, record: logging.LogRecord):
    handler.emit(record)


# ---------------------------------------------------------------- ring buffer


def test_ring_buffer_captures_entries():
    handler = RingBufferLogHandler()
    _run(handler, _record(message="first"))
    _run(handler, _record(level=logging.ERROR, message="boom"))
    entries = handler.entries()
    assert [entry.message for entry in entries] == ["first", "boom"]
    assert entries[1].level == "ERROR"
    assert entries[0].exc is None
    handler.clear()
    assert handler.entries() == []


def test_ring_buffer_is_bounded():
    handler = RingBufferLogHandler(max_entries=3)
    for i in range(5):
        _run(handler, _record(message=f"entry-{i}"))
    entries = handler.entries()
    assert [entry.message for entry in entries] == ["entry-2", "entry-3", "entry-4"]


def test_ring_buffer_bounds_messages():
    handler = RingBufferLogHandler(max_message_chars=10)
    _run(handler, _record(message="x" * 50))
    message = handler.entries()[0].message
    assert len(message) == 11  # 10 chars + ellipsis marker
    assert message.startswith("x" * 10)


def test_ring_buffer_captures_exception_traceback():
    try:
        raise ValueError("kaboom")
    except ValueError:
        exc_info = sys.exc_info()
    handler = RingBufferLogHandler()
    _run(handler, _record(level=logging.ERROR, message="failed", exc_info=exc_info))
    entry = handler.entries()[0]
    assert entry.exc is not None
    assert "ValueError: kaboom" in entry.exc


def test_ring_buffer_rejects_invalid_size():
    with pytest.raises(ValueError):
        RingBufferLogHandler(max_entries=0)
    with pytest.raises(ValueError):
        RingBufferLogHandler(max_message_chars=0)


# ------------------------------------------------------------------- filters


def test_filter_level_keeps_at_or_above():
    entries = [
        _entry(level="DEBUG"),
        _entry(level="INFO"),
        _entry(level="WARNING"),
        _entry(level="ERROR"),
    ]
    kept = diagops.filter_entries(entries, level="WARNING")
    assert [entry.level for entry in kept] == ["WARNING", "ERROR"]


def test_filter_invalid_level_raises():
    with pytest.raises(DiagnosticsError, match="Unknown log level"):
        diagops.filter_entries([], level="LOUD")


def test_filter_invalid_since_raises():
    with pytest.raises(DiagnosticsError):
        diagops.filter_entries([], since_minutes=-1)
    with pytest.raises(DiagnosticsError):
        diagops.filter_entries([], since_minutes="soon")


def test_filter_since_minutes():
    now = 2000.0
    entries = [
        _entry(ts=1000.0),
        _entry(ts=1960.0),  # 40s before now -> inside 1 minute
        _entry(ts=1999.0),
    ]
    kept = diagops.filter_entries(entries, since_minutes=1, now=now)
    assert [entry.timestamp for entry in kept] == [1960.0, 1999.0]


def test_filter_query_literal_case_insensitive_by_default():
    entries = [
        _entry(message="Indexed 10 files"),
        _entry(message="unrelated"),
    ]
    kept = diagops.filter_entries(entries, query="indexed")
    assert [entry.message for entry in kept] == ["Indexed 10 files"]
    kept = diagops.filter_entries(entries, query="indexed", case_sensitive=True)
    assert kept == []


def test_filter_query_regex():
    entries = [
        _entry(message="chunk 42 failed"),
        _entry(message="chunk ok"),
    ]
    kept = diagops.filter_entries(entries, query=r"chunk \d+ failed", regex=True)
    assert [entry.message for entry in kept] == ["chunk 42 failed"]


def test_filter_invalid_regex_raises():
    with pytest.raises(DiagnosticsError, match="Invalid regular expression"):
        diagops.filter_entries([], query="[unclosed", regex=True)


def test_filter_logger_substring():
    entries = [
        _entry(logger="code-intelligence.watcher"),
        _entry(logger="code-intelligence.embedding"),
    ]
    kept = diagops.filter_entries(entries, logger="embedding")
    assert [entry.logger for entry in kept] == ["code-intelligence.embedding"]


def test_entry_to_dict_roundtrip():
    entry = _entry(message="m", exc="trace", ts=1_700_000_000.0)
    data = diagops.entry_to_dict(entry)
    assert data["level"] == "INFO"
    assert data["message"] == "m"
    assert data["exc"] == "trace"
    assert data["timestamp"].startswith("2023-")
    assert data["epoch"] == 1_700_000_000.0


# ------------------------------------------------------------ error grouping


def test_application_errors_default_excludes_warnings():
    entries = [
        _entry(level="INFO", ts=1),
        _entry(level="WARNING", ts=2),
        _entry(level="ERROR", ts=3),
    ]
    result = diagops.application_errors(entries)
    assert result["count"] == 1
    assert result["include_warnings"] is False
    assert result["errors"][0]["level"] == "ERROR"


def test_application_errors_include_warnings():
    entries = [
        _entry(level="WARNING", ts=1),
        _entry(level="ERROR", ts=3),
    ]
    result = diagops.application_errors(entries, include_warnings=True)
    assert result["count"] == 2
    # newest first
    assert [entry["epoch"] for entry in result["errors"]] == [3, 1]


def test_application_errors_group_duplicates():
    entries = [
        _entry(level="ERROR", message="db down", ts=1),
        _entry(level="WARNING", message="db down", ts=2),
        _entry(level="ERROR", message="other", ts=3),
    ]
    result = diagops.application_errors(entries, include_warnings=True)
    assert result["count"] == 3
    groups = {group["message"]: group for group in result["groups"]}
    assert groups["db down"]["count"] == 2
    assert groups["db down"]["level"] == "ERROR"
    assert groups["other"]["count"] == 1
    # most recently seen first
    assert [group["message"] for group in result["groups"]] == ["other", "db down"]


def test_application_errors_truncates_list():
    entries = [_entry(level="ERROR", ts=float(i)) for i in range(10)]
    result = diagops.application_errors(entries, limit=3)
    assert result["count"] == 10
    assert result["truncated"] is True
    assert len(result["errors"]) == 3
    # newest first
    assert [entry["epoch"] for entry in result["errors"]] == [9.0, 8.0, 7.0]


def test_application_errors_since_window():
    now = 1000.0
    entries = [
        _entry(level="ERROR", ts=100.0),
        _entry(level="ERROR", ts=950.0),
    ]
    result = diagops.application_errors(entries, since_minutes=1, now=now)
    assert result["count"] == 1
    assert result["errors"][0]["epoch"] == 950.0


# ----------------------------------------------------------------- proc info


def test_process_info_on_linux():
    info = diagops.process_info()
    assert info["pid"] == os.getpid()
    assert info["threads"] and info["threads"] >= 1
    assert info["vm_rss_bytes"] and info["vm_rss_bytes"] > 0
    assert info["cpu_seconds"] >= 0
    assert info["python_version"]


def test_process_info_from_fake_base(tmp_path):
    base = tmp_path / "proc"
    (base / "fd").mkdir(parents=True)
    (base / "fd" / "0").write_text("")
    (base / "fd" / "1").write_text("")
    (base / "status").write_text(
        "Name:\tproc\nState:\tS (sleeping)\n"
        "VmRSS:\t12345 kB\nVmSize:\t99999 kB\nThreads:\t7\n"
    )
    # /proc/PID/stat: after the state token, fields 4..12 come first (9 values),
    # then utime (body[10]) and stime (body[11]).
    body = " ".join(["1"] * 9) + " 200 3 " + " ".join(["4"] * 10)
    (base / "stat").write_text(f"123 (test) S {body}\n")
    info = diagops.process_info(proc_base=base)
    assert info["threads"] == 7
    assert info["vm_rss_bytes"] == 12345 * 1024
    assert info["open_file_descriptors"] == 2
    hertz = os.sysconf("SC_CLK_TCK")
    assert info["cpu_seconds"] == pytest.approx(203 / hertz, rel=1e-6)


def test_process_info_missing_proc_raises(tmp_path):
    with pytest.raises(DiagnosticsError, match="/proc"):
        diagops.process_info(proc_base=tmp_path / "nope")


# ------------------------------------------------------------ system resources


def _fake_proc(tmp_path):
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "meminfo").write_text(
        "MemTotal:       16000000 kB\n"
        "MemFree:         4000000 kB\n"
        "MemAvailable:    8000000 kB\n"
        "SwapTotal:        2000000 kB\n"
        "SwapFree:         2000000 kB\n"
    )
    (proc / "loadavg").write_text("0.50 0.75 0.90\n")
    (proc / "uptime").write_text("12345.6 23456.7\n")
    ints = ["1000", "200", "300", "500", "40", "10", "5", "2"]
    (proc / "stat").write_text("cpu " + " ".join(ints) + "\n")
    return proc


def test_system_resources_from_fake_proc(tmp_path):
    proc = _fake_proc(tmp_path)
    index_dir = tmp_path / "idx"
    index_dir.mkdir()

    def fake_usage(path):
        return type("U", (), {"total": 100, "used": 40, "free": 60})

    result = diagops.system_resources(
        index_dirs=[index_dir, index_dir],  # duplicate should be deduped
        proc=proc,
        sample_delay=0,
        disk_usage=fake_usage,
    )

    memory = result["memory"]
    assert memory["total_bytes"] == 16_000_000 * 1024
    assert memory["available_bytes"] == 8_000_000 * 1024
    assert memory["used_percent"] == pytest.approx(50.0, abs=0.1)

    assert result["load"]["load_1m"] == 0.50
    assert result["load"]["load_15m"] == 0.90

    assert result["cpu"]["cpu_count"] == os.cpu_count()
    assert result["cpu"]["uptime_seconds"] == 12345.6

    assert len(result["disks"]) == 1
    disk = result["disks"][0]
    assert disk["total_bytes"] == 100
    assert disk["used_percent"] == 40.0


def test_system_resources_disk_errors_are_reported(tmp_path):
    proc = _fake_proc(tmp_path)

    def failing(path):
        raise OSError("no disk")

    result = diagops.system_resources(
        index_dirs=[tmp_path / "missing"],
        proc=proc,
        sample_delay=0,
        disk_usage=failing,
    )
    assert result["disks"][0]["error"]


def test_system_resources_missing_proc_raises(tmp_path):
    with pytest.raises(DiagnosticsError, match="/proc"):
        diagops.system_resources(proc=tmp_path / "nope")


# ---------------------------------------------------------------- dependencies


def test_dependency_status_unreachable_reports_error():
    result = diagops.dependency_status(
        "http://127.0.0.1:9",
        "http://127.0.0.1:9",
        timeout=0.2,
    )
    assert result["ollama"]["reachable"] is False
    assert result["ollama"]["error"]
    assert result["qdrant"]["reachable"] is False
    assert result["qdrant"]["error"]


def test_dependency_status_reachable_reports_detail():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/api/version":
                body = b'{"version": "0.12.3"}'
            elif self.path == "/healthz":
                body = b'{"status": "ok"}'
            else:
                body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        result = diagops.dependency_status(
            f"http://127.0.0.1:{port}",
            f"http://127.0.0.1:{port}",
            timeout=2,
        )
        assert result["ollama"]["reachable"] is True
        assert result["ollama"]["detail"]["version"] == "0.12.3"
        assert result["qdrant"]["reachable"] is True
        assert result["qdrant"]["detail"]["status"] == "ok"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ------------------------------------------------------------------ misc wiring


def test_handler_attaches_to_and_detaches_from_logger():
    logger = logging.getLogger("code-intelligence.test-diagnostics")
    handler = RingBufferLogHandler(max_entries=10)
    original_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        logger.info("captured %s", "message")
        logger.error("broken", exc_info=TypeError("nope"))
        entries = handler.entries()
        assert len(entries) == 2
        assert entries[0].message == "captured message"
        assert entries[1].exc and "TypeError" in entries[1].exc
    finally:
        logger.setLevel(original_level)
        logger.removeHandler(handler)
    assert not any(
        isinstance(h, RingBufferLogHandler) for h in logger.handlers
    )


def test_thread_safety_of_buffer():
    handler = RingBufferLogHandler(max_entries=1000)
    errors: list[Exception] = []

    def worker():
        try:
            for _ in range(200):
                _run(handler, _record(message="t"))
                handler.entries()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not errors
    assert len(handler.entries()) <= 1000