"""MCP server entrypoint: wiring and tool registration only.

Application state lives in :mod:`code_intelligence.app`, project
registration and reconciliation in :mod:`code_intelligence.registry`, the
shared ``MCPServer`` instance in :mod:`code_intelligence.mcp_server`, and
the tool handlers in :mod:`code_intelligence.tools` (one module per domain).
This module re-exports the ``MCPServer`` and the tool handlers so
``server.<name>`` references and test patches keep working. Because the
shared ``mcp`` object lives in its own module, ``code_intelligence.tools``
can be imported before or after ``code_intelligence.server`` without a
circular-import problem.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.modules.setdefault("code_intelligence.server", sys.modules["__main__"])

import yaml
from mcp.server.transport_security import TransportSecuritySettings

from code_intelligence.constants import BASE_DIR
from code_intelligence.mcp_server import mcp  # noqa: F401
from code_intelligence.registry import (  # noqa: F401
    app_lifespan,
    reconcile_project_config,
)

SERVER_CONFIG_PATH = BASE_DIR / "config" / "indexing.yaml"
# Loopback by default: the server has no authentication and exposes
# write tools, so a non-loopback bind must be an explicit opt-in in
# config/indexing.yaml.
DEFAULT_BIND_HOST = "127.0.0.1"
DEFAULT_BIND_PORT = 8000


def _default_server_settings() -> dict:
    return {
        "host": DEFAULT_BIND_HOST,
        "port": DEFAULT_BIND_PORT,
        "allowed_hosts": [
            f"localhost:{DEFAULT_BIND_PORT}",
            f"127.0.0.1:{DEFAULT_BIND_PORT}",
        ],
        "allowed_origins": [],
    }


def _str_list(value) -> list[str] | None:
    """Return ``value`` as a list of strings, or ``None`` when malformed."""
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        return None
    if not all(isinstance(item, str) for item in value):
        return None
    return list(value)


def load_server_settings(path: Path = SERVER_CONFIG_PATH) -> dict:
    """Resolve the server bind settings from the ``server:`` section of the
    indexing configuration, falling back to safe loopback defaults.

    Any malformed value (bad port, non-string host, non-list
    ``allowed_hosts``/``allowed_origins``) falls back to the defaults
    instead of crashing startup.
    """
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return _default_server_settings()
    if not isinstance(raw, dict) or not isinstance(raw.get("server"), dict):
        return _default_server_settings()
    section = raw["server"]

    try:
        port = int(section.get("port", DEFAULT_BIND_PORT))
    except (TypeError, ValueError):
        return _default_server_settings()
    if not 1 <= port <= 65535:
        return _default_server_settings()

    host = section.get("host", DEFAULT_BIND_HOST)
    if not isinstance(host, str) or not host.strip():
        return _default_server_settings()

    allowed_hosts = _str_list(section.get("allowed_hosts"))
    if not allowed_hosts:
        allowed_hosts = [f"localhost:{port}", f"127.0.0.1:{port}"]
    allowed_origins = _str_list(section.get("allowed_origins"))
    if allowed_origins is None:
        allowed_origins = []

    return {
        "host": host,
        "port": port,
        "allowed_hosts": allowed_hosts,
        "allowed_origins": allowed_origins,
    }


# Re-export the tool handlers (they live in code_intelligence.tools) so
# existing `server.<name>` references and test patches keep working.
# Import for registration side effects: MCP resources (ci://projects,
# ci://docs/...) and the project_task prompt.
from code_intelligence.tools import resources as _resources  # noqa: F401
from code_intelligence.tools.adr import (  # noqa: F401
    find_related_decisions,
    search_adrs,
)
from code_intelligence.tools.database import (  # noqa: F401
    db_explain,
    db_inspect_schema,
    db_list_databases,
    db_migrations,
    db_query,
    db_relationships,
    db_search_sql,
)
from code_intelligence.tools.diagnostics import (  # noqa: F401
    get_application_errors,
    get_coverage,
    get_recent_logs,
    get_service_status,
    get_system_resources,
    get_test_failures,
    index_status,
    inspect_process,
    reindex_project,
    run_build,
    run_check,
    run_test_for_file,
    run_tests,
    search_logs,
)
from code_intelligence.tools.docs import (  # noqa: F401
    explain_architecture,
    get_config,
    get_doc_config,
    get_readme,
    list_docs,
    search_docs,
)
from code_intelligence.tools.filesystem import (  # noqa: F401
    append_file,
    delete_file,
    file_exists,
    find_files,
    get_directory_tree,
    get_file_info,
    get_project_roots,
    list_directory,
    read_file,
    read_files,
    search_text,
    write_file,
)
from code_intelligence.tools.flow import (  # noqa: F401
    data_flow,
    dataflow_trace,
)
from code_intelligence.tools.git import (  # noqa: F401
    generate_conventional_commit_message,
    git_blame,
    git_branch_context,
    git_changed_files,
    git_checkout,
    git_commit,
    git_commit_summary,
    git_diff,
    git_log,
    git_restore,
    git_show,
    git_stage,
    git_status,
)
from code_intelligence.tools.graph import (  # noqa: F401
    call_cycles,
    callees,
    callers,
    dead_code,
    entry_points,
    explain_module,
    graph_summary,
    hotspots,
    impact,
    importees,
    importers,
    navigate_traceback,
    references_in,
    references_out,
    trace_symbol,
)
from code_intelligence.tools.memory import (  # noqa: F401
    memory_add,
    memory_list,
    memory_remove,
    memory_search,
    memory_update,
)
from code_intelligence.tools.reports import (  # noqa: F401
    affected_tests,
    generate_test_scaffold,
    investigate_symbol,
    review_changes,
)
from code_intelligence.tools.resources import project_task  # noqa: F401
from code_intelligence.tools.search import (  # noqa: F401
    search_code,
    search_todos,
)
from code_intelligence.tools.symbols import (  # noqa: F401
    find_symbol,
    get_file_structure,
    get_symbol,
    query_symbol_edges,
    rename_symbol,
)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    settings = load_server_settings()
    transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=settings["allowed_hosts"],
        allowed_origins=settings["allowed_origins"],
    )

    mcp.run(
        transport="streamable-http",
        host=settings["host"],
        port=settings["port"],
        streamable_http_path="/mcp",
        transport_security=transport_security,
    )


if __name__ == "__main__":
    main()
