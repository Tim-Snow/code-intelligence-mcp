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
DEFAULT_BIND_HOST = "0.0.0.0"
DEFAULT_BIND_PORT = 8000


def load_server_settings(path: Path = SERVER_CONFIG_PATH) -> dict:
    """Resolve the server bind settings from the ``server:`` section of the
    indexing configuration, falling back to safe loopback-friendly defaults.
    """
    section: dict = {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        raw = {}
    if isinstance(raw, dict) and isinstance(raw.get("server"), dict):
        section = raw["server"]

    port = int(section.get("port", DEFAULT_BIND_PORT))
    return {
        "host": str(section.get("host", DEFAULT_BIND_HOST)),
        "port": port,
        "allowed_hosts": list(
            section.get("allowed_hosts")
            or [f"localhost:{port}", f"127.0.0.1:{port}"]
        ),
        "allowed_origins": list(section.get("allowed_origins") or []),
    }


# Re-export the tool handlers (they live in code_intelligence.tools) so
# existing `server.<name>` references and test patches keep working.
from code_intelligence.tools.search import (  # noqa: F401
    search_code,
    search_todos,
)

from code_intelligence.tools.docs import (  # noqa: F401
    search_docs,
    get_readme,
    get_config,
    get_doc_config,
    list_docs,
    explain_architecture,
)

from code_intelligence.tools.adr import (  # noqa: F401
    search_adrs,
    find_related_decisions,
)

from code_intelligence.tools.symbols import (  # noqa: F401
    find_symbol,
    query_symbol_edges,
    get_file_structure,
    get_symbol,
    rename_symbol,
)

from code_intelligence.tools.filesystem import (  # noqa: F401
    list_directory,
    read_file,
    read_files,
    get_file_info,
    find_files,
    search_text,
    get_directory_tree,
    file_exists,
    get_project_roots,
    append_file,
    write_file,
    delete_file,
)

from code_intelligence.tools.git import (  # noqa: F401
    git_status,
    git_diff,
    git_log,
    git_blame,
    git_show,
    git_changed_files,
    git_commit_summary,
    git_branch_context,
    git_stage,
    git_commit,
    git_restore,
    git_checkout,
    generate_conventional_commit_message,
)

from code_intelligence.tools.database import (  # noqa: F401
    db_list_databases,
    db_inspect_schema,
    db_relationships,
    db_migrations,
    db_search_sql,
    db_query,
    db_explain,
)

from code_intelligence.tools.diagnostics import (  # noqa: F401
    index_status,
    reindex_project,
    get_service_status,
    get_recent_logs,
    search_logs,
    get_application_errors,
    inspect_process,
    get_system_resources,
    run_tests,
    run_test_for_file,
    run_build,
    run_check,
    get_test_failures,
    get_coverage,
)

from code_intelligence.tools.graph import (  # noqa: F401
    graph_summary,
    explain_module,
    entry_points,
    dead_code,
    hotspots,
    call_cycles,
    impact,
    trace_symbol,
    callers,
    callees,
    references_in,
    references_out,
    importees,
    importers,
    navigate_traceback,
)

from code_intelligence.tools.flow import (  # noqa: F401
    data_flow,
    dataflow_trace,
)

from code_intelligence.tools.reports import (  # noqa: F401
    investigate_symbol,
    review_changes,
    affected_tests,
    generate_test_scaffold,
)

from code_intelligence.tools.memory import (  # noqa: F401
    memory_add,
    memory_update,
    memory_list,
    memory_search,
    memory_remove,
)

# Import for registration side effects: MCP resources (ci://projects,
# ci://docs/...) and the project_task prompt.
from code_intelligence.tools import resources as _resources  # noqa: F401
from code_intelligence.tools.resources import project_task  # noqa: F401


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