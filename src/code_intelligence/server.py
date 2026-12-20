"""MCP server entrypoint: wiring and tool registration only.

Application state lives in :mod:`code_intelligence.app`, project
registration and reconciliation in :mod:`code_intelligence.registry`, and
the tool handlers in :mod:`code_intelligence.tools` (one module per domain).
This module creates the ``MCPServer``, binds the lifespan and middleware and
re-exports the tool handlers so ``server.<name>` references and test patches
keep working.
"""
from __future__ import annotations

import logging
import sys

if __name__ == "__main__":
    sys.modules.setdefault("code_intelligence.server", sys.modules["__main__"])

from mcp.server.transport_security import TransportSecuritySettings

from code_intelligence import dataflow  # noqa: F401  (compat re-export)
from code_intelligence import navigation as nav  # noqa: F401  (compat re-export)
from code_intelligence.app import (  # noqa: F401  (compat re-exports)
    AppContext,
    ProjectResolutionError,
    ProjectRuntime,
    json_result,
    resolve_project,
)
from code_intelligence.registry import (  # noqa: F401
    app_lifespan,
    reconcile_project_config,
)
from code_intelligence.storage.qdrant import collection_name_for  # noqa: F401

from code_intelligence.tool_logging import ToolDispatchLogger
from mcp.server import MCPServer


mcp = MCPServer(
    "local-code-intelligence",
    instructions=(
        "Local code intelligence server. Use search_code to discover "
        "relevant code, find_symbol to locate declarations, get_symbol "
        "to retrieve complete source, get_file_structure to inspect "
        "files, and index_status to inspect available projects. "
        "Search results identify source locations; the original source "
        "files remain the source of truth."
    ),
    lifespan=app_lifespan,
    middleware=[ToolDispatchLogger()],
)

# Re-export the tool handlers (they live in code_intelligence.tools) so
# existing `server.<name>` references and test patches keep working.
from code_intelligence.tools.search import (  # noqa: E402,F401
    search_code,
)

from code_intelligence.tools.docs import (  # noqa: E402,F401
    search_docs,
    get_readme,
    get_config,
    get_doc_config,
    search_adrs,
    list_docs,
    explain_architecture,
    find_related_decisions,
)

from code_intelligence.tools.symbols import (  # noqa: E402,F401
    find_symbol,
    query_symbol_edges,
    get_file_structure,
    get_symbol,
)

from code_intelligence.tools.filesystem import (  # noqa: E402,F401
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
)

from code_intelligence.tools.git import (  # noqa: E402,F401
    git_status,
    git_diff,
    git_log,
    git_blame,
    git_changed_files,
    git_commit_summary,
    git_branch_context,
    generate_conventional_commit_message,
)

from code_intelligence.tools.database import (  # noqa: E402,F401
    db_list_databases,
    db_inspect_schema,
    db_relationships,
    db_migrations,
    db_search_sql,
    db_query,
    db_explain,
)

from code_intelligence.tools.diagnostics import (  # noqa: E402,F401
    index_status,
    get_service_status,
    get_recent_logs,
    search_logs,
    get_application_errors,
    inspect_process,
    get_system_resources,
    run_tests,
    run_test_for_file,
    run_build,
    get_test_failures,
    get_coverage,
)

from code_intelligence.tools.graph import (  # noqa: E402,F401
    data_flow,
    dataflow_trace,
    graph_summary,
    explain_module,
    entry_points,
    hotspots,
    call_cycles,
    impact,
    investigate_symbol,
    trace_symbol,
    callers,
    callees,
    references_in,
    references_out,
    importees,
    importers,
)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[
            "192.168.1.28:8000",
            "localhost:8000",
            "127.0.0.1:8000",
        ],
        allowed_origins=[],
    )

    mcp.run(
        transport="streamable-http",
        host="0.0.0.0",
        port=8000,
        streamable_http_path="/mcp",
        transport_security=transport_security,
    )


if __name__ == "__main__":
    main()