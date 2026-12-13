from __future__ import annotations

import json
import logging
import sys
import threading

from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Any
from mcp.server.transport_security import TransportSecuritySettings

import yaml

from mcp.server import MCPServer
from mcp.server.mcpserver import Context

from code_intelligence.embedding import OllamaEmbedder
from code_intelligence.retrieval.hybrid import HybridRetriever
from code_intelligence.storage.lexical import LexicalStore
from code_intelligence.storage.metadata import load_index_metadata
from code_intelligence.storage.qdrant import CodeVectorStore
from code_intelligence.storage.lexical import normalize_identifiers


BASE_DIR = Path(__file__).resolve().parents[2]
PROJECTS_CONFIG = BASE_DIR / "config" / "projects.yaml"
INDEXING_CONFIG = BASE_DIR / "config" / "indexing.yaml"

logger = logging.getLogger("code-intelligence")


@dataclass
class ProjectRuntime:
    name: str
    root: Path
    index_path: Path
    vector_store: CodeVectorStore
    lexical_store: LexicalStore
    retriever: HybridRetriever


@dataclass
class AppContext:
    projects: dict[str, ProjectRuntime]
    embedder: OllamaEmbedder
    lock: threading.RLock


def json_result(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False, default=str)


def resolve_project(
    state: AppContext,
    project: str | None,
) -> ProjectRuntime:
    if project:
        if project not in state.projects:
            available = ", ".join(sorted(state.projects))
            raise ValueError(
                f"Unknown project '{project}'. Available projects: {available}"
            )

        return state.projects[project]

    if len(state.projects) == 1:
        return next(iter(state.projects.values()))

    if not state.projects:
        raise ValueError("No enabled projects are configured.")

    available = ", ".join(sorted(state.projects))
    raise ValueError(
        f"Specify a project. Available projects: {available}"
    )


@asynccontextmanager
async def app_lifespan(
    server: MCPServer,
) -> AsyncIterator[AppContext]:
    projects_config = yaml.safe_load(
        PROJECTS_CONFIG.read_text(encoding="utf-8")
    )

    indexing_config = yaml.safe_load(
        INDEXING_CONFIG.read_text(encoding="utf-8")
    )["embedding"]

    embedding = OllamaEmbedder(
        base_url=indexing_config["base_url"],
        model=indexing_config["model"],
        dimensions=indexing_config["dimensions"],
        batch_size=indexing_config["batch_size"],
        timeout=indexing_config["timeout"],
    )

    projects: dict[str, ProjectRuntime] = {}

    try:
        for name, config in projects_config["projects"].items():
            if not config.get("enabled", False):
                continue

            root = Path(config["path"]).resolve()
            index_path = Path(config["index_path"]).resolve()

            if not root.is_dir():
                raise RuntimeError(
                    f"Project directory does not exist: {root}"
                )

            if not index_path.is_dir():
                raise RuntimeError(
                    f"Index directory does not exist: {index_path}"
                )

            vector_store = CodeVectorStore(
                storage_path=index_path,
                dimensions=indexing_config["dimensions"],
            )

            try:
                lexical_store = LexicalStore(
                    index_path / "lexical.db"
                )
            except Exception:
                vector_store.close()
                raise

            retriever = HybridRetriever(
                embedder=embedding,
                vector_store=vector_store,
                lexical_store=lexical_store,
            )

            projects[name] = ProjectRuntime(
                name=name,
                root=root,
                index_path=index_path,
                vector_store=vector_store,
                lexical_store=lexical_store,
                retriever=retriever,
            )

            logger.info(
                "Loaded project '%s': %d vectors",
                name,
                vector_store.count(),
            )

        if not projects:
            raise RuntimeError("No enabled projects were loaded.")

        yield AppContext(
            projects=projects,
            embedder=embedding,
            lock=threading.RLock(),
        )

    finally:
        for project in projects.values():
            project.lexical_store.close()
            project.vector_store.close()

        embedding.close()

        logger.info("Code intelligence server stopped.")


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
)


@mcp.tool()
def search_code(
    query: str,
    ctx: Context[AppContext],
    project: str | None = None,
    limit: int = 10,
) -> str:
    """Search indexed source code using hybrid semantic and lexical retrieval."""

    state = ctx.request_context.lifespan_context

    try:
        runtime = resolve_project(state, project)
    except ValueError as exc:
        return json_result({"error": str(exc)})

    limit = max(1, min(limit, 30))

    with state.lock:
        results = runtime.retriever.search(
            query=query,
            project=runtime.name,
            limit=limit,
            candidate_limit=max(40, limit * 4),
        )

    output = []

    for result in results:
        source = result.get("source", "")

        output.append({
            "symbol_id": result.get("symbol_id"),
            "symbol_name": result.get("symbol_name"),
            "qualified_name": result.get("qualified_name"),
            "symbol_kind": result.get("symbol_kind"),
            "language": result.get("language"),
            "file_path": result.get("file_path"),
            "start_line": result.get("start_line"),
            "end_line": result.get("end_line"),
            "parent_context": result.get("parent_context"),
            "rrf_score": result.get("rrf_score"),
            "semantic_rank": result.get("semantic_rank"),
            "lexical_rank": result.get("lexical_rank"),
            "preview": source[:1200],
        })

    return json_result({
        "query": query,
        "project": runtime.name,
        "count": len(output),
        "results": output,
    })


@mcp.tool()
def find_symbol(
    name: str,
    ctx: Context[AppContext],
    project: str | None = None,
    exact: bool = False,
    limit: int = 20,
) -> str:
    """Find indexed symbols by exact or partial symbol name."""

    state = ctx.request_context.lifespan_context

    try:
        runtime = resolve_project(state, project)
    except ValueError as exc:
        return json_result({"error": str(exc)})

    normalized = normalize_identifiers(name)
    pattern = f"%{name}%"

    sql = """
        SELECT
            symbol_id,
            symbol_name,
            qualified_name,
            symbol_kind,
            language,
            file_path,
            start_line,
            end_line
        FROM code_chunks_fts
        WHERE project = ?
    """

    parameters: list[Any] = [runtime.name]

    if exact:
        sql += """
            AND (
                normalized_symbol = ?
                OR normalized_qualified = ?
            )
        """
        parameters.extend([normalized, normalized])
    else:
        sql += """
            AND (
                normalized_symbol LIKE ?
                OR normalized_qualified LIKE ?
                OR symbol_name LIKE ?
                OR qualified_name LIKE ?
            )
        """
        parameters.extend([
            f"%{normalized}%",
            f"%{normalized}%",
            pattern,
            pattern,
        ])

    sql += """
        ORDER BY
            CASE
                WHEN normalized_symbol = ? THEN 0
                WHEN normalized_qualified = ? THEN 1
                ELSE 2
            END,
            start_line
        LIMIT ?
    """

    parameters.extend([
        normalized,
        normalized,
        max(1, min(limit, 100)),
    ])

    with state.lock:
        rows = runtime.lexical_store.connection.execute(
            sql,
            parameters,
        ).fetchall()

    return json_result({
        "project": runtime.name,
        "query": name,
        "count": len(rows),
        "results": [dict(row) for row in rows],
    })


@mcp.tool()
def get_symbol(
    symbol_id: str,
    ctx: Context[AppContext],
    project: str | None = None,
) -> str:
    """Retrieve the complete source code for an indexed symbol ID."""

    state = ctx.request_context.lifespan_context

    try:
        runtime = resolve_project(state, project)
    except ValueError as exc:
        return json_result({"error": str(exc)})

    with state.lock:
        row = runtime.lexical_store.connection.execute(
            """
            SELECT *
            FROM code_chunks_fts
            WHERE project = ? AND symbol_id = ?
            LIMIT 1
            """,
            (runtime.name, symbol_id),
        ).fetchone()

    if row is None:
        return json_result({
            "error": "Symbol not found.",
            "symbol_id": symbol_id,
            "project": runtime.name,
        })

    return json_result(dict(row))


@mcp.tool()
def get_file_structure(
    file_path: str,
    ctx: Context[AppContext],
    project: str | None = None,
) -> str:
    """List indexed symbols and their line ranges in a source file."""

    state = ctx.request_context.lifespan_context

    try:
        runtime = resolve_project(state, project)
    except ValueError as exc:
        return json_result({"error": str(exc)})

    relative = Path(file_path.replace("\\", "/"))

    if relative.is_absolute() or ".." in relative.parts:
        return json_result({
            "error": "File path must be relative to the project root."
        })

    relative_path = relative.as_posix()

    with state.lock:
        rows = runtime.lexical_store.connection.execute(
            """
            SELECT
                symbol_id,
                symbol_name,
                qualified_name,
                symbol_kind,
                language,
                start_line,
                end_line
            FROM code_chunks_fts
            WHERE project = ? AND file_path = ?
            ORDER BY start_line ASC, end_line DESC
            """,
            (runtime.name, relative_path),
        ).fetchall()

    return json_result({
        "project": runtime.name,
        "file_path": relative_path,
        "count": len(rows),
        "symbols": [dict(row) for row in rows],
    })


@mcp.tool()
def index_status(
    ctx: Context[AppContext],
    project: str | None = None,
) -> str:
    """Report enabled projects, vector counts, lexical counts and index metadata."""

    state = ctx.request_context.lifespan_context

    if project:
        try:
            selected = [resolve_project(state, project)]
        except ValueError as exc:
            return json_result({"error": str(exc)})
    else:
        selected = list(state.projects.values())

    output = []

    with state.lock:
        for runtime in selected:
            metadata = load_index_metadata(runtime.index_path)

            lexical_count = runtime.lexical_store.connection.execute(
                "SELECT COUNT(*) FROM code_chunks_fts WHERE project = ?",
                (runtime.name,),
            ).fetchone()[0]

            output.append({
                "project": runtime.name,
                "root": str(runtime.root),
                "index_path": str(runtime.index_path),
                "vector_count": runtime.vector_store.count(),
                "lexical_count": lexical_count,
                "metadata": metadata,
            })

    return json_result({
        "project_count": len(output),
        "projects": output,
    })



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