# Code Intelligence MCP

A local, multi-language code intelligence server for coding agents. It indexes your repositories and provides semantic and lexical code search through the Model Context Protocol (MCP).

Designed for local development with Ollama, Qdrant and SQLite. No cloud embedding service or external vector database is required.

## Features

- **Hybrid code search** — combines semantic vector search and SQLite full-text search.
- **Multiple repositories** — index and search several projects through one MCP server.
- **Automatic indexing** — indexes projects at startup and updates indexes when files are created, modified, moved or deleted.
- **Symbol-aware chunking** — extracts functions, classes and other code structures where supported.
- **Multiple languages** — TypeScript, TSX, Rust, Go, Java, Kotlin and Python.
- **Local embeddings** — uses Ollama for embedding generation.
- **Persistent indexes** — stores vector and lexical indexes locally.
- **MCP integration** — exposes code intelligence tools to compatible coding agents, including Cline.

## Architecture overview

```text
                 Cline / MCP Client
                         |
                         v
                  MCP HTTP Server
                         |
              +----------+----------+
              |                     |
              v                     v
        Hybrid Retriever       Indexing / Watcher
              |                     |
       +------+-------+              |
       |              |              |
       v              v              v
    Qdrant         SQLite FTS5    Ollama Embeddings
    Vectors        Lexical Index
       |              |
       +------+-------+
              |
              v
        Search Results
```

The server uses:

- **Ollama** for local embedding generation.
- **Qdrant** (standalone local server in Docker) for vector storage.
- **SQLite FTS5** for lexical search.
- **Reciprocal Rank Fusion (RRF)** to combine search results.

See [docs/architecture.md](docs/architecture.md) for implementation details.

## Requirements

- Linux
- Python 3.11 or newer
- Ollama
- `qwen3-embedding:4b`
- Docker (for the standalone Qdrant server)
- A compatible MCP client

The project uses the following Python dependencies:

- `mcp` — Model Context Protocol SDK
- `qdrant-client` — vector storage
- `tree-sitter` and `tree-sitter-language-pack` — code parsing
- `httpx` — HTTP client
- `pyyaml` — YAML configuration
- `watchdog` — filesystem monitoring

Development dependencies:

- `pytest`
- `pytest-asyncio`

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd code-intelligence
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the project and development dependencies:

```bash
pip install -e ".[dev]"
```

Pull the embedding model:

```bash
ollama pull qwen3-embedding:4b
```

Start the standalone Qdrant server:

```bash
docker compose up -d qdrant
```

Ensure Ollama and Qdrant are running before starting the MCP server.

The project provides a command-line entry point:

```bash
code-intelligence
```

This invokes `code_intelligence.server:main`.

## Configuration

### Projects

Projects are configured in `config/projects.yaml`.

Each project specifies its name, source directory, supported languages, index location and whether it is enabled.

Example:

```yaml
projects:
  my-project:
    path: /mnt/dev/my-project
    languages:
      - python
      - rust
    index_path: data/indexes/my-project
    enabled: true
```

The `languages` field documents the languages associated with a project. Actual file discovery is based on the configured supported file extensions.

The server periodically reconciles project configuration changes. Newly enabled projects are loaded and watched; disabled projects are unloaded but their indexes are retained for later re-enabling. Removing a project deletes its Qdrant collection and unloads its runtime. Root changes trigger incremental reconciliation, while changing `index_path` rebuilds the vector index at the new location. A project rename is treated as removal of the old name and addition of the new name.

### Indexing configuration

Embedding settings are configured in `config/indexing.yaml`.

Current configuration:

```yaml
embedding:
  provider: ollama
  base_url: http://localhost:11434
  model: qwen3-embedding:4b
  dimensions: 2560
  batch_size: 16
  timeout: 120

qdrant:
  url: http://localhost:6333
  timeout: 60
```

| Setting | Description |
| --- | --- |
| `provider` | Embedding provider. Currently `ollama`. |
| `base_url` | Ollama API endpoint. |
| `model` | Embedding model name. |
| `dimensions` | Expected embedding vector dimensions. |
| `batch_size` | Number of texts submitted per embedding batch. |
| `timeout` | Embedding request timeout in seconds. |
| `qdrant.url` | Standalone Qdrant server endpoint (see `compose.yaml`). |
| `qdrant.timeout` | Qdrant request timeout in seconds. |

The Qdrant server is shared by all projects; each project uses its own collision-resistant collection derived from its project name (a sanitized name plus a deterministic hash).

The configured model and dimensions must match the existing vector index. Changing either may require rebuilding or migrating the affected indexes.

## MCP server

The server exposes its MCP endpoint over Streamable HTTP:

```text
http://192.168.1.28:8000/mcp
```

Configure your MCP client to connect to this endpoint.

The server is intended for use on a trusted local network. Keep its network exposure restricted to the devices that need access.

## Available MCP tools

| Tool | Purpose |
| --- | --- |
| `search_code` | Search indexed source code using hybrid retrieval. |
| `find_symbol` | Find a symbol by name. |
| `get_symbol` | Retrieve a symbol and its source. |
| `get_file_structure` | Inspect the structure of a source file. |
| `index_status` | Inspect project indexing status, vector/lexical count consistency, health status, watcher queue depth and indexing metrics. |

Search results are references to source code, not a replacement for reading the actual source files. Agents should inspect relevant code before making changes.

## Automatic indexing

Enabled projects are indexed during server startup.

After startup, the filesystem watcher monitors project source files and updates the indexes when files change.

The indexer supports incremental updates, avoiding a full repository reindex when only a small number of files have changed.

A manual indexing command is also available for maintenance and rebuilding indexes. See the project's CLI help for the current command syntax.

Manual indexing uses the same standalone Qdrant server as the MCP server, so it can run while the server is running. Avoid reindexing a project at the same time the watcher is indexing the same files.

## Running as a systemd user service

The project can be run as a systemd user service.

The service name and paths must match the local installation. In this environment the service is:

```bash
systemctl --user status code-intelligence.service
```

Useful commands:

```bash
systemctl --user restart code-intelligence.service
systemctl --user stop code-intelligence.service
journalctl --user -u code-intelligence.service -f
```

## Development

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Run tests:

```bash
pytest -q
```

Compile-check the source:

```bash
python -m compileall -q src
```

Check service logs:

```bash
journalctl --user -u code-intelligence.service -f
```

## Project structure

```text
code-intelligence/
├── compose.yaml
├── config/
│   ├── projects.yaml
│   └── indexing.yaml
├── data/
│   ├── indexes/
│   └── qdrant/
├── docs/
│   └── architecture.md
├── src/
│   └── code_intelligence/
│       ├── chunking/
│       ├── storage/
│       ├── indexing.py
│       ├── parsing.py
│       ├── watcher.py
│       └── server.py
├── tests/
├── AGENTS.md
└── README.md
```

The actual source tree may contain additional modules.

## Roadmap

### Infrastructure and indexing

- Expand index consistency checks and recovery for failures spanning Qdrant and SQLite.
- Add cross-process coordination for manual indexing and watcher updates if concurrent use becomes necessary.
- Extend retrieval evaluation with representative questions from the actual indexed repositories and measured embedding-model results.

### Code navigation

- `find_references`
- `get_callers`
- `get_callees`
- `get_dependencies`
- `trace_symbol`
- `explain_module`

### Test and build intelligence

- `run_tests`
- `run_test_for_file`
- `run_build`
- `get_test_failures`
- `get_coverage`

### Git intelligence

- `git_status`
- `git_diff`
- `git_log`
- `git_blame`
- `git_changed_files`
- `git_commit_summary`
- `git_branch_context`

### Documentation intelligence

- Index README files, Markdown, ADRs, API specifications and design notes.
- `search_docs`
- `get_document`
- `find_configuration`
- `explain_architecture`
- `find_related_decisions`

### Runtime diagnostics

- `get_service_status`
- `get_recent_logs`
- `search_logs`
- `get_application_errors`
- `inspect_process`
- `get_system_resources`

### Database intelligence

- Inspect database schemas and tables.
- Identify relationships and migrations.
- Search SQL queries.
- Run read-only queries.
- Inspect query plans.

## Design direction

The goal is a local code intelligence layer that supports a coding agent throughout its development workflow:

Understand → Plan → Implement → Verify → Review → Learn

The initial design keeps these capabilities in one MCP server, with modular internal tools. Separate services can be introduced later where security, resource isolation or lifecycle requirements justify them.
