# code-intelligence-mcp

A **local, multi-language code intelligence server** exposed over the [Model Context Protocol (MCP)](https://modelcontextprotocol.io). It indexes the symbols (functions, classes, methods, types, ...) of one or more codebases and serves them to AI assistants and other MCP clients via hybrid **semantic + lexical** search — fully self-hosted, with no cloud dependencies.

## Features

- **Symbol-aware chunking** via [tree-sitter](https://tree-sitter.github.io/) ASTs — indexes functions, classes, methods, traits, structs, interfaces, etc., not raw text slices.
- **Supported languages**: TypeScript/TSX, Rust, Go, Java, Kotlin, Python.
- **Automatic indexing**: every project is indexed on startup, indexed automatically when it is added to `projects.yaml`, and kept in sync as files are created, edited, deleted, or moved — no manual re-indexing step.
- **Hybrid retrieval**: semantic search (Ollama embeddings + [Qdrant](https://qdrant.tech/) local vector store) combined with full-text lexical search (SQLite FTS5), merged with Reciprocal Rank Fusion (RRF).
- **Identifier normalization**: camelCase/PascalCase/acronym splitting (`HTTPClient` matches `http client`), plus FTS5 tokenization and stopword filtering.
- **Multi-project**: index several projects at once, each with its own vector collection and lexical database; all served by a single MCP server.
- **MCP server**: streamable-HTTP transport with tools for search, symbol lookup, and index introspection.

## How it works

```md
config/projects.yaml     add a project here → it is indexed automatically
        │
        ▼
 server.py (lifespan)    • startup: index every enabled project
        │                • projects.yaml is polled → new projects auto-indexed
        │                • watcher.py re-indexes on create/edit/delete/move
        │                • incremental via file_manifest.json (per-file hashes)
        ▼
 discovery.py            walk root, filter language / dirs / size (≤ 2 MB)
        │
        ▼
 chunking/ast.py   tree-sitter parse → extract named symbols with
                   qualified names, parent context, line ranges
        │
        ├──► embedding.py    Ollama /api/embed (e.g. qwen3-embedding:4b)
        │        │
        │        ▼
        │   storage/qdrant.py   Qdrant embedded (local) vector store,
        │                       cosine distance, `code_chunks` collection
        │
        └──► storage/lexical.py  SQLite FTS5 (`lexical.db`) with
                                  normalized identifiers + normalized text
        │
        ▼
 retrieval/hybrid.py   run both searches, merge by symbol_id with RRF (k=60)
        │
        ▼
 server.py               MCP server exposing the tools below
```

## Requirements

- Python **3.11+**
- [Ollama](https://ollama.com) running locally with an embedding model (default: `qwen3-embedding:4b` — `ollama pull qwen3-embedding:4b`)

## Installation

```bash
git clone https://github.com/Tim-Snow/code-intelligence-mcp.git
cd code-intelligence-mcp

python3 -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"
```

## Configuration

### `config/projects.yaml` — which codebases to index

```yaml
projects:
  my-project:
    path: /absolute/path/to/my-project   # source root
    languages: [rust, typescript]        # informational; discovery uses file extensions
    index_path: /absolute/path/to/index  # where vector + lexical indexes live
    enabled: true
```

### `config/indexing.yaml` — embedding settings

```yaml
embedding:
  provider: ollama
  base_url: http://localhost:11434
  model: qwen3-embedding:4b
  dimensions: 2560
  batch_size: 16
  timeout: 120
```

> Changing the embedding model or dimensions invalidates existing indexes — rebuild with a fresh `index_path`.

## Indexing a project

**Indexing is automatic — there is nothing to run by hand.** The server keeps every configured project up to date:

- **On startup** — every enabled project in `config/projects.yaml` is indexed.
- **When a project is added** — `config/projects.yaml` is watched, so a newly added project is discovered and indexed automatically.
- **When source changes** — a file watcher re-indexes files as they are created, edited, deleted, or moved.

Indexing is *incremental*: a per-project `file_manifest.json` stores a hash of every indexed file, so only new or changed files are re-embedded and deleted files are dropped.

> Optional manual CLI (forced full rebuild):
>
> ```bash
> .venv/bin/python -m code_intelligence.index_project <project-name> [--full]
> ```

## Running the MCP server

The server is run as a **systemd user service** (starts with your session and restarts on failure):

```bash
systemctl --user enable --now code-intelligence-mcp    # start now + start on login
systemctl --user status code-intelligence-mcp          # check status
systemctl --user restart code-intelligence-mcp         # restart (e.g. after config changes)
journalctl --user -u code-intelligence-mcp -f          # follow logs
```

The unit lives at `~/.config/systemd/user/code-intelligence-mcp.service`:

```ini
[Service]
WorkingDirectory=/mnt/dev/code-intelligence-mcp
ExecStart=/mnt/dev/code-intelligence-mcp/.venv/bin/python -m code_intelligence.server
Restart=on-failure
RestartSec=5
```

> A `code-intelligence` console script also exists (`.venv/bin/code-intelligence`), but the systemd service is the intended way to run it — it survives terminal exits and restarts automatically.

The server listens on **`http://0.0.0.0:8000/mcp`** (streamable-HTTP transport) and serves every enabled project from `config/projects.yaml`. DNS-rebinding protection is enabled with a host allow-list (`localhost:8000`, `127.0.0.1:8000`, `192.168.1.28:8000`) — adjust in `src/code_intelligence/server.py` if you run from another host.

### Example client configuration (Claude Desktop / any MCP client)

```json
{
  "mcpServers": {
    "code-intelligence": {
      "url": "http://localhost:8000/mcp"
    }
  }
}
```

## MCP tools

| Tool | Description |
| --- | --- |
| `search_code(query, project?, limit?)` | Hybrid semantic + lexical search over indexed symbols. Returns symbol metadata, file location, line range, RRF rank info and a source preview. |
| `find_symbol(name, project?, exact?, limit?)` | Find symbols by exact or partial (fuzzy) name match, with identifier normalization. |
| `get_symbol(symbol_id, project?)` | Retrieve the complete source code for an indexed symbol. |
| `get_file_structure(file_path, project?)` | List all indexed symbols (with line ranges) in a given file, relative to the project root. |
| `index_status(project?)` | Report enabled projects, vector/lexical counts, and index metadata (model, dimensions, file/chunk counts). |

`project` is optional: if only one project is enabled it is used automatically; otherwise you must name one (the error message lists the available projects).

## Project layout

```md
config/
  projects.yaml        # codebases to index (path, index_path, enabled) — watched; new projects auto-indexed
  indexing.yaml        # Ollama embedding configuration
data/indexes/<project>/
  collection/code_chunks/  # Qdrant embedded vector store
  lexical.db               # SQLite FTS5 lexical index
  index_metadata.json      # model / dimensions / counts
  file_manifest.json       # per-file hashes → drives incremental (re)indexing
src/code_intelligence/
  server.py              # MCP server, tools, lifespan, automatic project loading
  watcher.py             # watchdog watcher → re-index files on change
  indexing.py            # shared single-file indexing (chunk → embed → store)
  index_project.py       # optional CLI: (re)build an index; `--full` rebuilds all
  discovery.py           # file discovery (languages, exclusions, size cap)
  parsing.py             # tree-sitter parser management
  chunking/ast.py        # symbol extraction from ASTs
  embedding.py           # Ollama embedding client (chunk formatting, batching)
  retrieval/hybrid.py    # RRF hybrid search over vector + lexical results
  scan.py                # diagnostic: discover + parse a project, report stats
  storage/
    qdrant.py            # Qdrant local vector store wrapper
    lexical.py           # SQLite FTS5 store, identifier normalization
    metadata.py          # index metadata (de)serialization
    manifest.py          # file-hash manifest for incremental indexing
tests/
```

## Development

```bash
# run the test suite
pytest

# quick sanity checks that ship with the package
python src/code_intelligence/test_search.py
python src/code_intelligence/test_lexical.py
python src/code_intelligence/test_hybrid.py
python src/code_intelligence/test_embedding.py

# diagnostics / inspection utilities
python src/code_intelligence/chunking/diagnose.py
python src/code_intelligence/chunking/inspect.py
```

## Design notes

- **Everything runs locally**: Qdrant runs in embedded (file-backed) mode under each project's `index_path`, the lexical index is a plain SQLite file, and embeddings are produced by a local Ollama instance.
- **Search results are pointers, not truth**: tools return file paths and line ranges into the *indexed* copy of a project; the live source files remain the source of truth.
- **Stable symbol IDs** (SHA-256 based) link the vector and lexical stores so RRF can merge the two result streams reliably.
- **Both indexes stay in sync automatically**: the shared single-file indexer (`indexing.py`) embeds a file's chunks and writes them to the Qdrant vector store and the SQLite FTS5 lexical store in the same step, whether triggered at startup, by adding a project, or by the file watcher.

## TODO

- Move Qdrant to standalone server mode
- Handling project removal and disabling
- Improve watcher concurrency
- Improve index reliability and observability
- Code navigation MCP
  - `find_references`: Find every use of a symbol
  - `get_callers`: Find functions that call a function
  - `get_callees`: Find functions called by a function
  - `get_dependencies`: Show module/import dependencies
  - `trace_symbol`: Follow a symbol across projects
  - `explain_module`: Summarise a module and its relationships

- Test and build MCP
  - `run_tests`: run selected pytest, cargo test, Gradle or other tests.
  - `run_test_for_file`: identify and execute relevant tests.
  - `run_build`: build a project.
  - `get_test_failures`: retrieve structured failures.
  - `get_coverage`: inspect coverage for changed code.

- Git intelligence MCP
  - `git_status`: Show working tree changes
  - `git_diff`: Inspect modifications
  - `git_log`: Understand recent history
  - `git_blame`: Find the origin of a line
  - `git_changed_files`: Identify modified files
  - `git_commit_summary`: Summarise a commit
  - `git_branch_context`: Explain branch differences

- Local documentation MCP

  It could index:

  - README files
  - Markdown documentation
  - Architecture decisions
  - API specifications
  - Configuration examples
  - Design notes
  - Project-specific instructions

  Potential tools:

  - `search_docs`
  - `get_document`
  - `find_configuration`
  - `explain_architecture`
  - `find_related_decisions`

- Runtime diagnostics MCP
  - `get_service_status`
  - `get_recent_logs`
  - `search_logs`
  - `get_application_errors`
  - `inspect_process`
  - `get_system_resources`

- Database intelligence MCP
  - Inspect schemas and tables.
  - Find relationships and foreign keys.
  - Explain migrations.
  - Search SQL queries in source code.
  - Run read-only queries.
  - Explain query plans.
