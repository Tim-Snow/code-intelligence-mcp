# code-intelligence

A **local, multi-language code intelligence server** exposed over the [Model Context Protocol (MCP)](https://modelcontextprotocol.io). It indexes the symbols (functions, classes, methods, types, ...) of one or more codebases and serves them to AI assistants and other MCP clients via hybrid **semantic + lexical** search — fully self-hosted, with no cloud dependencies.

## Features

- **Symbol-aware chunking** via [tree-sitter](https://tree-sitter.github.io/) ASTs — indexes functions, classes, methods, traits, structs, interfaces, etc., not raw text slices.
- **Supported languages**: TypeScript/TSX, Rust, Go, Java, Kotlin.
- **Hybrid retrieval**: semantic search (Ollama embeddings + [Qdrant](https://qdrant.tech/) local vector store) combined with full-text lexical search (SQLite FTS5), merged with Reciprocal Rank Fusion (RRF).
- **Identifier normalization**: camelCase/PascalCase/acronym splitting (`HTTPClient` matches `http client`), plus FTS5 tokenization and stopword filtering.
- **Multi-project**: index several projects at once, each with its own vector collection and lexical database; all served by a single MCP server.
- **MCP server**: streamable-HTTP transport with tools for search, symbol lookup, and index introspection.

## How it works

```
Source files (projects.yaml)
        │
        ▼
 discovery.py      walk project root, filter languages / dirs / size (≤ 2 MB)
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
git clone <repo-url> code-intelligence
cd code-intelligence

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

Run from the repository root (it reads `config/projects.yaml` and `config/indexing.yaml`):

```bash
.venv/bin/python -m code_intelligence.index_project <project-name>   # project name from projects.yaml
```

This discovers source files, extracts symbol chunks, generates embeddings via Ollama, and writes them to the project's Qdrant collection, along with `index_metadata.json`.

## Running the MCP server

```bash
code-intelligence
```

The server starts on **`http://0.0.0.0:8000/mcp`** (streamable-HTTP transport) and serves every enabled project from `config/projects.yaml`. DNS-rebinding protection is enabled with a host allow-list (`localhost:8000`, `127.0.0.1:8000`, `192.168.1.28:8000`) — adjust in `src/code_intelligence/server.py` if you run from another host.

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
|---|---|
| `search_code(query, project?, limit?)` | Hybrid semantic + lexical search over indexed symbols. Returns symbol metadata, file location, line range, RRF rank info and a source preview. |
| `find_symbol(name, project?, exact?, limit?)` | Find symbols by exact or partial (fuzzy) name match, with identifier normalization. |
| `get_symbol(symbol_id, project?)` | Retrieve the complete source code for an indexed symbol. |
| `get_file_structure(file_path, project?)` | List all indexed symbols (with line ranges) in a given file, relative to the project root. |
| `index_status(project?)` | Report enabled projects, vector/lexical counts, and index metadata (model, dimensions, file/chunk counts). |

`project` is optional: if only one project is enabled it is used automatically; otherwise you must name one (the error message lists the available projects).

## Project layout

```
config/
  projects.yaml        # codebases to index (path, index_path, enabled)
  indexing.yaml        # Ollama embedding configuration
data/indexes/<project>/
  collection/code_chunks/  # Qdrant embedded vector store
  lexical.db               # SQLite FTS5 lexical index
  index_metadata.json      # model / dimensions / counts
src/code_intelligence/
  server.py              # MCP server, tools, lifecycle
  index_project.py       # CLI: build an index for a configured project
  discovery.py           # file discovery (languages, exclusions, size cap)
  parsing.py             # tree-sitter parser management
  chunking/ast.py        # symbol extraction from ASTs
  embedding.py           # Ollama embedding client (chunk formatting, batching)
  retrieval/hybrid.py    # RRF hybrid search over vector + lexical results
  storage/
    qdrant.py            # Qdrant local vector store wrapper
    lexical.py           # SQLite FTS5 store, identifier normalization
    metadata.py          # index metadata (de)serialization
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
- The lexical FTS index is written by `LexicalStore.rebuild(...)`; the indexing CLI (`index_project.py`) currently produces the vector index and metadata, so keep `lexical.db` in sync via the lexical-store API if you extend the pipeline.

