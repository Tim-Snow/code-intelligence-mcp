# Code Intelligence MCP

A local, multi-language code intelligence server for coding agents. It indexes your repositories and provides semantic and lexical code search through the Model Context Protocol (MCP).

Designed for local development with Ollama, Qdrant and SQLite. No cloud embedding service or external vector database is required.

## Features

- **Hybrid code search** — combines semantic vector search and SQLite full-text search.
- **Multiple repositories** — index and search several projects through one MCP server.
- **Automatic indexing** — indexes projects at startup and updates indexes when files are created, modified, moved or deleted.
- **Symbol-aware chunking** — extracts functions, classes and other code structures where supported.
- **Multiple languages** — TypeScript, TSX, Rust, Go, Java, Kotlin and Python.
- **Documentation intelligence** — indexes README files, Markdown, ADRs, guides and YAML/JSON configuration; search results are typed by chunk kind (`readme`, `api-spec`, `adr`, `guide`, `note`).
- **Local embeddings** — uses Ollama for embedding generation.
- **Persistent indexes** — stores vector and lexical indexes locally.
- **Test and build execution** — runs the project's own tests and builds, with structured failure entries and per-file coverage.
- **Runtime diagnostics** — service status, bounded in-memory log search, an error digest and process/system resource introspection.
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
git clone https://github.com/Tim-Snow/code-intelligence-mcp.git code-intelligence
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

Copy the example configuration files and edit them to match your setup:

```bash
cp config/projects.yaml.example config/projects.yaml
cp config/indexing.yaml.example config/indexing.yaml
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
    # Optional: extra directory names to skip (in addition to built-in
    # exclusions such as .git and node_modules), e.g. puzzle or fixture data:
    # excluded_dirs: [res]
    enabled: true
```

The `languages` field documents the languages associated with a project. Actual file discovery is based on the configured supported file extensions.

Excluded directories are never indexed. Changing a project's `excluded_dirs` triggers a re-reconciliation: files that became excluded are removed from both indexes, and files that became included are indexed.

Projects whose root is inside a git repository additionally respect git's ignore rules: untracked files matching a `.gitignore` pattern (root or nested, plus `.git/info/exclude` and global excludes) are not indexed, while files that git already tracks always are. Projects outside a repository fall back to the excluded-dirs list only.

The server periodically reconciles project configuration changes. Newly enabled projects are loaded and watched; disabled projects are unloaded but their indexes are retained for later re-enabling. Removing a project deletes its Qdrant collection and unloads its runtime. Root changes trigger incremental reconciliation, while changing `index_path` rebuilds the vector index at the new location. A project rename is treated as removal of the old name and addition of the new name.

### Indexing configuration

Embedding settings are configured in `config/indexing.yaml` (copy from `config/indexing.yaml.example` and edit).

Example configuration:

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
| `git.timeout` | Timeout in seconds per git tool invocation (default 30). |
| `git.max_output_chars` | Maximum git output captured per tool call (default 20000). |
| `commit_message.model` | Ollama chat model that reads the diff and writes the Conventional Commits message for `generate_conventional_commit_message`; unset or unreachable falls back to the built-in heuristic (named in `fallback_reason`). |
| `commit_message.base_url` | Ollama endpoint for commit message drafting (default `http://localhost:11434`). |
| `commit_message.timeout` | Request timeout in seconds for commit message drafting (default 60). |
| `commit_message.max_diff_chars` | Maximum diff characters included in the commit message prompt (default 8000). |
| `filesystem.max_output_chars` | Maximum content returned by `read_file`/`read_files` per call (default 20000). |
| `execution.timeout` | Timeout in seconds per test/build tool invocation (default 600). |
| `execution.max_output_chars` | Maximum command output captured per execution tool call (default 100000). |
| `diagnostics.max_log_entries` | Log entries kept in the in-memory ring buffer (default 500). |
| `diagnostics.max_log_message_chars` | Maximum characters per captured log message (default 1000). |
| `diagnostics.capture_level` | Minimum logging level captured into the ring buffer (default `DEBUG`). |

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
| `search_code` | Search indexed source code using hybrid retrieval; `verbose=True` adds `symbol_id`, `rrf_score`, `semantic_rank`, `lexical_rank`. |
| `find_symbol` | Find a symbol by name; `verbose=True` adds `symbol_id`. |
| `query_symbol_edges` | Find call, reference and import edges that point at a symbol name. |
| `get_symbol` | Retrieve a symbol and its source. |
| `get_file_structure` | Inspect the structure of a source file. |
| `index_status` | Inspect project indexing status, vector/lexical count consistency, health status, watcher queue depth and indexing metrics. |

### Documentation intelligence

Search the project's documentation and configuration content — README files, Markdown, ADRs, guides and YAML/JSON configuration files (chunked within a fixed character budget so long files remain indexable):

| Tool | Purpose |
| --- | --- |
| `search_docs` | Search documentation and configuration content; `kind` filters to `readme`, `api-spec`, `adr`, `guide` or `note`; `verbose=True` adds `symbol_id`. |
| `get_readme` | Read the project README from the index. |
| `get_config` | List the project's indexed YAML/JSON configuration files, or read one by path or key. |
| `search_adrs` | Search indexed Architecture Decision Records (ADRs); `verbose=True` adds `symbol_id`. |
| `list_docs` | List indexed documentation and configuration files, optionally by kind. |

### Code navigation

Read-only navigation over the precomputed symbol-edge index (best-effort; treat results as candidates):

| Tool | Purpose |
| --- | --- |
| `callers` | Files and lines that call a symbol. |
| `references_in` | Files and lines that reference a symbol. |
| `callees` | Symbols that a given file calls. |
| `references_out` | Symbols that a given file references. |
| `importers` | Files whose imports point at a module. |
| `importees` | Modules that a given file imports. |
| `trace_symbol` | Multi-hop caller trace: who calls a symbol, and who calls those callers, with enclosing-symbol attribution. |
| `explain_module` | Bounded summary of a module: its symbols, imports, importers and outgoing calls. |
| `impact` | Transitive dependents of a symbol: what code could break if it changes. |
| `entry_points` | Symbols or files with no incoming calls: graph entry points (CLI, `main`, tests). |
| `hotspots` | Most-referenced symbols by incoming call and reference edges. |
| `call_cycles` | Groups of symbols that call each other (mutual recursion). |
| `graph_summary` | Bounded call/reference subgraph around a symbol, in both directions: the reached symbols and the edges between them. |
| `data_flow` | Parameter and local-variable data flow inside one function: where each is used, passed as a call argument or returned. |
| `dataflow_trace` | Trace a parameter or local variable forward through call boundaries: where it is passed as an argument, how it maps onto the callee's parameter (keyword, then position), and where it is used or returned inside the callee. |

### Git intelligence

Read-only inspection of the project's git repository (requires git on `PATH` and a repository at the project root):

| Tool | Purpose |
| --- | --- |
| `git_status` | Current branch and changed files: staged, unstaged and untracked. |
| `git_diff` | Unified diff of the worktree or index, or between two revisions. |
| `git_log` | Recent commits with author and date; optionally scoped to a file. |
| `git_blame` | Per-line commit attribution for a file, collapsed into runs. |
| `git_changed_files` | Files changed between two revisions, or a revision and the worktree (rename-aware). |
| `git_commit_summary` | One commit: subject, body, author, date and file-level change statistics. |
| `git_branch_context` | Current branch, upstream and ahead/behind, all branches, recent commits. |
| `generate_conventional_commit_message` | Draft a Conventional Commits message from staged, unstaged or base changes (LLM-drafted, heuristic fallback); nothing is committed. |

All refs and paths are validated, output is bounded, and each invocation runs under a fixed timeout (configurable via the `git:` section of `indexing.yaml`).

### Test and build execution

Runs the project's own test and build tooling (requires the relevant toolchain on `PATH`; Python projects use the project's `.venv/bin/python` when present):

| Tool | Purpose |
| --- | --- |
| `run_tests` | Run the project's test suite, optionally scoped to one test file. |
| `run_test_for_file` | Run only the tests for one test file (path relative to the project root). |
| `run_build` | Compile/build the project without running its tests. |
| `get_test_failures` | Run the tests and return failing tests as structured entries (name, file, line, type, message). |
| `get_coverage` | Run the Python test suite under coverage and report per-file line coverage (Python projects only; requires the `coverage` package). |

The runner is detected from the project-root manifest (Cargo.toml, go.mod, Python project files, package.json, pom.xml or build.gradle). Commands run in the project root, are killed after the timeout, and output is bounded (configurable via the `execution:` section of `indexing.yaml`).

### Runtime diagnostics

Read-only introspection of the running service (no project argument needed; Linux `/proc` for process and system metrics):

| Tool | Purpose |
| --- | --- |
| `get_service_status` | Service identity and uptime, per-project index state and watcher queues, and reachability of Ollama and Qdrant. |
| `get_recent_logs` | Recent log entries from a bounded in-memory ring buffer; filter by level, logger or time window. |
| `search_logs` | Search the ring buffer by substring or regular expression. |
| `get_application_errors` | Recent ERROR-level entries (optionally WARNING and above), deduplicated by message with counts. |
| `inspect_process` | Server process stats: memory, threads, open file descriptors and CPU time. |
| `get_system_resources` | System memory, load and CPU statistics, plus disk usage for each project's index directory. |

All results are bounded with explicit `truncated` flags; the ring buffer and its limits are configurable via the `diagnostics:` section of `indexing.yaml`.

### Filesystem

Read-only inspection of the project source tree, constrained to the project root (paths that escape the root, including symlinks, are rejected):

| Tool | Purpose |
| --- | --- |
| `list_directory` | Directory contents, optionally recursive with a depth bound. |
| `read_file` | File content, optionally a 1-based inclusive line range. |
| `read_files` | Read several files in one request; per-file errors do not abort the batch. |
| `get_file_info` | Size, type, timestamps and word/line/character counts. |
| `find_files` | Glob-based file discovery. |
| `search_text` | Line-based literal or regular expression search. |
| `get_directory_tree` | Bounded nested directory tree. |
| `file_exists` | Check whether a path exists (paths outside the root report `exists: false`). |
| `get_project_roots` | Configured projects, their source roots, index paths and load state. |

Paths are relative to the project root (an optional `project` argument selects it when several are loaded). Indexer-excluded directories (`.git`, `node_modules`, `venv`, …) are skipped, binary files are rejected, and every output is bounded with an explicit `truncated` flag.

Search results are references to source code, not a replacement for reading the actual source files. Agents should inspect relevant code before making changes.

## Automatic indexing

Enabled projects are indexed during server startup.

After startup, the filesystem watcher monitors project source files and updates the indexes when files change.

The indexer supports incremental updates, avoiding a full repository reindex when only a small number of files have changed.

## Manual indexing and consistency checks

```bash
python -m code_intelligence.index_project <project>           # index changes and repair
python -m code_intelligence.index_project <project> --verify  # report only; exit 1 if anything differs
python -m code_intelligence.index_project <project> --full    # rebuild from scratch
```

Run these from the same working directory as the server if `index_path` is relative; absolute paths are safer.

It is safe to run them while the server is running: a per-project file lock makes the watcher defer its updates until the command finishes. Searches still work, but may return partial results during `--full`. After upgrading, restart the server first, because older versions do not take the lock.

Startup and manual indexing compare Qdrant, SQLite and the source files, and repair only the files that differ. `index_status` reports `unsynced_files`: updates that started but have not reached both stores.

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

## Retrieval evaluation

A question set lists queries with the files and symbols that should answer them (see `evaluation/code_intelligence.json`, which covers this repository). The tool reports recall@1/5/10 and MRR.

```bash
# Lexical search only; needs no services
python -m code_intelligence.evaluate_retrieval evaluation/code_intelligence.json --root . --mode lexical

# Lexical, semantic and hybrid against an existing project index (Ollama and Qdrant)
python -m code_intelligence.evaluate_retrieval <cases.json> --project <project> --output results.json
```

**Tuning hybrid search:** `--compare-weights` scores several values of `retrieval.lexical_weight` (in `config/indexing.yaml`) on your questions and on lookups by exact symbol name. Set the value you choose and restart the server.

To evaluate the bundled set with embeddings, add this repository to `config/projects.yaml` and index it.

### Your own repositories

Question sets can be generated for every enabled project in `config/projects.yaml`. With the projects indexed and Ollama and Qdrant running:

```bash
python -m code_intelligence.generate_questions --model <chat-model>   # see: ollama list
python -m code_intelligence.evaluate_retrieval --local                # run and record
```

The generator samples symbols from each index, spread across files and skipping tests, and asks the local model for a question each one answers. `--project` and `--count` narrow or resize a run.

**Automatically:** uncomment `question_generation` in `config/indexing.yaml` and restart the server. It then writes a missing question set once a project is indexed, and checks an existing one after the index has been unchanged for `quiet_minutes`. Failures are logged and retried later.

**Staleness:** a generated question expires when its symbol is moved, renamed, removed or edited (whitespace aside). Only expired questions are replaced, whether by the server or by rerunning the command. Questions you delete are not topped up. Questions without `generated_by` are yours and are never modified; evaluation skips and lists any whose answer is no longer indexed. To keep a generated question permanently, remove its `generated_by` and `source_hash`.

The set does not grow to cover new code; use `--force` to resample. Switching to a long-lived branch can retire many questions. Each result file records a `question_set` ID: **compare scores only between runs with the same ID.**

Generated questions are a proxy. They are written from the code that answers them, only that symbol counts as correct, and some may be vague. Use the scores to compare configurations, not as a measure of real-world quality.

You can edit the files or write your own, in `evaluation/local/<project>.json`. Git ignores `evaluation/local/`.

```json
[
  {
    "query": "Where do we validate an incoming order?",
    "expected": [{"file": "src/orders/validate.ts", "symbol": "validateOrder"}]
  }
]
```

`file` is relative to the project root. `symbol` is optional. List several answers if any of them would do.

```bash
python -m code_intelligence.evaluate_retrieval --local --check  # are the expected answers indexed?
python -m code_intelligence.evaluate_retrieval --local          # run and record all question sets
```

Results go to `evaluation/local/results/`, one file per project and run. Because Git ignores these files, back them up yourself if you want to keep them; `git clean -x` deletes them.

For useful numbers:

- Use about 20 or more questions per project, worded the way you would ask an agent, without copying identifier names.
- Add questions from real work when you have them. Do not choose or reword questions based on what search already returns.
- Compare runs only when the questions are unchanged and the indexed source is close to the same.

## Project structure

```text
code-intelligence/
├── compose.yaml
├── config/
│   ├── projects.yaml.example
│   ├── projects.yaml       (local, gitignored)
│   ├── indexing.yaml.example
│   └── indexing.yaml       (local, gitignored)
├── data/
│   ├── indexes/
│   └── qdrant/
├── docs/
│   └── architecture.md
├── evaluation/
│   └── local/        (not tracked)
├── src/
│   └── code_intelligence/
│       ├── chunking/
│       ├── storage/
│       ├── indexing.py
│       ├── reconcile.py
│       ├── locking.py
│       ├── parsing.py
│       ├── watcher.py
│       └── server.py
├── tests/
├── AGENTS.md
└── README.md
```

The actual source tree may contain additional modules.

## Roadmap

### MCP tool ergonomics & observability

Done:

- Compact JSON results on every tool (no pretty-printing, compact separators).
- Single-copy results: each tool returns text only, so a payload is no longer duplicated into a `structuredContent` block.
- Opt-in `verbose` parameter on `search_code`, `search_docs`, `search_adrs` and `find_symbol`: the default result keeps the useful `symbol_name`, `file_path`, `start_line`, `end_line`, `preview` (plus `qualified_name`/`symbol_kind`/`language`/`parent_context` where present) and drops the 64-char `symbol_id` and, on `search_code`, `rrf_score`, `semantic_rank`, `lexical_rank`; pass `verbose=True` to include them.
- Multi-project ergonomics: when `project` is ambiguous, return the available projects as a hint instead of a bare error; add an `all_projects=True` mode for read-only tools.

Not yet done:

**Ergonomics**

- Uniform pagination: a consistent `limit` cap plus `total_available` and `offset`, so callers page inside the tool instead of the harness spilling a large result to a cache file.
- Short, stable, human-readable identifiers instead of 64-char hashes (or accept `file_path:start_line`).

**Observability**

- Log each tool dispatch at INFO with `tool`, `duration_ms`, `response_bytes`, `project` and `ok`. The diagnostics ring buffer already captures logs at DEBUG, so `get_recent_logs` / `search_logs` would then answer "which tools are slow or large".

**Structure**

- Split the single ~2800-line `server.py` (54 `@mcp.tool` handlers) into `tools/{search,filesystem,git,diagnostics,graph}.py` behind one shared decorator that applies the compact-output and logging concerns uniformly — turns those into a one-line change instead of ~54 edits (see also "Tech debt → godfiles need splitting").

**Known gaps (not yet fixed)**

- No server-side per-call latency or response-size logging.
- `project` is required on multi-project setups, but the error does not list the available projects.
- No `offset` pagination; large results are truncated by the client/harness rather than paged.

### Languages

- C(pp)
- JavaScript
- shell
- swift
- groovy
- objective-c(pp)
- ruby
- scala
- c#

### Documentation intelligence

- `explain_architecture`
- `find_related_decisions`

### Database intelligence

- Inspect database schemas and tables.
- Identify relationships and migrations.
- Search SQL queries.
- Run read-only queries.
- Inspect query plans.

### ComfyUI MCP

- Generate assets

### Orchestrator Agent Delegation

- Task with goal, it creates plan, hands off to top candidate agents (code/asset/thinking)
- Delegate to use free limits of claude/chatgpt/etc
- shared memory

### Containerise

- replicate host
- safe command execution
- command safety evaluation

### Tech debt

- languages array in projects.yaml should not be required
- index_path in projects.yaml should not be required
- launch indexing blocks MCP connection, needs refactor to non blocking loading of modules
- godfiles need splitting
- db cleanup dead cache
- launch reindexing already indexed files?

## Design direction

The goal is a local code intelligence layer that supports a coding agent throughout its development workflow:

Understand → Plan → Implement → Verify → Review → Learn

The initial design keeps these capabilities in one MCP server, with modular internal tools. Separate services can be introduced later where security, resource isolation or lifecycle requirements justify them.
