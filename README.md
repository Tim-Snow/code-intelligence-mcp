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
- **Runtime diagnostics** — service status, bounded in-memory log search (including per-call tool dispatch metrics), an error digest and process/system resource introspection.
- **Agent memory** — a small per-project scratchpad of facts and progress notes (`memory_add`/`memory_update`/`memory_list`/`memory_search`/`memory_remove`), so multi-session work can resume state without a separate harness store.
- **MCP resources and prompts** — documentation indexes, ADR records and templates are exposed as readable `ci://` resources for durable, search-free context, plus a `project_task` prompt template.
- **MCP integration** — exposes code intelligence tools to compatible coding agents, including Cline.
- **Bounded, paged results** — list-returning tools page their output with `limit`/`offset` and report `count`, `offset` and `total_available`, so callers can page inside the tool instead of the harness spilling a large result.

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
- `coverage` (used by the `get_coverage` tool)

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

Each project specifies its name and source directory; the remaining fields are optional.

Example:

```yaml
projects:
  my-project:
    path: /mnt/dev/my-project
    # Optional: index location; defaults to data/indexes/<project-name>.
    # index_path: data/indexes/my-project
    # Optional: extra directory names to skip (in addition to built-in
    # exclusions such as .git and node_modules), e.g. puzzle or fixture data:
    # excluded_dirs: [res]
    enabled: true
```

File discovery covers a fixed set of supported file extensions (see the language table in [docs/architecture.md](docs/architecture.md)). The `index_path` field sets where the project's index is stored; when omitted, the project defaults to `data/indexes/<project-name>` under the application directory.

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
| `consistency.repair_interval_seconds` | Interval in seconds between periodic reconciliation runs that repair interrupted cross-store updates while the server runs (default 300; 0 disables). |
| `qdrant.url` | Standalone Qdrant server endpoint (see `compose.yaml`). |
| `qdrant.timeout` | Qdrant request timeout in seconds. |
| `server.host` | Bind address for the MCP HTTP server (default `127.0.0.1`; the server has no authentication, so bind non-loopback addresses only on trusted networks). |
| `server.port` | Bind port for the MCP HTTP server (default `8000`). |
| `server.allowed_hosts` | Host headers accepted by DNS rebinding protection (default `localhost:<port>` and `127.0.0.1:<port>`; add the LAN address clients use). |
| `server.allowed_origins` | Origin headers accepted in addition to allowed hosts (default none). |
| `git.timeout` | Timeout in seconds per git tool invocation (default 30). |
| `git.write.enabled` | Enables the write-side git tools (`git_stage`, `git_commit`, `git_checkout`, `git_restore`); default `false`. The read-only git tools are unaffected. |
| `commit_message.model` | Ollama chat model that reads the diff and writes the Conventional Commits message for `generate_conventional_commit_message`; unset or unreachable falls back to the built-in heuristic (named in `fallback_reason`). |
| `commit_message.base_url` | Ollama endpoint for commit message drafting (default `http://localhost:11434`). |
| `commit_message.timeout` | Request timeout in seconds for commit message drafting (default 60). |
| `commit_message.max_diff_chars` | Maximum diff characters included in the commit message prompt (default 8000). |
| `execution.timeout` | Timeout in seconds per test/build tool invocation (default 600). |
| `database.timeout` | Timeout in seconds per database query/EXPLAIN invocation (default 30). |
| `database.max_query_rows` | Default maximum rows returned by `db_query` (default 200; hard cap 1000). |
| `database.max_scan_files` | Files scanned per `db_search_sql` invocation (default 2000). |
| `filesystem.max_scan_files` | Files opened per `search_text` scan (default 2000). |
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
| `search_code` | Search indexed source code using hybrid retrieval; tests rank below implementations, `exclude_tests=True` drops them; `verbose=True` adds `symbol_id`, `rrf_score`, `semantic_rank`, `lexical_rank`. |
| `search_todos` | Scan indexed chunk sources for `TODO`/`FIXME`/`HACK` markers (word-boundary, case-sensitive) or a custom regex `pattern`; results grouped by file and line with per-match `match_counts`; `markers` overrides the defaults, `file_path` restricts to one file, `all_projects=True` merges every loaded project. |
| `find_symbol` | Find a symbol by name; `verbose=True` adds `symbol_id` — a readable `path:line:col` / `path:line:end` locator. |
| `query_symbol_edges` | Find call, reference and import edges that point at a symbol name; `definitions` lists every code definition of the name with an `ambiguous` flag for same-name disambiguation by file; `file_path` restricts edges to one source file; `all_projects=True` merges every loaded project. |
| `rename_symbol` | Ambiguity-aware rename of a symbol across the project index: preview (default) reports every definition of the name, its call/reference/import edges and the word-boundary replacement count per affected file; `apply=true` replaces the whole-word occurrences and reindexes each changed file under the project lock (idempotent). |
| `get_symbol` | Retrieve a symbol and its source; `all_projects=True` lists every project carrying the id under `matches` (the id is only unique within its project). |
| `get_file_structure` | Inspect the structure of a source file. |
| `index_status` | Inspect project indexing status, vector/lexical count consistency, health status, watcher queue depth and indexing metrics. |
| `reindex_project` | Queue whole-project reconciliation or a full rebuild on the background indexer (the MCP equivalent of `index_project`); optionally fire-and-forget or bounded-wait. |

### Documentation intelligence

Search the project's documentation and configuration content — README files, Markdown, ADRs, guides and YAML/JSON configuration files (chunked within a fixed character budget so long files remain indexable). ADRs are detected by path (`adr/`, `adrs/`, `decisions/` directories, `ADR-NNNN-…` names) or by content (a title mentioning "ADR"/"Architecture Decision", or MADR-style sections such as Status/Context/Decision); see `docs/adr/template.md` for the authoring convention.

| Tool | Purpose |
| --- | --- |
| `search_docs` | Search documentation and configuration content; `kind` filters to `readme`, `api-spec`, `adr`, `guide` or `note`; `verbose=True` adds `symbol_id`; `all_projects=True` merges every loaded project. |
| `get_readme` | Read the project README from the index; default returns a section index, `section` fetches one section, `file` selects among multiple indexed READMEs (others are listed as `other_readme_files`), `full=true` returns everything. |
| `get_config` | Read the project's live configuration entry from `config/projects.yaml` (path, index path, enabled state, …). |
| `get_doc_config` | List the project's indexed YAML/JSON configuration files, or read one by path or key. |
| `search_adrs` | Search indexed Architecture Decision Records (ADRs); `verbose=True` adds `symbol_id`; `all_projects=True` merges every loaded project. |
| `lint_adr` | Validate a Markdown file against the MADR template without indexing it; reports missing/empty sections and unrecognized `Status` values. |
| `get_adr` | Read one Markdown ADR record in full from disk: MADR `title`/`status`, lint report and every section with heading, line range and content (line numbers match indexed chunks). |
| `explain_architecture` | Documentation-driven architecture overview: doc-kind stats, README section index, one row per ADR record and per guide (`max_items` caps listings). |
| `find_related_decisions` | Hybrid-search ADRs for a topic/component; groups hits per record with MADR `status` extraction and top non-ADR `related_docs`; `verbose=True` adds `symbol_id`; `all_projects=True` merges every loaded project. |
| `list_docs` | List indexed documentation and configuration files, optionally by kind. |

### Code navigation

Read-only navigation over the precomputed symbol-edge index (best-effort; treat results as candidates):

| Tool | Purpose |
| --- | --- |
| `callers` | Files and lines that call a symbol; `all_projects=True` merges every loaded project. |
| `references_in` | Files and lines that reference a symbol; `all_projects=True` merges every loaded project. |
| `callees` | Symbols that a given file calls; `all_projects=True` merges every loaded project. |
| `references_out` | Symbols that a given file references; `all_projects=True` merges every loaded project. |
| `importers` | Files whose imports point at a module (dotted paths and from-import bindings; parent-package imports not over-reported); `all_projects=True` merges every loaded project. |
| `importees` | Modules that a given file imports; `all_projects=True` merges every loaded project. |
| `trace_symbol` | Multi-hop caller trace: who calls a symbol, and who calls those callers, with enclosing-symbol attribution; `all_projects=True` merges every loaded project. |
| `explain_module` | Bounded summary of a module: its symbols, imports, importers and outgoing calls; `all_projects=True` returns one summary per project under `modules`. |
| `impact` | Transitive dependents of a symbol: what code could break if it changes. Optional `symbol_id` anchors one definition; results flag ambiguous same-name collisions. |
| `investigate_symbol` | Bounded one-call investigation report for a symbol: definitions, call sites, transitive dependents, matching test chunks and related ADRs, with per-section truncation flags. `include_callers`, `include_impact`, `include_tests` and `include_decisions` omit sections. |
| `review_changes` | Per-changed-symbol review digest for a changeset: for every indexed definition a changed diff line touches, its transitive dependents (impact walk) and calling files, to scope a review after an edit. Deleted and unindexed files are listed without a digest; `max_symbols` caps the digested definitions. |
| `affected_tests` | Map a changeset (like `review_changes`) to the test files that transitively exercise the changed symbols via the edge graph; changed test files are always included. `run=true` runs them through the detected runner (`max_runs` caps the runs, files missing from disk or beyond the `budget_s` wall-time budget — default 1800 — are skipped). |
| `generate_test_scaffold` | Synthesize a ready-to-edit test scaffold for a symbol: lists the test files that already reference it, learns conventions (pytest vs unittest, class vs function style, directory and naming pattern) from up to three existing test files, and returns a target path, `extend`/`create` mode and the scaffold text. Python follows the learned style; go, rust, typescript/tsx, java and kotlin get language-appropriate skeletons. Read-only — place it with `write_file`. |
| `entry_points` | Code symbols or files with no incoming calls: graph entry points (CLI, `main`, tests). Doc sections excluded. |
| `dead_code` | Dead-code candidates: defined symbols with no incoming call, reference or import edges and no entry-point role (dunder, `main`, test files). Name-based, so verify before deleting. |
| `hotspots` | Most-referenced symbols by incoming call and reference edges; `all_projects=True` merges every loaded project. |
| `call_cycles` | Groups of symbols that call each other (mutual recursion); `all_projects=True` merges every loaded project. |
| `graph_summary` | Bounded call/reference subgraph around a symbol, in both directions: the reached symbols and the edges between them. `edge_type` restricts the walk to `call` or `reference` edges; `edge_limit` caps the returned edge count during the walk; `nodes_only` omits the edge list for callers that only need the reached symbols. |
| `navigate_traceback` | Map an exception traceback (frames + line numbers) onto indexed symbols: each frame resolves to its smallest enclosing definition (with `symbol_id`), every resolved symbol gets a bounded static caller trace and a `call_chain`. Pass `test_file` to chain with `get_test_failures` and navigate each failing test's traceback. |
| `data_flow` | Parameter and local-variable data flow inside one function: where each is used, passed as a call argument or returned. |
| `dataflow_trace` | Trace a parameter or local variable forward through call boundaries: where it is passed as an argument, how it maps onto the callee's parameter (keyword, then position), and where it is used or returned inside the callee. Plain copies (`b = a`) are followed as aliases and names not defined in a function body are traced as best-effort dynamic-scope reads. |

### Git intelligence

Inspection of the project's git repository (requires git on `PATH` and a repository at the project root), plus opt-in write operations:

| Tool | Purpose |
| --- | --- |
| `git_status` | Current branch and changed files: staged, unstaged and untracked. Untracked directories are reported as a single entry, so `counts.untracked` counts directory entries, not every untracked file inside them. |
| `git_diff` | Unified diff of the worktree or index, or between two revisions. Bounded to `max_chars` (default 50000) with a `truncated` flag. |
| `git_log` | Recent commits with author and date; optionally scoped to a file. |
| `git_blame` | Per-line commit attribution for a file, collapsed into runs. |
| `git_show` | File content at a revision (optional line range), bounded to `max_chars` with a `truncated` flag; binary blobs are reported without content. |
| `git_changed_files` | Files changed between two revisions, or a revision and the worktree (rename-aware). |
| `git_commit_summary` | One commit: subject, body, author, date and file-level change statistics. |
| `git_branch_context` | Current branch, upstream and ahead/behind, all branches, recent commits. |
| `generate_conventional_commit_message` | Draft a Conventional Commits message from staged, unstaged or base changes (LLM-drafted, heuristic fallback); nothing is committed. |
| `git_stage` | Stage files (`paths` list, or `all: true` for every change) and report the resulting status. Disabled unless `git.write.enabled` is set. |
| `git_commit` | Commit the staged changes with a message and return the commit summary; unstaged and untracked changes are untouched. Disabled unless `git.write.enabled` is set. |
| `git_restore` | Discard worktree changes for the given paths, restoring them to their staged version (`git checkout -- <paths>`) and reporting the resulting status; staged and untracked files are untouched. Disabled unless `git.write.enabled` is set. |
| `git_checkout` | Switch branches (`create: true` creates a new one at HEAD); the watcher reconciles the index afterwards. Disabled unless `git.write.enabled` is set. |

All refs and paths are validated, output is bounded, and each invocation runs under a fixed timeout (configurable via the `git:` section of `indexing.yaml`). The four write tools are off by default; enable them with `git.write.enabled: true` under the same section and restart the server. All four declare MCP tool annotations (plus `openWorldHint: false`): `git_stage` is non-destructive and idempotent, `git_commit` is destructive and non-idempotent, `git_checkout` and `git_restore` are destructive and idempotent.

### Test and build execution

Runs the project's own test and build tooling (requires the relevant toolchain on `PATH`; Python projects use the project's `.venv/bin/python` when present):

| Tool | Purpose |
| --- | --- |
| `run_tests` | Run the project's test suite, optionally scoped to one test file (`file_path`) or filtered by test-name substring (`test_name`, e.g. pytest `-k`). |
| `run_test_for_file` | Run only the tests for one test file (path relative to the project root). |
| `run_build` | Compile/build the project without running its tests. |
| `run_check` | Run the project's lint/format checks without modifying files (`mode`: `lint`, `format` or `all`): ruff for Python, clippy/rustfmt for Rust, go vet/gofmt for Go, the lint and typecheck scripts (when defined) and local prettier for npm projects. |
| `get_test_failures` | Run the tests and return failing tests as structured entries (name, file, line, type, message). |
| `get_coverage` | Run the Python test suite under coverage and report per-file line coverage (Python projects only; requires the `coverage` package). |

The runner is detected from the project-root manifest (Cargo.toml, go.mod, Python project files, package.json, pom.xml or build.gradle); when the root carries no manifest, a single subdirectory package is used (monorepo support), and `package_dir` runs the tool inside a specific package directory — required when several subdirectories carry manifests. Commands run in the package working directory (the project root, or the selected package directory) and are killed after the timeout (configurable via the `execution:` section of `indexing.yaml`); runner output is returned in full, and results report the `workdir` they ran in.

### Database intelligence

Read-only inspection of SQLite database files discovered under the project root (`.db`, `.sqlite`, `.sqlite3`, `.db3` with a SQLite header; excluded directories and the project's index directory are skipped). The project's own index `lexical.db` is also offered, as a synthetic entry (`path` `lexical.db`, `index_store: true`), so the server's lexical store is queryable like any other database. No external database server or driver is required:

| Tool | Purpose |
| --- | --- |
| `db_list_databases` | List discovered SQLite database files (paged), with sizes, plus the project's own index `lexical.db` (`index_store: true`). |
| `db_inspect_schema` | Inspect tables with columns, indexes and primary keys, plus views. `database` selects one file; with several databases and no `database`, the available candidates are listed. |
| `db_relationships` | Foreign-key relationships between tables, with ON UPDATE/ON DELETE actions. |
| `db_migrations` | Migration scripts found by convention (`migrations`/`alembic` directories, Flyway `V<n>__*.sql`, numbered `NNN_name.sql`, `*.up.sql`/`*.down.sql` pairs), each with a best-effort framework label (paged). |
| `db_search_sql` | Search SQL statements in `.sql` files and migration scripts: statements are split on `;` with comments stripped and matched literally (case-insensitive) or as a regular expression (`regex=True`). |
| `db_query` | Run one read-only statement (SELECT/WITH/PRAGMA/EXPLAIN). The connection itself is read-only, writes are refused, results are capped at `max_rows` (default `database.max_query_rows`) with a `truncated` flag. |
| `db_explain` | `EXPLAIN QUERY PLAN` rows for one read-only statement. |

Queries run under the `database.timeout` deadline (configurable via the `database:` section of `indexing.yaml`); `db_search_sql` scans at most `database.max_scan_files` files (default 2000). Results are bounded with explicit `truncated` flags.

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

Inspection of the project source tree, constrained to the project root (paths that escape the root, including symlinks, are rejected), plus write tools:

| Tool | Purpose |
| --- | --- |
| `list_directory` | Directory contents, optionally recursive with a depth bound. |
| `read_file` | File content, optionally a 1-based inclusive line range. |
| `read_files` | Read several files in one request (at most 50 entries and 512 KB of returned content in total); per-file errors do not abort the batch. |
| `get_file_info` | Size, type, timestamps and word/line/character counts. |
| `find_files` | Glob-based file discovery; wildcards match at any depth by default (`recursive=True`), set `recursive=False` to limit matches to one directory level. |
| `search_text` | Line-based literal or regular expression search; `context_before`/`context_after` return the surrounding source lines per match (up to 50 lines each). |
| `get_directory_tree` | Bounded nested directory tree. |
| `file_exists` | Check whether a path exists (paths outside the root report `exists: false`). |
| `get_project_roots` | Configured projects, their source roots, index paths and load state. |
| `write_file` | Create or replace a text file (`overwrite` defaults to false); parent directories are created and the file is reindexed afterwards when indexable, waiting up to `timeout` seconds (default 30) for a whole-project writer to release the project lock. |
| `delete_file` | Delete one file or symlink and remove its records from both indexes (idempotent no-op if never indexed), with the same bounded project-lock wait. |
| `append_file` | Append text to an existing file; an optional `anchor` must match the current end of the file (trailing newlines ignored), and the file is reindexed afterwards when indexable, with the same bounded project-lock wait. |

Paths are relative to the project root (an optional `project` argument selects it when several are loaded). Indexer-excluded directories (`.git`, `node_modules`, `venv`, …) are skipped, binary files are rejected, and every output is bounded with an explicit `truncated` flag. In `find_files`, patterns that already contain `**` are used as written. In `read_file`/`read_files`, `truncated` is true only when the requested `end_line` was clamped to the end of the file, and `more_after` is true when the file has content beyond the returned range. In `search_text`, at most `filesystem.max_scan_files` files are opened per search (default 2000); `scan_truncated` is true when that cap was reached. With `context_before`/`context_after` set, each match additionally carries the surrounding lines (stripped and capped at 50 per side); the context keys are omitted when no context is requested.

The write tools declare MCP tool annotations (`readOnlyHint: false`, with a per-tool `destructiveHint`/`idempotentHint` and `openWorldHint: false`) so agents can auto-approve them by risk: `delete_file` is destructive and idempotent, `write_file` destructive and non-idempotent (`overwrite` defaults to false), `append_file` non-destructive and non-idempotent.

Search results are references to source code, not a replacement for reading the actual source files. Agents should inspect relevant code before making changes.

### Agent memory

A small per-project scratchpad of facts and progress notes, so multi-session work can resume state without a separate harness store. Notes are stored in `memory.db` inside the project's index directory — never parsed, embedded or reconciled with the code index.

| Tool | Purpose |
| --- | --- |
| `memory_add` | Record one note; `kind` is one of `fact`, `progress`, `decision`, `note` (default `note`). Content is bounded (8000 chars). |
| `memory_update` | Replace one note's `content` in place, keeping its `id` and position; errors when no note carries that `id`. |
| `memory_list` | List notes, newest first, optionally filtered by `kind`, paged with `limit`/`offset`. |
| `memory_search` | Case-insensitive literal substring search over note content, paged. |
| `memory_remove` | Delete one note by `id`. |

The scratchpad stays small: the oldest notes are pruned when the total exceeds 1000 per project. Renaming a project resets its notes (a rename is treated as removal of the old name plus addition of the new one); disabling or removing a project retains them with its other index files.

### Resources and prompts

Documentation, ADRs and templates are also exposed as MCP resources, so a client can read durable context via `resources/list`/`resources/read` without search or embedding queries. Content is assembled from the indexed documentation chunks in the lexical store (registrations in `tools/resources.py`).

| Resource | Purpose |
| --- | --- |
| `ci://projects` | JSON list of the loaded projects and a guide to the documentation templates. |
| `ci://docs/{project}` | Markdown documentation index: one line per indexed file with its kind, section count and line range, plus each ADR's MADR status. |
| `ci://docs/{project}/{path}` | Full content of one indexed documentation file (README, guide, note, ADR record, template), assembled from the index; capped at 50 000 characters. |

One prompt is registered: `project_task(project, task)` templates a coding task so the agent grounds itself in the project's documentation index and related ADRs before implementing.

## Automatic indexing

Enabled projects are indexed during server startup.

After startup, the filesystem watcher monitors project source files and updates the indexes when files change.

The indexer supports incremental updates, avoiding a full repository reindex when only a small number of files have changed.

A periodic repair task re-runs reconciliation for every loaded project on a fixed interval (`consistency.repair_interval_seconds` in `indexing.yaml`, default 300; 0 disables), so updates interrupted between the Qdrant and SQLite writes are repaired without a restart. Reconciliation is hash-based, so unchanged projects cost only a comparison.

## Manual indexing and consistency checks

```bash
python -m code_intelligence.index_project <project>           # index changes and repair
python -m code_intelligence.index_project <project> --verify  # report only; exit 1 if anything differs
python -m code_intelligence.index_project <project> --full    # rebuild from scratch
```

Run these from the same working directory as the server if `index_path` is relative; absolute paths are safer.

It is safe to run them while the server is running: a per-project file lock makes the watcher defer its updates until the command finishes. Searches still work, but may return partial results during `--full`. After upgrading, restart the server first, because older versions do not take the lock.

The same operations are available over MCP as the `reindex_project` tool (reconcile/repair and `full` rebuild, with fire-and-forget or bounded-wait semantics).

Startup and manual indexing compare Qdrant, SQLite and the source files, and repair only the files that differ. `index_status` reports `unsynced_files`: updates that started but have not reached both stores. Its `repair` hints name the diverged store and the minimal repair action: `reconcile` for cross-store divergence, `full` only when the recorded state was cleared while store records remain.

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

`stop` waits for in-flight indexing work (watcher tasks and background reconciliation) to drain before the process exits. The local unit sets `TimeoutStopSec=30` so a slow drain ends in a timely SIGKILL rather than the 90-second default; interrupted files are repaired by the next startup reconciliation.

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

Enable the commit-message hook (enforces Conventional Commits, real
newlines, subject and body length limits):

```bash
git config core.hooksPath scripts/git-hooks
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
│   ├── adr/
│   └── architecture.md
├── evaluation/
│   ├── code_intelligence.json
│   └── local/        (not tracked)
├── scripts/          (ad-hoc diagnostic scripts; not installed)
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

### ComfyUI MCP

- Generate assets

### Orchestrator Agent Delegation

- Task with goal, it creates plan, hands off to top candidate agents (code/asset/thinking)
- Delegate to use free limits of claude/chatgpt/etc
- shared memory/facts

### Containerise

- replicate host
- safe command execution
- command safety evaluation

## Design direction

The goal is a local code intelligence layer that supports a coding agent throughout its development workflow:

Understand → Plan → Implement → Verify → Review → Learn

The initial design keeps these capabilities in one MCP server, with modular internal tools. Separate services can be introduced later where security, resource isolation or lifecycle requirements justify them.
