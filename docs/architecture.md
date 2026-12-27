# Architecture

## Overview

Code Intelligence MCP is a local code indexing and retrieval service.

It supports multiple source repositories through one MCP server. Each repository has an independent index and retriever, while shared services such as the embedding model are reused.

The main components are:

- MCP server and application lifecycle.
- Project runtime management.
- Source discovery and incremental indexing.
- AST-aware code chunking.
- Local embedding generation.
- Qdrant vector storage.
- SQLite FTS5 lexical storage.
- Symbol-edge extraction and code navigation.
- Hybrid retrieval.
- Filesystem watching.

## High-level architecture

```text
                      MCP Client
                          |
                          v
                  Streamable HTTP MCP
                          |
                          v
                    AppContext
                          |
             +------------+------------+
             |            |            |
             v            v            v
         Project A    Project B    Project C
         Runtime      Runtime      Runtime
             |            |            |
         Retriever   Retriever   Retriever
             |            |            |
          +--+--+      +--+--+      +--+--+
          |     |      |     |      |     |
          v     v      v     v      v     v
        Qdrant SQLite Qdrant SQLite Qdrant SQLite

                          |
                          v
                  Shared Ollama Embedder
```

Each project has its own storage directory and independent source-file index.

## Application lifecycle

The application initializes shared services and then initializes each enabled project.

A project runtime contains:

- `name`
- `root`
- `index_path`
- `vector_store`
- `lexical_store`
- `retriever`

The application context contains:

- The registered project runtimes.
- The last applied project configuration snapshot.
- The shared embedding service.
- A shared application lock.
- The watcher and its bounded-work status.

During startup, enabled projects are initialized and their indexes are reconciled against the current source tree.

The filesystem watcher and configuration monitor are then started.

During shutdown, background tasks and the watcher are stopped before the underlying stores are closed. Shutdown is not instantaneous: in-flight indexing work drains first, and a single embedding request can hold a worker for up to `embedding.timeout` seconds. Reconciliation stop checks run between files, so a stopped reconcile job finishes its current file before exiting. When running as a systemd service, set `TimeoutStopSec` (the local unit uses 30) so a slow drain ends in a timely SIGKILL; interrupted files remain pending in `file_state` and are repaired by the next reconciliation.

## Project configuration

Projects are defined in `config/projects.yaml`.

A project configuration includes:

- Project name.
- Source root.
- Optional index path (defaults to `data/indexes/<project-name>`).
- Enabled state.

The configuration monitor polls the YAML file periodically and reconciles additions, removals, enablement and path changes.

- Newly enabled projects are initialized and added to the watcher.
- Disabled projects are unloaded and unwatched, but their Qdrant and SQLite indexes are retained for re-enabling.
- Removed project names (including the old side of a rename) are unloaded and their Qdrant collections are deleted.
- A source-root change reloads the runtime and reconciles files against the existing manifest.
- An index-path change deletes the project's Qdrant collection and initializes a fresh index at the new path.

Generated local index files are not recursively deleted when a project is removed; the configured paths may be outside the application directory. A later re-add will detect vector/lexical count mismatch and rebuild rather than treating an empty collection as current.

## Source discovery

The discovery layer walks configured project roots and identifies supported source files.

Supported language families currently include:

| Language | Extensions |
| --- | --- |
| TypeScript | `.ts`, `.tsx`, `.mts`, `.cts` |
| Rust | `.rs` |
| Go | `.go` |
| Java | `.java` |
| Kotlin | `.kt`, `.kts` |
| Python | `.py`, `.pyi` |

Discovery excludes generated, dependency and version-control directories.

Examples include `.git`, `.venv`, `node_modules`, `target`, `build`, `dist` and `vendor`.

When the project root is inside a git repository, discovery also applies git's ignore rules. The batch path (`discover_files`) resolves the repository toplevel once (`git rev-parse --show-toplevel`) and lists the non-ignored paths from that toplevel (`git ls-files --cached --others --exclude-standard -z`), then filters the walk: a path — or any directory prefix of it — in that set is indexable. The single-file path (`discover_file`) asks `git check-ignore -q`. Tracked files are always indexable, even when a pattern now matches them; untracked files matching a pattern are skipped. Roots outside a repository, and any git failure or timeout, fall back to excluded-dirs filtering only.

A maximum file-size limit prevents unexpectedly large files from being indexed.

## Chunking and parsing

The chunking layer extracts useful code units from source files.

Documentation and configuration files are typed by chunk kind (`readme`, `api-spec`, `adr`, `guide`, `note`). ADR classification combines path conventions (`adr/`, `adrs/`, `decisions/`, `decision-records/` directories; `ADR-…` names) with a content heuristic for Markdown: a first heading mentioning "ADR" or "Architecture Decision", or at least two standard MADR section headings. Authoring convention: `docs/adr/template.md`.

All languages are parsed with Tree-sitter grammars. Extracted structures include:

- Functions.
- Classes.
- Lambdas and closures.
- Class context.

Chunks retain source-location and project metadata so retrieval results can point back to the original source.

Every chunk has a `symbol_id` that identifies it within its file. It is a short, human-readable, 1-based source locator rather than an opaque digest:

- Code chunks: `<relative_path>:<line>:<column>`.
- Documentation and configuration chunks: `<relative_path>:<start_line>:<end_line>`.

The locator is unique within a file: the column separates several symbols that sit on one line, and the end line separates repeated headings or keys that share a start line. Per-file uniqueness is a hard requirement — a chunk's Qdrant point ID is derived from its `symbol_id`, so two chunks with the same `symbol_id` in one file would collide on upsert and one would be lost.

Because every current id starts with the file's own relative path, ids are directly traceable to their source location; `get_file_structure`, `find_symbol`, `data_flow` and `get_symbol` exchange these readable ids.

The goal is to return useful code units rather than arbitrary fixed-size text fragments.

## Embeddings

Embedding generation is performed locally through Ollama.

The configuration is stored in `config/indexing.yaml` (see `config/indexing.yaml.example`):

```yaml
embedding:
  provider: ollama
  base_url: http://localhost:11434
  model: qwen3-embedding:4b
  dimensions: 2560
  batch_size: 16
  timeout: 120
```

The current embedding model is `qwen3-embedding:4b`, producing 2560-dimensional vectors.

Embedding generation uses configurable batch sizes and request timeouts.

The embedding service is shared across project runtimes.

Changing the embedding model or its dimensions requires index compatibility checks. Existing vector indexes must not be queried with embeddings from an incompatible model or dimension.

The indexing configuration uses the field name `dimensions`. Persisted index metadata uses `embedding_dimensions`. These names belong to separate configuration and metadata schemas and should not be casually changed.

## Storage

### Qdrant

Qdrant stores vector representations of code chunks.

The server connects to a standalone local Qdrant server (Docker, defined in `compose.yaml`) that is shared by all projects. Each project uses its own collision-resistant collection derived by `collection_name_for` from a sanitized project name and deterministic hash.

Because the server is a shared service, the MCP server, manual indexing and test processes can connect to the same Qdrant concurrently; there is no per-directory storage ownership constraint. Collection isolation and per-file replacement semantics remain the consistency boundaries.

Vector records use deterministic UUID5 identifiers derived from each chunk's `symbol_id`, so a chunk can be replaced predictably.

File replacement:

1. Upserts the new points.
2. Retrieves existing points for the same project and file.
3. Deletes obsolete point IDs.

This avoids leaving old chunks behind when a file's contents or structure changes.

### SQLite FTS5

SQLite stores lexical search records.

The lexical index supports exact terms and identifier-oriented searches that may not be well represented by semantic embeddings.

File replacement is performed inside a SQLite transaction.

The SQLite connection is configured with cross-thread access enabled and protected by its own re-entrant lock. Searches, counts, replacements, deletions and close operations use that lock.

### Cross-store consistency

Qdrant and SQLite do not share a transaction.

A failure between the two writes can leave them inconsistent. Recovery relies on the `file_state` table in `lexical.db`, which holds one content hash per indexed file:

1. Before touching either store, the file's hash is set to empty (pending).
2. Qdrant is written.
3. The SQLite edge, import and `edge_state` records commit in one transaction.
4. The SQLite chunk rows and the new content hash commit in one transaction. Deletion removes the rows and state together.

Because the hash commits last, any interruption leaves the file pending, so reconciliation reindexes it and a committed hash always implies consistent edge records.

`reconcile.reconcile_project`, used by startup and manual indexing, then:

- reindexes files whose hash differs from the source, including pending ones;
- compares each file's `(symbol_id, source)` multiset between Qdrant and SQLite and reindexes files that differ (vectors themselves are not verified);
- removes recorded or indexed files that are no longer source files;
- rebuilds the whole project only if total counts still disagree afterwards.

The watcher retries failed operations with bounded exponential backoff. After it gives up, the file stays pending (if a store write had started) and is repaired at the next reconciliation. A single file that fails during startup reconciliation still fails startup.

While the server runs, `registry.run_periodic_consistency_repair` re-submits every loaded project to the `BackgroundIndexer` on a fixed interval (`consistency.repair_interval_seconds` in `indexing.yaml`, default 300; 0 disables), so an interrupted update is repaired within one interval without a restart or a manual command. Reconciliation is hash-based, so an unchanged project costs only a comparison, and jobs already in flight are reused.

`index_status` reports counts, `counts_match` (vector and lexical counts plus the persisted metadata `chunk_count`), `metadata_matches`, `unsynced_files`, recent success/error metrics and watcher queue counts. It also reports `repair` hints: which store diverges (`vector`, `lexical`, `metadata`) and the minimal repair action — `reconcile` (hash-based `reindex_project`) for cross-store divergence, or `full` when the recorded state was cleared while store records remain, so reconciliation would trust the empty state. It does not run the full comparison; use `index_project --verify`.

The `reindex_project` MCP tool queues whole-project reconciliation (or a full rebuild, which first forgets the manifest, lexical rows and vector contents under the exclusive project lock) on the `BackgroundIndexer`. An in-flight or queued job for the project is reused. With `wait=true` it blocks until the job finishes or `timeout` seconds elapse and then reports counts, `counts_match` and the indexing metrics; with `wait=false`, or after a timeout, the job keeps running and `index_status` reports its progress.

## Hybrid retrieval

The retriever combines:

- Semantic vector search from Qdrant.
- Lexical search from SQLite FTS5.

Results are combined using Reciprocal Rank Fusion (RRF), currently with a ranking constant of `k = 60`.

`retrieval.lexical_weight` (default 1.0) scales the keyword contribution. A symbol whose name is the whole query keeps full weight, so lookups by name are not lost at low weights.

Test chunks are identified at query time from file-path conventions (`tests/`, `test_*.py`, `*_test.go`, `*.test.ts`, `Test*.java`) and test-style symbol names (`test_foo`, `TestFoo`), so no reindexing is needed. Their fusion contribution is demoted by a fixed factor (`TEST_DEMOTION = 0.5`) so implementations outrank tests for the same query, and `search_code` accepts `exclude_tests=True` to drop test chunks from the results entirely.

Identifier normalization improves matching for code-specific naming patterns.

`search_todos` (handler in `tools/search.py`) is a lexical-only companion to the hybrid tools: it scans the `source` column of the project's chunk records for `TODO`/`FIXME`/`HACK` markers (word-boundary, case-sensitive) or a caller-supplied regex, pre-filtered by escaped `LIKE` clauses in literal mode. Match lines are reported with absolute line numbers (chunk `start_line` plus the in-chunk offset), grouped by file and line, paged through the standard envelope with a `match_counts` summary. Only text inside indexed chunks is scanned.

The purpose of hybrid retrieval is to combine semantic relevance with exact lexical matches.

Search results are pointers to source code. Agents should inspect the underlying source before making changes.

## Code navigation

The navigation tools are a read-only query layer over a precomputed symbol-edge index, stored in the SQLite lexical store alongside the chunk records.

During indexing, `chunking/edges.py` extracts call, reference and import edges for each file and writes them with the file's lexical records. A per-file `edge_state` marker records that extraction ran, even when a file produced no edges, and whether the extraction captured call-site receivers (`symbol_edges.receiver`). Reconciliation backfills edges for indexed files that are missing the marker, or whose extraction predates the receiver column, by re-running extraction only, without re-embedding. Until that backfill runs, legacy rows keep NULL receivers and one-element `call_cycles` entries are kept conservatively.

Edge records carry a `src_symbol` column that attributes each call and reference site to its enclosing symbol (the smallest `code_chunks_fts` definition containing the line). Edits that invalidate the index mark the file for re-extraction alongside re-embedding.

The `navigation` module exposes thirteen thin queries over these records:

- `callers` / `references_in` — files and lines that call or reference a symbol, each attributed to the enclosing `src_symbol` when known.
- `callees` / `references_out` — the symbols a given file calls or references.
- `importers` / `importees` — the import relationship in either direction. Importer matching covers the file's dotted module forms (`pkg.mod` for `src/pkg/mod.py`) and `from <parent> import <name>` bindings paired on the final segment, so parent-package imports are not over-reported for a submodule.
- `trace_symbol` — a bounded multi-hop caller trace above a symbol. Each call site is attributed to the enclosing symbol using the `code_chunks_fts` line ranges (smallest containing definition); hops stop on cycles, missing callers or `max_depth`, and the result carries a `truncated` flag when a bound was hit.
- `explain_module` — a bounded per-module summary: its symbols, imports, importers and outgoing calls.
- `impact` — the transitive dependents of a symbol over attributed call edges: hop 1 is the direct callers, then their callers, up to `max_depth` (1–10). Returns each reached symbol with its depth and the files where it is defined; stops early on cycles or an empty frontier. Call edges are name-based, so a name defined in several files merges its same-named symbols and the result carries an `ambiguous` flag; an optional `symbol_id` anchors the query to one indexed definition (the result then carries `symbol_id` and its `file_path`).
- `entry_points` — code symbols (or files, when the index has no definitions) with no incoming call edges: code reachable only from outside the index. Documentation chunks (readme, api-spec, adr, guide, note) are excluded.
- `dead_code` — defined code symbols nothing in the project uses: no incoming call or reference edges and no import binding naming them. Symbols with an implicit role name-based edges cannot see are excluded (dunder methods, `main`, definitions in test files, documentation chunks, anonymous closures); underscore-prefixed helpers are included on purpose. Symbol-level only; attribution is name-based, so the result is a candidate list rather than proof of death.
- `hotspots` — symbols ranked by incoming call and reference edge counts (file-level edge totals when the index has no definitions).
- `call_cycles` — strongly connected components (iterative Tarjan) of the attributed call-edge graph: multi-member cycles plus self-recursion. Call edges are resolved against symbol definitions, so same-name collisions across files and same-name cross-module delegation do not fabricate cycles. File-level fallback when edges are unattributed.
- `graph_summary` — a bounded breadth-first expansion around one symbol over both incoming and outgoing call/reference edges (import edges carry no source-symbol attribution, so they cannot join a symbol BFS): the nodes and the edges between them, deduplicated and ordered deterministically. Node growth is capped at `limit` (bounded to 1000), edge growth at `edge_limit` (bounded to 2000) and the walk at `max_depth` (bounded to 10); `truncated` is true when a bound cut off reachable symbols and `edges_truncated` when the edge cap was the cut. `edge_type` restricts the walk to `call` or `reference` edges (default `all`: call + reference). The MCP handler defaults `edge_limit` to 50 and offers `nodes_only` to omit the edge list from the response.

These are best-effort heuristics: import-path matching and symbol resolution are approximate, so results are candidates for navigation rather than a proof of a call or reference relationship.

`navigate_traceback` (handler in `tools/graph.py`, core logic in `traceback_nav.py`) is stack-trace navigation over the same index. It parses Python traceback text (interpreter- or pytest-formatted, standard `File "...", line N` frames preferred with a pytest short-form fallback) into frames, relativises absolute frame paths against the project root so they match the indexed `file_path` values, and resolves each frame onto the smallest `code_chunks_fts` code definition containing its line (documentation kinds excluded). Every resolved symbol gets a bounded static caller trace from `trace_symbol` (cached per symbol name, `max_depth` 1–10) and the resolved symbols are ordered into the traceback's `call_chain` (outermost caller first, consecutive duplicates collapsed). Frames whose file is unindexed or whose line lies outside every definition are still reported with `indexed: false` / `symbol: null` so a traceback is never silently shortened; frames are capped at 100 with a `truncated` flag. Passing `test_file` chains with `get_test_failures`: the tests run, the traceback text of up to 10 failures (exact `failure_count` in `total_available`) is parsed and navigated, and `results` carries one paged entry per failing test. Everything is computed on demand; nothing is stored.

`data_flow` is not an edge query: `chunking/flow.py` re-parses the function's source with Tree-sitter and tracks parameter and local assignments to their uses, call-argument positions and returns, with a Python/TypeScript/Rust/Go/Java/Kotlin spec table. Nested function and class bodies are traversed with shadow-aware filtering (an occurrence inside a nested scope counts only when that scope does not define the same name), so closure reads of outer names are captured. For an explicitly requested variable, plain copies (`b = a`) are followed as aliases and a name not defined in the function body is traced as a best-effort dynamic-scope read; occurrences inside composite arguments carry a best-effort `composite_operator` descriptor. Cross-function propagation is resolved by `dataflow_trace`; everything is computed on demand, never stored in the index.

`dataflow_trace` extends that across call boundaries in `dataflow.py`: a bounded breadth-first search over `(symbol, variable)` states. For each call argument of the tracked variable the callee is resolved from the lexical index definitions (same-file definitions win; unchosen candidates are reported `ambiguous`), the argument is mapped onto the callee's parameters by keyword label first and argument position second, and the trace continues inside the callee. Variables embedded in composite arguments map to their argument (by position, or by keyword when labeled) and the step reports the combining `composite_operator` (the argument's node type when no single operator node is found), though the exact value depends on the operator; plain copies (`b = a`) inside a traced function are followed as aliases (`alias`), and a requested name not defined in a function body is traced there as a best-effort dynamic-scope read; unresolvable callees stop the trace as `unresolved`. `max_depth` (1–10) and the step `limit` (bounded to 500) bound the search, a seen-set of `(symbol_id, variable)` states prevents infinite mutual recursion, and the result carries a `truncated` flag when a bound cut off the trace. As with `data_flow`, everything is computed on demand and never stored in the index.

## Git intelligence

`git.py` implements the twelve git tools (`git_status`, `git_diff`, `git_log`, `git_blame`, `git_show`, `git_changed_files`, `git_commit_summary`, `git_branch_context`, `git_stage`, `git_commit`, `git_restore`, `git_checkout`) as subprocess calls to the system `git` binary, one function per tool taking the project root.

- Argument lists only — never a shell — and only a fixed allowlist of subcommands (`status`, `diff`, `log`, `blame`, `branch`, `for-each-ref`, `show`, `rev-parse`; write tools add `add`, `commit`, `switch` and `checkout`). There is no free-form git invocation path.
- The four write tools (`git_stage`, `git_commit`, `git_restore`, `git_checkout`) are off by default and enabled with `git.write.enabled: true` under the optional `git:` section of `indexing.yaml`; handlers refuse with an explanatory error while disabled. `commit` checks `git diff --cached --quiet` first and refuses when nothing is staged; `restore` discards worktree changes for the given paths with `git checkout -- <paths>`, leaving the index and untracked files untouched; `checkout` validates the ref (creating a branch skips validation) and leaves index reconciliation to the watcher, which sees the changed worktree files as filesystem events.
- Refs are validated with `git rev-parse --verify --quiet <ref>^{commit}` and file paths must be relative without `..`, keeping every invocation constrained to the project root.
- `git_diff` bounds the diff text to `max_chars` (default 50000) and reports `truncated` when the cap cuts the output short; `git_show` bounds file content the same way and reports binary blobs without content. Other git tools page their lists with `limit`/`offset` instead.
- Every run is bounded by a timeout (default 30 s, configurable via the optional `git:` section of `indexing.yaml`); exceeding it raises `GitError` rather than returning partial data, and result payloads carry `truncated` flags where bounded lists are sliced by their `limit` parameter.
- `git_status` parses `status --porcelain=v1 --branch`. Rename entries (`R  old -> new`, quoted when paths contain special characters) are split on the quoted separator and both sides are returned unquoted. Porcelain reports only the nonzero ahead/behind side of the branch header, so the handler confirms single-sided headers against the tracking refs. Untracked directories arrive as one porcelain entry, so `counts.untracked` counts directory entries, not every untracked file inside them.
- `find_symbol` escapes `%`, `_` and `\` in its LIKE patterns (with `ESCAPE '\'`) so a search name matches literally instead of acting as a wildcard, and the SQL fetches the window from row 0 so the caller's `offset` is applied exactly once by the pagination layer. Partial mode runs an index-backed prefix pass first (patterns without a leading wildcard seek the `(project, symbol_name)` and `(project, normalized_symbol)` indexes); a project with no prefix matches falls back to the substring search on all name columns, preserving compatibility.
- `impact` in `all_projects` mode accumulates every project's resolution error instead of letting one success hide another's failure. The `all_projects` aggregation surface is symmetrized across the navigation and symbol tools: `callers`, `references_in`, `callees`, `references_out`, `importers`, `importees`, `trace_symbol`, `explain_module` (per-project summaries under `modules`) and `get_symbol` (every project carrying the id under `matches`) all accept `all_projects` and tag each merged row with its `project`.
- The MCP handlers run the blocking calls via `asyncio.to_thread`, holding the application lock only for project resolution (see the lock-scope convention under Concurrency and locking).

`generate_conventional_commit_message` is a separate drafting tool (still read-only; it never commits) implemented in `commit_message.py`. It asks the Ollama chat model configured under the optional `commit_message:` section of `indexing.yaml` to read the diff and write a Conventional Commits message. When no model is configured, the model is unreachable, or the reply fails validation (allowed type, scope charset and subject length), it falls back to the deterministic heuristic in `git_changeset.commit_message` (type from what changed, scope from the common directory, description from the per-file actions). The result carries the `files` summary plus `fallback_reason` (null when the model drafted the message) and `model` (null when the heuristic ran). The prompt is bounded to `max_diff_chars` of diff (default 8000) and the HTTP request to `timeout` (default 60 s); it is a chat completion over the Ollama API, independent of the embedding service.
`review_changes` (handler in `tools/reports.py`, core logic in `change_review.py`) scopes a review after an edit. It lists the files changed between `base` and `head` (or the worktree), runs a `git diff -U0` and maps each hunk's new-side line ranges onto the indexed code definitions of the same file; every definition a changed line touches is digested with its `impact` walk (transitive dependents, name-based and ambiguous-aware) and its direct call sites collapsed to the calling files. Deleted files and files with no indexed definitions are listed without a digest. The report is bounded, not paged: `max_symbols` (1–100, default 20) caps the digested definitions with a `truncated` flag, `max_depth` (1–10) bounds the impact walk, and the file listing is capped at 200 entries. It composes `git.changed_files` and the `navigation` queries; nothing is stored and nothing is written.

`affected_tests` (handler in `tools/reports.py`, core logic in `change_review.py`) complements `review_changes` by mapping the same changeset matching (`_changed_definitions`, shared with `review`) to the test files that exercise it: for every touched changed symbol it follows incoming call edges transitively (the name-based `impact` walk), plus direct call and reference sites, and keeps the reached files matching the `is_test_chunk` test-file convention. Changed test files are always included; each entry reports `changed`, `exists` (present on disk, so deleted files are listed but not runnable) and the changed symbols reaching it. Coupling is name-based: import-only reach is not traced. With `run=true` the affected files run through the detected runner (`execution.run_tests` per file) in bounded concurrent batches (at most four at a time) under an overall wall-time budget (default 1800 s, overridable with `budget_s`), so the run phase cannot take up to `max_runs` times the per-file timeout; `max_runs` (1–50, default 10) bounds the runs with `runs_truncated` and files missing from disk or beyond the budget are skipped under `runs_skipped` (reasons `missing`, `max_runs`, `budget`). Unlike `review_changes`, the handler holds `state.lock` only for project resolution — the git/lexical mapping and the run phase run in worker threads so a long run phase cannot stall the app lock.

`generate_test_scaffold` (handler in `tools/reports.py`, core logic in `test_scaffold.py`) closes the fix loop by synthesizing a test scaffold for a symbol. It resolves the symbol's indexed definitions (flagging ambiguous same-name collisions), lists the test files that already reference it via call/reference edges and lexical hits under the `is_test_chunk` convention, and learns the project's test conventions from up to three readable test files on disk: for Python it detects the framework (`unittest` vs `pytest`) and the class-vs-function style; the module's dotted import path is derived by walking past `__init__.py` package directories. The target path reuses an existing test file for the module (`extend` mode) or mirrors the learned directory/naming pattern (`create` mode); go, rust, typescript/tsx, java and kotlin get language-appropriate skeleton templates with TODO markers. The tool is read-only — it writes nothing, so the caller places the scaffold with `write_file`.

## Test and build execution

`execution.py` implements six execution tools (`run_tests`, `run_test_for_file`, `run_build`, `run_check`, `get_test_failures`, `get_coverage`). They run the project's own toolchain as argument-list subprocesses in the package working directory (the project root, or a selected package directory for monorepos) — never a shell, and there is no free-form command path.

- `detect_runner` picks the runner from project-root manifests, in order: `Cargo.toml`, `go.mod`, Python project files (`pyproject.toml`, `setup.py`, … or any `.py` files), `package.json`, `pom.xml`, gradle files. When the root carries no manifest, immediate subdirectories are scanned (hidden and excluded dirs skipped, alphabetical order) and a single package found there becomes the runner with that directory as working directory; several candidates are ambiguous and raise an `ExecutionError` listing them. Every tool accepts `package_dir` (validated relative, the directory must carry a manifest) to run inside one package explicitly. Runner commands execute in `root/workdir`; root-relative `file_path` values are re-based to the working directory, npm scripts and the local prettier resolve inside it, and results report `workdir`.
- Per-runner commands: `cargo test`/`cargo check`, `go test -count 1`/`go build ./...`, `python -m pytest -q`/`python -m compileall` (using the project's `.venv/bin/python` when present, else `python3`/`python` from `PATH`), `npm test`/`npm run build`, `mvn -q test`/`mvn -q compile` (preferring `mvnw`), `gradle test`/`gradle assemble` (preferring `gradlew`).
- `run_tests` accepts an optional `test_name` name-substring filter passed to the runner's own selection syntax: pytest `-k`, cargo's filter argument, go `-run`, jest `-t` (`npm test --` passthrough); maven and gradle get wildcard `*name*` filters (combined with a `file_path` scope, maven uses `-Dtest=Class#*name*`). Filters are passed as separate argv elements, so no shell quoting is involved.
- `_run` launches with `start_new_session=True` and kills the entire process group on timeout, so child processes (jest workers, cargo children) cannot outlive the limit. The environment is normalised (`LC_ALL=C`, `NO_COLOR=1`, `CI=1`) for deterministic output.
- `get_test_failures` returns structured failure entries (test name, file, line, type, message). pytest failures come from `--junitxml` written to a temp file, go from `go test -json`; cargo, jest, surefire and gradle are parsed from text output (best effort). The surefire parser handles both legacy indented and modern `[ERROR]`-prefixed Maven output. Details are capped at 2 000 chars and the failure list at 100 entries.
- `get_coverage` (pytest projects only, requires the `coverage` package) runs the suite under `coverage run` with source directories discovered from the project root, then `coverage json` to a temp file; per-file entries are bounded to 200 files and 50 uncovered line numbers.
- `run_check` runs read-only lint/format checks per runner as fixed command templates: Python via `ruff check`/`ruff format --check` (a probe raises a clear error when `ruff` is not installed in the project environment), Rust via `cargo clippy` (skipped with a reason when clippy is not installed) and `cargo fmt -- --check`, Go via `go vet ./...` and `gofmt -l .` (listed files fail the format check although gofmt exits zero), and npm via the package's `lint` script and the local `prettier --check .` binary (unavailable checks are reported as skipped with reasons; a plan with nothing runnable raises). `mode` selects `lint`, `format` or `all` (default); each check runs as a separate bounded subprocess under the same timeout, per-check output is capped like every other execution tool, and the aggregate `success` is the conjunction of all non-skipped checks. Maven and gradle have no defined checks and raise `ExecutionError`.
- Limits come from the optional `execution:` section of `indexing.yaml` (only `timeout`, default 600 s); runner stdout/stderr are capped per stream at `MAX_OUTPUT_CHARS` (100 000 characters), keeping head and tail with a truncation marker between them, and `truncated` is set when the cap cut the output.
- The MCP handlers run the blocking calls via `asyncio.to_thread`, holding the application lock only for project resolution (see the lock-scope convention under Concurrency and locking).

## Database intelligence

`database.py` implements seven read-only SQLite tools (`db_list_databases`, `db_inspect_schema`, `db_relationships`, `db_migrations`, `db_search_sql`, `db_query`, `db_explain`) over database files discovered inside the project root.

- Discovery accepts `.db`, `.sqlite`, `.sqlite3` and `.db3` files that carry the SQLite magic header, pruning the excluded directories and the project's index directory; results are capped and sorted. A `database` argument selects one discovered relative path; with several databases and no argument, the ambiguity is reported with the candidates. The index's own `lexical.db` (outside the root, so not found by the walk) is appended as a synthetic entry — `path` `lexical.db`, `index_store: true` — matched by that synthetic name, making the server's lexical store inspectable and queryable like any other database.
- Read-only enforcement is twofold: connections open with a `mode=ro` URI (SQLite refuses writes), and caller SQL must be a single statement starting with an allowlisted keyword (SELECT, WITH, PRAGMA, EXPLAIN) after comments and a trailing semicolon are stripped.
- Query execution runs under a `set_progress_handler` deadline (default 30 s, configurable via the optional `database:` section of `indexing.yaml`); exceeding it raises `DatabaseError` rather than returning partial data. `db_query` fetches `max_rows + 1` rows to compute an exact `truncated` flag (default 200, hard cap 1000).
- Schema inspection reports tables with columns, indexes and primary keys plus views, capped at 200 tables and 200 views; relationships are the `PRAGMA foreign_key_list` edges, capped at 500.
- Migration detection is convention-based (files under `migrations`/`migration`/`alembic` directories, Flyway `V<n>__*.sql`, numbered `NNN_name.sql`, golang-migrate `*.up.sql`/`*.down.sql` pairs) with a best-effort framework label; it is a listing heuristic, not a parsed migration graph.
- `db_search_sql` scans `.sql` files and migration scripts, strips `--`/`/* */` comments with a string-aware scanner, splits statements on `;` and matches them literally (case-insensitive) or as a regular expression; statement text is capped at 1 000 characters and scans at 2 000 files.
- All list results carry explicit caps with `truncated` flags, and the paged handlers follow the standard pagination envelope. The MCP handlers run the blocking calls via `asyncio.to_thread`, matching the git tool conventions.

## File write tools

`write_file`, `delete_file` and `append_file` (`filesystem_tools.*` plus the handlers in `tools/filesystem.py`) are the server's write tools, all with the same root-constrained path resolution as the read-only filesystem tools.

`write_file` creates or replaces a text file. An existing file refuses the write unless `overwrite` is set; parent directories are created; empty content truncates. `delete_file` removes one file or symlink and refuses directories. `append_file` appends text to an existing file, with an optional `anchor` verified against the current end of the file (trailing newlines on both sides ignored), which makes chunked file construction order-verifiable; `newline` (default true) writes a separator newline when the file does not already end with one.

After a successful write, the handler reindexes the file through the shared `index_file` pipeline when `discover_file` considers it indexable (extension, size, excluded directories, git ignore). After a successful delete it calls the shared `remove_file`, which is idempotent, so a file that was never indexed is a safe no-op. Both hold `project_lock` shared and commit under the runtime's `index_lock`, on a worker thread. When a whole-project writer holds the lock exclusively, the handler blocks up to `timeout` seconds (default 30) for it to release — `project_lock` supports this bounded wait by polling the `flock` — so the write is normally indexed before the tool responds; `wait=False` skips the wait. If the lock is still held when the deadline passes, the write or delete succeeds anyway and the response reports `reindexed: false` / `deindexed: false` with a deferral note, leaving the file to the next reconciliation or the watcher. This mirrors the watcher's single-file update semantics.

## Agent memory

`memory_add`, `memory_update`, `memory_list`, `memory_search` and `memory_remove` (handlers in `tools/memory.py`, store in `storage/memory.py`) give each project a small scratchpad of facts and progress notes so multi-session work can resume state without a separate harness store.

Notes live in `memory.db` inside the project's index directory, opened during project initialization and closed with the runtime. They are separate from the lexical index: never parsed, embedded or reconciled with Qdrant, so memory writes do not take `project_lock` and never affect retrieval. The store serializes access with its own re-entrant lock; concurrent writers from other processes rely on SQLite's file locking with a 30-second busy timeout, as in the lexical store.

Kinds are `fact`, `progress`, `decision` and `note` (the default). Content is capped at 8000 characters, and after each insert the oldest notes beyond 1000 per project are pruned in the same transaction, so the scratchpad stays small. Listing and search are paged with the standard envelope and exact `total_available`; search is a case-insensitive literal substring match with LIKE wildcards escaped. `memory_update` replaces one note's content in place (same validation as insert, `updated_at` refreshed), keeping its `id` and position so correcting a note never churns ids or order; it errors when no note carries the given `id`.

Because a rename is treated as removal of the old project name plus addition of the new one, `_reset_generated_index` also removes the `memory.db` artifacts, so a rename starts the scratchpad fresh. Disabling or removing a project retains the notes with its other index files; removing a project deletes only the Qdrant collection.

## MCP resources and prompts

`tools/resources.py` registers MCP resources and one prompt so documentation context is reachable without search. The `ci://projects` template (a bare URI, with an optional `{?project}` query variable — the SDK injects `Context` only into template resources) lists the loaded projects. `ci://docs/{project}` returns a Markdown index built from the lexical store's `code_chunks` (grouped per file by documentation kind, with each ADR's MADR status extracted from its Status chunk), and `ci://docs/{project}/{+path}` returns one file's full content assembled from its chunks, capped at 50 000 characters. The `{+path}` reserved-expansion variable carries multi-segment project-relative paths; the SDK's path-security policy rejects traversal and absolute paths in extracted parameters. Unknown projects and unindexed paths raise `ResourceError` with the available options. The `project_task(project, task)` prompt embeds the resource URIs and a grounding checklist (docs index, related ADRs, repository conventions) into a task message.

## MCP tool results

Every MCP tool handler lives in `code_intelligence/tools/` (one module per domain: search, docs, adr, symbols, filesystem, git, database, diagnostics, graph, flow, reports, memory) and is annotated `-> str`, returning a JSON string built by `json_result`. All 86 tools are registered as **unstructured** tools: `@mcp.tool(structured_output=False)`.

This is deliberate, and it removes a redundant double copy on the wire. The `mcp` SDK's `func_metadata` auto-detects structured output from the `-> str` return annotation: it synthesises a `{"result": str}` output model, so `convert_result` would validate the string against that model and emit it in *both* `content` (a `TextContent` holding the JSON string) and `structuredContent` (the same string nested under `result`) — plus an `outputSchema` that only ever wrapped a string. Passing `structured_output=False` makes `func_metadata` return a `FuncMetadata` with no `output_model`/`output_schema`, so `convert_result` returns `CallToolResult(content=...)` only — no `structuredContent` key and no advertised `outputSchema`. The JSON payload clients read in `content` is unchanged; only the redundant structured echo and the meaningless output schema are dropped.

Note: returning a `dict`/`TypedDict` from the handlers would *not* fix the double copy — it still populates both `content` and `structuredContent`. `structured_output=False` is the SDK's intended single-copy lever for string-returning tools.

**Pagination.** List-returning tools share one envelope built by `pagination.py`. `clamp` bounds `limit` to `[1, DEFAULT_CAP]` (default cap 1000) and `offset` to a non-negative value; `paginate` slices a materialised list into a `Page`, and `envelope` turns that into the response fields: `count` (length of the returned page, kept for backward compatibility), `offset`, `total_available` (total items before slicing) and `truncated` (true when more items exist beyond the returned page). Every list handler — search, code navigation, git, execution, filesystem and diagnostics — returns this shape, so callers page inside the tool with `limit`/`offset` instead of the harness spilling a large result to a cache file. Two shared helpers apply it uniformly to the single-project execution and filesystem paths (`_execution_call_paged`, `_filesystem_call_paged`); the `all_projects` variants flatten the per-project results (each item tagged with its `project`) and report the summed `total_available`.

## Runtime diagnostics

`diagnostics.py` implements the six service-level tools (`get_service_status`, `get_recent_logs`, `search_logs`, `get_application_errors`, `inspect_process`, `get_system_resources`). They introspect the running server rather than a project, so they take no `project` argument.

- Log capture is a `logging.Handler` (`RingBufferLogHandler`) attached to the `"code-intelligence"` named logger during application startup and detached at shutdown. It holds a bounded FIFO of `LogEntry` records under its own lock, truncates messages to `max_message_chars`, and only records at or above `capture_level`. No call-site logging changes are required.
- `ToolDispatchLogger` (`tool_logging.py`) is an SDK `ServerMiddleware` registered on the `MCPServer`. For every `tools/call` dispatch it logs one INFO line — `tool_dispatch tool=<name> project=<name|-> duration_ms=<float> response_bytes=<int> ok=<bool>` — on the `"code-intelligence"` logger, so the ring buffer above picks it up without further wiring. `ok` reflects a handler exception (re-raised unchanged) or `CallToolResult.is_error`; `response_bytes` is the JSON-serialized result length (0 when serialization fails). Non-tool requests bypass it. Note: the MCP SDK can convert an unexpected handler crash into a generic `Error executing tool <name>` result without the middleware observing `is_error`, so the `register` wrapper in `tools/_shared.py` additionally logs a `tool_failure` WARNING with the full traceback before re-raising; check `get_recent_logs`/`get_application_errors` when a tool returns that generic message.
- `filter_entries` is a single predicate pipeline (level, logger substring, time window, substring or regular-expression query) shared by `get_recent_logs` and `search_logs`; invalid regular expressions raise `DiagnosticsError`, which the MCP handlers return as a structured error.
- `application_errors` reuses the same buffer and deduplicates by message with a count, most-recently-seen first, bounded by an explicit limit.
- `process_info` and `system_resources` read `/proc/self` and `/proc` (status, stat, meminfo, loadavg, cpu times; disk usage via `shutil.disk_usage` on each project's index directory). They are Linux-only by design; other platforms receive a clear error rather than partial data.
- `dependency_status` performs bounded HTTP probes of the configured Ollama and Qdrant endpoints and reports reachability plus a short detail field on success or failure.
- Limits come from the optional `diagnostics:` section of `indexing.yaml` (`max_log_entries` default 500, `max_log_message_chars` default 1000, `capture_level` default `DEBUG`). Every tool output is bounded with explicit `truncated` flags.

## Incremental indexing

Incremental indexing avoids reprocessing unchanged files. The reconciliation steps are described under cross-store consistency. The shared `index_file` and `remove_file` functions perform all single-file updates.

### Metadata

Index metadata records:

- Project name.
- Embedding model.
- Embedding dimensions.
- Chunk count.

The embedding dimension field is named:

```text
embedding_dimensions
```

### Manifest

`file_manifest.json` maps relative paths to content hashes. It is written at the end of reconciliation; `file_state` is newer and takes precedence. Indexes that predate `file_state` are adopted from the manifest without re-embedding, unless both stores are empty.

Older code does not maintain `file_state`. After downgrading and upgrading again, run `index_project --full`.

Changes to the manifest or state format must preserve compatibility or include an explicit migration.

## Filesystem watcher

The watcher uses watchdog to observe source directories.

The watchdog observer runs on its own thread.

Its event handlers enqueue events for processing. They do not parse or index files directly.

Directory create, move and delete events are queued too; a worker expands them into the files that need updating. The same expansion runs for the project root when a watch is added, covering changes made between startup reconciliation and watching. Unchanged content is skipped.

Events under an excluded directory are dropped at enqueue time unless index records still exist under that excluded prefix; those records (for example after an `excluded_dirs` change) keep receiving events so they can be reconciled away. This keeps the server's own writes under its index directory (Qdrant storage churn) and trees like `.venv` from flooding the pending queue and delaying real file events.

The asynchronous watcher loop debounces events and dispatches a bounded number of jobs to a worker pool (four workers by default). A per-file lock prevents two in-process jobs from replacing the same file concurrently. Parsing and embedding can overlap across files; a per-project index lock serializes the Qdrant/SQLite commit pair and hybrid searches. Independent projects can therefore make progress concurrently without exposing the normal cross-store commit window to hybrid search.

### Parser thread affinity

The current Tree-sitter language-pack build has thread-affine native `Pack` objects. `parsing.get_language_parser` therefore stores a `Pack` and its parser cache in `threading.local()`. Each indexing worker lazily creates and uses its own native parser objects; no parser or language-pack instance is passed between threads.

The worker pool is bounded to avoid an unbounded backlog of executor jobs. Failed jobs are logged and retried with bounded exponential backoff. Watcher metrics expose pending events and in-flight files.

### Concurrency and locking

The application lock protects project runtime registration and query/lifecycle operations. The watcher only holds it briefly to resolve a runtime. SQLite serializes access to each lexical database with its own lock. Per-file watcher locks prevent overlapping same-file replacements in this process.

**Lock-scope convention for MCP handlers.** Handlers hold the application lock only long enough to resolve the project runtime and validate arguments. All long-blocking work — subprocess execution, git calls, store scans, graph walks, hybrid retrieval, LLM calls, file reads and parsing — runs afterwards via `asyncio.to_thread`, outside the lock. The shared dispatch helpers (`dispatch._execution_call`, `_execution_call_paged`, `_filesystem_call`, `_filesystem_call_paged`) and every tool handler follow this pattern. New handlers must do the same, so one long tool call cannot block unrelated requests or the watcher's event queue.

Across processes, `locking.project_lock` takes an `flock` on `<index_path>/index.lock`:

- Reconciliation, `--full` and `--verify` hold it exclusively for the whole run, including embedding.
- Each watcher file update holds it shared. If it is busy, the event is requeued without consuming a retry or blocking a worker.
- In addition, `CodeVectorStore` holds an exclusive per-file `flock` under `<index_path>/locks/` for its `replace_file` and `delete_file` sequences (via `locking.file_lock`). Since shared project-lock holders (for example a watcher update and a manual incremental run) can overlap on the same file, the store itself serializes concurrent replacement of the *same* file across processes. The per-file lock lives in its own file, so it never conflicts with a shared `index.lock` hold, and writers of different files do not block each other.

The lock coordinates writers only. Searches in the server can see a manual run's intermediate state. It does not cover configuration-driven removal of a project's collection, so do not remove, rename or repoint a project while indexing it manually. `flock` requires Linux and a local filesystem, and does not prioritize a waiting exclusive holder over new shared ones.

## Operational constraints

### Manual indexing

Manual indexing shares the Qdrant server and index directory with the MCP service and may run alongside it (see concurrency and locking).

The service currently runs as a systemd user service named:

```text
code-intelligence.service
```

### Standalone Qdrant

The Qdrant server runs locally in Docker via `compose.yaml`:

```bash
docker compose up -d qdrant
```

- Image: `qdrant/qdrant:v1.20.4`.
- Port: `127.0.0.1:6333` (localhost only).
- Storage: `./data/qdrant` (mounted at `/qdrant/storage`).
- Connection settings: the `qdrant` block in `config/indexing.yaml`.

Each project owns one collision-resistant collection derived from its name. Disabling retains the collection for later re-enabling. Removing a project deletes its collection. Changing the index path deletes and recreates the collection before reindexing; changing the source root reconciles against the existing manifest.

## Future architecture

The intended long-term capability is a local code intelligence platform that supports a complete coding-agent feedback loop:

```text
Understand
    |
    v
Plan
    |
    v
Implement
    |
    v
Verify
    |
    v
Review
    |
    v
Learn
```

Potential additions include:

- Deeper call-graph and data-flow analysis: cross-function propagation exists (`dataflow_trace`), and aliasing, dynamic scoping and composite-argument operators are modeled best-effort, but operator semantics are reported as descriptors rather than evaluated.

The initial approach is to keep these capabilities as modular tools in one MCP server.

Separate services should be introduced only when security boundaries, resource requirements or independent lifecycle management justify the added complexity.

## Retrieval evaluation

An offline retrieval regression test now exercises a representative mini-corpus through the real SQLite lexical index and hybrid RRF ranker. Its semantic candidates are deterministic fixtures, so the test does not require Ollama or a live Qdrant server. It measures hybrid ranking behaviour, not the embedding model's real semantic quality.

`evaluate_retrieval` measures recall@1/5/10 and MRR for a question set, in lexical, semantic or hybrid mode. `evaluation/code_intelligence.json` holds 20 natural-language questions about this repository; a test checks that the expected symbols still exist.

Lexical-only baseline on this repository (December 2026): recall@1 0.20, recall@5 0.45, recall@10 0.60, MRR@10 0.29. Semantic and hybrid results with the configured embedding model have not been recorded yet. Questions and results for other indexed repositories stay in the untracked `evaluation/local/`; do not copy them into tracked files. The questions were written with knowledge of the code, so treat these numbers as a rough baseline.

`generate_questions` drafts per-project sets from the lexical index with a local Ollama chat model; the sampled symbol is the expected answer.

When `question_generation` is configured, `question_maintainer` runs `update_question_set` on a daemon thread with its own SQLite connection, so indexing, search and shutdown do not wait for it. Generated cases carry a hash of their symbol's source, which is how expiry is detected.

Re-run it when changing chunking, embedding models, search parameters, identifier normalization, ranking or filtering.

The evaluation suite should make it possible to distinguish genuine retrieval improvements from changes that merely alter search results.

## Known limitations

- **No authentication.** The MCP server binds `127.0.0.1` by default
  and exposes write tools; a non-loopback `server.host` in
  `config/indexing.yaml` is an explicit opt-in for trusted networks
  only. Malformed `server:` settings fall back to the loopback
  defaults.
- **Subprocess output is buffered before capping.** `execution._run`
  uses `communicate()` and `git._run_git` uses `capture_output=True`,
  so a flooded test or git output can consume memory before
  `MAX_OUTPUT_CHARS` applies. Streaming with a per-stream cap is the
  intended fix.
- **User-supplied regex is unbounded.** `search_todos`, `search_text`,
  `db_search_sql` and `search_logs` compile caller patterns without
  length, complexity or timeout checks; `search_todos` runs under
  `runtime.index_lock`, so a catastrophic pattern can block indexing.
- **Oversized modules.** `tools/graph.py` holds 17 navigation tools
  in one file; splitting it by domain is deferred until after
  characterization tests.
- **No type-check gate.** Ruff (lint + format) runs in CI, but there
  is no mypy/pyright gate, and dependencies in `pyproject.toml` are
  unpinned with no lockfile.
