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

During shutdown, background tasks and the watcher are stopped before the underlying stores are closed.

## Project configuration

Projects are defined in `config/projects.yaml`.

A project configuration includes:

- Project name.
- Source root.
- Informational language list.
- Index path.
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

A maximum file-size limit prevents unexpectedly large files from being indexed.

## Chunking and parsing

The chunking layer extracts useful code units from source files.

Python uses AST-based extraction for structures such as:

- Functions.
- Classes.
- Lambdas and closures.
- Class context.

Other supported languages use the configured Tree-sitter grammars and parsing infrastructure.

Chunks retain source-location and project metadata so retrieval results can point back to the original source.

The goal is to return useful code units rather than arbitrary fixed-size text fragments.

## Embeddings

Embedding generation is performed locally through Ollama.

The current configuration is stored in `config/indexing.yaml`:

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

Vector records use deterministic UUID5 identifiers so a chunk can be replaced predictably.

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

The indexing pipeline updates both stores, but a failure between those updates can leave them temporarily inconsistent.

The watcher retries failed indexing operations with bounded exponential backoff. The manifest is only committed during successful startup reconciliation; watcher updates therefore remain detectable as changed files on the next startup. Startup compares Qdrant and SQLite chunk counts. If they disagree, it clears that project's records in both stores and reindexes the discovered source files.

Index status reports vector and lexical counts, a `counts_match` flag, recent success/error metrics, and watcher queue/in-flight counts. Equal counts are a useful consistency signal, not proof that every individual record is identical.

## Hybrid retrieval

The retriever combines:

- Semantic vector search from Qdrant.
- Lexical search from SQLite FTS5.

Results are combined using Reciprocal Rank Fusion (RRF), currently with a ranking constant of `k = 60`.

Identifier normalization improves matching for code-specific naming patterns.

The purpose of hybrid retrieval is to combine semantic relevance with exact lexical matches.

Search results are pointers to source code. Agents should inspect the underlying source before making changes.

## Incremental indexing

Incremental indexing avoids reprocessing every file on every startup.

The indexer:

1. Discovers current source files.
2. Loads the previous file manifest.
3. Compares current files with recorded metadata.
4. Identifies changed, unchanged and removed files.
5. Removes deleted files from both indexes.
6. Reindexes changed files.
7. Saves updated index metadata and manifest.

Unchanged files should not be re-embedded.

The shared single-file indexing function is responsible for extracting chunks, embedding them and updating both stores.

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

The manifest tracks indexed files and the information needed to determine whether their contents have changed.

Changes to the manifest format must preserve compatibility or include an explicit migration.

## Filesystem watcher

The watcher uses watchdog to observe source directories.

The watchdog observer runs on its own thread.

Its event handlers enqueue events for processing. They do not parse or index files directly.

The asynchronous watcher loop debounces events and dispatches a bounded number of jobs to a worker pool (four workers by default). A per-file lock prevents two in-process jobs from replacing the same file concurrently. Parsing and embedding can overlap across files; a per-project index lock serializes the Qdrant/SQLite commit pair and hybrid searches. Independent projects can therefore make progress concurrently without exposing the normal cross-store commit window to hybrid search.

### Parser thread affinity

The current Tree-sitter language-pack build has thread-affine native `Pack` objects. `parsing.get_language_parser` therefore stores a `Pack` and its parser cache in `threading.local()`. Each indexing worker lazily creates and uses its own native parser objects; no parser or language-pack instance is passed between threads.

The worker pool is bounded to avoid an unbounded backlog of executor jobs. Failed jobs are logged and retried with bounded exponential backoff. Watcher metrics expose pending events and in-flight files.

### Concurrency and locking

The application lock protects project runtime registration and query/lifecycle operations. The watcher only holds it briefly to resolve a runtime. SQLite serializes access to each lexical database with its own lock. Per-file watcher locks prevent overlapping same-file replacements in this process.

Qdrant and SQLite still do not share an atomic transaction. If a write fails between stores, the watcher retries; startup count reconciliation provides a broader recovery path. Do not run a separate manual indexer against the same files while the watcher is replacing them: the per-file locks are process-local and do not coordinate separate processes.

## Operational constraints

### Manual indexing

Manual indexing connects to the same standalone Qdrant server as the MCP server, so it can run while the MCP service is running.

Avoid running a full reindex of a project at the same time the watcher is indexing the same files, because file replacement is an upsert-then-delete sequence.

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

- Code navigation and call-graph tools.
- Test and build execution.
- Git history and change analysis.
- Local documentation retrieval.
- Runtime diagnostics.
- Database schema and query intelligence.

The initial approach is to keep these capabilities as modular tools in one MCP server.

Separate services should be introduced only when security boundaries, resource requirements or independent lifecycle management justify the added complexity.

## Retrieval evaluation

An offline retrieval regression test now exercises a representative mini-corpus through the real SQLite lexical index and hybrid RRF ranker. Its semantic candidates are deterministic fixtures, so the test does not require Ollama or a live Qdrant server. It measures hybrid ranking behaviour, not the embedding model's real semantic quality.

The next evaluation step is to add cases from the actual indexed repositories and an optional live benchmark that uses the configured embedding model and Qdrant. The suite should contain representative questions with expected relevant files or symbols and measure recall@k and MRR when changing:

- Chunking strategies.
- Embedding models.
- Search parameters.
- Identifier normalization.
- Hybrid ranking.
- Metadata and filtering.

The evaluation suite should make it possible to distinguish genuine retrieval improvements from changes that merely alter search results.
