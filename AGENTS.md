# AGENTS.md

## Purpose

This repository implements a local code intelligence MCP server.

The server indexes multiple source repositories and exposes search and code-inspection tools to coding agents.

When working in this repository, preserve the existing architecture and its operational constraints.

## Working principles

1. Read the relevant source files before making changes.
2. Do not assume APIs, data structures or function signatures. Inspect their implementations and callers.
3. Make the smallest change that correctly solves the task.
4. Follow existing naming, typing, error-handling and logging conventions.
5. Avoid new dependencies and abstractions unless they are necessary.
6. Do not silently change index formats, metadata schemas or configuration formats.
7. When asked to implement something, make the changes rather than only describing them.
8. Review the final diff for duplicated, unfinished or conflicting code.
9. Run relevant tests and checks after making changes.
10. Report what changed and what was actually verified.

## Finding and reading code

Use the code intelligence MCP tools when they are available:

- Use `search_code` to find code by meaning.
- Use `find_symbol` when the symbol name is known.
- Use `get_symbol` to inspect a symbol's implementation.
- Use `get_file_structure` to understand a file's layout.
- Use `index_status` to check whether project indexes are healthy.

If search results are missing, stale or insufficient, use `rg`, `fd` or direct file inspection.

Always inspect the actual source before editing it.

## Architecture constraints

### One shared MCP server

The intended architecture is one MCP server hosting multiple project runtimes.

Each project runtime owns its own:

- Project root.
- Index directory.
- Qdrant collection.
- SQLite lexical store.
- Hybrid retriever.

Shared services, such as the embedding model, should be reused where appropriate.

Do not create a separate MCP server or duplicate shared infrastructure without a clear architectural reason.

### Qdrant standalone server

Qdrant runs as a standalone local server (Docker, see `compose.yaml`) shared by all projects.

Each project uses its own collision-resistant Qdrant collection derived by `collection_name_for` (sanitized project name plus a deterministic hash).

Multiple processes (the MCP server, manual indexing, migrations) may connect to the same Qdrant server concurrently; there is no embedded-storage ownership constraint.

Because file replacement performs upsert-then-delete, every index writer must hold `locking.project_lock`: exclusive for whole-project work, shared for single-file updates. The lock is not re-entrant.

Do not move back to embedded storage without also changing the storage lifecycle management.

### Watcher and parser thread affinity

The filesystem observer runs on its own thread.

Its event handler must enqueue filesystem events rather than perform parsing or indexing directly.

The asynchronous watcher loop debounces events and dispatches a bounded number of file-indexing jobs to a worker pool.

`parsing.get_language_parser` uses thread-local Tree-sitter `Pack` and `Parser` instances. Each worker must create and use its own parser objects; never pass a native parser or language-pack instance between threads.

Keep the worker pool bounded and preserve per-file serialization so two jobs in this process cannot replace the same file concurrently. File parsing and embedding may overlap across workers; the project's `index_lock` serializes the Qdrant/SQLite commit pair and hybrid reads. Correctness and parser safety take priority over throughput.

### Shared runtime stores

Watcher indexing must reuse the existing project's `CodeVectorStore` and `LexicalStore` instances.

Do not open a second Qdrant client for an already-open project collection.

Use the existing application locking conventions when accessing shared runtime state or stores.

### Project registration

Project configuration is read from `config/projects.yaml` and periodically reconciled.

New enabled projects are initialized using the shared embedding service and registered in the application state. Disabled projects are unloaded while their indexes are retained for later re-enabling. Removed projects have their Qdrant collection deleted; generated local lexical/index files are retained rather than deleting arbitrary configured paths. Root changes trigger index reconciliation. Index-path changes discard the project's Qdrant collection and rebuild against the new index path. A rename is treated as removal of the old project name plus addition of the new name.

The watcher must be registered for a newly initialized project.

When modifying project registration, preserve the initialization sequence:

1. Validate the project configuration and source directory.
2. Prepare its index directory.
3. Validate existing index metadata.
4. Open its vector and lexical stores.
5. Create its retriever and runtime.
6. Reconcile the existing index against discovered files.
7. Register the runtime.
8. Register the filesystem watcher.

Project removal, disabling, renaming and path-change handling are implemented by the configuration reconciler. Preserve their cleanup and reinitialization semantics when changing project registration.

## Indexing and data integrity

### Single-file indexing

Use the shared `index_file` and `remove_file` functions for single-file updates, and `reconcile_project` for whole-project indexing.

Avoid implementing separate indexing logic in the watcher, startup initialization or other callers.

The indexing pipeline should continue to:

1. Read the source file.
2. Extract chunks.
3. Generate embeddings.
4. Replace the file's vector records.
5. Replace the file's lexical records.

### Incremental indexing

Preserve incremental indexing behaviour.

Unchanged files should not be re-embedded unnecessarily.

Changed files should have their previous records replaced.

Deleted files must be removed from both the vector and lexical indexes.

File identity and replacement behaviour must remain consistent across both stores.

### Vector and lexical consistency

Qdrant and SQLite are separate storage systems.

Updates are not automatically one atomic transaction across both stores.

When changing indexing logic:

- Consider failure between vector and lexical updates.
- Avoid leaving stale records when replacing or deleting files.
- Preserve the existing file-level replacement APIs.
- Add tests for changed and deleted files.
- Ensure index status reports meaningful counts and flags vector/lexical count mismatches.
- Keep the order: mark the file pending in `file_state`, write Qdrant, then commit the SQLite edge records and, last, the chunk rows and hash together.
- Reconciliation must repair files that differ between the stores, and rebuild the project if chunk counts still disagree.

Do not claim that cross-store updates are transactionally atomic.

### Metadata and manifests

Preserve the existing metadata schema.

The embedding dimension field is named `embedding_dimensions`.

Do not rename it to `dimensions` without updating every reader, writer and existing index migration path.

Manifest comparison currently returns changed files keyed by relative path. Inspect the actual return type before modifying callers.

When changing metadata or manifest formats, provide a deliberate migration or compatibility strategy.

### Index paths

Each project must retain its own index directory.

Do not accidentally share an index directory between projects.

Do not delete or rebuild an existing index unless the task explicitly requires it.

## File discovery and chunking

File discovery must continue to respect the configured supported file extensions, excluded directories and — when the root is inside a git repository — git's ignore rules (untracked ignored files skipped, tracked files always indexed, non-repository roots fall back to excluded-dirs filtering only).

Avoid indexing generated or dependency directories such as:

- `.git`
- `.gradle`
- `.idea`
- `.venv`
- `__pycache__`
- `build`
- `dist`
- `eval`
- `evaluation`
- `node_modules`
- `target`
- `vendor`

Preserve the existing maximum file-size guard.

When adding language support:

1. Add or update the extension mapping.
2. Confirm the parser grammar is available.
3. Add or update chunk extraction.
4. Add representative tests.
5. Verify that indexing and retrieval work for the new language.

Do not assume that adding a language to the parser support automatically enables indexing; the extension mapping must list it.

## MCP tools

MCP handlers should remain focused on their specific responsibilities.

When adding tools:

- Reuse the existing project runtime and retriever.
- Validate project names and input arguments.
- Return useful, bounded results.
- Avoid exposing internal storage implementation details unnecessarily.
- Preserve read-only behaviour for search and inspection tools.
- Do not add arbitrary shell execution to the MCP interface.

Tools that execute tests, builds or other commands require particular care. Consider process isolation, command restrictions, timeouts and output limits before implementing them.

## Security and local operation

This is a local development service.

Do not expose it publicly or weaken network restrictions as a shortcut.

Do not add unrestricted filesystem access, arbitrary command execution or destructive operations without explicit requirements and appropriate safeguards.

Keep project access constrained to configured project roots.

Do not log secrets, credentials or sensitive environment values.

## Testing and verification

After relevant changes, run:

```bash
.venv/bin/python -m compileall -q src
.venv/bin/pytest -q
```

Run narrower tests during development where appropriate, but run the full suite before considering a substantial change complete.

For indexing changes, verify as applicable:

- Initial indexing.
- No-change incremental indexing.
- Changed-file replacement.
- Deleted-file removal.
- Vector and lexical count consistency.
- MCP `index_status`.

For watcher changes, verify as applicable:

- File creation.
- File modification.
- File deletion.
- Unsupported file extensions.
- Excluded directories.
- Clean service shutdown.

Do not report a test as passing unless it was actually run.

Never add `evaluation/local/` to version control, or copy its questions, file names or results into tracked files.

## Documentation

Keep `README.md` focused on user-facing information:

- Project purpose and features.
- Requirements and installation.
- Configuration.
- MCP connection.
- Available tools.
- Development and operation.

Keep implementation-specific architecture details in `docs/architecture.md`.

Keep this file focused on instructions that affect how an agent should work in the repository.

Update documentation when behaviour, configuration or architecture changes.

## Commit messages

Use Conventional Commits: `type(scope): description`, type in
feat/fix/docs/refactor/perf/test/build/chore/ci/revert. Subject at most 72
characters and at least 15; body lines at most 100. Write real newlines,
never literal `\n` sequences (pass the message with `git commit -F file` or
multi-line quoting rather than single-line escaping). Keep the body to the
reason and the notable consequences, not a restatement of the diff.

A tracked hook enforces this: `scripts/git-hooks/commit-msg`, activated with
`git config core.hooksPath scripts/git-hooks` (documented in the README
Development section). Re-run that command after a fresh clone.

Record significant architectural decisions as MADR records in `docs/adr/`
(numbered, `Accepted`/`Proposed`/etc.), authored from the history that made
them; see `docs/adr/template.md`.

## Completion report

When finishing a task, briefly state:

- What changed.
- Important implementation decisions.
- Tests and checks run, including their results.
- Anything not tested or any remaining limitations.
