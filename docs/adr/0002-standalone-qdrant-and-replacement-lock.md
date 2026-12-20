# 0002 - Standalone Qdrant server with per-project collections and a project lock

## Status

Accepted

## Context

Multiple processes — the MCP server, manual indexing and migrations — may
touch the same project indexes concurrently. File replacement is an
upsert-then-delete operation, so two concurrent writers can resurrect deleted
chunks or interleave replacements of the same file.

## Decision

Run Qdrant as a standalone local server (Docker, `compose.yaml`) shared by all
projects. Each project gets its own collision-resistant collection derived by
`collection_name_for` (sanitized project name plus a deterministic hash).
Every index writer must hold `locking.project_lock`: exclusive for
whole-project work, shared for single-file updates. The lock is not
re-entrant.

## Consequences

Easier: no per-directory storage ownership constraints, concurrent readers and
writers, clean separation of storage lifecycle. Harder: every new writer must
acquire the project lock in the correct mode, and moving back to embedded
storage would also require reworking storage lifecycle management.

## Alternatives

Embedded Qdrant storage was rejected because it imposes single-process
ownership of index directories, which conflicts with concurrent manual
indexing and watcher updates.