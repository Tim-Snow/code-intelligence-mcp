# 0004 - Background indexing so the server accepts connections immediately

## Status

Accepted

## Context

Whole-project reconciliation is embedding-heavy: indexing a large project can
take minutes, and blocking startup on it would leave the MCP server unable to
accept connections until every project finished. The watcher must also be
registered before indexing completes so file events are not missed.

## Decision

Initialize each project's stores at startup, then queue its reconciliation on
a bounded `BackgroundIndexer` (a single-worker pool; projects reconcile one at
a time so the shared embedder is not saturated). The server serves requests as
soon as the stores are open; `index_status` reports per-project indexing
progress (`state`, `done`, `total`). Project initialization runs in a worker
thread and is cancellation-safe: a cancelled lifespan waits for the worker and
closes any runtime it produced before shutdown continues.

## Consequences

Easier: fast startup, no lost watcher events, and reconciliation stays
resumable because interrupted files remain pending in `file_state`. Harder:
searches may return partial results while indexing is in progress, and tool
responses must surface index state instead of assuming a complete index.

## Alternatives

Blocking startup indexing was rejected because connection latency would scale
with corpus size. Per-project parallelism was rejected because it saturates
the single embedding model and starves watcher jobs.