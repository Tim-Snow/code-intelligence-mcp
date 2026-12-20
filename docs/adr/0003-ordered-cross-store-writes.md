# 0003 - Ordered cross-store writes with reconciliation instead of transactions

## Status

Accepted

## Context

Qdrant vectors and SQLite FTS5 lexical rows are separate storage systems with
no shared transaction. A failure between the two writes can leave the stores
inconsistent, and agents rely on `index_status` counts to trust an index.

## Decision

Do not claim cross-store atomicity. Enforce a strict order per file: mark the
file pending in `file_state`, write Qdrant, then commit the SQLite edge records
and, last, the chunk rows and the content hash, each in its own transaction.
Reconciliation repairs files that differ between the stores and rebuilds the
project if chunk counts still disagree. `index_status` reports vector/lexical
count mismatches.

## Consequences

Easier: no distributed transaction machinery; per-file replacement semantics
stay predictable and deterministic UUID5 point IDs make replacement safe.
Harder: every indexing-logic change must reason about the failure window
between the two writes, and callers must not assume that a committed file is
consistent until reconciliation has run.

## Alternatives

A two-phase commit protocol was rejected as disproportionate for a local
single-node service; eventual consistency through pending-hash repair covers
the realistic failure modes.