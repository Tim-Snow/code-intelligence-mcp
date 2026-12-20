# 0005 - Periodic cross-store consistency repair

## Status

Accepted

## Context

Qdrant and SQLite updates are not transactional (see ADR 0003). An update
interrupted between the two stores leaves the index inconsistent, and without
a repair trigger it stays that way until a restart or a manual command.

## Decision

Re-run reconciliation for every loaded project on a fixed interval
(`consistency.repair_interval_seconds`, default 300, 0 disables). Reconciliation
is hash-based, so an unchanged project costs only a comparison. Jobs already in
flight are reused, and the whole-project reconcile takes the project lock
exclusively, so watcher single-file updates defer while a repair runs. The
repair task is joined before the indexer shuts down.

## Consequences

Easier: bounded window for cross-store inconsistency without operator
intervention; the same code path serves startup, watcher-triggered and
periodic repair. Harder: a repair can momentarily defer watcher writes behind
the exclusive project lock, and the interval adds baseline background work.

## Alternatives

Event-driven repair on detected mismatch was rejected because divergence is
only observable through full comparisons, which the interval already schedules.