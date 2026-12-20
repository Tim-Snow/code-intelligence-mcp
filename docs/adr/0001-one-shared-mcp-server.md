# 0001 - One shared MCP server hosting multiple project runtimes

## Status

Accepted

## Context

The service must index several source repositories for coding agents. An
earlier direction was one server instance per repository, which would have
duplicated the embedding model, the Qdrant client and the process overhead per
repository, and would have forced agents to connect to many endpoints.

## Decision

Run a single MCP server that hosts multiple project runtimes. Each project
runtime owns its project root, index directory, Qdrant collection, SQLite
lexical store and hybrid retriever. Shared services — the embedding model and
the application lock — are reused across runtimes. Projects are declared in
`config/projects.yaml` and reconciled periodically by the configuration
monitor.

## Consequences

Easier: one connection for agents, one process, one embedding service, shared
configuration. Harder: every change must preserve per-project isolation (own
collection, own index directory, own locks) and the runtime initialization
sequence (validate config, prepare index dir, validate metadata, open stores,
create retriever/runtime, reconcile, register runtime, register watcher).

## Alternatives

A server per repository was rejected: it duplicates shared infrastructure and
fragments the tool surface. An embedded vector store per project was rejected
in favor of the standalone Qdrant server (see ADR-0002).