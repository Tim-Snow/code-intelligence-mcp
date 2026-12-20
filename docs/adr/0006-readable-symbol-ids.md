# 0006 - Readable position-based symbol ids

## Status

Accepted

## Context

Symbol ids were sha256 digests over project, path, kind, qualified name and
byte range. They were unreadable in tool output, and files indexed under the
old scheme kept ids that `data_flow` and `get_symbol` could not correlate with
the current scheme.

## Decision

Encode a symbol's position as `file:start_line:start_column` (1-based). The id
is one-to-one with the source byte offset, so it stays unique even for
anonymous or overloaded symbols sharing a line; the name is deliberately kept
out of the id and carried in the chunk payload (`symbol_name`,
`qualified_name`). Files still carrying legacy 64-hex ids are detected by
reconciliation (`files_with_legacy_symbol_ids`) and re-indexed, because both
stores agree on the legacy ids and divergence checks cannot see them.

## Consequences

Easier: ids are human-readable and stable across renames of unrelated symbols;
tool output no longer leaks opaque hashes. Harder: ids change when a file's
line/column layout changes, so callers must not persist them across edits, and
legacy indexes require a reconciliation pass to converge.

## Alternatives

Content-hash ids were rejected because they change on every edit and collide
for anonymous symbols. Name-based ids were rejected because overloads and
anonymous definitions collide.