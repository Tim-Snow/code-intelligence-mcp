# ADR Template

Authoring convention for Architecture Decision Records in this project.

To author a new record:

1. Copy this file to `docs/adr/NNNN-short-title.md` with the next free number.
2. Replace the title with the decision itself (for example
   `# 0007 - Use standalone Qdrant`), not "ADR 0007".
3. Fill in the sections below; delete the guidance text.

Detection notes: a document is indexed with the `adr` chunk kind (and becomes
searchable through `search_adrs`) when it sits under an `adr/`, `adrs/`,
`decisions/` or `decision-records/` directory, is named like `ADR-NNNN-…`, has
a title heading mentioning "ADR" or "Architecture Decision", or follows the
section structure below (at least two standard MADR sections).

## Status

Proposed | Accepted | Rejected | Superseded by ADR-NNNN

## Context

What is the issue or force that motivates this change? Describe constraints
and the situation that made a decision necessary.

## Decision

What change are we making? State it as an active recommendation.

## Consequences

What becomes easier or harder as a result? Include accepted costs.

## Alternatives

Optional. Which options were considered and why they were not chosen?