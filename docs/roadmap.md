# MCP Tools Audit & Roadmap

Audit date: 2026-12-21. Scope: every MCP tool handler in `src/code_intelligence/tools/`,
the dispatch/locking layer, the hybrid retriever, the lexical store and the watcher.

## Audit summary

- Full test suite: **799 passed** in 12.6s (`run_tests`, code-intelligence project).
- No `tool_failure` entries in the captured logs; no ERROR/WARNING groups.
- Every tool family was exercised live (search, symbols, graph, navigation, git,
  database, filesystem, docs/ADR, memory, diagnostics, execution, reports): all
  returned correct, bounded, paged results.
- A transient `degraded` index state was observed while the server re-indexed its
  own workspace; reconciliation repaired it automatically (counts matched again).

## Findings

### Bugs / correctness

1. **`get_coverage` file scoping is wrong** (`execution.py`). The `file_path`
   filter uses the *directory* prefix (`file_path.rsplit("/", 1)[0] + "/"`), so
   scoping to `tests/test_x.py` includes every file under `tests/`, not just the
   file's coverage. The reported `scope` misleads.
2. **Unbounded subprocess output** (`execution.py` `_execute`). `run_tests`,
   `run_build`, `get_test_failures` and `affected_tests` return full stdout/stderr
   with `truncated` hard-coded to `False`. A large suite can return megabytes in a
   single MCP response.
3. **`review_changes` blocks the event loop** (`reports.py`). Unlike its sibling
   `affected_tests` (which the code comments explicitly note runs in a worker
   thread), `review_changes` calls `change_review.review` synchronously, running
   git subprocesses and lexical queries on the event loop thread.
4. **`navigate_traceback` does not validate `max_depth`** at the handler level
   (docstring says 1–10; navigation clamps internally, so behaviour is safe but
   inconsistent with `trace_symbol`/`impact`, which reject `< 1`).

### Concurrency / performance

5. **`state.lock` held across blocking calls** — the biggest systemic issue.
   - `dispatch._execution_call` holds the app-wide lock for the *entire*
     test/build subprocess run (default timeout 600s). Every other tool call and
     the watcher's `enqueue` stall behind it. `_execution_call_paged` (used by
     `get_test_failures`/`get_coverage`) correctly releases the lock first —
     the two dispatch helpers are inconsistent.
   - All git handlers (`git_status` … `git_checkout`) and
     `generate_conventional_commit_message` (an LLM HTTP call) hold `state.lock`
     across `asyncio.to_thread`.
   - `search_todos` holds `state.lock` across a full-chunk regex scan of every
     selected project.
   - `index_status` holds `state.lock` across per-project Qdrant counts, SQLite
     counts and full `file_state` reads.
   - `navigate_traceback` and `call_cycles`/`hotspots`/`dead_code`/`entry_points`
     hold `state.lock` across graph walks.
   The hybrid search tools (`search_code`, `search_adrs`, `search_docs`) already
   use the right pattern (resolve under the lock, retrieve outside it); the rest
   should follow it.
6. **Lexical store hot queries are full table scans.** `code_chunks_fts` has no
   indexes on its UNINDEXED columns. Verified with `db_explain`: filtering by
   `project`, `file_path` or `symbol_id` produces
   `SCAN code_chunks_fts VIRTUAL TABLE INDEX 0`. This hits the hottest write path
   (`replace_file`/`delete_file` DELETE per watcher update) and every read path
   (`get_symbol`, `find_symbol`, `get_file_structure`, `data_flow`, `impact`).
   Fine at ~2k chunks; O(N) per operation at large repository scale.
7. **Inline blocking on the event loop** in `data_flow` (file read + tree-sitter
   parse), `dataflow_trace` (under `state.lock`), `lint_adr`/`get_adr` (file
   reads). Individually small; collectively they stall the loop.

### Useful additions (candidates)

8. `git_show` — file content at a revision (complements blame/log; currently
   requires reading through `git_diff`).
9. Output bounding for `graph_summary` defaults (edge_limit 200 produced a
   ~12 KB payload for a mid-size symbol; consider a smaller default and a
   `nodes_only` mode).
10. Cache/reuse identical hybrid-query embeddings within a short window (agents
    frequently re-run the same query with different `limit`).

## Roadmap (prioritised by benefit ÷ effort)

### P0 — High benefit, low effort

| # | Item | Files | Effort | Benefit |
|---|------|-------|--------|---------|
| 1 | ✅ Release `state.lock` before blocking work in `_execution_call`, all git handlers, `generate_conventional_commit_message`; mirror `_execution_call_paged`'s pattern | `dispatch.py`, `tools/git.py` | S | Server no longer freezes for the whole test run; watcher event queue stops stalling |
| 2 | ✅ Move `review_changes` into `asyncio.to_thread` | `tools/reports.py` | XS | Event loop no longer blocked by git subprocesses |
| 3 | ✅ Cap subprocess stdout/stderr (`MAX_OUTPUT_CHARS`, set `truncated`) in `_execute` | `execution.py` | S | Bounded MCP payloads on large suites |
| 4 | ✅ Fix `get_coverage` per-file scoping (match the exact file, not its directory) | `execution.py` | XS | Correct coverage scoping |

### P1 — High benefit, medium effort

| # | Item | Files | Effort | Benefit |
|---|------|-------|--------|---------|
| 5 | ✅ Add an indexed metadata table (or FTS5 external-content + side index) for `project`/`file_path`/`symbol_id` lookups; migrate via existing reconcile path | `storage/lexical.py`, `reconcile.py` | M | Removes O(N) scans from per-file watcher updates and all symbol/file lookups at scale |
| 6 | ✅ Move `search_todos`, `index_status`, `navigate_traceback`, `call_cycles`/`hotspots`/`dead_code` work off `state.lock` (per-runtime locks only) | `tools/search.py`, `tools/diagnostics.py`, `tools/graph.py` | S–M | Concurrent tools stop serialising behind scans |
| 7 | ✅ Run `data_flow`/`dataflow_trace`/`lint_adr`/`get_adr` file+parse work in worker threads | `tools/flow.py`, `tools/adr.py` | S | Event loop stays responsive |

### P2 — Medium benefit

| # | Item | Files | Effort | Benefit |
|---|------|-------|--------|---------|
| 8 | ✅ Unify argument validation (`max_depth`, `edge_type`) across handlers | `tools/graph.py` | XS | Consistent errors |
| 9 | ✅ Short-window embedding cache for identical queries | `retrieval/hybrid.py` | S | Lower Ollama load for repeated agent queries |
| 10 | ✅ `git_show` tool | `git.py`, `tools/git.py` | S | Complete the git read set |

### P3 — Polish

- ✅ Smaller default `graph_summary` output / `nodes_only` mode (handler default
  `edge_limit` 200 → 50; `nodes_only` omits the `edges` list; README/architecture
  updated; 2 tests; full suite 824 passed).
- ✅ Harmonise `total_available` heuristics across capped list tools (audit found
  all families already follow the envelope contract; `tests/test_pagination_standard.py`
  extended with 14 tests covering the hybrid search, graph, symbols, memory,
  database, docs and log families; full suite 838 passed).
- Documentation: record the lock-scope convention ("resolve under `state.lock`,
  run outside it") in `docs/architecture.md` so new handlers follow it.

## Verification performed

- `run_tests` (full suite): 799 passed, exit 0.
- Live tool probes: `search_code`, `find_symbol`, `callers`, `graph_summary`,
  `hotspots`, `call_cycles`, `dead_code`, `entry_points`, `search_adrs`,
  `navigate_traceback`, `memory_list`, `db_list_databases`, `db_query`,
  `db_explain`, `git_status`, `review_changes`, `affected_tests`, `index_status`,
  `search_logs`, `get_application_errors`, `inspect_process` — all functional.
- `db_explain` confirmed the full-scan query plans (finding 6).
- Not exercised live: write-side git tools (disabled by config), `reindex_project`,
  `git_write`-gated flows, `get_coverage` runtime behaviour (code read only).