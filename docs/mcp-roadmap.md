# MCP Tool Audit & Roadmap

> **Status update (2026-12-21):** All five P1 items are implemented and
> verified (full suite 848 passed; new lock-scope, scan-cap and truncation
> tests added). `impact` was additionally unified on the lock-release
> pattern. **P2 items #6–#9 are now implemented and verified as well**
> (single doc-kind search in `find_related_decisions`/`investigate_symbol`,
> budgeted + concurrent `affected_tests` run phase, SQL aggregation in
> `get_doc_config` list mode, index-backed prefix pass in `find_symbol`
> partial mode with a new `(project, normalized_symbol)` index; full suite
> 851 passed). **P3 item #10 is now implemented and verified too**:
> `all_projects` symmetrized across trace_symbol, callees, references_out,
> importers, importees, explain_module and get_symbol (full suite 864
> passed; 13 new aggregation tests). P3 items #11–#12 remain open.

Audit of all 86 registered MCP tool handlers (src/code_intelligence/tools/),
plus shared support internals (app, pagination, locking, dispatch), performed
2026-12-21. Verification: full test suite 838 passed; live tool spot-checks
(index_status, get_project_roots, search_code, search_text, run_tests,
directory tree) all functional; all four project indexes healthy.

## Findings summary

### Correctness (minor)

- **Docs drift**: docs/architecture.md says "All 82 tools"; 86 are registered
  (adr 4, database 7, diagnostics 13, docs 6, filesystem 12, flow 2, git 13,
  graph 15, memory 5, reports 3, search 2, symbols 4).
- `get_file_structure` error payloads omit the `project` field that every
  sibling tool carries (tools/symbols.py, relative-path rejection branch).
- `query_symbol_edges` sorts merged rows with
  `{"call": 0, "reference": 1, "import": 2}[r["edge_type"]]` — a KeyError if
  a new edge type is ever stored; should use `.get(..., 3)`.
- `get_readme` section/full content is silently sliced at 50 000 chars with
  no `truncated` flag (unlike `get_doc_config`, which reports one).

### Performance / concurrency

- **App-lock holds across blocking I/O**: all database tools
  (db_list_databases, db_inspect_schema, db_relationships, db_migrations,
  db_search_sql, db_query, db_explain) and all memory tools hold
  `state.lock` across `asyncio.to_thread`. Tree walks and SQL scans stall
  every other tool call, across all projects. The search/graph tools already
  follow the better pattern (resolve under lock, release, then use
  `runtime.index_lock`).
- **Sync graph tools hold `state.lock` during edge walks**: graph_summary,
  explain_module, trace_symbol, callers, callees, references_in,
  references_out, importees, importers run under `state.lock` while their
  single-project siblings (entry_points, dead_code, hotspots, call_cycles)
  correctly release it first. Inconsistent and serializing.
- **`runtime.index_lock` held across `await` in async handlers**:
  dataflow_trace and navigate_traceback hold the RLock on the event-loop
  thread while a worker thread runs; any other coroutine needing the same
  lock blocks the whole loop until the worker finishes (trace depth up to 10
  hops of parse + lexical reads).
- `search_todos` scans every chunk source of the project(s) per call with no
  scan cap (LIKE pre-filter helps literal mode only; regex mode loads all
  sources into memory). Bounded by chunk count but grows unboundedly with
  index size.
- `find_symbol` partial mode uses `LIKE '%x%'` on four columns — cannot seek
  the btree indexes; the count query doubles the scan per call.
- `find_related_decisions` and `investigate_symbol` issue two retriever
  searches per project (two Ollama embedding round-trips per query); one
  search over all doc kinds, split client-side, would halve network cost.
- `affected_tests` with run=true runs up to 50 test files sequentially inside
  one call, each with the full `execution_timeout` — worst case is 50x the
  timeout with no overall budget.
- `get_doc_config` loads every configuration chunk per call even in list
  mode; should aggregate in SQL.

### Asymmetries / functionality gaps

- `all_projects` exists on callers/impact/entry_points/etc. but not on
  trace_symbol, callees, references_out, importers, importees,
  explain_module, get_symbol — asymmetric aggregation surface.
- `index_status` degradation is correct (last_error is cleared per success in
  watcher.py; verified), but there is no per-store repair hint beyond
  "run reindex_project".
- No aggregate budget or progress reporting for multi-file test runs.

## Roadmap (prioritised by effort x benefit)

### P1 — low effort, high benefit (do first) — **all done 2026-12-21**

1. ✅ **Release `state.lock` before blocking I/O in database and memory tools**
   (effort: S, benefit: H). Copy the existing resolve-under-lock pattern from
   search.py. Removes cross-project stalls behind tree walks and SQL scans.
2. ✅ **Move `runtime.index_lock` acquisition into the worker thread** for
   dataflow_trace and navigate_traceback (effort: S, benefit: H). Prevents
   event-loop-wide stalls under contention. navigate_traceback now runs its
   whole navigation loop in one worker thread under the lock.
3. ✅ **Unify graph single-project tools on the lock-release pattern** of
   entry_points/dead_code (effort: S, benefit: M-H). graph_summary,
   trace_symbol, callers, references_in, callees, references_out, importees,
   importers, explain_module — plus `impact`, which had the same in-lock walk
   (roadmap oversight, fixed too).
4. ✅ **Add a scan cap + `truncated`/`scan_truncated` flag to search_todos**
   (effort: S, benefit: M). Bound regex-mode memory use on large indexes;
   implemented as `_TODO_SCAN_CHUNK_CAP = 20_000` chunks per project in
   tools/search.py (no config key added); `scan_truncated: true` when the cap
   cut the scan short.
5. ✅ **Doc/count fixes**: architecture.md tool count (82→86, verified
   against 86 `@register` decorators); `project` field in get_file_structure
   errors; `.get()` edge-type sort key; `truncated` flag in get_readme
   (section and full modes).

### P2 — medium effort, high benefit — **all done 2026-12-21**

6. ✅ **Single retriever call in find_related_decisions / investigate_symbol**
   (effort: S-M, benefit: M). One embedding + one hybrid search over all doc
   kinds, split adr/non-adr client-side via `search_doc_kinds` in
   tools/adr.py. Halves Ollama round-trips per find_related_decisions query.
7. ✅ **Overall time budget + parallel runs for affected_tests run phase**
   (effort: M, benefit: M-H). Files run in bounded concurrent batches (4 at
   a time) under an overall wall-time budget (default 1800 s, overridable
   with `budget_s`); skipped files carry reason `budget`, the report echoes
   `run_budget_s`.
8. ✅ **SQL aggregation for get_doc_config list mode** (effort: S, benefit:
   M). GROUP BY file_path with a unit-separator GROUP_CONCAT of keys in
   SQLite; name mode still loads chunk sources.
9. ✅ **Prefix/FTS support for find_symbol partial mode** (effort: M,
   benefit: M). Index-backed prefix pass on symbol_name/normalized_symbol
   (new additive index `idx_code_chunks_project_normalized_symbol`);
   `%x%` substring search remains as the per-project fallback.

### P3 — larger effort

10. ✅ **Symmetrize `all_projects` across the graph/symbol surface** (effort:
    M, benefit: M). trace_symbol, callees, references_out, importers,
    importees and explain_module follow the callers/references_in merge
    pattern (rows tagged with `project`; explain_module returns one summary
    per project under `modules`); get_symbol returns every project carrying
    the id under `matches` (ids are only unique within a project). Full suite
    864 passed; 13 new tests in test_all_projects_and_ambiguity.py.
11. **Test-run caching keyed on worktree hash** for run_tests /
    get_test_failures (effort: L, benefit: M). Avoids re-running full suites
    for unchanged trees; invalidate on watcher events.
12. **index_status repair hints** (effort: S-M, benefit: S-M). Report which
    store diverges and the minimal repair action (reconcile vs full).

### Not recommended

- Moving search/graph handlers to fully async store access: the current
  sync-handler + RLock design is correct and tested (838 passing); churn is
  not justified.
- Adding shell execution or arbitrary-command tools: AGENTS.md forbids it.