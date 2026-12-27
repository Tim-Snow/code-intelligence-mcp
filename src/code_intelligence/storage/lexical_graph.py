"""Graph-query surface of the SQLite lexical store.

Precomputed symbol-edge, import and chunk queries layered on top of the
lexical schema: per-file edge persistence, navigation lookups and call-graph
analytics. Mixed into :class:`code_intelligence.storage.lexical.LexicalStore`,
which owns the schema, the connection and the locking conventions.
"""

from datetime import datetime, timezone

from code_intelligence.chunking.docs import DOC_CHUNK_KINDS
from code_intelligence.discovery import ALL_LANGUAGES


def _import_path_variants(file_path: str) -> list[str]:
    """Import path forms that may point at an indexed file.

    A file path with a known extension (``src/pkg/app.py``) may be imported
    as ``src/pkg/app.py``, ``src/pkg/app``, ``pkg.app`` or, when imported
    relatively, simply ``app``. A dotted target with no extension
    (``pkg.app``) is a module path, not a file name: it matches its exact
    path and its final segment, never a truncated parent, so files importing
    the parent package are not reported for the submodule. This is a
    heuristic: several files may match, so callers must treat matches as
    candidates and report the basis of the match.
    """
    parts = file_path.replace("\\", "/")
    base = parts.rsplit("/", 1)[-1]
    variants = [parts]
    if "." not in base:
        return variants
    if "/" in parts:
        stem = parts.rsplit(".", 1)[0]
        variants.append(stem)
        segments = stem.split("/")
        variants.extend(".".join(segments[i:]) for i in range(len(segments)))
        if base != parts:
            variants.append(base.rsplit(".", 1)[0])
    elif "." + base.rsplit(".", 1)[-1] in ALL_LANGUAGES:
        # Bare file name with a known extension: module form without it.
        variants.append(base.rsplit(".", 1)[0])
    else:
        # Dotted module path with no file extension: final segment only.
        variants.append(base.rsplit(".", 1)[1])
    return list(dict.fromkeys(variants))


def _parent_import_forms(file_path: str) -> tuple[list[str], str]:
    """(import_path forms, import_name) for ``from <parent> import <name>``.

    A module can be bound through ``from <parent> import <name>`` where the
    parent is a dotted contiguous slice of the file's module path minus its
    last segment. Returns the candidate parent import paths and the bound
    final-segment name; empty parents when the target has no segments to
    pair (a bare name or single-segment stem).
    """
    parts = file_path.replace("\\", "/")
    base = parts.rsplit("/", 1)[-1]
    if "." not in base:
        return [], ""
    if "/" in parts:
        segments = parts.rsplit(".", 1)[0].split("/")
    else:
        segments = parts.split(".")
    if len(segments) < 2:
        return [], ""
    parents = [".".join(segments[i : len(segments) - 1]) for i in range(len(segments) - 1)]
    return list(dict.fromkeys(parents)), segments[-1]


class LexicalGraphQueries:
    """Query methods over the precomputed edge, import and chunk records.

    Uses the host store's ``_lock``, ``connection`` and ``fetchall``/``fetchone`` helpers (see ``LexicalStore``).
    """

    def replace_file_edges(self, project: str, file_path: str, edges, imports):
        """Replace one file's call/reference edges and imports.

        Runs in a single transaction so a reader never sees a half-replaced
        file. ``edges`` and ``imports`` are the dataclasses from
        ``code_intelligence.chunking.edges``.
        """
        with self._lock:
            with self.connection:
                self.connection.execute(
                    "DELETE FROM symbol_edges WHERE project = ? AND src_file = ?",
                    (project, file_path),
                )
                self.connection.execute(
                    "DELETE FROM symbol_imports WHERE project = ? AND src_file = ?",
                    (project, file_path),
                )

                if edges:
                    rows: dict[tuple, tuple] = {}
                    for edge in edges:
                        row = (
                            project,
                            edge.src_file,
                            edge.src_line,
                            edge.dst_name,
                            edge.edge_type,
                            # getattr keeps plain-stub edges (tests) working.
                            getattr(edge, "src_symbol", None),
                            getattr(edge, "receiver", None),
                        )
                        # Extraction can report one (line, name, type) several
                        # times for a file, e.g. ``self.add(self)`` or, with
                        # differing receivers, ``x.foo(y.foo)`` on one line;
                        # the table is keyed on exactly the first five fields,
                        # so keep the first occurrence per key.
                        rows.setdefault(row[:5], row)
                    self.connection.executemany(
                        """
                        INSERT INTO symbol_edges (
                            project, src_file, src_line, dst_name, edge_type,
                            src_symbol, receiver
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        list(rows.values()),
                    )

                if imports:
                    rows = [
                        (
                            project,
                            imp.src_file,
                            imp.import_path,
                            imp.import_name or "",
                            imp.language,
                        )
                        for imp in imports
                    ]
                    # Same file importing one name twice yields the same
                    # (path, name) pair; the table is keyed on it.
                    self.connection.executemany(
                        """
                        INSERT INTO symbol_imports (
                            project, src_file, import_path, import_name, language
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        list(dict.fromkeys(rows)),
                    )

                # Extraction ran for this file, even if it produced no edges.
                # ``receivers`` marks receiver-aware extraction; legacy rows
                # (NULL receivers) stay 0 so reconciliation re-extracts them.
                self.connection.execute(
                    """
                    INSERT INTO edge_state(
                        project, file_path, extracted_at, receivers
                    )
                    VALUES (?, ?, ?, 1)
                    ON CONFLICT(project, file_path)
                    DO UPDATE SET
                        extracted_at = excluded.extracted_at,
                        receivers = 1
                    """,
                    (
                        project,
                        file_path,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )

    def remove_file_edges(self, project: str, file_path: str):
        with self._lock:
            with self.connection:
                self.connection.execute(
                    "DELETE FROM symbol_edges WHERE project = ? AND src_file = ?",
                    (project, file_path),
                )
                self.connection.execute(
                    "DELETE FROM symbol_imports WHERE project = ? AND src_file = ?",
                    (project, file_path),
                )
                self.connection.execute(
                    "DELETE FROM edge_state WHERE project = ? AND file_path = ?",
                    (project, file_path),
                )

    def edges_for_name(
        self,
        project: str,
        name: str,
        edge_type: str | None = None,
        limit: int = 50,
        src_file: str | None = None,
    ) -> list[dict]:
        """Call, reference and import edges that point at ``name``.

        Call and reference rows carry ``{edge_type, src_file, src_line,
        src_symbol, detail}`` with ``detail`` None. Import rows carry
        ``{edge_type, src_file, detail}`` where ``detail`` is the import
        path; imports are not attributed to a source line, so they carry
        no ``src_line`` key. When ``src_file`` is set, only edges that
        originate in that file are returned (per-file disambiguation for
        same-name lookups).
        """
        limit = max(1, min(limit, 1000))
        call_sql = (
            "SELECT src_file, src_line, dst_name, src_symbol FROM symbol_edges "
            "WHERE project = ? AND dst_name = ? AND edge_type = 'call'"
        )
        ref_sql = (
            "SELECT src_file, src_line, dst_name, src_symbol FROM symbol_edges "
            "WHERE project = ? AND dst_name = ? AND edge_type = 'reference'"
        )
        imp_sql = (
            "SELECT src_file, import_path, import_name FROM symbol_imports "
            "WHERE project = ? AND (import_name = ? OR import_path = ?)"
        )
        file_filter = ""
        file_params: tuple = ()
        if src_file is not None:
            file_filter = " AND src_file = ?"
            file_params = (src_file,)

        results: list[dict] = []

        if edge_type in (None, "call"):
            for row in self.fetchall(call_sql + file_filter, (project, name, *file_params)):
                results.append(
                    {
                        "edge_type": "call",
                        "src_file": row["src_file"],
                        "src_line": row["src_line"],
                        "src_symbol": row["src_symbol"],
                        "detail": None,
                    }
                )
        if edge_type in (None, "reference"):
            for row in self.fetchall(ref_sql + file_filter, (project, name, *file_params)):
                results.append(
                    {
                        "edge_type": "reference",
                        "src_file": row["src_file"],
                        "src_line": row["src_line"],
                        "src_symbol": row["src_symbol"],
                        "detail": None,
                    }
                )
        if edge_type in (None, "import"):
            for row in self.fetchall(imp_sql + file_filter, (project, name, name, *file_params)):
                results.append(
                    {
                        "edge_type": "import",
                        "src_file": row["src_file"],
                        "detail": row["import_path"],
                    }
                )

        results.sort(
            key=lambda r: (
                {"call": 0, "reference": 1, "import": 2}[r["edge_type"]],
                r["src_file"],
                r.get("src_line") or 0,
            )
        )
        return results[:limit]

    def definitions_for_name(self, project: str, name: str, limit: int = 200) -> list[dict]:
        """Every indexed code definition of the exact symbol ``name``.

        Documentation sections (readme, api-spec, adr, guide, note) are
        excluded: they are not rename targets. Rows carry ``{file_path,
        symbol_id, qualified_name, symbol_kind, start_line, end_line}``
        ordered by file and start line. Callers use this to disambiguate
        name-based edge results when several files define the same name.
        """
        limit = max(1, min(limit, 1000))
        placeholders = ",".join("?" for _ in DOC_CHUNK_KINDS)
        rows = self.fetchall(
            "SELECT file_path, symbol_id, qualified_name, symbol_kind, "
            "start_line, end_line FROM code_chunks "
            "WHERE project = ? AND symbol_name = ? "
            f"AND symbol_kind NOT IN ({placeholders}) "
            "ORDER BY file_path, start_line",
            (project, name, *sorted(DOC_CHUNK_KINDS)),
        )
        return [dict(row) for row in rows][:limit]

    def edge_count(self, project: str) -> int:
        with self._lock:
            return self.connection.execute(
                "SELECT COUNT(*) FROM symbol_edges WHERE project = ?",
                (project,),
            ).fetchone()[0]

    def edge_file_count(self, project: str) -> int:
        """Files for which edge extraction has run (see ``edge_state``)."""
        with self._lock:
            return self.connection.execute(
                "SELECT COUNT(*) FROM edge_state WHERE project = ?",
                (project,),
            ).fetchone()[0]

    def files_with_current_edges(self, project: str) -> set[str]:
        """Files whose edge extraction ran with receiver attribution.

        Rows from before the receiver column (``receivers = 0``) are excluded:
        reconciliation re-extracts them edge-only so one-element cycle
        detection sees complete receiver attribution.
        """
        return {
            row[0]
            for row in self.fetchall(
                "SELECT file_path FROM edge_state WHERE project = ? AND receivers = 1",
                (project,),
            )
        }

    def entry_point_symbols(self, project: str, limit: int = 50) -> list[dict]:
        """Defined code symbols that no call edge in the project targets.

        Entry points of the call graph: anything that can only be reached
        from outside the index (module entry, CLI, tests, ...). Documentation
        chunks (readme, api-spec, adr, guide, note) are excluded: their
        sections are never call targets, so they would otherwise be reported
        as spurious entry points. Anonymous closures (``<anonymous-closure>``)
        and underscore-prefixed private helpers are excluded as a heuristic:
        their incoming edges are frequently routed through dispatch tables or
        comprehension scopes that name-based attribution cannot see, so
        listing them as entry points is mostly noise.
        """
        limit = max(1, min(limit, 1000))
        placeholders = ",".join("?" for _ in DOC_CHUNK_KINDS)
        rows = self.fetchall(
            "SELECT c.file_path, c.symbol_name, c.symbol_kind "
            "FROM code_chunks c "
            "WHERE c.project = ? "
            f"AND c.symbol_kind NOT IN ({placeholders}) "
            "AND c.symbol_name <> '<anonymous-closure>' "
            "AND c.symbol_name NOT LIKE '\\_%' ESCAPE '\\' "
            "AND NOT EXISTS ("
            "    SELECT 1 FROM symbol_edges e "
            "    WHERE e.project = c.project "
            "      AND e.edge_type = 'call' "
            "      AND e.dst_name = c.symbol_name"
            ") "
            "ORDER BY c.file_path, c.symbol_name",
            (project, *sorted(DOC_CHUNK_KINDS)),
        )
        return [dict(row) for row in rows][:limit]

    def dead_code_symbols(self, project: str, limit: int = 50) -> list[dict]:
        """Defined code symbols that nothing in the project uses.

        Dead-code cleanup candidates: code chunks with no incoming call or
        reference edges and no import binding that names them. Symbols with an
        implicit role that name-based edges cannot see are excluded: dunder
        methods (the runtime invokes them), ``main``, and definitions in test
        files (the test runner collects them). Documentation chunks and
        anonymous closures are excluded like entry points. Underscore-prefixed
        private helpers are included on purpose -- they are the prime cleanup
        suspects -- but attribution is name-based, so dispatch-table or dynamic
        access can hide incoming edges; the result is a candidate list, not
        proof of death.
        """
        limit = max(1, min(limit, 1000))
        placeholders = ",".join("?" for _ in DOC_CHUNK_KINDS)
        rows = self.fetchall(
            "SELECT c.file_path, c.symbol_name, c.symbol_kind "
            "FROM code_chunks c "
            "WHERE c.project = ? "
            f"AND c.symbol_kind NOT IN ({placeholders}) "
            "AND c.symbol_name <> '<anonymous-closure>' "
            "AND c.symbol_name NOT GLOB '__*__' "
            "AND c.symbol_name <> 'main' "
            "AND c.file_path NOT LIKE 'test/%' AND c.file_path NOT LIKE '%/test/%' "
            "AND c.file_path NOT LIKE 'test\\_%' ESCAPE '\\' "
            "AND c.file_path NOT LIKE '%/test\\_%' ESCAPE '\\' "
            "AND c.file_path NOT LIKE '%\\_test.%' ESCAPE '\\' "
            "AND NOT EXISTS ("
            "    SELECT 1 FROM symbol_edges e "
            "    WHERE e.project = c.project AND e.dst_name = c.symbol_name"
            ") "
            "AND NOT EXISTS ("
            "    SELECT 1 FROM symbol_imports si "
            "    WHERE si.project = c.project AND si.import_name = c.symbol_name"
            ") "
            "ORDER BY c.file_path, c.symbol_name",
            (project, *sorted(DOC_CHUNK_KINDS)),
        )
        return [dict(row) for row in rows][:limit]

    def symbol_fan_in(self, project: str, limit: int = 20) -> list[dict]:
        """Symbols with the most incoming call/reference edges.

        Only names defined in the project are ranked; edge targets without a
        local definition (builtins like ``len``/``print``, library calls) are
        excluded so the ranking reflects project symbols.
        """
        limit = max(1, min(limit, 1000))
        rows = self.fetchall(
            "SELECT e.dst_name AS dst_name, "
            "    SUM(CASE WHEN e.edge_type = 'call' THEN 1 ELSE 0 END) AS calls, "
            "    SUM(CASE WHEN e.edge_type = 'reference' THEN 1 ELSE 0 END) AS refs "
            "FROM symbol_edges e "
            "JOIN (SELECT DISTINCT symbol_name FROM code_chunks WHERE project = ?) d "
            "    ON d.symbol_name = e.dst_name "
            "WHERE e.project = ? "
            "GROUP BY e.dst_name "
            "ORDER BY calls DESC, refs DESC, e.dst_name",
            (project, project),
        )
        return [
            {
                "symbol_name": row["dst_name"],
                "incoming_calls": row["calls"],
                "incoming_references": row["refs"],
            }
            for row in rows[:limit]
        ]

    def file_edge_totals(self, project: str, limit: int = 20) -> list[dict]:
        """Files with the most edge involvement (incoming + outgoing)."""
        limit = max(1, min(limit, 1000))
        rows = self.fetchall(
            "SELECT src_file, "
            "    SUM(edge_type = 'call') AS outgoing, "
            "    0 AS incoming "
            "FROM symbol_edges WHERE project = ? GROUP BY src_file "
            "UNION ALL "
            "SELECT dst_name AS src_file, 0, COUNT(*) "
            "FROM symbol_edges WHERE project = ? AND edge_type = 'call' "
            "GROUP BY dst_name",
            (project, project),
        )
        merged: dict[str, dict] = {}
        for row in rows:
            entry = merged.setdefault(
                row["src_file"], {"file_path": row["src_file"], "incoming": 0, "outgoing": 0}
            )
            entry["incoming"] += row["incoming"]
            entry["outgoing"] += row["outgoing"]

        return sorted(
            merged.values(),
            key=lambda e: (-(e["incoming"] + e["outgoing"]), e["file_path"]),
        )[:limit]

    def symbol_call_pairs(self, project: str) -> list[tuple[str, str, str]]:
        """Attributed (caller symbol, callee name, caller file) triples.

        Deduplicated. The caller file lets callers resolve same-name
        collisions against definitions instead of merging distinct symbols
        into one graph node.
        """
        rows = self.fetchall(
            "SELECT DISTINCT src_symbol, dst_name, src_file FROM symbol_edges "
            "WHERE project = ? AND edge_type = 'call' AND src_symbol IS NOT NULL",
            (project,),
        )
        return [(row[0], row[1], row[2]) for row in rows]

    def self_call_receivers(self, project: str, name: str) -> list:
        """Distinct receivers of self-named call edges (``dst_name`` = ``name``
        attributed to ``name`` itself). ``None`` marks a bare call, or an
        unresolved receiver on rows written before the receiver column that
        reconciliation has not re-extracted yet. Used to tell recursion from
        library-method collisions in cycle detection.
        """
        rows = self.fetchall(
            "SELECT DISTINCT receiver FROM symbol_edges "
            "WHERE project = ? AND edge_type = 'call' "
            "AND dst_name = ? AND src_symbol = ?",
            (project, name, name),
        )
        return [row[0] for row in rows]

    def symbol_definition_files(self, project: str) -> list[tuple[str, str]]:
        """Distinct (symbol name, defining file) pairs for code chunks.

        Documentation sections are excluded: they are never attributed
        callers or meaningful call targets, so counting them would only add
        false name ambiguity.
        """
        placeholders = ",".join("?" for _ in DOC_CHUNK_KINDS)
        rows = self.fetchall(
            "SELECT DISTINCT symbol_name, file_path FROM code_chunks "
            "WHERE project = ? "
            f"AND symbol_kind NOT IN ({placeholders})",
            (project, *sorted(DOC_CHUNK_KINDS)),
        )
        return [(row[0], row[1]) for row in rows]

    def imports_for_file(self, project: str, file_path: str, limit: int = 100) -> list[dict]:
        """Import records for one file: ``{import_path, import_name, language}``."""
        limit = max(1, min(limit, 1000))
        rows = self.fetchall(
            "SELECT import_path, import_name, language FROM symbol_imports "
            "WHERE project = ? AND src_file = ? "
            "ORDER BY import_path, import_name",
            (project, file_path),
        )
        return [dict(row) for row in rows][:limit]

    def outgoing_edges(
        self,
        project: str,
        file_path: str,
        edge_type: str | None = None,
        limit: int = 200,
    ) -> list[dict]:
        """Call/reference edges originating in one file, in line order."""
        limit = max(1, min(limit, 1000))
        sql = (
            "SELECT edge_type, dst_name, src_line FROM symbol_edges "
            "WHERE project = ? AND src_file = ?"
        )
        parameters: list = [project, file_path]
        if edge_type:
            sql += " AND edge_type = ?"
            parameters.append(edge_type)
        sql += " ORDER BY src_line, dst_name"
        return [dict(row) for row in self.fetchall(sql, tuple(parameters))][:limit]

    def symbols_in_file(self, project: str, file_path: str) -> list[dict]:
        """Symbols defined in one file, in line order."""
        rows = self.fetchall(
            "SELECT symbol_name, qualified_name, symbol_kind, start_line, end_line "
            "FROM code_chunks WHERE project = ? AND file_path = ? "
            "ORDER BY start_line, symbol_name",
            (project, file_path),
        )
        return [dict(row) for row in rows]

    def files_importing(self, project: str, file_path: str, limit: int = 100) -> list[dict]:
        """Files whose import paths may point at ``file_path`` (heuristic).

        Matching covers dotted module forms of the file (``pkg.mod`` for
        ``src/pkg/mod.py``) via exact comparison, plus ``from <parent> import
        <name>`` bindings paired on the final segment, so a parent-package
        import only counts when it binds the module's own name. Parent forms
        are never matched on their own.
        """
        variants = _import_path_variants(file_path)
        parents, final = _parent_import_forms(file_path)
        conditions = [f"import_path IN ({', '.join('?' for _ in variants)})"]
        parameters: list = [project, *variants]
        if parents:
            conditions.append(
                f"(import_path IN ({', '.join('?' for _ in parents)}) AND import_name = ?)"
            )
            parameters.extend([*parents, final])
        rows = self.fetchall(
            "SELECT DISTINCT src_file, import_path, import_name "
            "FROM symbol_imports "
            f"WHERE project = ? AND ({' OR '.join(conditions)}) "
            "ORDER BY src_file, import_path",
            parameters,
        )
        return [dict(row) for row in rows][:limit]
