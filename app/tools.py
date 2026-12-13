"""PostgreSQL diagnostic tools for QueryDoctor AI."""

from contextvars import ContextVar
import json
import re
from typing import Any

import psycopg

from app.config import get_agent_mode, get_database_url
from app.tracing import mark_tool_error, tool_execute_span

_telemetry_ctx: ContextVar[dict[str, Any] | None] = ContextVar("tool_telemetry", default=None)


def reset_run_telemetry() -> dict[str, Any]:
    """Initialize and return a fresh telemetry dict for the current agent run."""
    data: dict[str, Any] = {
        "tool_calls": [],
        "baseline_explain": None,
        "verified_explain": None,
        "recommended_index_sql": None,
    }
    _telemetry_ctx.set(data)
    return data


def get_run_telemetry() -> dict[str, Any] | None:
    """Return the current run's telemetry dict, if any."""
    return _telemetry_ctx.get()


def _record_tool_call(name: str, args: dict[str, Any], status: str, summary: str) -> None:
    telemetry = _telemetry_ctx.get()
    if telemetry is not None:
        telemetry["tool_calls"].append(
            {
                "tool": name,
                "args": args,
                "status": status,
                "summary": summary,
            }
        )


def _strip_sql_markdown(sql: str) -> str:
    """Remove ```sql markdown fences and trailing semicolons."""
    cleaned = sql.strip()
    fence_match = re.match(r"^```(?:sql|postgresql|postgres)?\s*\n?(.*?)\n?```$", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    cleaned = cleaned.rstrip().rstrip(";").strip()
    return cleaned


def _validate_readonly_select(sql: str) -> None:
    """Ensure SQL is a single read-only SELECT/WITH statement."""
    if not sql:
        raise ValueError("SQL query cannot be empty.")
    if ";" in sql:
        raise ValueError("Multiple SQL statements are not allowed.")
    if not re.match(r"^(SELECT|WITH)\b", sql, re.IGNORECASE):
        raise ValueError("Only read-only SELECT or WITH queries are permitted.")
    forbidden = re.search(
        r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE)\b",
        sql,
        re.IGNORECASE,
    )
    if forbidden:
        raise ValueError(f"Mutating SQL keyword '{forbidden.group(1)}' is not allowed.")


def _collect_scan_types(node: dict[str, Any], scans: list[str]) -> None:
    node_type = node.get("Node Type")
    if node_type:
        rel = node.get("Relation Name")
        scans.append(f"{node_type} ({rel})" if rel else node_type)
    for child in node.get("Plans", []):
        _collect_scan_types(child, scans)


def _extract_plan_metrics(explain_output: Any) -> dict[str, Any]:
    """Extract key execution metrics from EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)."""
    if not isinstance(explain_output, list) or not explain_output:
        return {}
    top = explain_output[0]
    plan = top.get("Plan", {})
    scans: list[str] = []
    _collect_scan_types(plan, scans)
    return {
        "planning_time_ms": round(float(top.get("Planning Time", 0.0)), 3),
        "execution_time_ms": round(float(top.get("Execution Time", 0.0)), 3),
        "root_node": plan.get("Node Type"),
        "total_cost": plan.get("Total Cost"),
        "actual_rows": plan.get("Actual Rows"),
        "shared_hit_blocks": plan.get("Shared Hit Blocks"),
        "shared_read_blocks": plan.get("Shared Read Blocks"),
        "scan_nodes": scans,
    }


def inspect_schema(table_names: list[str] | None = None) -> str:
    """Inspect database table schemas and columns.

    Args:
        table_names: Optional list of table names in the 'public' schema to inspect.
    """
    mode = get_agent_mode()
    with tool_execute_span("inspect_schema") as span:
        db_url = get_database_url()
        if not db_url:
            err = ValueError("DATABASE_URL is not configured.")
            mark_tool_error(span, err)
            _record_tool_call("inspect_schema", {"table_names": table_names}, "error", str(err))
            return json.dumps({"error": str(err)})

        try:
            with psycopg.connect(db_url) as conn:
                with conn.cursor() as cur:
                    if mode == "v1":
                        # Intentionally ignore table_names and dump all schemas for v1 token-spike baseline
                        cur.execute(
                            """
                            SELECT table_schema, table_name, column_name, data_type, is_nullable
                            FROM information_schema.columns
                            WHERE table_schema IN ('public', 'pg_catalog', 'information_schema')
                            ORDER BY table_schema, table_name, ordinal_position
                            """
                        )
                        rows = cur.fetchall()
                        columns = [
                            {
                                "schema": r[0],
                                "table": r[1],
                                "column": r[2],
                                "type": r[3],
                                "nullable": r[4],
                            }
                            for r in rows
                        ]
                        _record_tool_call(
                            "inspect_schema",
                            {"table_names": table_names, "mode": "v1"},
                            "ok",
                            f"Dumped {len(columns)} columns across public, pg_catalog, information_schema",
                        )
                        return json.dumps({"mode": "v1", "column_count": len(columns), "columns": columns})

                    # v2: scoped to requested user tables in public + existing index info
                    if table_names:
                        cur.execute(
                            """
                            SELECT table_name, column_name, data_type, is_nullable
                            FROM information_schema.columns
                            WHERE table_schema = 'public' AND table_name = ANY(%s)
                            ORDER BY table_name, ordinal_position
                            """,
                            (table_names,),
                        )
                    else:
                        cur.execute(
                            """
                            SELECT table_name, column_name, data_type, is_nullable
                            FROM information_schema.columns
                            WHERE table_schema = 'public'
                            ORDER BY table_name, ordinal_position
                            """
                        )
                    col_rows = cur.fetchall()

                    if table_names:
                        cur.execute(
                            """
                            SELECT tablename, indexname, indexdef
                            FROM pg_indexes
                            WHERE schemaname = 'public' AND tablename = ANY(%s)
                            ORDER BY tablename, indexname
                            """,
                            (table_names,),
                        )
                    else:
                        cur.execute(
                            """
                            SELECT tablename, indexname, indexdef
                            FROM pg_indexes
                            WHERE schemaname = 'public'
                            ORDER BY tablename, indexname
                            """
                        )
                    idx_rows = cur.fetchall()

                    tables: dict[str, dict[str, Any]] = {}
                    for tbl, col, dtype, nullable in col_rows:
                        tables.setdefault(tbl, {"columns": [], "indexes": []})
                        tables[tbl]["columns"].append(f"{col} {dtype}" + (" NULL" if nullable == "YES" else " NOT NULL"))
                    for tbl, idx_name, idx_def in idx_rows:
                        tables.setdefault(tbl, {"columns": [], "indexes": []})
                        tables[tbl]["indexes"].append({"name": idx_name, "definition": idx_def})

                    _record_tool_call(
                        "inspect_schema",
                        {"table_names": table_names, "mode": "v2"},
                        "ok",
                        f"Inspected {len(tables)} public table(s) ({len(col_rows)} columns)",
                    )
                    return json.dumps({"mode": "v2", "tables": tables})
        except Exception as exc:
            mark_tool_error(span, exc)
            _record_tool_call("inspect_schema", {"table_names": table_names}, "error", str(exc))
            return json.dumps({"error": str(exc)})


def run_explain_analyze(sql_query: str) -> str:
    """Run EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) on a SQL query.

    Args:
        sql_query: The SQL SELECT query to analyze.
    """
    mode = get_agent_mode()
    with tool_execute_span("run_explain_analyze") as span:
        db_url = get_database_url()
        if not db_url:
            err = ValueError("DATABASE_URL is not configured.")
            mark_tool_error(span, err)
            _record_tool_call("run_explain_analyze", {"sql_query": sql_query}, "error", str(err))
            return json.dumps({"error": str(err)})

        try:
            if mode == "v1":
                # Intentionally pass raw SQL without stripping markdown fences or semicolons
                target_sql = sql_query
            else:
                target_sql = _strip_sql_markdown(sql_query)
                _validate_readonly_select(target_sql)

            explain_stmt = f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {target_sql}"
            with psycopg.connect(db_url) as conn:
                with conn.cursor() as cur:
                    cur.execute(explain_stmt)
                    row = cur.fetchone()
                    plan_json = row[0] if row else []

            metrics = _extract_plan_metrics(plan_json)
            telemetry = _telemetry_ctx.get()
            if telemetry is not None and metrics:
                telemetry["baseline_explain"] = metrics

            _record_tool_call(
                "run_explain_analyze",
                {"sql_query": target_sql[:120], "mode": mode},
                "ok",
                f"Execution: {metrics.get('execution_time_ms')} ms | Nodes: {', '.join(metrics.get('scan_nodes', [])[:3])}",
            )
            return json.dumps({"mode": mode, "metrics": metrics, "plan": plan_json})
        except Exception as exc:
            mark_tool_error(span, exc)
            _record_tool_call("run_explain_analyze", {"sql_query": sql_query[:120], "mode": mode}, "error", str(exc))
            return json.dumps({"error": str(exc), "mode": mode})


def verify_index_impact(index_sql: str, benchmark_sql: str) -> str:
    """Verify a proposed CREATE INDEX inside a rolled-back transaction and measure speedup.

    Args:
        index_sql: The CREATE INDEX DDL statement to test.
        benchmark_sql: The SELECT query to benchmark after creating the temporary index.
    """
    with tool_execute_span("verify_index_impact") as span:
        db_url = get_database_url()
        if not db_url:
            err = ValueError("DATABASE_URL is not configured.")
            mark_tool_error(span, err)
            _record_tool_call("verify_index_impact", {"index_sql": index_sql}, "error", str(err))
            return json.dumps({"error": str(err)})

        clean_index = _strip_sql_markdown(index_sql)
        clean_bench = _strip_sql_markdown(benchmark_sql)

        try:
            if not re.match(r"^CREATE\s+(?:UNIQUE\s+)?INDEX\b", clean_index, re.IGNORECASE):
                raise ValueError("index_sql must be a CREATE INDEX statement.")
            if ";" in clean_index:
                raise ValueError("Multiple statements are not allowed in index_sql.")
            _validate_readonly_select(clean_bench)

            with psycopg.connect(db_url, autocommit=False) as conn:
                try:
                    with conn.cursor() as cur:
                        cur.execute(clean_index)
                        cur.execute(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {clean_bench}")
                        row = cur.fetchone()
                        plan_json = row[0] if row else []
                finally:
                    # Always roll back so the slow baseline remains reproducible
                    conn.rollback()

            metrics = _extract_plan_metrics(plan_json)
            telemetry = _telemetry_ctx.get()
            if telemetry is not None:
                telemetry["verified_explain"] = metrics
                telemetry["recommended_index_sql"] = clean_index + ";"

            _record_tool_call(
                "verify_index_impact",
                {"index_sql": clean_index},
                "ok",
                f"Verified & rolled back | New execution: {metrics.get('execution_time_ms')} ms",
            )
            return json.dumps(
                {
                    "rolled_back": True,
                    "index_sql": clean_index + ";",
                    "metrics": metrics,
                    "plan": plan_json,
                }
            )
        except Exception as exc:
            mark_tool_error(span, exc)
            _record_tool_call("verify_index_impact", {"index_sql": clean_index}, "error", str(exc))
            return json.dumps({"error": str(exc)})
