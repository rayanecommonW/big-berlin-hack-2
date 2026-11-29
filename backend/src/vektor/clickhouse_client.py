"""Real-time ClickHouse observability and benchmark analytics client.

All queries use ClickHouse HTTP parameterized query bindings (`param_*`) to prevent
SQL injection. Writes are async and fail-safe so hardware control never blocks if
ClickHouse is temporarily unreachable.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from .config import VektorConfig

log = logging.getLogger("vektor.clickhouse")


class ClickHouseTelemetry:
    def __init__(self, cfg: VektorConfig) -> None:
        self.cfg = cfg
        self.available = False
        self._client = httpx.AsyncClient(
            base_url=cfg.clickhouse_url,
            auth=(cfg.clickhouse_user, cfg.clickhouse_password),
            timeout=5.0,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def ping(self) -> bool:
        try:
            r = await self._client.get("/", params={"query": "SELECT 1"})
            self.available = r.status_code == 200 and r.text.strip() == "1"
        except Exception:
            self.available = False
        return self.available

    async def _insert_json(self, table: str, rows: list[dict[str, Any]]) -> bool:
        if not rows:
            return True
        allowed = {
            "inference_telemetry",
            "joint_telemetry",
            "throw_events",
            "eval_benchmarks",
        }
        if table not in allowed:
            raise ValueError(f"Unknown ClickHouse table: {table}")
        body = "\n".join(json.dumps(row, separators=(",", ":")) for row in rows)
        sql = f"INSERT INTO {self.cfg.clickhouse_db}.{table} FORMAT JSONEachRow"
        try:
            r = await self._client.post("/", params={"query": sql}, content=body.encode("utf-8"))
            if r.status_code == 200:
                self.available = True
                return True
            log.warning("ClickHouse insert %s failed (%d): %s", table, r.status_code, r.text[:200])
        except Exception as exc:
            log.debug("ClickHouse insert %s unavailable: %s", table, exc)
            self.available = False
        return False

    async def query_json(self, sql: str, params: dict[str, str | int | float] | None = None) -> list[dict[str, Any]]:
        q_params: dict[str, str] = {"query": f"{sql} FORMAT JSONEachRow"}
        if params:
            for k, v in params.items():
                q_params[f"param_{k}"] = str(v)
        try:
            r = await self._client.get("/", params=q_params)
            if r.status_code != 200:
                log.warning("ClickHouse query failed (%d): %s", r.status_code, r.text[:200])
                return []
            self.available = True
            lines = [ln for ln in r.text.splitlines() if ln.strip()]
            return [json.loads(ln) for ln in lines]
        except Exception as exc:
            log.debug("ClickHouse query unavailable: %s", exc)
            self.available = False
            return []

    async def record_inference(self, row: dict[str, Any]) -> None:
        await self._insert_json("inference_telemetry", [row])

    async def record_joints(self, row: dict[str, Any]) -> None:
        await self._insert_json("joint_telemetry", [row])

    async def record_throw(self, row: dict[str, Any]) -> None:
        await self._insert_json("throw_events", [row])

    async def record_eval_rows(self, rows: list[dict[str, Any]]) -> bool:
        return await self._insert_json("eval_benchmarks", rows)

    async def dashboard_summary(self, window_minutes: int = 120) -> dict[str, Any]:
        window_minutes = max(1, min(1440, int(window_minutes)))
        online = await self.ping()
        if not online:
            return {"connected": False, "window_minutes": window_minutes}

        inf_stats = await self.query_json(
            """
            SELECT
                model_variant,
                any(model_name) AS model_name,
                count() AS calls,
                round(quantile(0.50)(latency_ms), 1) AS p50_ms,
                round(quantile(0.95)(latency_ms), 1) AS p95_ms,
                round(avg(tokens_per_sec), 1) AS avg_tps,
                round(100.0 * avg(valid_json), 1) AS valid_json_pct,
                sum(safety_blocked) AS safety_blocks
            FROM vektor.inference_telemetry
            WHERE ts >= now() - toIntervalMinute({win:UInt32})
            GROUP BY model_variant
            ORDER BY calls DESC
            """,
            {"win": window_minutes},
        )

        action_dist = await self.query_json(
            """
            SELECT
                action,
                count() AS cnt,
                round(avg(latency_ms), 1) AS avg_ms
            FROM vektor.inference_telemetry
            WHERE ts >= now() - toIntervalMinute({win:UInt32})
            GROUP BY action
            ORDER BY cnt DESC
            LIMIT 12
            """,
            {"win": window_minutes},
        )

        latency_series = await self.query_json(
            """
            SELECT
                toStartOfInterval(ts, INTERVAL 5 SECOND) AS bucket,
                round(avg(latency_ms), 1) AS avg_ms,
                count() AS calls
            FROM vektor.inference_telemetry
            WHERE ts >= now() - toIntervalMinute({win:UInt32})
            GROUP BY bucket
            ORDER BY bucket DESC
            LIMIT 40
            """,
            {"win": window_minutes},
        )
        latency_series.reverse()

        joint_summary = await self.query_json(
            """
            SELECT
                count() AS samples,
                max(max_temp_c) AS peak_temp_c,
                round(min(min_volt), 2) AS min_volt,
                max(abs(max_load)) AS peak_load
            FROM vektor.joint_telemetry
            WHERE ts >= now() - toIntervalMinute({win:UInt32})
            """,
            {"win": window_minutes},
        )

        throws = await self.query_json(
            """
            SELECT
                toString(ts) AS ts,
                target_type,
                round(pan_deg, 1) AS pan_deg,
                throw_style,
                round(release_speed_mps, 2) AS speed_mps,
                round(release_elev_deg, 1) AS elev_deg,
                round(estimated_range_m, 2) AS range_m,
                dry_run,
                model_name
            FROM vektor.throw_events
            ORDER BY ts DESC
            LIMIT 15
            """
        )

        eval_summary = await self.query_json(
            """
            SELECT
                model_variant,
                any(model_name) AS model_name,
                count() AS n_rows,
                round(100.0 * avg(exact_match), 1) AS exact_pct,
                round(100.0 * avg(action_match), 1) AS action_pct,
                round(100.0 * avg(json_valid), 1) AS json_pct,
                round(100.0 * avg(safety_ok), 1) AS safety_pct,
                round(quantile(0.50)(latency_ms), 1) AS p50_ms
            FROM vektor.eval_benchmarks
            WHERE run_id = (SELECT argMax(run_id, ts) FROM vektor.eval_benchmarks)
            GROUP BY model_variant
            ORDER BY exact_pct DESC
            """
        )

        return {
            "connected": True,
            "window_minutes": window_minutes,
            "inference_by_variant": inf_stats,
            "action_distribution": action_dist,
            "latency_series": latency_series,
            "joint_health": joint_summary[0] if joint_summary else {},
            "recent_throws": throws,
            "eval_comparison": eval_summary,
        }
