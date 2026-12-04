from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from .stability_model_registry import (
    DEFAULT_DB_PATH,
    DEFAULT_STABILITY_MODEL_REGISTRY,
    TRACKED_INDEX_INDUSTRY,
    StabilityModelRegistry,
)


def build_index_dashboard(
    db_path: Path = DEFAULT_DB_PATH,
    model_registry: StabilityModelRegistry | None = DEFAULT_STABILITY_MODEL_REGISTRY,
) -> dict[str, Any]:
    path = Path(db_path)
    if not path.exists():
        return _empty_payload()

    try:
        with sqlite3.connect(path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT
                    stock.code,
                    stock.name,
                    SUM(CASE WHEN bars.kl_type = 'DAY' THEN 1 ELSE 0 END) AS day_bars,
                    SUM(CASE WHEN bars.kl_type = '30M' THEN 1 ELSE 0 END) AS minute_bars,
                    COALESCE(
                        MAX(CASE WHEN bars.kl_type = '30M' THEN bars.timestamp END),
                        MAX(CASE WHEN bars.kl_type = 'DAY' THEN bars.timestamp END)
                    ) AS latest_time,
                    (
                        SELECT latest.close
                        FROM kline_data AS latest
                        WHERE latest.code = stock.code
                          AND latest.kl_type IN ('30M', 'DAY')
                        ORDER BY
                            CASE WHEN latest.kl_type = '30M' THEN 0 ELSE 1 END,
                            latest.timestamp DESC,
                            latest.rowid DESC
                        LIMIT 1
                    ) AS latest_close
                FROM stock_info AS stock
                LEFT JOIN kline_data AS bars ON bars.code = stock.code
                WHERE stock.industry = ?
                GROUP BY stock.code, stock.name
                ORDER BY stock.code
                """,
                (TRACKED_INDEX_INDUSTRY,),
            ).fetchall()
            scan_runs, scan_signals = _latest_scan_results(conn)
    except sqlite3.Error:
        return _empty_payload()

    items = [
        {
            "code": str(row["code"]),
            "name": str(row["name"] or ""),
            "dayBars": int(row["day_bars"] or 0),
            "minuteBars": int(row["minute_bars"] or 0),
            "latestTime": _display_time(row["latest_time"]),
            "latestClose": (
                float(row["latest_close"])
                if row["latest_close"] is not None
                else None
            ),
            "chartUrl": (
                f"/chart?code={row['code']}&lv=30m&data_src=CACHE_DB"
            ),
            "scanSignals": scan_signals.get(str(row["code"]), {}),
        }
        for row in rows
    ]
    latest_data = max((item["latestTime"] for item in items), default="")
    return {
        "count": len(items),
        "summary": {
            "dayCovered": sum(item["dayBars"] > 0 for item in items),
            "minuteCovered": sum(item["minuteBars"] > 0 for item in items),
            "latestData": latest_data,
        },
        "stabilityModels": _stability_models(model_registry, items),
        "scanRuns": scan_runs,
        "items": items,
    }


def _empty_payload() -> dict[str, Any]:
    return {
        "count": 0,
        "summary": {"dayCovered": 0, "minuteCovered": 0, "latestData": ""},
        "stabilityModels": [],
        "scanRuns": {},
        "items": [],
    }


def _display_time(value: Any) -> str:
    return str(value or "").removesuffix(".000000")


def _latest_scan_results(
    conn: sqlite3.Connection,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[str, Any]]]]:
    try:
        run_rows = conn.execute(
            """
            WITH ranked_runs AS (
                SELECT id, target_group, finished_at, min_prob,
                       candidate_count, filtered_count,
                       ROW_NUMBER() OVER (
                           PARTITION BY target_group
                           ORDER BY finished_at DESC, id DESC
                       ) AS run_rank
                FROM bsp_probability_scan_runs
                WHERE universe = 'tracked_index'
            )
            SELECT id, target_group, finished_at, min_prob,
                   candidate_count, filtered_count
            FROM ranked_runs
            WHERE run_rank = 1
            ORDER BY target_group
            """
        ).fetchall()
    except sqlite3.Error:
        return {}, {}

    scan_runs = {
        str(row["target_group"]): {
            "runId": int(row["id"]),
            "finishedAt": str(row["finished_at"]),
            "minProbability": float(row["min_prob"]),
            "candidateCount": int(row["candidate_count"]),
            "filteredCount": int(row["filtered_count"]),
        }
        for row in run_rows
    }
    if not scan_runs:
        return {}, {}

    run_ids = [detail["runId"] for detail in scan_runs.values()]
    placeholders = ",".join("?" for _ in run_ids)
    signal_cols = {
        str(col["name"])
        for col in conn.execute("PRAGMA table_info(bsp_probability_scan_signals)").fetchall()
    }
    has_quality_cols = "quality_probability" in signal_cols and "composite_score" in signal_cols
    extra_select = ", quality_probability, composite_score" if has_quality_cols else ""
    signal_rows = conn.execute(
        f"""
        SELECT run_id, code, target_group, signal_side, probability,
               signal_time, price, hit_min_prob{extra_select}
        FROM bsp_probability_scan_signals
        WHERE run_id IN ({placeholders})
        ORDER BY probability DESC, signal_time DESC
        """,
        run_ids,
    ).fetchall()
    scan_signals: dict[str, dict[str, dict[str, Any]]] = {}
    for row in signal_rows:
        code = str(row["code"])
        target_group = str(row["target_group"])
        by_group = scan_signals.setdefault(code, {})
        if target_group in by_group:
            continue
        item_payload: dict[str, Any] = {
            "runId": int(row["run_id"]),
            "signalSide": str(row["signal_side"]),
            "probability": float(row["probability"]),
            "signalTime": str(row["signal_time"] or ""),
            "price": float(row["price"]),
            "hitMinProbability": bool(row["hit_min_prob"]),
        }
        if has_quality_cols:
            if row["quality_probability"] is not None:
                item_payload["qualityProbability"] = float(row["quality_probability"])
            if row["composite_score"] is not None:
                item_payload["compositeScore"] = float(row["composite_score"])
        by_group[target_group] = item_payload
    return scan_runs, scan_signals


def _stability_models(
    registry: StabilityModelRegistry | None,
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if registry is None or not items:
        return []
    label_groups = ["first", "second"]
    has_model_fn = getattr(registry, "has_model", None)
    if callable(has_model_fn) and (
        has_model_fn(items[0]["code"], "third", "buy")
        or has_model_fn(items[0]["code"], "third", "sell")
    ):
        label_groups.append("third")
    models = []
    for label_group in label_groups:
        for signal_side in ("buy", "sell"):
            try:
                models.append(
                    registry.describe_model(
                        items[0]["code"], label_group, signal_side
                    ).as_payload()
                )
            except (FileNotFoundError, ValueError) as exc:
                models.append(
                    {
                        "labelGroup": label_group,
                        "signalSide": signal_side,
                        "qualityStatus": "error",
                        "reason": str(exc),
                    }
                )
    return models
