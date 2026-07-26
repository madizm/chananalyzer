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
        "items": items,
    }


def _empty_payload() -> dict[str, Any]:
    return {
        "count": 0,
        "summary": {"dayCovered": 0, "minuteCovered": 0, "latestData": ""},
        "stabilityModels": [],
        "items": [],
    }


def _display_time(value: Any) -> str:
    return str(value or "").removesuffix(".000000")


def _stability_models(
    registry: StabilityModelRegistry | None,
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if registry is None or not items:
        return []
    models = []
    for label_group in ("first", "second"):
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
