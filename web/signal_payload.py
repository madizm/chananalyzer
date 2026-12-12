from __future__ import annotations

import json
import sqlite3
from bisect import bisect_right
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT_DIR / "chan.db"
RUN_TABLE = "bsp_probability_scan_runs"
SIGNAL_TABLE = "bsp_probability_scan_signals"
TOP_INDUSTRY_LIMIT = 10
TOP_CONCEPT_LIMIT = 10
LIQUIDITY_LOOKBACK_DAYS = 20
LIQUIDITY_POOL_LIMITS: Dict[str, Optional[int]] = {
    "all": None,
    "top300": 300,
    "top800": 800,
}
_LIQUIDITY_RANK_CACHE: Dict[Tuple[str, int, str, int], Dict[str, Dict[str, Any]]] = {}


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def _json_loads(value: Any, default):
    if value in (None, ""):
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def _row_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return dict(row)


def _parse_run(row: sqlite3.Row) -> Dict[str, Any]:
    data = _row_dict(row)
    data["target_bsp_types"] = _json_loads(data.get("target_bsp_types"), [])
    data["dependency_bsp_types"] = _json_loads(data.get("dependency_bsp_types"), [])
    data["signal_sides"] = _json_loads(data.get("signal_sides"), [])
    data["thresholds"] = _json_loads(data.get("thresholds"), [])
    data["failures"] = _json_loads(data.get("failures"), {})
    data["summary"] = _json_loads(data.get("summary_json"), {})
    data.pop("summary_json", None)
    return data


def _optional_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_signal(row: sqlite3.Row) -> Dict[str, Any]:
    data = _row_dict(row)
    data["hit_min_prob"] = bool(data.get("hit_min_prob"))
    data["threshold_hits"] = _json_loads(data.get("threshold_hits"), {})
    data["feature_snapshot"] = _json_loads(data.get("feature_snapshot_json"), {})
    if isinstance(data["feature_snapshot"], dict):
        for key, value in data["feature_snapshot"].items():
            data.setdefault(key, value)
    data.pop("feature_snapshot_json", None)
    data["quality_probability"] = _optional_float(data.get("quality_probability"))
    data["composite_score"] = _optional_float(data.get("composite_score"))
    data["attributions"] = _json_loads(data.get("attributions_json"), None)
    data.pop("attributions_json", None)
    data["top_reasons"] = data.get("top_reasons") or ""
    data["name"] = data.get("name") or data.get("code")
    data["chart_url"] = _chart_url(data)
    return data


def _chart_url(signal: Dict[str, Any]) -> str:
    end_dt = datetime.now()
    begin_dt = _add_months(end_dt, -4)
    begin = begin_dt.date().isoformat()
    end = end_dt.date().isoformat()
    params = {
        "code": signal.get("code", ""),
        "lv": "30m",
        "data_src": "CACHE_DB",
        "x_range": "500",
    }
    if begin:
        params["begin"] = begin
    if end:
        params["end"] = end
    return f"/chart?{urlencode(params)}"


def _add_months(dt: datetime, months: int) -> datetime:
    month = dt.month - 1 + months
    year = dt.year + month // 12
    month = month % 12 + 1
    days_in_month = [31, 29 if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    day = min(dt.day, days_in_month[month - 1])
    return dt.replace(year=year, month=month, day=day)


def _empty_payload(message: str) -> Dict[str, Any]:
    return {
        "available": False,
        "message": message,
        "runs": [],
        "selected_run": None,
        "summary": {},
        "market_regime": {"available": False},
        "signals": [],
        "stats": {
            "probability_distribution": [],
            "side_stats": [],
            "industry_stats": [],
            "concept_stats": [],
        },
    }


def build_market_regime_status(
    conn: sqlite3.Connection,
    *,
    benchmark_code: str = "000300.SH",
    benchmark_name: str = "沪深300",
    kl_type: str = "30M",
    ma_bars: int = 40,
) -> Dict[str, Any]:
    """Compute real-time CSI300 30M MA40 regime gate + latest industry breadth context."""
    if not _table_exists(conn, "kline_data"):
        return {"available": False}
    try:
        rows = conn.execute(
            """
            SELECT date, close
            FROM kline_data
            WHERE code = ? AND kl_type = ?
            ORDER BY date DESC
            LIMIT ?
            """,
            (benchmark_code, kl_type, max(1, int(ma_bars))),
        ).fetchall()
    except sqlite3.Error:
        return {"available": False}

    if not rows:
        return {"available": False}

    closes = [float(r["close"]) for r in rows if r["close"] is not None]
    if not closes:
        return {"available": False}

    latest_time = str(rows[0]["date"] or "")
    latest_close = closes[0]
    ma_value = sum(closes) / float(len(closes))
    dist_pct = (latest_close - ma_value) / ma_value if ma_value > 1e-12 else 0.0
    allow_open = bool(latest_close >= ma_value)

    breadth_date: Optional[str] = None
    hot_ratio: Optional[float] = None
    ice_ratio: Optional[float] = None
    if _table_exists(conn, "industry_breadth_daily"):
        try:
            d_row = conn.execute(
                """
                SELECT MAX(date) AS max_d
                FROM industry_breadth_daily
                WHERE source = 'industry' AND metric = 'price'
                """
            ).fetchone()
            if d_row and d_row["max_d"]:
                breadth_date = str(d_row["max_d"])
                b_rows = conn.execute(
                    """
                    SELECT short
                    FROM industry_breadth_daily
                    WHERE source = 'industry' AND metric = 'price' AND date = ?
                    """,
                    (breadth_date,),
                ).fetchall()
                vals = [float(r["short"]) for r in b_rows if r["short"] is not None]
                if vals:
                    hot_ratio = sum(1 for v in vals if v >= 80.0) / float(len(vals))
                    ice_ratio = sum(1 for v in vals if v <= 20.0) / float(len(vals))
        except sqlite3.Error:
            pass

    return {
        "available": True,
        "benchmark_code": benchmark_code,
        "benchmark_name": benchmark_name,
        "kl_type": kl_type,
        "ma_bars": int(ma_bars),
        "sample_bars": len(closes),
        "latest_time": latest_time,
        "latest_close": round(latest_close, 2),
        "ma_value": round(ma_value, 2),
        "dist_pct": round(dist_pct, 5),
        "allow_open": allow_open,
        "status": "allow" if allow_open else "defensive",
        "label": "允许开仓（站上30M MA40）" if allow_open else "建议防御（跌破30M MA40）",
        "advice": (
            "沪深300站上30M MA40，建议优先使用「大盘一买Top5% / 二买精选」，配合移动止盈（+3%启动、回撤3%止盈）把握波段。"
            if allow_open
            else "沪深300位于30M MA40下方，回测显示宜控仓防御，仅关注流动性Top300内Top5%买点并收紧止盈止损。"
        ),
        "breadth_date": breadth_date,
        "hot_ratio": round(hot_ratio, 4) if hot_ratio is not None else None,
        "ice_ratio": round(ice_ratio, 4) if ice_ratio is not None else None,
    }


def list_signal_runs(limit: int = 20, db_path: Path = DEFAULT_DB_PATH) -> Dict[str, Any]:
    if not db_path.exists():
        return {"available": False, "runs": []}
    with _connect(db_path) as conn:
        if not _table_exists(conn, RUN_TABLE):
            return {"available": False, "runs": []}
        rows = conn.execute(
            f"""
            SELECT id, started_at, finished_at, model_name, target_group, target_bsp_types,
                   begin_time, end_time, min_prob, recent_bars,
                   scan_code_count, success_code_count, failure_code_count,
                   candidate_count, filtered_count, buy_candidate_count, sell_candidate_count,
                   created_at
            FROM {RUN_TABLE}
            ORDER BY id DESC
            LIMIT ?
            """,
            (max(1, min(limit, 100)),),
        ).fetchall()
    return {"available": True, "runs": [_parse_run(row) for row in rows]}


def _latest_run_id(conn: sqlite3.Connection) -> Optional[int]:
    row = conn.execute(f"SELECT id FROM {RUN_TABLE} ORDER BY id DESC LIMIT 1").fetchone()
    return int(row["id"]) if row else None


def _load_run(conn: sqlite3.Connection, run_id: Optional[int]) -> Optional[Dict[str, Any]]:
    selected_id = run_id if run_id is not None else _latest_run_id(conn)
    if selected_id is None:
        return None
    row = conn.execute(f"SELECT * FROM {RUN_TABLE} WHERE id=?", (selected_id,)).fetchone()
    return _parse_run(row) if row else None


def _load_signals(conn: sqlite3.Connection, run_id: int) -> List[Dict[str, Any]]:
    if not _table_exists(conn, "stock_info"):
        rows = conn.execute(
            f"""
            SELECT *
            FROM {SIGNAL_TABLE}
            WHERE run_id=?
            ORDER BY probability DESC, open_time DESC, code ASC, signal_side ASC
            """,
            (run_id,),
        ).fetchall()
        return [_parse_signal(row) for row in rows]

    rows = conn.execute(
        f"""
        SELECT s.*, i.name, i.industry, i.area
        FROM {SIGNAL_TABLE} AS s
        LEFT JOIN stock_info AS i ON i.code = s.code
        WHERE s.run_id=?
        ORDER BY s.probability DESC, s.open_time DESC, s.code ASC, s.signal_side ASC
        """,
        (run_id,),
    ).fetchall()
    return [_parse_signal(row) for row in rows]


def _attach_concepts(conn: sqlite3.Connection, signals: List[Dict[str, Any]]) -> None:
    if not signals or not _table_exists(conn, "tdx_concept_sector_stocks") or not _table_exists(conn, "tdx_concept_sectors"):
        for signal in signals:
            signal["concepts"] = []
        return

    codes = sorted({str(signal.get("code") or "") for signal in signals if signal.get("code")})
    concept_by_code: Dict[str, List[Dict[str, str]]] = {code: [] for code in codes}
    for offset in range(0, len(codes), 800):
        batch = codes[offset:offset + 800]
        placeholders = ",".join("?" for _ in batch)
        rows = conn.execute(
            f"""
            SELECT t.code AS stock_code, s.code AS concept_code, s.name AS concept_name
            FROM tdx_concept_sector_stocks AS t
            JOIN tdx_concept_sectors AS s ON s.code = t.sector_code
            WHERE t.code IN ({placeholders})
            ORDER BY s.name, s.code
            """,
            batch,
        ).fetchall()
        for row in rows:
            concept_by_code.setdefault(row["stock_code"], []).append({
                "code": row["concept_code"],
                "name": row["concept_name"],
            })

    for signal in signals:
        signal["concepts"] = concept_by_code.get(str(signal.get("code") or ""), [])


def _is_a_share_stock_code(code: str) -> bool:
    clean = str(code or "").strip()
    return len(clean) == 6 and clean.isdigit()


def _load_liquidity_ranks(
    conn: sqlite3.Connection,
    *,
    db_path: Path,
    lookback_days: int = LIQUIDITY_LOOKBACK_DAYS,
) -> Dict[str, Dict[str, Any]]:
    """Compute market-wide 20-day average daily turnover ranks for 6-digit A-share stocks.

    Uses the `(code, kl_type, timestamp)` index on `kline_data` and caches by
    `(db_path, mtime_ns, latest_day_ts, lookback_days)` for sub-millisecond UI filtering.
    """
    if not _table_exists(conn, "kline_data"):
        return {}

    n_days = max(1, int(lookback_days))
    try:
        day_rows = conn.execute(
            """
            SELECT timestamp
            FROM kline_data
            WHERE code = '000300.SH' AND kl_type = 'DAY'
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (n_days,),
        ).fetchall()
        if not day_rows:
            day_rows = conn.execute(
                """
                SELECT DISTINCT timestamp
                FROM kline_data
                WHERE kl_type = 'DAY'
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (n_days,),
            ).fetchall()
    except sqlite3.Error:
        return {}

    if not day_rows:
        return {}

    latest_ts = str(day_rows[0]["timestamp"])
    min_ts = str(day_rows[-1]["timestamp"])
    try:
        mtime_ns = int(db_path.stat().st_mtime_ns)
    except OSError:
        mtime_ns = 0
    cache_key = (str(db_path.resolve()), mtime_ns, latest_ts, n_days)
    cached = _LIQUIDITY_RANK_CACHE.get(cache_key)
    if cached is not None:
        return cached

    codes: List[str] = []
    if _table_exists(conn, "stock_info"):
        try:
            codes = [
                str(r["code"]).strip()
                for r in conn.execute("SELECT code FROM stock_info").fetchall()
                if _is_a_share_stock_code(str(r["code"]))
            ]
        except sqlite3.Error:
            codes = []
    if not codes:
        try:
            codes = [
                str(r["code"]).strip()
                for r in conn.execute(
                    "SELECT DISTINCT code FROM kline_data WHERE kl_type = 'DAY' AND timestamp >= ?",
                    (min_ts,),
                ).fetchall()
                if _is_a_share_stock_code(str(r["code"]))
            ]
        except sqlite3.Error:
            return {}

    avg_amt_wan: Dict[str, float] = {}
    for offset in range(0, len(codes), 800):
        batch = codes[offset : offset + 800]
        placeholders = ",".join("?" for _ in batch)
        try:
            rows = conn.execute(
                f"""
                SELECT code, AVG(amount) AS avg_amt
                FROM kline_data
                WHERE code IN ({placeholders})
                  AND kl_type = 'DAY'
                  AND timestamp >= ?
                  AND amount > 0
                GROUP BY code
                """,
                [*batch, min_ts],
            ).fetchall()
        except sqlite3.Error:
            continue
        for r in rows:
            if r["avg_amt"] is not None:
                avg_amt_wan[str(r["code"]).strip()] = float(r["avg_amt"])

    ranked_items = sorted(avg_amt_wan.items(), key=lambda item: (-item[1], item[0]))
    result: Dict[str, Dict[str, Any]] = {}
    for idx, (code, amt_wan) in enumerate(ranked_items, start=1):
        result[code] = {
            "liquidity_rank": idx,
            "avg_daily_amount_yi": round(amt_wan / 10_000.0, 2),
        }

    # Keep cache bounded
    if len(_LIQUIDITY_RANK_CACHE) > 8:
        _LIQUIDITY_RANK_CACHE.clear()
    _LIQUIDITY_RANK_CACHE[cache_key] = result
    return result


def _attach_liquidity(
    conn: sqlite3.Connection,
    signals: List[Dict[str, Any]],
    *,
    db_path: Path,
) -> int:
    if not signals:
        return 0
    ranks = _load_liquidity_ranks(conn, db_path=db_path)
    for signal in signals:
        info = ranks.get(str(signal.get("code") or "").strip())
        if info is not None:
            signal["liquidity_rank"] = info["liquidity_rank"]
            signal["avg_daily_amount_yi"] = info["avg_daily_amount_yi"]
        else:
            signal["liquidity_rank"] = None
            signal["avg_daily_amount_yi"] = None
    return len(ranks)


def _passes_liquidity_pool(signal: Dict[str, Any], liquidity_pool: str) -> bool:
    top_n = LIQUIDITY_POOL_LIMITS.get(liquidity_pool)
    if top_n is None:
        return True
    rank = signal.get("liquidity_rank")
    return rank is not None and int(rank) <= top_n


def _attach_quality_percentiles(
    signals: List[Dict[str, Any]],
    *,
    liquidity_pool: str = "all",
    quality_top_pct: float = 0.0,
) -> Dict[Tuple[str, str], float]:
    """Attach cross-sectional quality_percentile within each `(target_group, signal_side)` cohort.

    When `liquidity_pool` is `top300` or `top800`, computes the reference distribution
    within that liquidity pool so high-volatility micro-caps do not distort large-cap ranks.
    Returns `{(target_group, signal_side): quantile_cutoff}` when `quality_top_pct > 0`.
    """
    pools: Dict[Tuple[str, str], List[float]] = {}
    for signal in signals:
        if not _passes_liquidity_pool(signal, liquidity_pool):
            continue
        q_val = _optional_float(signal.get("quality_probability"))
        if q_val is None:
            continue
        key = (str(signal.get("target_group") or ""), str(signal.get("signal_side") or ""))
        pools.setdefault(key, []).append(q_val)

    sorted_pools: Dict[Tuple[str, str], List[float]] = {k: sorted(v) for k, v in pools.items()}
    cutoffs: Dict[Tuple[str, str], float] = {}
    if 0.0 < quality_top_pct < 1.0:
        for k, vals in sorted_pools.items():
            if vals:
                cutoffs[k] = float(np.quantile(vals, 1.0 - quality_top_pct))

    for signal in signals:
        q_val = _optional_float(signal.get("quality_probability"))
        key = (str(signal.get("target_group") or ""), str(signal.get("signal_side") or ""))
        vals = sorted_pools.get(key)
        if q_val is None or not vals or not _passes_liquidity_pool(signal, liquidity_pool):
            signal["quality_percentile"] = None
            signal["quality_top_pct_rank"] = None
            continue
        pctl = bisect_right(vals, q_val) / float(len(vals))
        signal["quality_percentile"] = round(pctl, 4)
        # Human-friendly "Top X%" rank (e.g. 0.05 means Top 5%)
        signal["quality_top_pct_rank"] = round(max(1.0 / len(vals), 1.0 - pctl + (1.0 / len(vals))), 4)

    return cutoffs


def _metric_value(signal: Dict[str, Any], metric: str) -> Optional[float]:
    if metric == "quality":
        return _optional_float(signal.get("quality_probability"))
    if metric == "composite":
        return _optional_float(signal.get("composite_score"))
    return _optional_float(signal.get("probability"))


def _distribution(signals: List[Dict[str, Any]], min_prob: float, metric: str = "probability") -> List[Dict[str, Any]]:
    buckets = [
        {
            "bucket": f"{idx / 10:.1f}-{(idx + 1) / 10:.1f}",
            "score_min": idx / 10,
            "score_max": (idx + 1) / 10,
            "count": 0,
            "side_stats": [],
            "industry_stats": [],
            "concept_stats": [],
            "_signals": [],
        }
        for idx in range(10)
    ]
    for signal in signals:
        score = _metric_value(signal, metric)
        if score is None:
            continue
        idx = max(0, min(9, int(score * 10)))
        buckets[idx]["count"] += 1
        buckets[idx]["_signals"].append(signal)
    for bucket in buckets:
        bucket["side_stats"] = _side_stats(bucket["_signals"], min_prob)
        bucket["industry_stats"] = _industry_stats(bucket["_signals"])
        bucket["concept_stats"] = _concept_stats(bucket["_signals"])
        bucket.pop("_signals", None)
    return buckets


def _avg_optional(items: List[Dict[str, Any]], key: str) -> Optional[float]:
    vals = [float(item[key]) for item in items if item.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def _side_stats(signals: List[Dict[str, Any]], min_prob: float) -> List[Dict[str, Any]]:
    rows = []
    for side in ("buy", "sell"):
        items = [signal for signal in signals if signal.get("signal_side") == side]
        high_items = [signal for signal in items if float(signal.get("probability") or 0.0) >= min_prob]
        rows.append({
            "signal_side": side,
            "candidate_count": len(items),
            "high_score_count": len(high_items),
            "avg_probability": sum(float(item.get("probability") or 0.0) for item in items) / len(items) if items else None,
            "max_probability": max((float(item.get("probability") or 0.0) for item in items), default=None),
            "avg_quality": _avg_optional(items, "quality_probability"),
            "avg_composite": _avg_optional(items, "composite_score"),
            "code_count": len({item.get("code") for item in items}),
        })
    return rows


def _industry_stats(signals: List[Dict[str, Any]], limit: int = TOP_INDUSTRY_LIMIT) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for signal in signals:
        industry = signal.get("industry") or "未分类"
        grouped.setdefault(industry, []).append(signal)
    rows = []
    for industry, items in grouped.items():
        rows.append({
            "industry": industry,
            "candidate_count": len(items),
            "buy_count": sum(1 for item in items if item.get("signal_side") == "buy"),
            "sell_count": sum(1 for item in items if item.get("signal_side") == "sell"),
            "code_count": len({item.get("code") for item in items}),
            "avg_probability": sum(float(item.get("probability") or 0.0) for item in items) / len(items) if items else None,
            "max_probability": max((float(item.get("probability") or 0.0) for item in items), default=None),
            "avg_quality": _avg_optional(items, "quality_probability"),
            "avg_composite": _avg_optional(items, "composite_score"),
        })
    rows.sort(key=lambda item: (-item["candidate_count"], -(item["avg_probability"] or 0.0), item["industry"]))
    return rows[:limit]


def _concept_stats(signals: List[Dict[str, Any]], limit: int = TOP_CONCEPT_LIMIT) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    concept_name_by_key: Dict[str, str] = {}
    for signal in signals:
        concepts = signal.get("concepts") or []
        if not concepts:
            grouped.setdefault("未分类", []).append(signal)
            concept_name_by_key["未分类"] = "未分类"
            continue
        for concept in concepts:
            concept_code = concept.get("code") or concept.get("name") or "未分类"
            concept_name_by_key[concept_code] = concept.get("name") or concept_code
            grouped.setdefault(concept_code, []).append(signal)

    rows = []
    for concept_code, items in grouped.items():
        rows.append({
            "concept_code": concept_code,
            "concept_name": concept_name_by_key.get(concept_code, concept_code),
            "candidate_count": len(items),
            "buy_count": sum(1 for item in items if item.get("signal_side") == "buy"),
            "sell_count": sum(1 for item in items if item.get("signal_side") == "sell"),
            "code_count": len({item.get("code") for item in items}),
            "avg_probability": sum(float(item.get("probability") or 0.0) for item in items) / len(items) if items else None,
            "max_probability": max((float(item.get("probability") or 0.0) for item in items), default=None),
            "avg_quality": _avg_optional(items, "quality_probability"),
            "avg_composite": _avg_optional(items, "composite_score"),
        })
    rows.sort(key=lambda item: (-item["candidate_count"], -(item["avg_probability"] or 0.0), item["concept_name"]))
    return rows[:limit]


def _industry_options(signals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, set] = {}
    for signal in signals:
        industry = signal.get("industry") or "未分类"
        grouped.setdefault(industry, set()).add(signal.get("code"))
    return [
        {"industry": industry, "code_count": len(codes)}
        for industry, codes in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0]))
    ]


def _concept_options(signals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, set] = {}
    name_by_code: Dict[str, str] = {}
    for signal in signals:
        for concept in signal.get("concepts") or []:
            concept_code = concept.get("code") or concept.get("name")
            if not concept_code:
                continue
            name_by_code[concept_code] = concept.get("name") or concept_code
            grouped.setdefault(concept_code, set()).add(signal.get("code"))
    return [
        {"concept_code": concept_code, "concept_name": name_by_code.get(concept_code, concept_code), "code_count": len(codes)}
        for concept_code, codes in sorted(grouped.items(), key=lambda item: (-len(item[1]), name_by_code.get(item[0], item[0])))
    ]


def _parse_date_filter(value: Optional[str], is_end: bool = False) -> Optional[datetime]:
    if not value:
        return None
    clean = value.strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M"):
        try:
            parsed = datetime.strptime(clean, fmt)
            if fmt in ("%Y-%m-%d", "%Y/%m/%d") and is_end:
                return parsed + timedelta(days=1) - timedelta(seconds=1)
            return parsed
        except ValueError:
            continue
    raise ValueError(f"invalid date filter: {value}")


def _signal_time(signal: Dict[str, Any]) -> Optional[datetime]:
    try:
        value = signal.get("signal_time") or signal.get("open_time") or ""
        return datetime.strptime(str(value), "%Y/%m/%d %H:%M")
    except ValueError:
        return None


def _filter_signals(
    signals: List[Dict[str, Any]],
    *,
    side: str,
    min_prob: float,
    min_quality: float,
    liquidity_pool: str = "all",
    quality_top_pct: float = 0.0,
    quality_cutoffs: Optional[Dict[Tuple[str, str], float]] = None,
    score_metric: str,
    score_min: Optional[float],
    score_max: Optional[float],
    industry: str,
    concept: str,
    start_date: Optional[str],
    end_date: Optional[str],
) -> List[Dict[str, Any]]:
    start_dt = _parse_date_filter(start_date)
    end_dt = _parse_date_filter(end_date, is_end=True)
    filtered = []
    for signal in signals:
        probability = float(signal.get("probability") or 0.0)
        quality_probability = _optional_float(signal.get("quality_probability"))
        if side != "both" and signal.get("signal_side") != side:
            continue
        if not _passes_liquidity_pool(signal, liquidity_pool):
            continue
        if industry and industry != "all" and (signal.get("industry") or "未分类") != industry:
            continue
        if concept and concept != "all":
            concepts = signal.get("concepts") or []
            if not any(concept in {item.get("code"), item.get("name")} for item in concepts):
                continue
        if score_min is not None or score_max is not None:
            bucket_score = _metric_value(signal, score_metric)
            if bucket_score is None:
                continue
            if score_min is not None and bucket_score < score_min:
                continue
            if score_max is not None:
                if score_max >= 1.0:
                    if bucket_score > 1.0:
                        continue
                elif bucket_score >= score_max:
                    continue
        else:
            if probability < min_prob:
                continue
            if min_quality > 0.0 and (quality_probability is None or quality_probability < min_quality):
                continue
            if 0.0 < quality_top_pct < 1.0:
                if quality_probability is None:
                    continue
                key = (str(signal.get("target_group") or ""), str(signal.get("signal_side") or ""))
                cutoff = (quality_cutoffs or {}).get(key)
                if cutoff is not None and quality_probability < cutoff - 1e-12:
                    continue
        open_dt = _signal_time(signal)
        if start_dt is not None and (open_dt is None or open_dt < start_dt):
            continue
        if end_dt is not None and (open_dt is None or open_dt > end_dt):
            continue
        filtered.append(signal)
    return filtered


def _sort_signals(signals: List[Dict[str, Any]], sort_by: str) -> List[Dict[str, Any]]:
    if sort_by == "quality":
        return sorted(
            signals,
            key=lambda s: (
                s.get("quality_probability") is not None,
                float(s.get("quality_probability") or -1.0),
                float(s.get("probability") or 0.0),
                str(s.get("signal_time") or s.get("open_time") or ""),
            ),
            reverse=True,
        )
    if sort_by == "composite":
        return sorted(
            signals,
            key=lambda s: (
                s.get("composite_score") is not None,
                float(s.get("composite_score") or -1.0),
                float(s.get("quality_probability") or -1.0),
                float(s.get("probability") or 0.0),
            ),
            reverse=True,
        )
    if sort_by == "time":
        return sorted(
            signals,
            key=lambda s: (
                str(s.get("signal_time") or s.get("open_time") or ""),
                float(s.get("composite_score") if s.get("composite_score") is not None else s.get("probability") or 0.0),
            ),
            reverse=True,
        )
    return sorted(
        signals,
        key=lambda s: (
            float(s.get("probability") or 0.0),
            float(s.get("quality_probability") or -1.0),
            str(s.get("signal_time") or s.get("open_time") or ""),
        ),
        reverse=True,
    )


def _attach_atr_position_sizing(
    conn: sqlite3.Connection,
    signals: List[Dict[str, Any]],
    *,
    atr_period: int = 14,
    base_pos_pct: float = 0.10,
    atr_ref_pct: float = 0.018,
    atr_min_position_pct: float = 0.03,
    atr_max_position_pct: float = 0.15,
) -> None:
    """Attach causal latest 30M ATR14% and inverse-volatility suggested weight to filtered signals."""
    if not signals:
        return
    from Debug.bsp_portfolio_backtest import compute_atr_position_weight

    codes = sorted({str(s.get("code") or "").strip() for s in signals if s.get("code")})
    atr_by_code: Dict[str, Optional[float]] = {}
    if _table_exists(conn, "kline_data") and codes:
        fetch_bars = max(atr_period + 2, 16)
        for code in codes:
            try:
                rows = conn.execute(
                    """
                    SELECT open, high, low, close
                    FROM kline_data
                    WHERE code = ? AND kl_type = '30M'
                    ORDER BY timestamp DESC
                    LIMIT ?
                    """,
                    (code, fetch_bars),
                ).fetchall()
            except sqlite3.Error:
                rows = []
            if len(rows) < 2:
                atr_by_code[code] = None
                continue
            chron = list(reversed(rows))
            trs: List[float] = []
            prev_c = float(chron[0]["open"])
            for r in chron:
                h = float(r["high"])
                l = float(r["low"])
                c = float(r["close"])
                trs.append(max(h - l, abs(h - prev_c), abs(l - prev_c)))
                prev_c = c
            tail = trs[-atr_period:]
            last_close = float(chron[-1]["close"])
            if tail and last_close > 0:
                atr_by_code[code] = (sum(tail) / float(len(tail))) / last_close
            else:
                atr_by_code[code] = None

    for signal in signals:
        code = str(signal.get("code") or "").strip()
        atr_pct = _optional_float(signal.get("entry_atr_14_pct"))
        if atr_pct is None or atr_pct <= 0:
            atr_pct = atr_by_code.get(code)
        weight = compute_atr_position_weight(
            atr_pct,
            base_pos_pct=base_pos_pct,
            atr_ref_pct=atr_ref_pct,
            atr_min_position_pct=atr_min_position_pct,
            atr_max_position_pct=atr_max_position_pct,
        )
        signal["atr_14_pct"] = round(float(atr_pct), 5) if atr_pct is not None else None
        signal["suggested_weight_pct"] = round(float(weight), 4)


def _apply_industry_cap(signals: List[Dict[str, Any]], max_per_industry: int) -> Tuple[List[Dict[str, Any]], int]:
    """Keep at most `max_per_industry` highest-ranked signals per non-empty industry."""
    cap = int(max_per_industry or 0)
    if cap <= 0:
        return list(signals), 0
    kept: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    trimmed = 0
    for signal in signals:
        ind = str(signal.get("industry") or "").strip()
        if ind:
            cur = counts.get(ind, 0)
            if cur >= cap:
                trimmed += 1
                continue
            counts[ind] = cur + 1
        kept.append(signal)
    return kept, trimmed


def build_signal_dashboard(
    *,
    run_id: Optional[int] = None,
    min_prob: float = 0.60,
    min_quality: float = 0.0,
    liquidity_pool: str = "all",
    quality_top_pct: float = 0.0,
    max_per_industry: int = 0,
    sort_by: str = "probability",
    score_min: Optional[float] = None,
    score_max: Optional[float] = None,
    side: str = "both",
    industry: str = "all",
    concept: str = "all",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    limit: int = 200,
    db_path: Path = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    if not db_path.exists():
        return _empty_payload("扫描数据库不存在，请先运行模型扫描。")

    clean_pool = liquidity_pool if liquidity_pool in LIQUIDITY_POOL_LIMITS else "all"
    clean_top_pct = float(quality_top_pct or 0.0)

    with _connect(db_path) as conn:
        if not _table_exists(conn, RUN_TABLE) or not _table_exists(conn, SIGNAL_TABLE):
            return _empty_payload("扫描结果表不存在，请先运行模型扫描。")
        selected_run = _load_run(conn, run_id)
        if selected_run is None:
            return _empty_payload("暂无扫描记录。")
        all_signals = _load_signals(conn, int(selected_run["id"]))
        _attach_concepts(conn, all_signals)
        liquidity_universe_size = _attach_liquidity(conn, all_signals, db_path=db_path)
        market_regime = build_market_regime_status(conn)
        runs = list_signal_runs(limit=20, db_path=db_path)["runs"]

    has_quality = any(signal.get("quality_probability") is not None for signal in all_signals)
    score_metric = sort_by if (sort_by in ("quality", "composite") and has_quality) else "probability"
    quality_cutoffs = _attach_quality_percentiles(
        all_signals,
        liquidity_pool=clean_pool,
        quality_top_pct=clean_top_pct,
    )

    filtered = _filter_signals(
        all_signals,
        side=side,
        min_prob=min_prob,
        min_quality=min_quality,
        liquidity_pool=clean_pool,
        quality_top_pct=clean_top_pct,
        quality_cutoffs=quality_cutoffs,
        score_metric=score_metric,
        score_min=score_min,
        score_max=score_max,
        industry=industry,
        concept=concept,
        start_date=start_date,
        end_date=end_date,
    )
    filtered = _sort_signals(filtered, sort_by)
    clean_max_ind = max(0, int(max_per_industry or 0))
    filtered, trimmed_by_industry = _apply_industry_cap(filtered, clean_max_ind)
    filtered = filtered[:max(1, min(limit, 1000))]
    with _connect(db_path) as conn:
        _attach_atr_position_sizing(conn, filtered)
    active_group = str(selected_run.get("target_group") or "")
    effective_side_cutoff = (
        quality_cutoffs.get((active_group, side))
        if side in ("buy", "sell")
        else quality_cutoffs.get((active_group, "buy"))
    )
    summary_payload = dict(selected_run.get("summary") or selected_run)
    summary_payload["has_quality"] = has_quality
    summary_payload["avg_quality"] = _avg_optional(all_signals, "quality_probability")
    summary_payload["avg_composite"] = _avg_optional(all_signals, "composite_score")
    summary_payload["liquidity_universe_size"] = liquidity_universe_size
    summary_payload["quality_top_pct_cutoff"] = round(effective_side_cutoff, 4) if effective_side_cutoff is not None else None
    summary_payload["max_per_industry"] = clean_max_ind
    summary_payload["trimmed_by_industry"] = trimmed_by_industry
    try:
        from Common.ModelUniverse import EQUITY_UNIVERSE, resolve_quality_blend_specs

        active_universe = str(selected_run.get("universe") or EQUITY_UNIVERSE)
        specs = resolve_quality_blend_specs(active_universe, active_group, "buy")
        avail = [d for d, _w in specs if (ROOT_DIR / "Debug" / "model_output" / d / "model.pkl").exists()]
        if len(avail) > 1:
            summary_payload["quality_model_tag"] = "全A+Top800集成"
        elif len(avail) == 1:
            summary_payload["quality_model_tag"] = "全A质量模型"
    except Exception:
        pass

    return {
        "available": True,
        "message": "",
        "runs": runs,
        "selected_run": selected_run,
        "summary": summary_payload,
        "market_regime": market_regime,
        "has_quality": has_quality,
        "score_metric": score_metric,
        "signals": filtered,
        "stats": {
            "probability_distribution": _distribution(all_signals, min_prob, metric=score_metric),
            "side_stats": _side_stats(all_signals, min_prob),
            "industry_stats": _industry_stats(all_signals),
            "concept_stats": _concept_stats(all_signals),
        },
        "industry_options": _industry_options(all_signals),
        "concept_options": _concept_options(all_signals),
        "filters": {
            "run_id": selected_run["id"],
            "min_prob": min_prob,
            "min_quality": min_quality,
            "liquidity_pool": clean_pool,
            "quality_top_pct": clean_top_pct,
            "quality_top_pct_cutoff": round(effective_side_cutoff, 4) if effective_side_cutoff is not None else None,
            "max_per_industry": clean_max_ind,
            "sort_by": sort_by,
            "score_metric": score_metric,
            "score_min": score_min,
            "score_max": score_max,
            "side": side,
            "industry": industry,
            "concept": concept,
            "start_date": start_date,
            "end_date": end_date,
            "limit": limit,
        },
    }
