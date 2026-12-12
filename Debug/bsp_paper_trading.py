"""Paper Trading (simulated live portfolio) tracking engine for Chan BSP ML signals.

Reuses the exact execution rules from `Debug.bsp_portfolio_backtest` so shadow accounts
maintain 100% parity with research backtests while capturing real-world:
- Signal drift / repaint audit (`signal_retained`)
- Execution gap & slippage (`fill_price` vs `signal_price`, manual live fills)
- Live rolling win-rate / profit-factor monitoring for retrain triggers

Persists state idempotently across 5 SQLite tables in `chan.db`:
`paper_accounts`, `paper_orders`, `paper_positions`, `paper_trades`, `paper_daily_nav`.
"""
from __future__ import annotations

import json
import math
import sqlite3
from bisect import bisect_left
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from Debug.bsp_liquidity_pool import CausalLiquidityUniverse
from Debug.bsp_portfolio_backtest import (
    DEFAULT_BENCHMARK_CODE,
    DEFAULT_DB_PATH,
    BacktestConfig,
    Bar,
    SignalCandidate,
    _bar_notional_yuan,
    _build_causal_atr_pct_map,
    _build_causal_bar_notional_map,
    _calc_buy_fee,
    _calc_sell_fee,
    _compute_csi300_ma_gate,
    _filter_candidates_by_rolling_percentile,
    _is_flat_limit_down,
    _is_flat_limit_up,
    _norm_bar_time,
    _norm_date,
    _round_lot_shares,
    compute_atr_position_weight,
    load_bars_from_db,
    load_industry_map_from_db,
)

ROOT_DIR = Path(__file__).resolve().parents[1]


DEFAULT_PAPER_ACCOUNTS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "top300_ind2_atr12",
        "name": "全天候低回撤 (Top300+行业2+ATR)",
        "description": "对应回测预设 13_top300_first_ind2_atr12：因果Top300大盘池 + 1买全A/Top800集成Top5% + 单行业<=2只/20% + 因果ATR倒数仓位[4%,12%] + 移动止盈12/4/3。",
        "mode": "auto",
        "initial_capital": 1_000_000.0,
        "config": {
            "max_positions": 10,
            "exec_mode": "next_open",
            "allowed_groups": ["first"],
            "quality_top_pct": 0.05,
            "percentile_lookback_days": 20,
            "liquidity_top_n": 300,
            "liquidity_lookback_days": 20,
            "max_positions_per_industry": 2,
            "max_industry_weight": 0.20,
            "position_sizing_mode": "atr_inverse",
            "atr_period": 14,
            "atr_ref_pct": 0.018,
            "atr_min_position_pct": 0.04,
            "atr_max_position_pct": 0.12,
            "take_profit": 0.12,
            "stop_loss": 0.04,
            "trailing_stop": 0.03,
            "trailing_activate": 0.03,
            "horizon_bars": 40,
            "enforce_t1": True,
            "rank_by": "quality",
            "regime_mode": "none",
            "regime_ma_bars": 40,
            "slippage_bps": 5.0,
            "benchmark_code": DEFAULT_BENCHMARK_CODE,
            "min_scan_codes": 1000,
            "max_signal_age_trading_days": 2,
        },
    },
    {
        "id": "top300_ind3_ma40",
        "name": "MA40多头门控 (Top300+行业3)",
        "description": "对应回测预设 14_top300_first_ind3_ma40：沪深300站上30M MA40开仓 + Top300大盘池 + 1买Top5% + 单行业<=3只等权 + 移动止盈12/4/3。",
        "mode": "auto",
        "initial_capital": 1_000_000.0,
        "config": {
            "max_positions": 10,
            "exec_mode": "next_open",
            "allowed_groups": ["first"],
            "quality_top_pct": 0.05,
            "percentile_lookback_days": 20,
            "liquidity_top_n": 300,
            "liquidity_lookback_days": 20,
            "max_positions_per_industry": 3,
            "position_sizing_mode": "equal",
            "atr_period": 14,
            "atr_ref_pct": 0.018,
            "take_profit": 0.12,
            "stop_loss": 0.04,
            "trailing_stop": 0.03,
            "trailing_activate": 0.03,
            "horizon_bars": 40,
            "enforce_t1": True,
            "rank_by": "quality",
            "regime_mode": "csi300_ma",
            "regime_ma_bars": 40,
            "slippage_bps": 5.0,
            "benchmark_code": DEFAULT_BENCHMARK_CODE,
            "min_scan_codes": 1000,
            "max_signal_age_trading_days": 2,
        },
    },
    {
        "id": "second_ma40_watch",
        "name": "二买顺势观察 (S>=85%+Q>=40%+MA40)",
        "description": "独立二买观察账户（不抢占1买槽位）：沪深300站上30M MA40开仓 + Top300大盘池 + 2买高稳定(>=85%)&质量(>=40%) + 单行业<=3只 + 移动止盈12/4/3。",
        "mode": "auto",
        "initial_capital": 1_000_000.0,
        "config": {
            "max_positions": 10,
            "exec_mode": "next_open",
            "allowed_groups": ["second"],
            "min_stability": 0.85,
            "min_quality": 0.40,
            "liquidity_top_n": 300,
            "liquidity_lookback_days": 20,
            "max_positions_per_industry": 3,
            "position_sizing_mode": "equal",
            "atr_period": 14,
            "atr_ref_pct": 0.018,
            "take_profit": 0.12,
            "stop_loss": 0.04,
            "trailing_stop": 0.03,
            "trailing_activate": 0.03,
            "horizon_bars": 40,
            "enforce_t1": True,
            "rank_by": "composite",
            "regime_mode": "csi300_ma",
            "regime_ma_bars": 40,
            "slippage_bps": 5.0,
            "benchmark_code": DEFAULT_BENCHMARK_CODE,
            "min_scan_codes": 1000,
            "max_signal_age_trading_days": 2,
        },
    },
    {
        "id": "manual_live",
        "name": "人工实盘对照账本",
        "description": "自动同步 Top300 一买 Top5% 推荐挂单（行业上限2只 + ATR建议仓位），待手动确认实盘成交价/股数后入仓跟踪，与影子组合直连对比滑点与收益。",
        "mode": "manual",
        "initial_capital": 1_000_000.0,
        "config": {
            "max_positions": 10,
            "exec_mode": "next_open",
            "allowed_groups": ["first"],
            "quality_top_pct": 0.05,
            "percentile_lookback_days": 20,
            "liquidity_top_n": 300,
            "liquidity_lookback_days": 20,
            "max_positions_per_industry": 2,
            "max_industry_weight": 0.20,
            "position_sizing_mode": "atr_inverse",
            "atr_period": 14,
            "atr_ref_pct": 0.018,
            "atr_min_position_pct": 0.04,
            "atr_max_position_pct": 0.12,
            "take_profit": 0.12,
            "stop_loss": 0.04,
            "trailing_stop": 0.03,
            "trailing_activate": 0.03,
            "horizon_bars": 40,
            "enforce_t1": True,
            "rank_by": "quality",
            "regime_mode": "none",
            "regime_ma_bars": 40,
            "slippage_bps": 5.0,
            "benchmark_code": DEFAULT_BENCHMARK_CODE,
            "min_scan_codes": 1000,
            "max_signal_age_trading_days": 2,
        },
    },
)


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _shift_date(date_str: str, delta_days: int) -> str:
    dt = datetime.strptime(_norm_date(date_str), "%Y-%m-%d")
    return (dt + timedelta(days=delta_days)).strftime("%Y-%m-%d")


def _config_from_dict(raw: Dict[str, Any], initial_capital: float = 1_000_000.0) -> BacktestConfig:
    data = dict(raw or {})
    if "allowed_groups" in data and isinstance(data["allowed_groups"], list):
        data["allowed_groups"] = tuple(data["allowed_groups"])
    if "sell_exit_groups" in data and isinstance(data["sell_exit_groups"], list):
        data["sell_exit_groups"] = tuple(data["sell_exit_groups"])
    valid_fields = set(BacktestConfig.__dataclass_fields__.keys())
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    filtered["initial_capital"] = float(initial_capital)
    return BacktestConfig(**filtered)


def ensure_paper_tables(conn: sqlite3.Connection) -> None:
    """Create the 5 paper-trading tables idempotently."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS paper_accounts (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT DEFAULT '',
            mode TEXT NOT NULL DEFAULT 'auto',
            initial_capital REAL NOT NULL DEFAULT 1000000.0,
            cash REAL NOT NULL DEFAULT 1000000.0,
            config_json TEXT NOT NULL,
            last_processed_bar TEXT,
            last_ingested_run_id INTEGER DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS paper_orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            account_id TEXT NOT NULL,
            code TEXT NOT NULL,
            name TEXT DEFAULT '',
            industry TEXT DEFAULT '',
            target_group TEXT NOT NULL DEFAULT 'first',
            signal_side TEXT NOT NULL DEFAULT 'buy',
            signal_run_id INTEGER,
            signal_time TEXT NOT NULL,
            bi_end_time TEXT,
            first_confirmed_time TEXT,
            scan_time TEXT,
            signal_price REAL NOT NULL,
            stability_prob REAL,
            quality_prob REAL,
            composite_score REAL,
            atr_14_pct REAL,
            target_weight REAL,
            target_shares REAL,
            top_reasons TEXT DEFAULT '',
            status TEXT NOT NULL DEFAULT 'pending',
            reject_reason TEXT DEFAULT '',
            fill_time TEXT,
            fill_price REAL,
            filled_shares REAL,
            fill_fee REAL,
            theoretical_fill_price REAL,
            slippage_bps REAL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(account_id, code, target_group, signal_side, signal_time)
        );
        CREATE INDEX IF NOT EXISTS idx_paper_orders_acc_status
            ON paper_orders (account_id, status, signal_time);

        CREATE TABLE IF NOT EXISTS paper_positions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            account_id TEXT NOT NULL,
            order_id INTEGER,
            code TEXT NOT NULL,
            name TEXT DEFAULT '',
            industry TEXT DEFAULT '',
            target_group TEXT NOT NULL DEFAULT 'first',
            signal_time TEXT NOT NULL,
            signal_price REAL NOT NULL,
            entry_time TEXT NOT NULL,
            entry_date TEXT NOT NULL,
            entry_price REAL NOT NULL,
            shares REAL NOT NULL,
            entry_cost REAL NOT NULL,
            entry_fee REAL NOT NULL,
            stability_prob REAL,
            quality_prob REAL,
            composite_score REAL,
            entry_atr_pct REAL,
            position_weight REAL,
            high_watermark REAL NOT NULL,
            last_price REAL NOT NULL,
            bars_held INTEGER NOT NULL DEFAULT 0,
            tp_price REAL NOT NULL,
            sl_price REAL NOT NULL,
            signal_retained INTEGER,
            status TEXT NOT NULL DEFAULT 'open',
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_paper_positions_acc_status
            ON paper_positions (account_id, status);

        CREATE TABLE IF NOT EXISTS paper_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            account_id TEXT NOT NULL,
            position_id INTEGER,
            order_id INTEGER,
            code TEXT NOT NULL,
            name TEXT DEFAULT '',
            industry TEXT DEFAULT '',
            target_group TEXT NOT NULL DEFAULT 'first',
            signal_time TEXT NOT NULL,
            signal_price REAL,
            entry_time TEXT NOT NULL,
            exit_time TEXT NOT NULL,
            entry_price REAL NOT NULL,
            exit_price REAL NOT NULL,
            shares REAL NOT NULL,
            gross_pnl REAL NOT NULL,
            fees REAL NOT NULL,
            net_pnl REAL NOT NULL,
            gross_return REAL NOT NULL,
            net_return REAL NOT NULL,
            holding_bars INTEGER NOT NULL,
            stability_prob REAL,
            quality_prob REAL,
            composite_score REAL,
            entry_atr_pct REAL,
            position_weight REAL,
            slippage_bps REAL,
            exit_reason TEXT NOT NULL,
            signal_retained INTEGER,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_paper_trades_acc_exit
            ON paper_trades (account_id, exit_time DESC);

        CREATE TABLE IF NOT EXISTS paper_daily_nav (
            account_id TEXT NOT NULL,
            date TEXT NOT NULL,
            equity REAL NOT NULL,
            cash REAL NOT NULL,
            market_value REAL NOT NULL,
            open_positions INTEGER NOT NULL DEFAULT 0,
            nav REAL NOT NULL,
            daily_return REAL NOT NULL DEFAULT 0.0,
            drawdown REAL NOT NULL DEFAULT 0.0,
            benchmark_close REAL,
            benchmark_nav REAL,
            max_industry_positions INTEGER NOT NULL DEFAULT 0,
            max_industry_weight REAL NOT NULL DEFAULT 0.0,
            PRIMARY KEY (account_id, date)
        );
        """
    )
    order_cols = {
        row[1]
        for row in conn.execute("PRAGMA table_info(paper_orders)").fetchall()
    }
    for col_name in ("bi_end_time", "first_confirmed_time", "scan_time"):
        if col_name not in order_cols:
            conn.execute(f"ALTER TABLE paper_orders ADD COLUMN {col_name} TEXT")


def init_default_paper_accounts(
    db_path: Path = DEFAULT_DB_PATH,
    *,
    accounts: Sequence[Dict[str, Any]] = DEFAULT_PAPER_ACCOUNTS,
) -> List[str]:
    """Ensure schema and default paper trading accounts exist (idempotent)."""
    created: List[str] = []
    now = _now_iso()
    with sqlite3.connect(db_path) as conn:
        ensure_paper_tables(conn)
        for spec in accounts:
            row = conn.execute(
                "SELECT config_json FROM paper_accounts WHERE id = ?",
                (spec["id"],),
            ).fetchone()
            if row is not None:
                # Backfill new ingestion guard keys on existing accounts without overriding user customizations
                try:
                    existing_cfg = json.loads(row[0] or "{}")
                    changed = False
                    for guard_key in ("min_scan_codes", "max_signal_age_trading_days"):
                        if guard_key not in existing_cfg and guard_key in (spec.get("config") or {}):
                            existing_cfg[guard_key] = spec["config"][guard_key]
                            changed = True
                    if changed:
                        conn.execute(
                            "UPDATE paper_accounts SET config_json = ?, updated_at = ? WHERE id = ?",
                            (json.dumps(existing_cfg, ensure_ascii=False), now, spec["id"]),
                        )
                except Exception:
                    pass
                continue
            conn.execute(
                """
                INSERT INTO paper_accounts (
                    id, name, description, mode, initial_capital, cash,
                    config_json, last_processed_bar, last_ingested_run_id,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, 0, ?, ?)
                """,
                (
                    spec["id"],
                    spec["name"],
                    spec.get("description", ""),
                    spec.get("mode", "auto"),
                    float(spec.get("initial_capital", 1_000_000.0)),
                    float(spec.get("initial_capital", 1_000_000.0)),
                    json.dumps(spec.get("config", {}), ensure_ascii=False),
                    now,
                    now,
                ),
            )
            created.append(str(spec["id"]))
        conn.commit()
    return created


def _load_stock_name_and_industry(conn: sqlite3.Connection) -> Tuple[Dict[str, str], Dict[str, str]]:
    has_tbl = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='stock_info'"
    ).fetchone()
    if not has_tbl:
        return {}, {}
    rows = conn.execute("SELECT code, name, industry FROM stock_info").fetchall()
    names: Dict[str, str] = {}
    inds: Dict[str, str] = {}
    for c, n, i in rows:
        cs = str(c).strip()
        names[cs] = str(n or "").strip()
        inds[cs] = str(i or "").strip()
    return names, inds


def _latest_benchmark_time(conn: sqlite3.Connection, benchmark_code: str = DEFAULT_BENCHMARK_CODE) -> Optional[str]:
    has_tbl = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='kline_data'"
    ).fetchone()
    if not has_tbl:
        return None
    row = conn.execute(
        """
        SELECT date FROM kline_data
        WHERE code = ? AND kl_type = '30M'
        ORDER BY timestamp DESC
        LIMIT 1
        """,
        (benchmark_code,),
    ).fetchone()
    if row:
        return _norm_bar_time(row[0])
    row2 = conn.execute(
        "SELECT MAX(date) FROM kline_data WHERE kl_type = '30M'"
    ).fetchone()
    return _norm_bar_time(row2[0]) if (row2 and row2[0]) else None


def _compute_latest_atr_map(
    conn: sqlite3.Connection,
    codes: Sequence[str],
    *,
    atr_period: int = 14,
) -> Dict[str, Optional[float]]:
    if not codes:
        return {}
    fetch_bars = max(atr_period + 2, 16)
    result: Dict[str, Optional[float]] = {}
    for code in sorted({str(c).strip() for c in codes if c}):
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
        if len(rows) < 2:
            result[code] = None
            continue
        chron = list(reversed(rows))
        trs: List[float] = []
        prev_c = float(chron[0][0])
        for _o, h, l, c in chron:
            trs.append(max(float(h) - float(l), abs(float(h) - prev_c), abs(float(l) - prev_c)))
            prev_c = float(c)
        tail = trs[-atr_period:]
        last_close = float(chron[-1][3])
        result[code] = ((sum(tail) / float(len(tail))) / last_close) if (tail and last_close > 0) else None
    return result


def _resolve_min_fresh_signal_date(
    conn: sqlite3.Connection,
    ref_date: str,
    max_trading_days: int,
    *,
    benchmark_code: str = DEFAULT_BENCHMARK_CODE,
) -> Optional[str]:
    """Return earliest allowed signal date within `max_trading_days` trading days <= `ref_date`."""
    n_days = int(max_trading_days or 0)
    if n_days <= 0 or not ref_date:
        return None
    norm_ref = _norm_date(ref_date)
    ts_end = f"{norm_ref} 23:59:59"
    try:
        rows = conn.execute(
            """
            SELECT DISTINCT substr(timestamp, 1, 10) AS d
            FROM kline_data
            WHERE code = ? AND kl_type = '30M' AND timestamp <= ?
            ORDER BY d DESC
            LIMIT ?
            """,
            (benchmark_code, ts_end, n_days),
        ).fetchall()
        if not rows:
            rows = conn.execute(
                """
                SELECT DISTINCT substr(timestamp, 1, 10) AS d
                FROM kline_data
                WHERE kl_type = 'DAY' AND timestamp <= ?
                ORDER BY d DESC
                LIMIT ?
                """,
                (ts_end, n_days),
            ).fetchall()
    except sqlite3.Error:
        rows = []
    if rows:
        return _norm_date(rows[-1][0])
    return _shift_date(norm_ref, -(n_days - 1))


def _lookup_causal_csi_gate(
    csi_gate: Dict[str, bool],
    bench_times: Sequence[str],
    *,
    before_ts: str,
) -> bool:
    """Return CSI300 MA gate using strictly completed benchmark bars (`< before_ts`).

    Used at execution bar open so the execution bar's own future close price is never peeked.
    """
    if not csi_gate or not bench_times:
        return True
    idx = bisect_left(bench_times, before_ts) - 1
    if idx < 0:
        return True
    return bool(csi_gate.get(bench_times[idx], True))


def _scan_signal_select_exprs(conn: sqlite3.Connection) -> Tuple[str, str, str]:
    sig_cols = {
        row[1]
        for row in conn.execute("PRAGMA table_info(bsp_probability_scan_signals)").fetchall()
    }
    bi_end_expr = (
        "COALESCE(NULLIF(s.bi_end_time, ''), s.open_time)"
        if "bi_end_time" in sig_cols
        else "s.open_time"
    )
    first_conf_expr = (
        "COALESCE(NULLIF(s.first_confirmed_time, ''), NULLIF(s.decision_time, ''), s.open_time)"
        if "first_confirmed_time" in sig_cols
        else "COALESCE(NULLIF(s.decision_time, ''), s.open_time)"
    )
    scan_time_expr = "NULLIF(s.scan_time, '')" if "scan_time" in sig_cols else "NULL"
    return bi_end_expr, first_conf_expr, scan_time_expr


def _ingest_scan_signals_for_account(
    conn: sqlite3.Connection,
    account: Dict[str, Any],
    cfg: BacktestConfig,
    *,
    raw_cfg: Optional[Dict[str, Any]] = None,
    db_path: Path,
    run_id: Optional[int] = None,
    names_by_code: Dict[str, str],
    inds_by_code: Dict[str, str],
    latest_bar_time: Optional[str],
    csi_allow_now: bool,
) -> Dict[str, int]:
    """Ingest latest qualifying buy signals from `bsp_probability_scan_runs` as pending orders.

    Shares the exact causal rolling `percentile_lookback_days` (default 20 trading days)
    quantile logic (`_filter_candidates_by_rolling_percentile`) with `run_portfolio_backtest`,
    deduplicating repeated scan sightings by earliest visible record `(target_group, code, bi_end_time)`.
    """
    has_runs = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bsp_probability_scan_runs'"
    ).fetchone()
    has_sigs = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bsp_probability_scan_signals'"
    ).fetchone()
    if not has_runs or not has_sigs:
        return {"ingested": 0, "skipped_regime": 0, "skipped_stale": 0}

    extra_cfg = raw_cfg or {}
    min_scan_codes = int(extra_cfg.get("min_scan_codes") or 0)
    max_sig_age_td = int(extra_cfg.get("max_signal_age_trading_days") or 0)

    allowed_groups = list(cfg.allowed_groups or ("first",))
    placeholders = ",".join("?" for _ in allowed_groups)

    # Pick latest full-market equity run per allowed group (or explicit run_id)
    if run_id is not None:
        run_rows = conn.execute(
            f"""
            SELECT id, target_group FROM bsp_probability_scan_runs
            WHERE id = ? AND target_group IN ({placeholders})
            """,
            [int(run_id), *allowed_groups],
        ).fetchall()
    else:
        run_rows = conn.execute(
            f"""
            SELECT MAX(id) AS id, target_group
            FROM bsp_probability_scan_runs
            WHERE (universe = 'equity' OR universe IS NULL)
              AND COALESCE(scan_code_count, 0) >= ?
              AND target_group IN ({placeholders})
            GROUP BY target_group
            """,
            [min_scan_codes, *allowed_groups],
        ).fetchall()

    last_ingested_run_id = int(account.get("last_ingested_run_id") or 0)
    target_runs = [(int(r[0]), str(r[1])) for r in run_rows if r[0] is not None and int(r[0]) > last_ingested_run_id]
    if not target_runs:
        return {"ingested": 0, "skipped_regime": 0, "skipped_stale": 0}

    target_run_ids = {rid for rid, _ in target_runs}
    max_run_id = max(target_run_ids)
    bi_end_expr, first_conf_expr, scan_time_expr = _scan_signal_select_exprs(conn)

    # Load current target-run buy signals
    target_sig_rows = []
    for rid, _grp in target_runs:
        rows = conn.execute(
            f"""
            SELECT s.run_id, s.code, s.target_group, s.signal_side,
                   {bi_end_expr} AS bi_end_ts,
                   {first_conf_expr} AS first_conf_ts,
                   {scan_time_expr} AS scan_ts,
                   s.price, s.probability, s.quality_probability, s.composite_score, s.top_reasons
            FROM bsp_probability_scan_signals AS s
            WHERE s.run_id = ? AND s.signal_side = 'buy'
            """,
            (rid,),
        ).fetchall()
        target_sig_rows.extend(rows)

    if not target_sig_rows:
        conn.execute(
            "UPDATE paper_accounts SET last_ingested_run_id = ?, updated_at = ? WHERE id = ?",
            (max_run_id, _now_iso(), account["id"]),
        )
        return {"ingested": 0, "skipped_regime": 0, "skipped_stale": 0}

    ref_date = _norm_date(latest_bar_time) if latest_bar_time else _norm_date(target_sig_rows[0][5] or target_sig_rows[0][4])
    ref_end_ts = _norm_bar_time(latest_bar_time) if latest_bar_time else f"{ref_date.replace('-', '/')} 23:59"

    # Build trailing historical scan pool for unified causal rolling `percentile_lookback_days` quantile.
    # Deduplicate repeated scan sightings by earliest visible run per `(target_group, code, bi_end_time)`.
    needs_rolling_pct = (
        cfg.quality_top_pct is not None and 0.0 < float(cfg.quality_top_pct) < 1.0
    ) or any(0.0 < float(v) < 1.0 for v in cfg.quality_top_pct_by_group.values())

    hist_rows = list(target_sig_rows)
    if needs_rolling_pct:
        hist_lookback_td = max(int(cfg.percentile_lookback_days), 1) + 5
        hist_start_date = _resolve_min_fresh_signal_date(
            conn,
            ref_date,
            hist_lookback_td,
            benchmark_code=cfg.benchmark_code,
        ) or _shift_date(ref_date, -max(int(cfg.percentile_lookback_days) * 2, 40))
        hist_start_slash = hist_start_date.replace("-", "/")
        hist_run_filter = (
            f"r.id <= ? AND (r.universe = 'equity' OR r.universe IS NULL) "
            f"AND COALESCE(r.scan_code_count, 0) >= ? AND r.target_group IN ({placeholders})"
        )
        hist_params: List[Any] = [max_run_id, min_scan_codes, *allowed_groups, hist_start_slash]
        if run_id is not None:
            hist_run_filter = f"(({hist_run_filter}) OR r.id = ?)"
            hist_params = [max_run_id, min_scan_codes, *allowed_groups, int(run_id), hist_start_slash]
        hist_rows = conn.execute(
            f"""
            SELECT s.run_id, s.code, s.target_group, s.signal_side,
                   {bi_end_expr} AS bi_end_ts,
                   {first_conf_expr} AS first_conf_ts,
                   {scan_time_expr} AS scan_ts,
                   s.price, s.probability, s.quality_probability, s.composite_score, s.top_reasons
            FROM bsp_probability_scan_signals AS s
            JOIN bsp_probability_scan_runs AS r ON r.id = s.run_id
            WHERE {hist_run_filter}
              AND s.signal_side = 'buy'
              AND COALESCE(NULLIF({first_conf_expr}, ''), s.open_time) >= ?
            ORDER BY s.run_id ASC, s.id ASC
            """,
            hist_params,
        ).fetchall()

    # Deduplicate by `(target_group, code, bi_end_time)` keeping earliest visible snapshot (`first_seen`)
    # while tracking which dedup keys appeared in the current `target_run_ids`.
    dedup_records: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    target_record_by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for r in hist_rows:
        rid = int(r[0])
        code = str(r[1]).strip()
        grp = str(r[2])
        side = str(r[3])
        bi_end_t = _norm_bar_time(r[4])
        first_conf_t = _norm_bar_time(r[5] or r[4])
        scan_t = _norm_bar_time(r[6]) if r[6] else None
        if first_conf_t > ref_end_ts:
            continue
        q_prob = float(r[9]) if r[9] is not None else None
        s_prob = float(r[8]) if r[8] is not None else 0.0
        comp = float(r[10]) if r[10] is not None else (s_prob * q_prob if q_prob is not None else 0.0)
        rec = {
            "run_id": rid,
            "code": code,
            "target_group": grp,
            "signal_side": side,
            "bi_end_time": bi_end_t,
            "first_confirmed_time": first_conf_t,
            "scan_time": scan_t,
            "signal_time": first_conf_t,
            "signal_price": float(r[7] or 0.0),
            "stability_prob": s_prob,
            "quality_prob": q_prob,
            "composite_score": comp,
            "top_reasons": str(r[11] or ""),
        }
        dkey = (grp, code, bi_end_t)
        if dkey not in dedup_records:
            dedup_records[dkey] = rec
        if rid in target_run_ids:
            target_record_by_key[dkey] = rec

    # Ensure every target-run row is represented even if hist query missed it due to `min_scan_codes` + explicit `run_id`
    for r in target_sig_rows:
        rid = int(r[0])
        code = str(r[1]).strip()
        grp = str(r[2])
        bi_end_t = _norm_bar_time(r[4])
        first_conf_t = _norm_bar_time(r[5] or r[4])
        scan_t = _norm_bar_time(r[6]) if r[6] else None
        q_prob = float(r[9]) if r[9] is not None else None
        s_prob = float(r[8]) if r[8] is not None else 0.0
        comp = float(r[10]) if r[10] is not None else (s_prob * q_prob if q_prob is not None else 0.0)
        dkey = (grp, code, bi_end_t)
        rec = {
            "run_id": rid,
            "code": code,
            "target_group": grp,
            "signal_side": str(r[3]),
            "bi_end_time": bi_end_t,
            "first_confirmed_time": first_conf_t,
            "scan_time": scan_t,
            "signal_time": first_conf_t,
            "signal_price": float(r[7] or 0.0),
            "stability_prob": s_prob,
            "quality_prob": q_prob,
            "composite_score": comp,
            "top_reasons": str(r[11] or ""),
        }
        if dkey not in dedup_records:
            dedup_records[dkey] = rec
        target_record_by_key[dkey] = rec

    # Causal T-1 liquidity pool filter per signal date (for EOD scans on `ref_date`, use `ref_date + 1`
    # so completed daily turnover of `ref_date` is available for next-session orders).
    liq_uni: Optional[CausalLiquidityUniverse] = None
    if cfg.liquidity_top_n is not None and cfg.liquidity_top_n > 0:
        liq_query_dates = sorted(
            {
                _shift_date(_norm_date(rec["scan_time"] or rec["signal_time"]), 1)
                if rec.get("scan_time")
                else (
                    _shift_date(ref_date, 1)
                    if _norm_date(rec["signal_time"]) == ref_date
                    else _norm_date(rec["signal_time"])
                )
                for rec in dedup_records.values()
            }
        )
        if liq_query_dates:
            liq_uni = CausalLiquidityUniverse.from_db(
                liq_query_dates,
                db_path=db_path,
                lookback_days=cfg.liquidity_lookback_days,
            )

    def _in_liquidity_pool(rec: Dict[str, Any]) -> bool:
        if liq_uni is None or cfg.liquidity_top_n is None or cfg.liquidity_top_n <= 0:
            return True
        if rec.get("scan_time"):
            q_date = _shift_date(_norm_date(rec["scan_time"]), 1)
        elif _norm_date(rec["signal_time"]) == ref_date:
            q_date = _shift_date(ref_date, 1)
        else:
            q_date = _norm_date(rec["signal_time"])
        allowed_codes = liq_uni.top_n_codes(q_date, int(cfg.liquidity_top_n))
        return (not allowed_codes) or (rec["code"] in allowed_codes)

    # Convert pool-eligible deduplicated history into `SignalCandidate` objects and run the exact
    # shared causal rolling percentile filter from `Debug.bsp_portfolio_backtest`.
    hist_candidates: List[SignalCandidate] = []
    cand_to_dkey: Dict[Tuple[str, str, str, str], Tuple[str, str, str]] = {}
    for dkey, rec in dedup_records.items():
        if not _in_liquidity_pool(rec):
            continue
        if rec["quality_prob"] is None and needs_rolling_pct:
            continue
        qp = float(rec["quality_prob"]) if rec["quality_prob"] is not None else 0.0
        sp = float(rec["stability_prob"])
        cand = SignalCandidate(
            code=rec["code"],
            group=rec["target_group"],
            signal_side=rec["signal_side"],
            signal_time=rec["first_confirmed_time"],
            signal_date=_norm_date(rec["first_confirmed_time"]),
            entry_price=rec["signal_price"],
            stability_prob=sp,
            quality_prob=qp,
            composite_score=float(rec["composite_score"]),
            bi_end_time=rec["bi_end_time"],
            first_confirmed_time=rec["first_confirmed_time"],
            scan_time=rec["scan_time"],
        )
        hist_candidates.append(cand)
        cand_to_dkey[(cand.group, cand.code, cand.signal_time, cand.bi_end_time or "")] = dkey

    kept_cands, _blocked_pct = _filter_candidates_by_rolling_percentile(
        hist_candidates,
        cfg,
        start_bound=None,
        end_bound=ref_end_ts,
    )
    kept_dkeys = {
        cand_to_dkey[(c.group, c.code, c.signal_time, c.bi_end_time or "")]
        for c in kept_cands
    }

    min_fresh_date = _resolve_min_fresh_signal_date(
        conn,
        ref_date,
        max_sig_age_td,
        benchmark_code=cfg.benchmark_code,
    )

    selected: List[Dict[str, Any]] = []
    skipped_stale = 0
    for dkey, rec in target_record_by_key.items():
        if not _in_liquidity_pool(rec):
            continue
        if needs_rolling_pct and dkey not in kept_dkeys:
            continue
        qp = rec["quality_prob"]
        sp = rec["stability_prob"]
        if sp < cfg.min_stability:
            continue
        if cfg.min_quality > 0.0 and (qp is None or qp < cfg.min_quality):
            continue
        if min_fresh_date is not None and _norm_date(rec["first_confirmed_time"]) < min_fresh_date:
            skipped_stale += 1
            continue
        # Preserve earliest `first_confirmed_time` and earliest `scan_time` for stable order identity
        base_rec = dedup_records.get(dkey, rec)
        merged_rec = dict(rec)
        merged_rec["first_confirmed_time"] = base_rec["first_confirmed_time"]
        merged_rec["signal_time"] = base_rec["first_confirmed_time"]
        merged_rec["scan_time"] = rec["scan_time"] or base_rec["scan_time"]
        selected.append(merged_rec)

    selected.sort(
        key=lambda c: (
            float(c["quality_prob"] if c["quality_prob"] is not None else -1.0)
            if cfg.rank_by == "quality"
            else (float(c["stability_prob"]) if cfg.rank_by == "stability" else float(c["composite_score"])),
            c["signal_time"],
            c["code"],
        ),
        reverse=True,
    )

    # Compute equity & ATR target weights for suggested plan sizing
    open_rows = conn.execute(
        "SELECT code, shares, last_price, industry FROM paper_positions WHERE account_id = ? AND status = 'open'",
        (account["id"],),
    ).fetchall()
    held_codes = {str(r[0]) for r in open_rows}
    held_mv = sum(float(r[1]) * float(r[2]) for r in open_rows)
    cur_equity = float(account["cash"]) + held_mv
    base_pos_pct = float(cfg.position_pct) if cfg.position_pct is not None else (1.0 / max(1, cfg.max_positions))

    atr_map = _compute_latest_atr_map(conn, [c["code"] for c in selected], atr_period=cfg.atr_period)

    ingested = 0
    skipped_regime = 0
    now = _now_iso()
    regime_blocked = (cfg.regime_mode == "csi300_ma") and (not csi_allow_now)

    # Preview industry count cap when queuing orders (full check also runs at fill time)
    ind_counts: Dict[str, int] = {}
    for _, _, _, ind in open_rows:
        if ind:
            ind_counts[str(ind)] = ind_counts.get(str(ind), 0) + 1

    for c in selected:
        code = c["code"]
        if not cfg.allow_pyramid and code in held_codes:
            continue
        ind = inds_by_code.get(code, "")
        atr_pct = atr_map.get(code)
        if cfg.position_sizing_mode == "atr_inverse":
            t_wt = compute_atr_position_weight(
                atr_pct,
                base_pos_pct=base_pos_pct,
                atr_target_risk_pct=cfg.atr_target_risk_pct,
                atr_ref_pct=cfg.atr_ref_pct,
                atr_min_position_pct=cfg.atr_min_position_pct,
                atr_max_position_pct=cfg.atr_max_position_pct,
            )
        else:
            t_wt = base_pos_pct

        sig_px = float(c["signal_price"])
        t_shares = _round_lot_shares((cur_equity * t_wt) / max(sig_px, 1e-4), cfg.lot_size) if sig_px > 0 else 0.0

        status = "pending"
        reject_reason = ""
        if regime_blocked:
            status = "rejected_regime"
            reject_reason = "沪深300跌破30M MA40防御门控"
            skipped_regime += 1
        elif (
            cfg.max_positions_per_industry is not None
            and int(cfg.max_positions_per_industry) > 0
            and ind
            and ind_counts.get(ind, 0) >= int(cfg.max_positions_per_industry)
        ):
            status = "rejected_industry"
            reject_reason = f"单行业上限({ind} >= {cfg.max_positions_per_industry})"
        else:
            if ind:
                ind_counts[ind] = ind_counts.get(ind, 0) + 1

        cur = conn.execute(
            """
            INSERT OR IGNORE INTO paper_orders (
                account_id, code, name, industry, target_group, signal_side,
                signal_run_id, signal_time, bi_end_time, first_confirmed_time, scan_time,
                signal_price,
                stability_prob, quality_prob, composite_score,
                atr_14_pct, target_weight, target_shares, top_reasons,
                status, reject_reason, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                account["id"],
                code,
                names_by_code.get(code, code),
                ind,
                c["target_group"],
                c["signal_side"],
                c["run_id"],
                c["signal_time"],
                c.get("bi_end_time"),
                c.get("first_confirmed_time"),
                c.get("scan_time"),
                sig_px,
                c["stability_prob"],
                c["quality_prob"],
                c["composite_score"],
                atr_pct,
                round(float(t_wt), 4),
                float(t_shares),
                c["top_reasons"],
                status,
                reject_reason,
                now,
                now,
            ),
        )
        if cur.rowcount > 0 and status == "pending":
            ingested += 1

    conn.execute(
        "UPDATE paper_accounts SET last_ingested_run_id = ?, updated_at = ? WHERE id = ?",
        (max_run_id, now, account["id"]),
    )
    return {"ingested": ingested, "skipped_regime": skipped_regime, "skipped_stale": skipped_stale}


def _audit_signal_drift(conn: sqlite3.Connection, account_id: str, latest_bar_time: Optional[str]) -> int:
    """Check whether signals opened >= 3 calendar days ago still exist in the latest scan run."""
    if not latest_bar_time:
        return 0
    has_runs = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bsp_probability_scan_runs'"
    ).fetchone()
    has_sigs = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bsp_probability_scan_signals'"
    ).fetchone()
    if not has_runs or not has_sigs:
        return 0

    cutoff_date = _shift_date(latest_bar_time, -3)
    latest_runs = dict(
        conn.execute(
            """
            SELECT target_group, MAX(id)
            FROM bsp_probability_scan_runs
            WHERE universe = 'equity' OR universe IS NULL
            GROUP BY target_group
            """
        ).fetchall()
    )
    if not latest_runs:
        return 0

    # Build lookup of (target_group, code, time) in latest scan runs (match both first_confirmed_time & open_time)
    bi_end_expr, first_conf_expr, _ = _scan_signal_select_exprs(conn)
    retained_keys: set[Tuple[str, str, str]] = set()
    for grp, rid in latest_runs.items():
        if rid is None:
            continue
        for c, ot, ft in conn.execute(
            f"SELECT s.code, {bi_end_expr}, {first_conf_expr} FROM bsp_probability_scan_signals AS s WHERE s.run_id = ? AND s.signal_side = 'buy'",
            (int(rid),),
        ).fetchall():
            cs = str(c).strip()
            if ot:
                retained_keys.add((str(grp), cs, _norm_bar_time(ot)))
            if ft:
                retained_keys.add((str(grp), cs, _norm_bar_time(ft)))

    updated = 0
    for table in ("paper_positions", "paper_trades"):
        rows = conn.execute(
            f"""
            SELECT id, target_group, code, signal_time, entry_time
            FROM {table}
            WHERE account_id = ? AND signal_retained IS NULL
            """,
            (account_id,),
        ).fetchall()
        for row_id, grp, code, sig_t, entry_t in rows:
            if _norm_date(entry_t) > cutoff_date:
                continue
            key = (str(grp), str(code).strip(), _norm_bar_time(sig_t))
            retained = 1 if key in retained_keys else 0
            conn.execute(
                f"UPDATE {table} SET signal_retained = ? WHERE id = ?",
                (retained, int(row_id)),
            )
            updated += 1
    return updated


def step_paper_account(
    account_id: str,
    *,
    db_path: Path = DEFAULT_DB_PATH,
    ingest_signals: bool = True,
    run_id: Optional[int] = None,
    up_to_time: Optional[str] = None,
) -> Dict[str, Any]:
    """Advance one paper trading account chronologically through all new 30M bars (idempotent)."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_paper_tables(conn)
        acc_row = conn.execute("SELECT * FROM paper_accounts WHERE id = ?", (account_id,)).fetchone()
        if acc_row is None:
            raise ValueError(f"模拟账户不存在: {account_id}")
        account = dict(acc_row)
        raw_cfg = json.loads(account["config_json"])
        cfg = _config_from_dict(raw_cfg, initial_capital=float(account["initial_capital"]))
        mode = str(account.get("mode") or "auto")
        cash = float(account["cash"])
        last_proc = _norm_bar_time(account["last_processed_bar"]) if account.get("last_processed_bar") else None

        names_by_code, inds_by_code = _load_stock_name_and_industry(conn)
        latest_db_bar = _norm_bar_time(up_to_time) if up_to_time else _latest_benchmark_time(conn, cfg.benchmark_code)

        # Load open positions & pending orders
        open_positions = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM paper_positions WHERE account_id = ? AND status = 'open' ORDER BY id ASC",
                (account_id,),
            ).fetchall()
        ]
        pending_orders = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM paper_orders WHERE account_id = ? AND status = 'pending' ORDER BY quality_prob DESC, id ASC",
                (account_id,),
            ).fetchall()
        ]

        # Collect needed codes & date range for 30M bars
        active_codes = sorted(
            {str(p["code"]) for p in open_positions}
            | {str(o["code"]) for o in pending_orders}
        )
        start_anchor = last_proc
        if not start_anchor:
            times = [str(p["entry_time"]) for p in open_positions] + [str(o["signal_time"]) for o in pending_orders]
            start_anchor = min(times) if times else latest_db_bar

        bars_by_code: Dict[str, List[Bar]] = {}
        bench_bars: List[Bar] = []
        if start_anchor and latest_db_bar:
            load_start = _shift_date(start_anchor, -10)
            load_end = _norm_date(latest_db_bar)
            if active_codes:
                bars_by_code = load_bars_from_db(
                    active_codes, start_date=load_start, end_date=load_end, kl_type="30M", db_path=db_path
                )
            bench_bars = load_bars_from_db(
                [cfg.benchmark_code], start_date=_shift_date(start_anchor, -20), end_date=load_end, kl_type="30M", db_path=db_path
            ).get(cfg.benchmark_code, [])
            if latest_db_bar:
                bench_bars = [b for b in bench_bars if b.time <= latest_db_bar]

        bar_map_by_code = {c: {b.time: b for b in blist} for c, blist in bars_by_code.items()}
        bench_map = {b.time: b for b in bench_bars}
        bench_times = [b.time for b in bench_bars]
        csi_gate = _compute_csi300_ma_gate(bench_bars, cfg.regime_ma_bars) if cfg.regime_mode == "csi300_ma" else {}
        atr_pct_map = (
            _build_causal_atr_pct_map(bars_by_code, atr_period=cfg.atr_period)
            if cfg.position_sizing_mode == "atr_inverse"
            else {}
        )
        causal_notional_map = (
            _build_causal_bar_notional_map(bars_by_code)
            if cfg.max_bar_participation_pct > 0
            else {}
        )

        # Build chronological timeline strictly after `last_processed_bar`
        time_set = set()
        for b in bench_bars:
            if (last_proc is None or b.time > last_proc) and (latest_db_bar is None or b.time <= latest_db_bar):
                time_set.add(b.time)
        for blist in bars_by_code.values():
            for b in blist:
                if (last_proc is None or b.time > last_proc) and (latest_db_bar is None or b.time <= latest_db_bar):
                    time_set.add(b.time)
        timeline = sorted(time_set)

        # Read previous NAV state for continuous drawdown/return tracking
        nav_hist = conn.execute(
            "SELECT date, equity, benchmark_close, benchmark_nav FROM paper_daily_nav WHERE account_id = ? ORDER BY date ASC",
            (account_id,),
        ).fetchall()
        peak_equity = max([float(account["initial_capital"]), *[float(r[1]) for r in nav_hist]])
        prev_day_equity = float(nav_hist[-1][1]) if nav_hist else float(account["initial_capital"])
        bench_base_close: Optional[float] = None
        for r in nav_hist:
            if r[2] is not None and float(r[2]) > 0:
                bench_base_close = float(r[2])
                break
        last_bench_close = float(nav_hist[-1][2]) if (nav_hist and nav_hist[-1][2] is not None) else None

        slip = float(cfg.slippage_bps) / 10_000.0
        base_pos_pct = float(cfg.position_pct) if cfg.position_pct is not None else (1.0 / max(1, cfg.max_positions))

        fills_count = 0
        exits_count = 0
        rejected_count = 0
        now = _now_iso()

        def _close_paper_pos(pos: Dict[str, Any], exit_price: float, exit_time: str, exit_reason: str) -> None:
            nonlocal cash, exits_count
            fill_exit = max(exit_price * (1.0 - slip), 1e-4)
            gross_proc = float(pos["shares"]) * fill_exit
            sell_fee = _calc_sell_fee(gross_proc, cfg)
            net_proc = gross_proc - sell_fee
            cash += net_proc
            total_fees = float(pos["entry_fee"]) + sell_fee
            gross_pnl = gross_proc - float(pos["shares"]) * float(pos["entry_price"])
            net_pnl = net_proc - float(pos["entry_cost"])
            gross_ret = (fill_exit - float(pos["entry_price"])) / max(float(pos["entry_price"]), 1e-8)
            net_ret = net_pnl / max(float(pos["entry_cost"]), 1e-8)
            entry_slip_bps = (
                ((float(pos["entry_price"]) - float(pos["signal_price"])) / float(pos["signal_price"])) * 10_000.0
                if float(pos["signal_price"] or 0.0) > 0
                else None
            )
            conn.execute(
                "UPDATE paper_positions SET status = 'closed', last_price = ?, bars_held = ?, updated_at = ? WHERE id = ?",
                (fill_exit, int(pos["bars_held"]), now, int(pos["id"])),
            )
            conn.execute(
                """
                INSERT INTO paper_trades (
                    account_id, position_id, order_id, code, name, industry, target_group,
                    signal_time, signal_price, entry_time, exit_time,
                    entry_price, exit_price, shares, gross_pnl, fees, net_pnl,
                    gross_return, net_return, holding_bars,
                    stability_prob, quality_prob, composite_score,
                    entry_atr_pct, position_weight, slippage_bps,
                    exit_reason, signal_retained, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    account_id,
                    int(pos["id"]),
                    pos.get("order_id"),
                    pos["code"],
                    pos.get("name", ""),
                    pos.get("industry", ""),
                    pos["target_group"],
                    pos["signal_time"],
                    pos["signal_price"],
                    pos["entry_time"],
                    exit_time,
                    float(pos["entry_price"]),
                    fill_exit,
                    float(pos["shares"]),
                    gross_pnl,
                    total_fees,
                    net_pnl,
                    gross_ret,
                    net_ret,
                    int(pos["bars_held"]),
                    pos.get("stability_prob"),
                    pos.get("quality_prob"),
                    pos.get("composite_score"),
                    pos.get("entry_atr_pct"),
                    pos.get("position_weight"),
                    entry_slip_bps,
                    exit_reason,
                    pos.get("signal_retained"),
                    now,
                ),
            )
            exits_count += 1

        for idx_t, ts in enumerate(timeline):
            cur_date = _norm_date(ts)

            # =================================================================
            # PHASE 1: BAR OPEN (strictly open prices, pre-bar slots & cash)
            # =================================================================
            for pos in open_positions:
                bar = bar_map_by_code.get(pos["code"], {}).get(ts)
                if bar is not None and bar.open > 0:
                    pos["last_price"] = float(bar.open)

            pre_bar_positions: List[Dict[str, Any]] = list(open_positions)

            # 1a. Fill pending orders strictly AFTER max(signal_time, scan_time) using pre-bar slots/cash
            if mode == "auto" and pending_orders:
                next_pending: List[Dict[str, Any]] = []
                for order in pending_orders:
                    sig_t = _norm_bar_time(order["signal_time"])
                    scan_t = _norm_bar_time(order.get("scan_time") or "")
                    exec_after = max(sig_t, scan_t) if scan_t else sig_t
                    if ts <= exec_after:
                        next_pending.append(order)
                        continue
                    code = str(order["code"])
                    bar = bar_map_by_code.get(code, {}).get(ts)
                    if bar is None or bar.open <= 0 or bar.close <= 0:
                        if cur_date > _shift_date(exec_after, 3):
                            conn.execute(
                                "UPDATE paper_orders SET status = 'expired', reject_reason = '停牌或无行情超时', updated_at = ? WHERE id = ?",
                                (now, int(order["id"])),
                            )
                            rejected_count += 1
                        else:
                            next_pending.append(order)
                        continue

                    # Strictly causal regime check: ONLY completed benchmark bars strictly `< ts`
                    if csi_gate and not _lookup_causal_csi_gate(csi_gate, bench_times, before_ts=ts):
                        conn.execute(
                            "UPDATE paper_orders SET status = 'rejected_regime', reject_reason = '执行前沪深300低于30M MA40', updated_at = ? WHERE id = ?",
                            (now, int(order["id"])),
                        )
                        rejected_count += 1
                        continue
                    if len(open_positions) >= cfg.max_positions:
                        conn.execute(
                            "UPDATE paper_orders SET status = 'rejected_slots', reject_reason = '持仓槽位已满', updated_at = ? WHERE id = ?",
                            (now, int(order["id"])),
                        )
                        rejected_count += 1
                        continue
                    if not cfg.allow_pyramid and any(p["code"] == code for p in open_positions):
                        conn.execute(
                            "UPDATE paper_orders SET status = 'rejected_duplicate', reject_reason = '已持有该标的', updated_at = ? WHERE id = ?",
                            (now, int(order["id"])),
                        )
                        rejected_count += 1
                        continue
                    cand_ind = str(order.get("industry") or inds_by_code.get(code, ""))
                    if (
                        cfg.max_positions_per_industry is not None
                        and int(cfg.max_positions_per_industry) > 0
                        and cand_ind
                        and sum(1 for p in open_positions if str(p.get("industry") or "") == cand_ind)
                        >= int(cfg.max_positions_per_industry)
                    ):
                        conn.execute(
                            "UPDATE paper_orders SET status = 'rejected_industry', reject_reason = ?, updated_at = ? WHERE id = ?",
                            (f"单行业上限({cand_ind} >= {cfg.max_positions_per_industry})", now, int(order["id"])),
                        )
                        rejected_count += 1
                        continue
                    if _is_flat_limit_up(bar, cfg.limit_move_pct):
                        conn.execute(
                            "UPDATE paper_orders SET status = 'rejected_limit_up', reject_reason = '一字涨停无法买入', updated_at = ? WHERE id = ?",
                            (now, int(order["id"])),
                        )
                        rejected_count += 1
                        continue

                    fill_price = float(bar.open) * (1.0 + slip)
                    held_mv = sum(float(p["shares"]) * float(p["last_price"]) for p in open_positions)
                    cur_equity = cash + held_mv

                    entry_atr_pct: Optional[float] = None
                    if cfg.position_sizing_mode == "atr_inverse":
                        atr_pair = atr_pct_map.get(code, {}).get(ts)
                        entry_atr_pct = atr_pair[1] if atr_pair is not None else order.get("atr_14_pct")
                        eff_wt = compute_atr_position_weight(
                            entry_atr_pct,
                            base_pos_pct=base_pos_pct,
                            atr_target_risk_pct=cfg.atr_target_risk_pct,
                            atr_ref_pct=cfg.atr_ref_pct,
                            atr_min_position_pct=cfg.atr_min_position_pct,
                            atr_max_position_pct=cfg.atr_max_position_pct,
                        )
                    else:
                        eff_wt = base_pos_pct

                    target_budget = min(cash, cur_equity * eff_wt)
                    if (
                        cfg.max_industry_weight is not None
                        and float(cfg.max_industry_weight) > 0.0
                        and cand_ind
                    ):
                        ind_mv = sum(
                            float(p["shares"]) * float(p["last_price"])
                            for p in open_positions
                            if str(p.get("industry") or "") == cand_ind
                        )
                        rem_ind = max(0.0, cur_equity * float(cfg.max_industry_weight) - ind_mv)
                        if rem_ind < fill_price * max(1, cfg.lot_size):
                            conn.execute(
                                "UPDATE paper_orders SET status = 'rejected_industry', reject_reason = ?, updated_at = ? WHERE id = ?",
                                (f"单行业权重上限({cand_ind} >= {cfg.max_industry_weight:.0%})", now, int(order["id"])),
                            )
                            rejected_count += 1
                            continue
                        target_budget = min(target_budget, rem_ind)

                    if cfg.max_bar_participation_pct > 0:
                        bar_yuan = float(causal_notional_map.get(code, {}).get(ts, 0.0))
                        if bar_yuan > 0:
                            cap_budget = bar_yuan * float(cfg.max_bar_participation_pct)
                            if cap_budget < target_budget:
                                if cap_budget < fill_price * max(1, cfg.lot_size):
                                    conn.execute(
                                        "UPDATE paper_orders SET status = 'rejected_liquidity', reject_reason = '历史成交额参与率不足1手', updated_at = ? WHERE id = ?",
                                        (now, int(order["id"])),
                                    )
                                    rejected_count += 1
                                    continue
                                target_budget = cap_budget

                    est_fee_rate = cfg.commission_rate + cfg.transfer_fee_rate + 1e-6
                    shares = _round_lot_shares(
                        max(0.0, (target_budget - cfg.min_commission) / (1.0 + est_fee_rate)) / fill_price,
                        cfg.lot_size,
                    )
                    if shares <= 0:
                        conn.execute(
                            "UPDATE paper_orders SET status = 'rejected_cash', reject_reason = '可用资金或流动性不足1手', updated_at = ? WHERE id = ?",
                            (now, int(order["id"])),
                        )
                        rejected_count += 1
                        continue

                    gross_cost = shares * fill_price
                    fee = _calc_buy_fee(gross_cost, cfg)
                    total_outlay = gross_cost + fee
                    if total_outlay > cash + 1e-6:
                        conn.execute(
                            "UPDATE paper_orders SET status = 'rejected_cash', reject_reason = '资金不足', updated_at = ? WHERE id = ?",
                            (now, int(order["id"])),
                        )
                        rejected_count += 1
                        continue

                    cash -= total_outlay
                    sig_px = float(order["signal_price"] or 0.0)
                    slip_bps = ((fill_price - sig_px) / sig_px * 10_000.0) if sig_px > 0 else None
                    actual_wt = (gross_cost / cur_equity) if cur_equity > 0 else eff_wt
                    tp_price = fill_price * (1.0 + cfg.take_profit)
                    sl_price = fill_price * (1.0 - cfg.stop_loss)

                    conn.execute(
                        """
                        UPDATE paper_orders
                        SET status = 'filled', fill_time = ?, fill_price = ?, filled_shares = ?,
                            fill_fee = ?, theoretical_fill_price = ?, slippage_bps = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (ts, fill_price, shares, fee, fill_price, slip_bps, now, int(order["id"])),
                    )
                    cur_pos = conn.execute(
                        """
                        INSERT INTO paper_positions (
                            account_id, order_id, code, name, industry, target_group,
                            signal_time, signal_price, entry_time, entry_date, entry_price,
                            shares, entry_cost, entry_fee,
                            stability_prob, quality_prob, composite_score,
                            entry_atr_pct, position_weight,
                            high_watermark, last_price, bars_held, tp_price, sl_price,
                            signal_retained, status, updated_at
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,'open',?)
                        """,
                        (
                            account_id,
                            int(order["id"]),
                            code,
                            order.get("name") or names_by_code.get(code, code),
                            cand_ind,
                            order["target_group"],
                            sig_t,
                            sig_px,
                            ts,
                            cur_date,
                            fill_price,
                            shares,
                            total_outlay,
                            fee,
                            order.get("stability_prob"),
                            order.get("quality_prob"),
                            order.get("composite_score"),
                            entry_atr_pct,
                            actual_wt,
                            float(bar.open),
                            float(bar.open),
                            0,
                            tp_price,
                            sl_price,
                            now,
                        ),
                    )
                    open_positions.append(
                        {
                            "id": int(cur_pos.lastrowid),
                            "account_id": account_id,
                            "order_id": int(order["id"]),
                            "code": code,
                            "name": order.get("name") or names_by_code.get(code, code),
                            "industry": cand_ind,
                            "target_group": order["target_group"],
                            "signal_time": sig_t,
                            "signal_price": sig_px,
                            "entry_time": ts,
                            "entry_date": cur_date,
                            "entry_price": fill_price,
                            "shares": shares,
                            "entry_cost": total_outlay,
                            "entry_fee": fee,
                            "stability_prob": order.get("stability_prob"),
                            "quality_prob": order.get("quality_prob"),
                            "composite_score": order.get("composite_score"),
                            "entry_atr_pct": entry_atr_pct,
                            "position_weight": actual_wt,
                            "high_watermark": float(bar.open),
                            "last_price": float(bar.open),
                            "bars_held": 0,
                            "tp_price": tp_price,
                            "sl_price": sl_price,
                            "signal_retained": None,
                            "status": "open",
                        }
                    )
                    fills_count += 1
                pending_orders = next_pending

            opened_at_open: List[Dict[str, Any]] = open_positions[len(pre_bar_positions):]

            # 1b. Process open-price gap exits on pre-existing positions
            after_open_pre: List[Dict[str, Any]] = []
            for pos in pre_bar_positions:
                bar = bar_map_by_code.get(pos["code"], {}).get(ts)
                if bar is None:
                    after_open_pre.append(pos)
                    continue
                pos["bars_held"] = int(pos["bars_held"]) + 1
                exit_price: Optional[float] = None
                exit_reason: Optional[str] = None
                if mode == "auto":
                    t1_ok = (not cfg.enforce_t1) or (cur_date > str(pos["entry_date"]))
                    limit_down = _is_flat_limit_down(bar, cfg.limit_move_pct)
                    tp_price = float(pos["tp_price"])
                    sl_price = float(pos["sl_price"])
                    if t1_ok and not limit_down:
                        if bar.open <= sl_price:
                            exit_price, exit_reason = float(bar.open), "stop_loss_gap"
                        elif (
                            cfg.trailing_stop is not None
                            and float(pos["high_watermark"]) >= float(pos["entry_price"]) * (1.0 + cfg.trailing_activate)
                            and bar.open <= float(pos["high_watermark"]) * (1.0 - cfg.trailing_stop)
                        ):
                            exit_price, exit_reason = float(bar.open), "trailing_stop"
                        elif bar.open >= tp_price:
                            exit_price, exit_reason = float(bar.open), "take_profit_gap"
                if exit_reason is not None and exit_price is not None:
                    _close_paper_pos(pos, exit_price, ts, exit_reason)
                else:
                    after_open_pre.append(pos)

            # =================================================================
            # PHASE 2: INTRADAY (high/low SL/trailing/TP exits + HWM update)
            # =================================================================
            after_intraday_pre: List[Dict[str, Any]] = []
            for pos in after_open_pre:
                bar = bar_map_by_code.get(pos["code"], {}).get(ts)
                if bar is None:
                    after_intraday_pre.append(pos)
                    continue
                exit_price = None
                exit_reason = None
                if mode == "auto":
                    t1_ok = (not cfg.enforce_t1) or (cur_date > str(pos["entry_date"]))
                    limit_down = _is_flat_limit_down(bar, cfg.limit_move_pct)
                    tp_price = float(pos["tp_price"])
                    sl_price = float(pos["sl_price"])
                    if t1_ok and not limit_down:
                        if bar.low <= sl_price:
                            exit_price, exit_reason = float(sl_price), "stop_loss"
                        elif (
                            cfg.trailing_stop is not None
                            and float(pos["high_watermark"]) >= float(pos["entry_price"]) * (1.0 + cfg.trailing_activate)
                            and bar.low <= float(pos["high_watermark"]) * (1.0 - cfg.trailing_stop)
                        ):
                            trail_px = float(pos["high_watermark"]) * (1.0 - cfg.trailing_stop)
                            exit_price, exit_reason = float(trail_px), "trailing_stop"
                        elif bar.high >= tp_price:
                            exit_price, exit_reason = float(tp_price), "take_profit"
                if exit_reason is not None and exit_price is not None:
                    _close_paper_pos(pos, exit_price, ts, exit_reason)
                else:
                    pos["high_watermark"] = max(float(pos["high_watermark"]), float(bar.high))
                    after_intraday_pre.append(pos)

            for pos in opened_at_open:
                bar = bar_map_by_code.get(pos["code"], {}).get(ts)
                if bar is not None and bar.high > 0:
                    pos["high_watermark"] = max(float(pos["high_watermark"]), float(bar.high))

            # =================================================================
            # PHASE 3: BAR CLOSE (close marks, timeout exit, EOD NAV snapshot)
            # =================================================================
            b_bar = bench_map.get(ts)
            if b_bar is not None and b_bar.close > 0:
                if bench_base_close is None:
                    bench_base_close = float(b_bar.close)
                last_bench_close = float(b_bar.close)

            for pos in after_intraday_pre:
                bar = bar_map_by_code.get(pos["code"], {}).get(ts)
                if bar is not None and bar.close > 0:
                    pos["last_price"] = float(bar.close)
            for pos in opened_at_open:
                bar = bar_map_by_code.get(pos["code"], {}).get(ts)
                if bar is not None and bar.close > 0:
                    pos["last_price"] = float(bar.close)

            after_close_pre: List[Dict[str, Any]] = []
            for pos in after_intraday_pre:
                bar = bar_map_by_code.get(pos["code"], {}).get(ts)
                if bar is None:
                    after_close_pre.append(pos)
                    continue
                exit_price = None
                exit_reason = None
                if mode == "auto":
                    t1_ok = (not cfg.enforce_t1) or (cur_date > str(pos["entry_date"]))
                    limit_down = _is_flat_limit_down(bar, cfg.limit_move_pct)
                    if t1_ok and not limit_down and cfg.horizon_bars > 0 and int(pos["bars_held"]) >= int(cfg.horizon_bars):
                        exit_price, exit_reason = float(bar.close), "horizon_timeout"
                if exit_reason is not None and exit_price is not None:
                    _close_paper_pos(pos, exit_price, ts, exit_reason)
                else:
                    after_close_pre.append(pos)

            open_positions = after_close_pre + opened_at_open

            # 3b. End-of-day mark-to-market NAV snapshot
            is_day_end = (idx_t == len(timeline) - 1) or (_norm_date(timeline[idx_t + 1]) != cur_date)
            if is_day_end:
                mv = 0.0
                ind_cnt_day: Dict[str, int] = {}
                ind_mv_day: Dict[str, float] = {}
                for pos in open_positions:
                    bar = bar_map_by_code.get(pos["code"], {}).get(ts)
                    if bar is not None and bar.close > 0:
                        pos["last_price"] = float(bar.close)
                    pmv = float(pos["shares"]) * float(pos["last_price"])
                    mv += pmv
                    ind = str(pos.get("industry") or "")
                    if ind:
                        ind_cnt_day[ind] = ind_cnt_day.get(ind, 0) + 1
                        ind_mv_day[ind] = ind_mv_day.get(ind, 0.0) + pmv
                equity = cash + mv
                peak_equity = max(peak_equity, equity)
                dd = (equity - peak_equity) / peak_equity if peak_equity > 0 else 0.0
                d_ret = (equity - prev_day_equity) / prev_day_equity if prev_day_equity > 0 else 0.0
                prev_day_equity = equity
                b_nav = (
                    float(last_bench_close / bench_base_close)
                    if (bench_base_close and last_bench_close and bench_base_close > 0)
                    else None
                )
                max_ind_pos = max(ind_cnt_day.values(), default=0)
                max_ind_wt = (max(ind_mv_day.values()) / equity) if (equity > 0 and ind_mv_day) else 0.0
                conn.execute(
                    """
                    INSERT INTO paper_daily_nav (
                        account_id, date, equity, cash, market_value, open_positions,
                        nav, daily_return, drawdown, benchmark_close, benchmark_nav,
                        max_industry_positions, max_industry_weight
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(account_id, date) DO UPDATE SET
                        equity = excluded.equity,
                        cash = excluded.cash,
                        market_value = excluded.market_value,
                        open_positions = excluded.open_positions,
                        nav = excluded.nav,
                        daily_return = excluded.daily_return,
                        drawdown = excluded.drawdown,
                        benchmark_close = excluded.benchmark_close,
                        benchmark_nav = excluded.benchmark_nav,
                        max_industry_positions = excluded.max_industry_positions,
                        max_industry_weight = excluded.max_industry_weight
                    """,
                    (
                        account_id,
                        cur_date,
                        equity,
                        cash,
                        mv,
                        len(open_positions),
                        equity / float(account["initial_capital"]),
                        d_ret,
                        dd,
                        last_bench_close,
                        b_nav,
                        max_ind_pos,
                        round(max_ind_wt, 4),
                    ),
                )

        # Persist updated open positions & account state
        for pos in open_positions:
            conn.execute(
                """
                UPDATE paper_positions
                SET high_watermark = ?, last_price = ?, bars_held = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    float(pos["high_watermark"]),
                    float(pos["last_price"]),
                    int(pos["bars_held"]),
                    now,
                    int(pos["id"]),
                ),
            )

        new_last_bar = timeline[-1] if timeline else (last_proc or latest_db_bar)
        conn.execute(
            "UPDATE paper_accounts SET cash = ?, last_processed_bar = ?, updated_at = ? WHERE id = ?",
            (cash, new_last_bar, now, account_id),
        )
        account["cash"] = cash
        account["last_processed_bar"] = new_last_bar

        # Ensure at least an initial NAV point exists on the latest market date
        if not nav_hist and not timeline and latest_db_bar:
            d0 = _norm_date(latest_db_bar)
            b_close = None
            if bench_bars:
                b_close = float(bench_bars[-1].close)
            mv0 = sum(float(p["shares"]) * float(p["last_price"]) for p in open_positions)
            eq0 = cash + mv0
            conn.execute(
                """
                INSERT OR IGNORE INTO paper_daily_nav (
                    account_id, date, equity, cash, market_value, open_positions,
                    nav, daily_return, drawdown, benchmark_close, benchmark_nav,
                    max_industry_positions, max_industry_weight
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0.0, 0.0, ?, ?, 0, 0.0)
                """,
                (
                    account_id,
                    d0,
                    eq0,
                    cash,
                    mv0,
                    len(open_positions),
                    eq0 / float(account["initial_capital"]),
                    b_close,
                    1.0 if b_close else None,
                ),
            )

        # 4. Ingest newly scanned signals for next session
        ingest_res = {"ingested": 0, "skipped_regime": 0, "skipped_stale": 0}
        if ingest_signals:
            csi_allow_now = True
            if cfg.regime_mode == "csi300_ma" and bench_bars:
                # Re-evaluate latest bar against MA40
                gate_all = _compute_csi300_ma_gate(bench_bars, cfg.regime_ma_bars)
                csi_allow_now = bool(gate_all.get(bench_bars[-1].time, True))
            ingest_res = _ingest_scan_signals_for_account(
                conn,
                account,
                cfg,
                raw_cfg=raw_cfg,
                db_path=db_path,
                run_id=run_id,
                names_by_code=names_by_code,
                inds_by_code=inds_by_code,
                latest_bar_time=new_last_bar,
                csi_allow_now=csi_allow_now,
            )

        # 5. Audit signal drift for positions/trades >= 3 days old
        drift_audited = _audit_signal_drift(conn, account_id, new_last_bar)
        conn.commit()

    return {
        "account_id": account_id,
        "bars_processed": len(timeline),
        "last_processed_bar": new_last_bar,
        "fills": fills_count,
        "exits": exits_count,
        "rejected": rejected_count,
        "ingested_orders": ingest_res["ingested"],
        "skipped_regime_orders": ingest_res["skipped_regime"],
        "skipped_stale_orders": ingest_res.get("skipped_stale", 0),
        "drift_audited": drift_audited,
        "open_positions": len(open_positions),
        "cash": round(cash, 2),
    }


def step_all_paper_accounts(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    account_id: Optional[str] = None,
    ingest_signals: bool = True,
    run_id: Optional[int] = None,
    up_to_time: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Initialize defaults if missing and step all (or one) paper accounts."""
    init_default_paper_accounts(db_path=db_path)
    with sqlite3.connect(db_path) as conn:
        if account_id:
            acc_ids = [account_id]
        else:
            acc_ids = [str(r[0]) for r in conn.execute("SELECT id FROM paper_accounts ORDER BY id").fetchall()]
    return [
        step_paper_account(
            aid,
            db_path=db_path,
            ingest_signals=ingest_signals,
            run_id=run_id,
            up_to_time=up_to_time,
        )
        for aid in acc_ids
    ]


def record_manual_fill(
    order_id: int,
    *,
    fill_price: float,
    shares: Optional[float] = None,
    fill_time: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Manually confirm & fill a pending order with actual live execution price & shares."""
    if fill_price <= 0:
        raise ValueError("成交价必须大于 0")
    now = _now_iso()
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_paper_tables(conn)
        order = conn.execute("SELECT * FROM paper_orders WHERE id = ?", (int(order_id),)).fetchone()
        if order is None:
            raise ValueError(f"订单不存在: {order_id}")
        if order["status"] != "pending":
            raise ValueError(f"订单当前状态为 {order['status']}，仅 pending 订单可确认成交")

        acc = conn.execute("SELECT * FROM paper_accounts WHERE id = ?", (order["account_id"],)).fetchone()
        if acc is None:
            raise ValueError(f"账户不存在: {order['account_id']}")
        cfg = _config_from_dict(json.loads(acc["config_json"]), initial_capital=float(acc["initial_capital"]))
        cash = float(acc["cash"])

        eff_shares = float(shares) if (shares is not None and float(shares) > 0) else float(order["target_shares"] or 0.0)
        eff_shares = _round_lot_shares(eff_shares, cfg.lot_size)
        if eff_shares <= 0:
            raise ValueError("成交股数必须至少 1 手（100 股）")

        gross_cost = eff_shares * float(fill_price)
        fee = _calc_buy_fee(gross_cost, cfg)
        total_outlay = gross_cost + fee
        if total_outlay > cash + 1e-6:
            raise ValueError(f"可用资金不足: 需要 {total_outlay:.2f}，当前可用 {cash:.2f}")

        exec_time = _norm_bar_time(fill_time) if fill_time else datetime.now().strftime("%Y/%m/%d %H:%M")
        exec_date = _norm_date(exec_time)
        sig_px = float(order["signal_price"] or 0.0)
        slip_bps = ((float(fill_price) - sig_px) / sig_px * 10_000.0) if sig_px > 0 else None

        open_mv = sum(
            float(r[0]) * float(r[1])
            for r in conn.execute(
                "SELECT shares, last_price FROM paper_positions WHERE account_id = ? AND status = 'open'",
                (order["account_id"],),
            ).fetchall()
        )
        cur_eq = cash + open_mv
        actual_wt = (gross_cost / cur_eq) if cur_eq > 0 else float(order["target_weight"] or 0.1)
        new_cash = cash - total_outlay

        conn.execute(
            """
            UPDATE paper_orders
            SET status = 'filled', fill_time = ?, fill_price = ?, filled_shares = ?,
                fill_fee = ?, slippage_bps = ?, updated_at = ?
            WHERE id = ?
            """,
            (exec_time, float(fill_price), eff_shares, fee, slip_bps, now, int(order_id)),
        )
        cur_pos = conn.execute(
            """
            INSERT INTO paper_positions (
                account_id, order_id, code, name, industry, target_group,
                signal_time, signal_price, entry_time, entry_date, entry_price,
                shares, entry_cost, entry_fee,
                stability_prob, quality_prob, composite_score,
                entry_atr_pct, position_weight,
                high_watermark, last_price, bars_held, tp_price, sl_price,
                signal_retained, status, updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,'open',?)
            """,
            (
                order["account_id"],
                int(order_id),
                order["code"],
                order["name"] or order["code"],
                order["industry"] or "",
                order["target_group"],
                order["signal_time"],
                sig_px,
                exec_time,
                exec_date,
                float(fill_price),
                eff_shares,
                total_outlay,
                fee,
                order["stability_prob"],
                order["quality_prob"],
                order["composite_score"],
                order["atr_14_pct"],
                actual_wt,
                float(fill_price),
                float(fill_price),
                0,
                float(fill_price) * (1.0 + cfg.take_profit),
                float(fill_price) * (1.0 - cfg.stop_loss),
                now,
            ),
        )
        conn.execute(
            "UPDATE paper_accounts SET cash = ?, updated_at = ? WHERE id = ?",
            (new_cash, now, order["account_id"]),
        )
        conn.commit()
        return {
            "order_id": int(order_id),
            "position_id": int(cur_pos.lastrowid),
            "account_id": order["account_id"],
            "code": order["code"],
            "fill_price": float(fill_price),
            "shares": eff_shares,
            "fee": round(fee, 2),
            "slippage_bps": round(slip_bps, 1) if slip_bps is not None else None,
            "cash_after": round(new_cash, 2),
        }


def skip_paper_order(order_id: int, *, reason: str = "人工跳过", db_path: Path = DEFAULT_DB_PATH) -> Dict[str, Any]:
    now = _now_iso()
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_paper_tables(conn)
        order = conn.execute("SELECT id, status, account_id, code FROM paper_orders WHERE id = ?", (int(order_id),)).fetchone()
        if order is None:
            raise ValueError(f"订单不存在: {order_id}")
        if order["status"] != "pending":
            raise ValueError(f"仅 pending 订单可跳过，当前状态: {order['status']}")
        conn.execute(
            "UPDATE paper_orders SET status = 'skipped', reject_reason = ?, updated_at = ? WHERE id = ?",
            (str(reason or "人工跳过"), now, int(order_id)),
        )
        conn.commit()
        return {"order_id": int(order_id), "status": "skipped", "code": order["code"]}


def close_paper_position(
    position_id: int,
    *,
    exit_price: float,
    exit_time: Optional[str] = None,
    exit_reason: str = "manual_close",
    db_path: Path = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Manually close an open paper position at a real exit price."""
    if exit_price <= 0:
        raise ValueError("平仓价必须大于 0")
    now = _now_iso()
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_paper_tables(conn)
        pos = conn.execute("SELECT * FROM paper_positions WHERE id = ?", (int(position_id),)).fetchone()
        if pos is None:
            raise ValueError(f"持仓不存在: {position_id}")
        if pos["status"] != "open":
            raise ValueError(f"持仓已平仓: {position_id}")
        acc = conn.execute("SELECT * FROM paper_accounts WHERE id = ?", (pos["account_id"],)).fetchone()
        cfg = _config_from_dict(json.loads(acc["config_json"]), initial_capital=float(acc["initial_capital"]))

        close_ts = _norm_bar_time(exit_time) if exit_time else datetime.now().strftime("%Y/%m/%d %H:%M")
        gross_proc = float(pos["shares"]) * float(exit_price)
        sell_fee = _calc_sell_fee(gross_proc, cfg)
        net_proc = gross_proc - sell_fee
        new_cash = float(acc["cash"]) + net_proc
        total_fees = float(pos["entry_fee"]) + sell_fee
        gross_pnl = gross_proc - float(pos["shares"]) * float(pos["entry_price"])
        net_pnl = net_proc - float(pos["entry_cost"])
        gross_ret = (float(exit_price) - float(pos["entry_price"])) / max(float(pos["entry_price"]), 1e-8)
        net_ret = net_pnl / max(float(pos["entry_cost"]), 1e-8)
        sig_px = float(pos["signal_price"] or 0.0)
        entry_slip_bps = ((float(pos["entry_price"]) - sig_px) / sig_px * 10_000.0) if sig_px > 0 else None

        conn.execute(
            "UPDATE paper_positions SET status = 'closed', last_price = ?, updated_at = ? WHERE id = ?",
            (float(exit_price), now, int(position_id)),
        )
        cur_tr = conn.execute(
            """
            INSERT INTO paper_trades (
                account_id, position_id, order_id, code, name, industry, target_group,
                signal_time, signal_price, entry_time, exit_time,
                entry_price, exit_price, shares, gross_pnl, fees, net_pnl,
                gross_return, net_return, holding_bars,
                stability_prob, quality_prob, composite_score,
                entry_atr_pct, position_weight, slippage_bps,
                exit_reason, signal_retained, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                pos["account_id"],
                int(position_id),
                pos["order_id"],
                pos["code"],
                pos["name"],
                pos["industry"],
                pos["target_group"],
                pos["signal_time"],
                sig_px,
                pos["entry_time"],
                close_ts,
                float(pos["entry_price"]),
                float(exit_price),
                float(pos["shares"]),
                gross_pnl,
                total_fees,
                net_pnl,
                gross_ret,
                net_ret,
                int(pos["bars_held"]),
                pos["stability_prob"],
                pos["quality_prob"],
                pos["composite_score"],
                pos["entry_atr_pct"],
                pos["position_weight"],
                entry_slip_bps,
                str(exit_reason or "manual_close"),
                pos["signal_retained"],
                now,
            ),
        )
        conn.execute(
            "UPDATE paper_accounts SET cash = ?, updated_at = ? WHERE id = ?",
            (new_cash, now, pos["account_id"]),
        )
        conn.commit()
        return {
            "trade_id": int(cur_tr.lastrowid),
            "position_id": int(position_id),
            "code": pos["code"],
            "exit_price": float(exit_price),
            "net_pnl": round(net_pnl, 2),
            "net_return": round(net_ret, 5),
            "cash_after": round(new_cash, 2),
        }
