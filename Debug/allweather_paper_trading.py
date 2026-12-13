"""Strictly Causal Cross-Asset All-Weather Shadow Paper Trading Engine.

Tracks the 3 validated 9-year multi-cycle Cross-Asset All-Weather strategies in daily shadow mode:
  1. `aw_global_rp_b4`:
     Global Risk Parity (No-Nasdaq, Bond Cap <= 40%):
     A-Share 5-Tranche Sector Rotation (`MultiMom+InvVol`) + S&P 500 (`513500.SH`) +
     Gold (`518880.SH`) + China 10Y Treasury (`511260.SH`), 60D causal InvVol, monthly (20D) rebalance.
     (9Y verified: +12.06%/yr, MDD -9.31%, Sharpe +1.560, Excess Sharpe +1.274, 9/9 positive years)
  2. `aw_domestic_rp_a4`:
     Domestic-Only Risk Parity (Zero QDII premium risk, Bond Cap <= 45%):
     A-Share 5-Tranche Sector Rotation + Gold (`518880.SH`) + China 10Y Treasury (`511260.SH`).
     (9Y verified: +11.63%/yr, MDD -10.76%, Sharpe +1.383, Excess Sharpe +1.123, 9/9 positive years)
  3. `aw_global_trend_rp_b7`:
     Global Trend-Protected Risk Parity (B4 + independent own-`MA60` trend shift to 10Y Treasury safe haven,
     biweekly 10D rebalance).
     (9Y verified: +11.13%/yr, MDD -6.11%, Sharpe +1.783, Excess Sharpe +1.429, 9/9 positive years)

Persists idempotently across 3 dedicated SQLite tables in `chan.db`:
  `aw_paper_accounts`, `aw_paper_rebalances`, `aw_paper_daily_nav`.
"""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from Debug.chan_risk_control import run_5tranche_chan_risk_backtest
from Debug.cross_asset_allocation import (
    align_sleeve_nav_series,
    load_etf_daily_bars_by_codes,
    make_causal_risk_parity_fn,
    make_trend_protected_risk_parity_fn,
    precompute_sleeve_signals,
)
from Debug.etf_rotation import (
    CURATED_SECTOR_POOL,
    build_score_matrix,
    load_tracked_index_daily_bars,
)

SLEEVE_ETF_META: Dict[str, Tuple[str, str]] = {
    "A_Sector_5T": ("A股行业轮动", "5-Tranche MultiMom+InvVol (穿透底层26行业ETF)"),
    "US_SP500": ("513500.SH", "标普500ETF"),
    "Gold": ("518880.SH", "黄金ETF"),
    "Bond_10Y": ("511260.SH", "10年国债ETF"),
    "Cash_MMF": ("511880.SH", "银华日利ETF"),
    "CN_CSI300": ("510300.SH", "沪深300ETF"),
}

SLEEVE_DB_CODES: Dict[str, str] = {
    "US_SP500": "513500.SH",
    "Gold": "518880.SH",
    "Bond_10Y": "511260.SH",
    "Cash_MMF": "511880.SH",
    "CN_CSI300": "510300.SH",
}

DEFAULT_AW_PAPER_ACCOUNTS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "aw_global_rp_b4",
        "name": "全球全天候风险平价 B4 (A股轮动+标普500+黄金+10年国债)",
        "description": (
            "9年实证主推（2018-2026累计+160.4%/年化+12.06%/MDD-9.31%/夏普+1.56/超额夏普+1.27/9年全正）："
            "60D因果反波动率风险平价（国债上限40%，零纳指后视偏差，零择时参数），每20交易日月频再平衡（偏离>=2%触发），"
            "自动穿透A股5份行业轮动到底层场内ETF执行权重。"
        ),
        "initial_capital": 1_000_000.0,
        "config": {
            "mode": "risk_parity",
            "sleeves": ["A_Sector_5T", "US_SP500", "Gold", "Bond_10Y"],
            "safe_haven_sleeve": "Bond_10Y",
            "max_weight_by_sleeve": {"Bond_10Y": 0.40},
            "vol_window": 60,
            "trend_ma_days": 60,
            "rebalance_freq_days": 20,
            "min_rebalance_drift": 0.02,
            "one_way_cost": 0.00045,
        },
    },
    {
        "id": "aw_domestic_rp_a4",
        "name": "国内全天候风险平价 A4 (A股轮动+黄金+10年国债·零QDII)",
        "description": (
            "9年纯国内资产主推（2018-2026累计+152.2%/年化+11.63%/MDD-10.76%/夏普+1.38/超额夏普+1.12/9年全正）："
            "100%国内场内ETF（零美股、零QDII溢价风险），60D因果风险平价（国债上限45%），月频再平衡。"
        ),
        "initial_capital": 1_000_000.0,
        "config": {
            "mode": "risk_parity",
            "sleeves": ["A_Sector_5T", "Gold", "Bond_10Y"],
            "safe_haven_sleeve": "Bond_10Y",
            "max_weight_by_sleeve": {"Bond_10Y": 0.45},
            "vol_window": 60,
            "trend_ma_days": 60,
            "rebalance_freq_days": 20,
            "min_rebalance_drift": 0.02,
            "one_way_cost": 0.00045,
        },
    },
    {
        "id": "aw_global_trend_rp_b7",
        "name": "全球趋势避险全天候 B7 (B4 + 独立MA60切债防守)",
        "description": (
            "9年极低回撤防守版（2018-2026累计+142.9%/年化+11.13%/MDD-6.11%/夏普+1.78/超额夏普+1.43/9年全正）："
            "在B4风险平价基础上，每10交易日独立检查各进攻子仓自身MA60趋势，跌破MA60的子仓份额自动切入10年国债ETF避险。"
        ),
        "initial_capital": 1_000_000.0,
        "config": {
            "mode": "trend_risk_parity",
            "sleeves": ["A_Sector_5T", "US_SP500", "Gold", "Bond_10Y"],
            "offensive_sleeves": ["A_Sector_5T", "US_SP500", "Gold"],
            "safe_haven_sleeve": "Bond_10Y",
            "max_weight_by_sleeve": {"Bond_10Y": 0.40},
            "vol_window": 60,
            "trend_ma_days": 60,
            "rebalance_freq_days": 10,
            "min_rebalance_drift": 0.02,
            "one_way_cost": 0.00045,
        },
    },
)


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def ensure_aw_paper_tables(conn: sqlite3.Connection) -> None:
    """Create the 3 All-Weather paper-trading tables idempotently."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS aw_paper_accounts (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT DEFAULT '',
            initial_capital REAL NOT NULL DEFAULT 1000000.0,
            equity REAL NOT NULL DEFAULT 1000000.0,
            weights_json TEXT NOT NULL DEFAULT '{}',
            config_json TEXT NOT NULL,
            start_date TEXT,
            last_processed_date TEXT,
            trading_day_counter INTEGER NOT NULL DEFAULT 0,
            pending_plan_json TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS aw_paper_rebalances (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            account_id TEXT NOT NULL,
            signal_date TEXT NOT NULL,
            exec_date TEXT NOT NULL,
            sleeve TEXT NOT NULL,
            etf_code TEXT DEFAULT '',
            etf_name TEXT DEFAULT '',
            side TEXT NOT NULL,
            prev_weight REAL NOT NULL,
            target_weight REAL NOT NULL,
            delta_weight REAL NOT NULL,
            notional REAL NOT NULL,
            fee REAL NOT NULL,
            reason TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            UNIQUE(account_id, exec_date, sleeve, side)
        );
        CREATE INDEX IF NOT EXISTS idx_aw_paper_reb_acc_date
            ON aw_paper_rebalances (account_id, exec_date DESC, id DESC);

        CREATE TABLE IF NOT EXISTS aw_paper_daily_nav (
            account_id TEXT NOT NULL,
            date TEXT NOT NULL,
            equity REAL NOT NULL,
            nav REAL NOT NULL,
            daily_return REAL NOT NULL,
            drawdown REAL NOT NULL,
            a_sector_nav REAL,
            csi300_nav REAL,
            mmf_nav REAL,
            weights_json TEXT DEFAULT '{}',
            PRIMARY KEY (account_id, date)
        );
        """
    )


def init_default_aw_paper_accounts(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    accounts: Sequence[Dict[str, Any]] = DEFAULT_AW_PAPER_ACCOUNTS,
) -> List[str]:
    """Idempotently initialize default All-Weather shadow accounts."""
    created: List[str] = []
    now = _now_iso()
    with sqlite3.connect(db_path) as conn:
        ensure_aw_paper_tables(conn)
        for spec in accounts:
            aid = str(spec["id"])
            if conn.execute("SELECT 1 FROM aw_paper_accounts WHERE id = ?", (aid,)).fetchone() is not None:
                continue
            init_cap = float(spec["initial_capital"])
            conn.execute(
                """
                INSERT INTO aw_paper_accounts (
                    id, name, description, initial_capital, equity, weights_json,
                    config_json, start_date, last_processed_date, trading_day_counter,
                    pending_plan_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, '{}', ?, NULL, NULL, 0, NULL, ?, ?)
                """,
                (
                    aid,
                    str(spec["name"]),
                    str(spec.get("description") or ""),
                    init_cap,
                    init_cap,
                    json.dumps(spec["config"], ensure_ascii=False),
                    now,
                    now,
                ),
            )
            created.append(aid)
        conn.commit()
    return created


def reset_aw_paper_account(account_id: str, *, db_path: Path = DEFAULT_DB_PATH) -> None:
    """Reset one All-Weather shadow account back to initial capital & empty history."""
    now = _now_iso()
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_aw_paper_tables(conn)
        acc = conn.execute("SELECT initial_capital FROM aw_paper_accounts WHERE id = ?", (account_id,)).fetchone()
        if acc is None:
            raise ValueError(f"全天候模拟盘账户不存在: {account_id}")
        init_cap = float(acc["initial_capital"])
        conn.execute("DELETE FROM aw_paper_rebalances WHERE account_id = ?", (account_id,))
        conn.execute("DELETE FROM aw_paper_daily_nav WHERE account_id = ?", (account_id,))
        conn.execute(
            """
            UPDATE aw_paper_accounts
            SET equity = ?, weights_json = '{}', start_date = NULL, last_processed_date = NULL,
                trading_day_counter = 0, pending_plan_json = NULL, updated_at = ?
            WHERE id = ?
            """,
            (init_cap, now, account_id),
        )
        conn.commit()


def _build_weight_fn_for_config(
    cfg: Dict[str, Any],
    vol_maps: Dict[str, Dict[str, float]],
    trend_maps: Dict[str, Dict[str, bool]],
):
    mode = str(cfg.get("mode") or "risk_parity")
    sleeves = list(cfg.get("sleeves") or ["A_Sector_5T", "Gold", "Bond_10Y"])
    caps = dict(cfg.get("max_weight_by_sleeve") or {})
    if mode == "trend_risk_parity":
        safe = str(cfg.get("safe_haven_sleeve") or "Bond_10Y")
        offensive = list(cfg.get("offensive_sleeves") or [s for s in sleeves if s != safe])
        return make_trend_protected_risk_parity_fn(
            offensive_sleeves=offensive,
            safe_haven_sleeve=safe,
            full_vol_series=vol_maps,
            full_trend_ok=trend_maps,
            max_safe_base_weight=float(caps.get(safe, 0.40)),
        )
    return make_causal_risk_parity_fn(
        sleeves=sleeves,
        full_vol_series=vol_maps,
        max_weight_by_sleeve=caps,
    )


def build_all_sleeve_nav_maps(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    up_to_date: Optional[str] = None,
    tail_days: int = 360,
) -> Dict[str, Dict[str, float]]:
    """Build strictly causal daily NAV maps for `A_Sector_5T` + all cross-asset ETFs over recent `tail_days`."""
    all_idx_bars, _ = load_tracked_index_daily_bars(codes=None, db_path=db_path)
    cur_sec_bars = {c: all_idx_bars[c] for c in CURATED_SECTOR_POOL if c in all_idx_bars}
    bench_bars = all_idx_bars.get("000300.SH", [])
    if not cur_sec_bars or not bench_bars:
        return {}

    raw_dates = sorted(b.date for b in bench_bars)
    if up_to_date:
        end_d = up_to_date.replace("/", "-")[:10]
        raw_dates = [d for d in raw_dates if d <= end_d]
    if len(raw_dates) < 60:
        return {}

    # Slice enough bars prior to tail_days so 5-Tranche MultiMom + 60D Vol + MA60 are 100% warmed up
    sim_start_idx = max(45, len(raw_dates) - max(120, int(tail_days)))
    eval_dates = raw_dates[sim_start_idx:]
    _, sc_mm, ab_mm, vol_mm = build_score_matrix(cur_sec_bars, strategy_type="multi_mom", abs_ma_days=20)
    a_5t = run_5tranche_chan_risk_backtest(
        bars_by_code=cur_sec_bars,
        scores_by_date=sc_mm,
        abs_ok_by_date=ab_mm,
        vols_by_date=vol_mm,
        benchmark_bars=bench_bars,
        eval_dates=eval_dates,
    )
    a_dates = a_5t["common_dates"]
    a_nav = np.concatenate([[1.0], np.cumprod(1.0 + a_5t["daily_returns"])])
    out: Dict[str, Dict[str, float]] = {
        "A_Sector_5T": {d: float(a_nav[i]) for i, d in enumerate(a_dates)}
    }

    cross_bars = load_etf_daily_bars_by_codes(list(SLEEVE_DB_CODES.values()), db_path=db_path)
    for sleeve, code in SLEEVE_DB_CODES.items():
        blist = cross_bars.get(code, [])
        if up_to_date:
            end_d = up_to_date.replace("/", "-")[:10]
            blist = [b for b in blist if b.date <= end_d]
        if blist:
            out[sleeve] = {b.date: float(b.close) for b in blist}
    return out


def _build_plan_payload(
    *,
    signal_date: str,
    equity: float,
    cur_weights: Dict[str, float],
    target_weights: Dict[str, float],
    vol_maps: Dict[str, Dict[str, float]],
    trend_maps: Dict[str, Dict[str, bool]],
    min_drift: float,
    will_execute_next_open: bool,
    days_until_rebalance: int,
) -> Dict[str, Any]:
    all_sleeves = sorted(set(cur_weights.keys()) | set(target_weights.keys()))
    l1_drift = sum(abs(target_weights.get(k, 0.0) - cur_weights.get(k, 0.0)) for k in all_sleeves)
    actions = []
    for k in all_sleeves:
        cw = float(cur_weights.get(k, 0.0))
        tw = float(target_weights.get(k, 0.0))
        dw = tw - cw
        side = "hold" if abs(dw) < 0.005 else ("buy" if dw > 0 else "sell")
        etf_c, etf_n = SLEEVE_ETF_META.get(k, ("", k))
        v = vol_maps.get(k, {}).get(signal_date, math.nan)
        tr_ok = trend_maps.get(k, {}).get(signal_date, True)
        actions.append(
            {
                "sleeve": k,
                "etf_code": etf_c,
                "etf_name": etf_n,
                "side": side,
                "current_weight": round(cw, 4),
                "target_weight": round(tw, 4),
                "delta_weight": round(dw, 4),
                "est_notional": round(dw * equity, 2),
                "vol60_ann": round(float(v), 4) if math.isfinite(v) else None,
                "above_ma60": bool(tr_ok),
            }
        )
    order_map = {"sell": 0, "buy": 1, "hold": 2}
    actions.sort(key=lambda x: (order_map.get(x["side"], 9), -abs(x["delta_weight"])))
    return {
        "signal_date": signal_date,
        "equity": round(equity, 2),
        "l1_drift": round(l1_drift, 4),
        "exceeds_drift_threshold": bool(l1_drift >= min_drift),
        "will_execute_next_open": bool(will_execute_next_open and l1_drift >= min_drift),
        "days_until_rebalance": int(days_until_rebalance),
        "target_weights": {k: round(float(v), 6) for k, v in target_weights.items()},
        "actions": actions,
    }


def step_aw_paper_account(
    account_id: str,
    *,
    db_path: Path = DEFAULT_DB_PATH,
    start_date: Optional[str] = None,
    up_to_date: Optional[str] = None,
    default_bootstrap_days: int = 60,
    preloaded_nav_maps: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Incrementally & idempotently step one Cross-Asset All-Weather shadow account to the latest DAY bar."""
    init_default_aw_paper_accounts(db_path=db_path)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_aw_paper_tables(conn)
        acc = conn.execute("SELECT * FROM aw_paper_accounts WHERE id = ?", (account_id,)).fetchone()
        if acc is None:
            raise ValueError(f"全天候模拟盘账户不存在: {account_id}")
        cfg = json.loads(acc["config_json"])

    req_sleeves = list(cfg.get("sleeves") or [])
    ref_keys = sorted(set(req_sleeves) | {"A_Sector_5T", "CN_CSI300", "Cash_MMF"})
    nav_maps = preloaded_nav_maps
    if nav_maps is None:
        nav_maps = build_all_sleeve_nav_maps(
            db_path=db_path,
            up_to_date=up_to_date,
            tail_days=max(260, int(default_bootstrap_days) + 140),
        )
    missing = [k for k in req_sleeves if k not in nav_maps]
    if missing:
        return {
            "account_id": account_id,
            "days_processed": 0,
            "last_processed_date": acc["last_processed_date"],
            "rebalances_executed": 0,
            "message": f"缺少跨资产日线数据: {missing}，请先运行 scripts/backfill_cross_asset_etfs.py",
        }

    # Align across required sleeves + benchmarks
    avail_maps = {k: nav_maps[k] for k in ref_keys if k in nav_maps}
    common_dates = sorted(set.intersection(*(set(m.keys()) for m in avail_maps.values())))
    if up_to_date:
        end_d = up_to_date.replace("/", "-")[:10]
        common_dates = [d for d in common_dates if d <= end_d]
    if len(common_dates) < 2:
        return {"account_id": account_id, "days_processed": 0, "last_processed_date": acc["last_processed_date"], "rebalances_executed": 0}

    last_processed = acc["last_processed_date"]
    if last_processed is None:
        if start_date:
            eff_start = start_date.replace("/", "-")[:10]
        else:
            idx0 = max(65, len(common_dates) - max(1, int(default_bootstrap_days)))
            idx0 = min(idx0, len(common_dates) - 1)
            eff_start = common_dates[idx0]
        step_dates = [d for d in common_dates if d >= eff_start]
    else:
        eff_start = acc["start_date"] or last_processed
        step_dates = [d for d in common_dates if d > last_processed]

    if not step_dates:
        return {
            "account_id": account_id,
            "days_processed": 0,
            "last_processed_date": last_processed,
            "rebalances_executed": 0,
        }

    vol_w = int(cfg.get("vol_window") or 60)
    ma_d = int(cfg.get("trend_ma_days") or 60)
    freq = max(1, int(cfg.get("rebalance_freq_days") or 20))
    min_drift = float(cfg.get("min_rebalance_drift", 0.02))
    one_way_cost = float(cfg.get("one_way_cost", 0.00045))
    init_cap = float(acc["initial_capital"])

    vol_maps, trend_maps, _ = precompute_sleeve_signals(avail_maps, vol_window=vol_w, trend_ma_days=ma_d)
    w_fn = _build_weight_fn_for_config(cfg, vol_maps, trend_maps)
    date_to_cidx = {d: i for i, d in enumerate(common_dates)}

    now = _now_iso()
    rebalances_executed = 0

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_aw_paper_tables(conn)

        equity = float(acc["equity"])
        cur_w: Dict[str, float] = {k: float(v) for k, v in json.loads(acc["weights_json"] or "{}").items()}
        day_counter = int(acc["trading_day_counter"] or 0)
        pending_plan = json.loads(acc["pending_plan_json"]) if acc["pending_plan_json"] else None

        prev_rows = conn.execute(
            "SELECT date, nav, a_sector_nav, csi300_nav, mmf_nav FROM aw_paper_daily_nav WHERE account_id = ? ORDER BY date ASC",
            (account_id,),
        ).fetchall()
        peak_nav = max([float(r["nav"]) for r in prev_rows], default=1.0)
        prev_nav = float(prev_rows[-1]["nav"]) if prev_rows else 1.0

        # Baselines on eff_start for benchmark NAV normalization
        base_d = eff_start if eff_start in avail_maps["A_Sector_5T"] else step_dates[0]
        base_a = float(avail_maps["A_Sector_5T"].get(base_d, 1.0))
        base_csi = float(avail_maps["CN_CSI300"].get(base_d, 1.0)) if "CN_CSI300" in avail_maps else None
        base_mmf = float(avail_maps["Cash_MMF"].get(base_d, 1.0)) if "Cash_MMF" in avail_maps else None

        for d in step_dates:
            ci = date_to_cidx[d]
            if not cur_w:
                # Initial entry at eff_start using strictly causal weights as of `d`
                init_w = w_fn(ci, common_dates, {})
                cur_w = {k: float(init_w.get(k, 0.0)) for k in req_sleeves}
                # Charge initial one-way buy friction cleanly
                equity *= (1.0 - one_way_cost)
                for k, tw in cur_w.items():
                    if tw <= 1e-4:
                        continue
                    etf_c, etf_n = SLEEVE_ETF_META.get(k, ("", k))
                    notional = equity * tw
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO aw_paper_rebalances (
                            account_id, signal_date, exec_date, sleeve, etf_code, etf_name,
                            side, prev_weight, target_weight, delta_weight, notional, fee, reason, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, 'buy', 0.0, ?, ?, ?, ?, '初始建仓', ?)
                        """,
                        (account_id, d, d, k, etf_c, etf_n, round(tw, 4), round(tw, 4), round(notional, 2), round(notional * one_way_cost, 2), now),
                    )
                    rebalances_executed += 1
                d_ret = 0.0
            else:
                # Day `d` earns return from previous close -> today close under `cur_w`
                prev_d = common_dates[ci - 1]
                sleeve_r: Dict[str, float] = {}
                for k in req_sleeves:
                    p0 = float(avail_maps[k][prev_d])
                    p1 = float(avail_maps[k][d])
                    sleeve_r[k] = (p1 / max(p0, 1e-12) - 1.0)
                day_r = sum(cur_w.get(k, 0.0) * sleeve_r[k] for k in req_sleeves)
                equity *= (1.0 + day_r)
                if abs(1.0 + day_r) > 1e-12:
                    cur_w = {k: cur_w.get(k, 0.0) * (1.0 + sleeve_r[k]) / (1.0 + day_r) for k in req_sleeves}

                # Execute pending rebalance plan scheduled at previous day's close!
                if pending_plan is not None and pending_plan.get("will_execute_next_open"):
                    tgt_w = {k: float(v) for k, v in (pending_plan.get("target_weights") or {}).items()}
                    l1_diff = sum(abs(tgt_w.get(k, 0.0) - cur_w.get(k, 0.0)) for k in req_sleeves)
                    if l1_diff >= min_drift:
                        sig_d = str(pending_plan["signal_date"])
                        fee_tot = equity * l1_diff * one_way_cost
                        equity = max(0.0, equity - fee_tot)
                        for k in req_sleeves:
                            pw = cur_w.get(k, 0.0)
                            tw = tgt_w.get(k, 0.0)
                            dw = tw - pw
                            if abs(dw) < 0.005:
                                continue
                            side = "buy" if dw > 0 else "sell"
                            etf_c, etf_n = SLEEVE_ETF_META.get(k, ("", k))
                            notional = abs(dw) * equity
                            reason = "趋势避险切债" if (cfg.get("mode") == "trend_risk_parity" and k == cfg.get("safe_haven_sleeve")) else "风险平价定期再平衡"
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO aw_paper_rebalances (
                                    account_id, signal_date, exec_date, sleeve, etf_code, etf_name,
                                    side, prev_weight, target_weight, delta_weight, notional, fee, reason, created_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    account_id, sig_d, d, k, etf_c, etf_n, side,
                                    round(pw, 4), round(tw, 4), round(dw, 4),
                                    round(notional, 2), round(notional * one_way_cost, 2), reason, now,
                                ),
                            )
                            rebalances_executed += 1
                        cur_w = {k: float(tgt_w.get(k, 0.0)) for k in req_sleeves}
                d_ret = (equity / init_cap) / max(prev_nav, 1e-12) - 1.0

            nav = equity / init_cap
            prev_nav = nav
            peak_nav = max(peak_nav, nav)
            dd = (nav - peak_nav) / max(peak_nav, 1e-12)

            a_n = float(avail_maps["A_Sector_5T"][d]) / max(base_a, 1e-12)
            csi_n = (float(avail_maps["CN_CSI300"][d]) / max(base_csi, 1e-12)) if (base_csi and "CN_CSI300" in avail_maps) else None
            mmf_n = (float(avail_maps["Cash_MMF"][d]) / max(base_mmf, 1e-12)) if (base_mmf and "Cash_MMF" in avail_maps) else None

            conn.execute(
                """
                INSERT OR REPLACE INTO aw_paper_daily_nav (
                    account_id, date, equity, nav, daily_return, drawdown,
                    a_sector_nav, csi300_nav, mmf_nav, weights_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    account_id,
                    d,
                    round(equity, 2),
                    round(nav, 6),
                    round(d_ret, 6),
                    round(dd, 6),
                    round(a_n, 6),
                    round(csi_n, 6) if csi_n is not None else None,
                    round(mmf_n, 6) if mmf_n is not None else None,
                    json.dumps({k: round(cur_w.get(k, 0.0), 4) for k in req_sleeves}),
                ),
            )

            # At close of day `d`, evaluate latest target weights & whether next open triggers rebalance
            day_counter += 1
            rem = freq - (day_counter % freq) if (day_counter % freq) != 0 else 0
            will_exec = (day_counter % freq == 0)
            tgt_now = w_fn(ci, common_dates, {})
            pending_plan = _build_plan_payload(
                signal_date=d,
                equity=equity,
                cur_weights=cur_w,
                target_weights=tgt_now,
                vol_maps=vol_maps,
                trend_maps=trend_maps,
                min_drift=min_drift,
                will_execute_next_open=will_exec,
                days_until_rebalance=0 if will_exec else rem,
            )

        conn.execute(
            """
            UPDATE aw_paper_accounts
            SET equity = ?,
                weights_json = ?,
                start_date = COALESCE(start_date, ?),
                last_processed_date = ?,
                trading_day_counter = ?,
                pending_plan_json = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                round(equity, 2),
                json.dumps({k: round(cur_w.get(k, 0.0), 6) for k in req_sleeves}),
                eff_start,
                step_dates[-1],
                day_counter,
                json.dumps(pending_plan, ensure_ascii=False) if pending_plan is not None else None,
                now,
                account_id,
            ),
        )
        conn.commit()

    return {
        "account_id": account_id,
        "days_processed": len(step_dates),
        "start_date": eff_start,
        "last_processed_date": step_dates[-1],
        "rebalances_executed": rebalances_executed,
        "equity": round(equity, 2),
    }


def step_all_aw_paper_accounts(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    account_id: Optional[str] = None,
    start_date: Optional[str] = None,
    up_to_date: Optional[str] = None,
    default_bootstrap_days: int = 60,
) -> List[Dict[str, Any]]:
    """Initialize defaults if missing and step all (or one) All-Weather shadow accounts."""
    init_default_aw_paper_accounts(db_path=db_path)
    with sqlite3.connect(db_path) as conn:
        if account_id:
            acc_ids = [account_id]
        else:
            acc_ids = [str(r[0]) for r in conn.execute("SELECT id FROM aw_paper_accounts ORDER BY id").fetchall()]

    nav_maps = build_all_sleeve_nav_maps(
        db_path=db_path,
        up_to_date=up_to_date,
        tail_days=max(260, int(default_bootstrap_days) + 140),
    )
    return [
        step_aw_paper_account(
            aid,
            db_path=db_path,
            start_date=start_date,
            up_to_date=up_to_date,
            default_bootstrap_days=default_bootstrap_days,
            preloaded_nav_maps=nav_maps,
        )
        for aid in acc_ids
    ]
