"""Strictly causal 5-Tranche Sector ETF Rotation Paper Trading (Shadow Account) Engine.

Tracks the validated 9-year multi-cycle ETF rotation strategies in live daily shadow mode:
  1. `etf_multimom_invvol_5t`:
     Curated 26 orthogonal A-share sector indices × Multi-Horizon Risk-Adjusted Momentum (10/20/40D)
     × Own Absolute Trend Filter (score > 0 & close > MA20) × Inverse-Volatility Sizing (`inv_vol`)
     × 5-Tranche Overlapping Weekly Rebalancing (eliminates weekday timing luck).
  2. `etf_multimom_chanveto_5t`:
     Same 5-tranche + InvVol architecture + Causal Point-in-Time Daily Chan Sell-BSP / Below-ZS Veto.

Execution & Accounting Parity with `Debug/etf_rotation.py`:
  - Decision strictly at Day `T` close (zero look-ahead).
  - Rebalance executes strictly at Day `T+1` open price for active tranche `(day_idx % n_tranches)`.
  - Zero stamp duty, 1.5bp commission + 3bp slippage per side (configurable).
  - Cash slots earn 0% (conservative).
  - Maps all 26 underlying tracked sector indices to flagship high-liquidity A-share ETFs for live execution.

Persists idempotently across 4 dedicated SQLite tables in `chan.db`:
  `etf_paper_accounts`, `etf_paper_tranches`, `etf_paper_rebalances`, `etf_paper_daily_nav`.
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
from Debug.etf_rotation import (
    CURATED_SECTOR_POOL,
    DailyBar,
    build_score_matrix,
    compute_causal_daily_chan_signals,
    load_tracked_index_daily_bars,
)

# Representative high-liquidity A-share tradable ETF mapping for each of the 26 orthogonal sector indices.
# Used for live execution reference alongside the tracked index benchmark.
SECTOR_INDEX_TO_ETF: Dict[str, Tuple[str, str]] = {
    "000685.SH": ("588200.SH", "科创芯片ETF"),
    "000993.SH": ("159939.SZ", "信息技术ETF"),
    "399389.SZ": ("515880.SH", "通信ETF"),
    "399971.SZ": ("512980.SH", "传媒ETF"),
    "399264.SZ": ("159852.SZ", "软件ETF"),
    "399994.SZ": ("512720.SH", "计算机ETF"),
    "399808.SZ": ("516160.SH", "新能源ETF"),
    "399976.SZ": ("515030.SH", "新能源车ETF"),
    "000693.SH": ("588990.SH", "科创机械ETF"),
    "399967.SZ": ("512660.SH", "军工ETF"),
    "399438.SZ": ("562550.SH", "绿电ETF"),
    "000819.SH": ("512400.SH", "有色金属ETF"),
    "399998.SZ": ("515220.SH", "煤炭ETF"),
    "399439.SZ": ("159697.SZ", "油气ETF"),
    "000987.SH": ("159944.SZ", "材料ETF"),
    "399995.SZ": ("516970.SH", "基建50ETF"),
    "399986.SZ": ("512800.SH", "银行ETF"),
    "399975.SZ": ("512880.SH", "证券ETF"),
    "399965.SZ": ("512200.SH", "房地产ETF"),
    "000932.SH": ("159928.SZ", "消费ETF"),
    "399987.SZ": ("512690.SH", "酒ETF"),
    "000991.SH": ("159938.SZ", "医药卫生ETF"),
    "399989.SZ": ("512170.SH", "医疗ETF"),
    "399814.SZ": ("159825.SZ", "农业ETF"),
    "399433.SZ": ("561320.SH", "交通运输ETF"),
    "000015.SH": ("510880.SH", "红利ETF"),
}

DEFAULT_ETF_PAPER_ACCOUNTS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "etf_multimom_invvol_5t",
        "name": "行业ETF轮动主策略 (MultiMom+InvVol 5份错峰)",
        "description": (
            "9年多牛熊验证主推（2018-2026累计+168.0%/年化+12.4%/MDD-35.6%/Sharpe+0.61/P(>EW)=98.8%）："
            "26正交行业池 × 10/20/40D多周期风险调整动量 × 标的自身MA20绝对趋势过滤 × 20D反波动率加权 × "
            "5份错峰周频调仓（周一至周五各独立执行1份，彻底消除调仓日运气），T收盘决策→T+1开盘成交。"
        ),
        "initial_capital": 1_000_000.0,
        "config": {
            "universe": "Curated_26_Sectors",
            "strategy_type": "multi_mom",
            "top_k": 3,
            "hold_rank_buffer": 5,
            "n_tranches": 5,
            "rebalance_freq_days": 5,
            "absolute_trend_filter": True,
            "abs_ma_days": 20,
            "sizing_mode": "inv_vol",
            "commission_rate": 0.00015,
            "slippage_bps": 3.0,
            "benchmark_code": "000300.SH",
            "use_chan_veto": False,
        },
    },
    {
        "id": "etf_multimom_chanveto_5t",
        "name": "行业ETF轮动防守版 (MultiMom+ChanVeto+InvVol 5份错峰)",
        "description": (
            "9年防守稳健变体（2018-2026累计+137.9%/年化+10.9%/最低MDD-34.9%/最差相位年化+6.2%全表最高）："
            "在主策略基础上叠加逐日因果日线缠论顶背驰/卖点及跌破中枢下沿否决（ChanVeto），主动规避力竭领涨板块。"
        ),
        "initial_capital": 1_000_000.0,
        "config": {
            "universe": "Curated_26_Sectors",
            "strategy_type": "multi_mom_chan_veto",
            "top_k": 3,
            "hold_rank_buffer": 5,
            "n_tranches": 5,
            "rebalance_freq_days": 5,
            "absolute_trend_filter": True,
            "abs_ma_days": 20,
            "sizing_mode": "inv_vol",
            "commission_rate": 0.00015,
            "slippage_bps": 3.0,
            "benchmark_code": "000300.SH",
            "use_chan_veto": True,
        },
    },
)


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def ensure_etf_paper_tables(conn: sqlite3.Connection) -> None:
    """Create the 4 ETF rotation paper-trading tables idempotently."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS etf_paper_accounts (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT DEFAULT '',
            initial_capital REAL NOT NULL DEFAULT 1000000.0,
            config_json TEXT NOT NULL,
            start_date TEXT,
            last_processed_date TEXT,
            trading_day_counter INTEGER NOT NULL DEFAULT 0,
            pending_plan_json TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS etf_paper_tranches (
            account_id TEXT NOT NULL,
            tranche_id INTEGER NOT NULL,
            cash REAL NOT NULL,
            holdings_json TEXT NOT NULL DEFAULT '{}',
            last_rebalance_date TEXT,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (account_id, tranche_id)
        );

        CREATE TABLE IF NOT EXISTS etf_paper_rebalances (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            account_id TEXT NOT NULL,
            tranche_id INTEGER NOT NULL,
            signal_date TEXT NOT NULL,
            exec_date TEXT NOT NULL,
            code TEXT NOT NULL,
            name TEXT DEFAULT '',
            etf_code TEXT DEFAULT '',
            etf_name TEXT DEFAULT '',
            side TEXT NOT NULL,
            exec_price REAL NOT NULL,
            delta_shares REAL NOT NULL,
            notional REAL NOT NULL,
            fee REAL NOT NULL,
            target_weight REAL NOT NULL,
            score REAL,
            reason TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            UNIQUE(account_id, tranche_id, exec_date, code, side)
        );
        CREATE INDEX IF NOT EXISTS idx_etf_paper_reb_acc_date
            ON etf_paper_rebalances (account_id, exec_date DESC, id DESC);

        CREATE TABLE IF NOT EXISTS etf_paper_daily_nav (
            account_id TEXT NOT NULL,
            date TEXT NOT NULL,
            equity REAL NOT NULL,
            cash REAL NOT NULL,
            market_value REAL NOT NULL,
            exposure REAL NOT NULL,
            n_holdings INTEGER NOT NULL,
            nav REAL NOT NULL,
            daily_return REAL NOT NULL,
            drawdown REAL NOT NULL,
            benchmark_close REAL,
            benchmark_nav REAL,
            ew_nav REAL,
            holdings_json TEXT DEFAULT '{}',
            PRIMARY KEY (account_id, date)
        );
        """
    )


def init_default_etf_paper_accounts(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    accounts: Sequence[Dict[str, Any]] = DEFAULT_ETF_PAPER_ACCOUNTS,
) -> List[str]:
    """Idempotently initialize default 5-tranche ETF rotation shadow accounts."""
    created: List[str] = []
    now = _now_iso()
    with sqlite3.connect(db_path) as conn:
        ensure_etf_paper_tables(conn)
        for spec in accounts:
            aid = str(spec["id"])
            exists = conn.execute("SELECT 1 FROM etf_paper_accounts WHERE id = ?", (aid,)).fetchone()
            if exists is not None:
                continue
            init_cap = float(spec["initial_capital"])
            cfg = dict(spec["config"])
            n_tranches = max(1, int(cfg.get("n_tranches") or 5))
            tranche_cap = init_cap / float(n_tranches)
            conn.execute(
                """
                INSERT INTO etf_paper_accounts (
                    id, name, description, initial_capital, config_json,
                    start_date, last_processed_date, trading_day_counter,
                    pending_plan_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, NULL, NULL, 0, NULL, ?, ?)
                """,
                (
                    aid,
                    str(spec["name"]),
                    str(spec.get("description") or ""),
                    init_cap,
                    json.dumps(cfg, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            for tid in range(n_tranches):
                conn.execute(
                    """
                    INSERT INTO etf_paper_tranches (
                        account_id, tranche_id, cash, holdings_json, last_rebalance_date, updated_at
                    ) VALUES (?, ?, ?, '{}', NULL, ?)
                    """,
                    (aid, tid, tranche_cap, now),
                )
            created.append(aid)
        conn.commit()
    return created


def reset_etf_paper_account(
    account_id: str,
    *,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Reset a single ETF paper account back to initial cash & empty history."""
    now = _now_iso()
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_etf_paper_tables(conn)
        acc = conn.execute("SELECT * FROM etf_paper_accounts WHERE id = ?", (account_id,)).fetchone()
        if acc is None:
            raise ValueError(f"ETF 模拟盘账户不存在: {account_id}")
        cfg = json.loads(acc["config_json"])
        n_tranches = max(1, int(cfg.get("n_tranches") or 5))
        tranche_cap = float(acc["initial_capital"]) / float(n_tranches)
        conn.execute("DELETE FROM etf_paper_rebalances WHERE account_id = ?", (account_id,))
        conn.execute("DELETE FROM etf_paper_daily_nav WHERE account_id = ?", (account_id,))
        conn.execute("DELETE FROM etf_paper_tranches WHERE account_id = ?", (account_id,))
        for tid in range(n_tranches):
            conn.execute(
                """
                INSERT INTO etf_paper_tranches (
                    account_id, tranche_id, cash, holdings_json, last_rebalance_date, updated_at
                ) VALUES (?, ?, ?, '{}', NULL, ?)
                """,
                (account_id, tid, tranche_cap, now),
            )
        conn.execute(
            """
            UPDATE etf_paper_accounts
            SET start_date = NULL, last_processed_date = NULL, trading_day_counter = 0,
                pending_plan_json = NULL, updated_at = ?
            WHERE id = ?
            """,
            (now, account_id),
        )
        conn.commit()


def _select_tranche_target_weights(
    *,
    scores_d: Dict[str, float],
    abs_ok_d: Dict[str, bool],
    vols_d: Dict[str, float],
    current_holdings: Dict[str, float],
    top_k: int,
    hold_rank_buffer: int,
    absolute_trend_filter: bool,
    sizing_mode: str,
) -> Tuple[Dict[str, float], List[Tuple[str, float]]]:
    """Compute target weights for a single tranche on decision day T (exact parity with `etf_rotation.py`)."""
    ranked = sorted(
        ((c, s) for c, s in scores_d.items() if math.isfinite(s)),
        key=lambda kv: kv[1],
        reverse=True,
    )
    rank_of = {c: idx + 1 for idx, (c, _) in enumerate(ranked)}
    buf = max(top_k, hold_rank_buffer)

    selected: List[str] = []
    # 1. Retain existing holdings within hysteresis buffer & passing absolute trend filter
    for c in sorted(current_holdings.keys()):
        if current_holdings.get(c, 0.0) <= 1e-9:
            continue
        if c not in rank_of:
            continue
        if rank_of[c] <= buf:
            if (not absolute_trend_filter) or abs_ok_d.get(c, False):
                selected.append(c)

    # 2. Fill remaining slots from highest ranked eligible candidates
    for c, _ in ranked:
        if len(selected) >= top_k:
            break
        if c in selected:
            continue
        if (not absolute_trend_filter) or abs_ok_d.get(c, False):
            selected.append(c)

    selected = selected[:top_k]
    if not selected:
        return {}, ranked

    n_slots = float(top_k)
    invested_frac = min(1.0, len(selected) / n_slots)
    if sizing_mode == "inv_vol":
        inv_vols = {}
        for c in selected:
            v = vols_d.get(c, math.nan)
            inv_vols[c] = 1.0 / max(v if math.isfinite(v) and v > 1e-4 else 0.25, 0.05)
        tot_iv = sum(inv_vols.values())
        weights = {c: invested_frac * (inv_vols[c] / tot_iv) for c in selected}
    else:
        w = invested_frac / len(selected)
        weights = {c: w for c in selected}
    return weights, ranked


def _compute_tranche_equity(
    cash: float,
    holdings: Dict[str, float],
    close_prices: Dict[str, float],
) -> Tuple[float, float]:
    mv = 0.0
    for c, sh in holdings.items():
        if sh <= 1e-9:
            continue
        px = close_prices.get(c)
        if px is not None and px > 0:
            mv += sh * px
    return cash + mv, mv


def _execute_tranche_rebalance(
    *,
    cash: float,
    holdings: Dict[str, float],
    target_weights: Dict[str, float],
    open_prices: Dict[str, float],
    last_close_prices: Dict[str, float],
    commission_rate: float,
    slippage_bps: float,
    scores_d: Dict[str, float],
    names_by_code: Dict[str, str],
) -> Tuple[float, Dict[str, float], List[Dict[str, Any]]]:
    """Execute tranche rebalance strictly at T+1 open price with ETF friction (zero stamp duty)."""
    slip = slippage_bps / 10_000.0
    exec_px: Dict[str, float] = {}
    for c in set(holdings.keys()) | set(target_weights.keys()):
        op = open_prices.get(c)
        if op is not None and op > 0:
            exec_px[c] = op
        else:
            lc = last_close_prices.get(c)
            if lc is not None and lc > 0:
                exec_px[c] = lc

    eq_open = cash + sum(sh * exec_px.get(c, 0.0) for c, sh in holdings.items() if sh > 1e-9)
    new_holdings = {c: sh for c, sh in holdings.items() if sh > 1e-9}
    trades: List[Dict[str, Any]] = []

    # 1. Sell / reduce first
    for c in sorted(list(new_holdings.keys())):
        px = exec_px.get(c, 0.0)
        if px <= 0:
            continue
        cur_sh = new_holdings[c]
        tgt_val = eq_open * float(target_weights.get(c, 0.0))
        cur_val = cur_sh * px
        if tgt_val < cur_val - 1.0:
            sell_val = cur_val - tgt_val
            sell_sh = min(cur_sh, sell_val / px)
            fill_px = px * (1.0 - slip)
            gross = sell_sh * fill_px
            fee = gross * commission_rate
            cash += gross - fee
            rem = cur_sh - sell_sh
            if rem <= 1e-6 or target_weights.get(c, 0.0) <= 1e-9:
                new_holdings.pop(c, None)
            else:
                new_holdings[c] = rem
            etf_c, etf_n = SECTOR_INDEX_TO_ETF.get(c, ("", ""))
            trades.append(
                {
                    "code": c,
                    "name": names_by_code.get(c, c),
                    "etf_code": etf_c,
                    "etf_name": etf_n,
                    "side": "sell",
                    "exec_price": round(fill_px, 4),
                    "delta_shares": round(-sell_sh, 4),
                    "notional": round(gross, 2),
                    "fee": round(fee, 2),
                    "target_weight": round(float(target_weights.get(c, 0.0)), 4),
                    "score": round(float(scores_d[c]), 4) if c in scores_d and math.isfinite(scores_d[c]) else None,
                    "reason": "掉出Top5缓冲或跌破MA20" if target_weights.get(c, 0.0) <= 1e-9 else "反波动率调仓减配",
                }
            )

    # 2. Buy / increase using available cash
    for c in sorted(target_weights.keys()):
        w = float(target_weights[c])
        if w <= 1e-9:
            continue
        px = exec_px.get(c, 0.0)
        if px <= 0:
            continue
        cur_sh = new_holdings.get(c, 0.0)
        cur_val = cur_sh * px
        tgt_val = eq_open * w
        if tgt_val > cur_val + 1.0:
            need_val = tgt_val - cur_val
            fill_px = px * (1.0 + slip)
            max_affordable = cash / (1.0 + commission_rate)
            buy_val = min(need_val, max_affordable)
            if buy_val <= 1.0:
                continue
            buy_sh = buy_val / fill_px
            fee = buy_val * commission_rate
            cash = max(0.0, cash - buy_val - fee)
            new_holdings[c] = cur_sh + buy_sh
            etf_c, etf_n = SECTOR_INDEX_TO_ETF.get(c, ("", ""))
            trades.append(
                {
                    "code": c,
                    "name": names_by_code.get(c, c),
                    "etf_code": etf_c,
                    "etf_name": etf_n,
                    "side": "buy",
                    "exec_price": round(fill_px, 4),
                    "delta_shares": round(buy_sh, 4),
                    "notional": round(buy_val, 2),
                    "fee": round(fee, 2),
                    "target_weight": round(w, 4),
                    "score": round(float(scores_d[c]), 4) if c in scores_d and math.isfinite(scores_d[c]) else None,
                    "reason": "进入Top3且通过趋势过滤" if cur_sh <= 1e-9 else "反波动率调仓增配",
                }
            )

    return cash, new_holdings, trades


def _build_pending_plan_payload(
    *,
    signal_date: str,
    tranche_id: int,
    cash: float,
    holdings: Dict[str, float],
    target_weights: Dict[str, float],
    close_prices: Dict[str, float],
    scores_d: Dict[str, float],
    vols_d: Dict[str, float],
    names_by_code: Dict[str, str],
) -> Dict[str, Any]:
    """Build transparent human-readable & executable T+1 open rebalance plan for the active tranche."""
    eq, _ = _compute_tranche_equity(cash, holdings, close_prices)
    actions: List[Dict[str, Any]] = []
    all_codes = sorted(set(holdings.keys()) | set(target_weights.keys()))
    for c in all_codes:
        px = close_prices.get(c, 0.0)
        cur_val = holdings.get(c, 0.0) * px
        cur_w = (cur_val / eq) if eq > 0 else 0.0
        tgt_w = float(target_weights.get(c, 0.0))
        delta_w = tgt_w - cur_w
        if abs(delta_w) < 0.005:
            side = "hold"
        elif delta_w > 0:
            side = "buy"
        else:
            side = "sell"
        etf_c, etf_n = SECTOR_INDEX_TO_ETF.get(c, ("", ""))
        actions.append(
            {
                "code": c,
                "name": names_by_code.get(c, c),
                "etf_code": etf_c,
                "etf_name": etf_n,
                "side": side,
                "close_price": round(px, 4),
                "current_weight": round(cur_w, 4),
                "target_weight": round(tgt_w, 4),
                "delta_weight": round(delta_w, 4),
                "est_notional": round(delta_w * eq, 2),
                "score": round(float(scores_d[c]), 4) if c in scores_d and math.isfinite(scores_d[c]) else None,
                "vol20": round(float(vols_d[c]), 4) if c in vols_d and math.isfinite(vols_d[c]) else None,
            }
        )
    # Sort sells first, then buys, then holds
    order_map = {"sell": 0, "buy": 1, "hold": 2}
    actions.sort(key=lambda a: (order_map.get(a["side"], 9), -abs(a["delta_weight"])))
    return {
        "signal_date": signal_date,
        "tranche_id": int(tranche_id),
        "tranche_equity": round(eq, 2),
        "target_weights": {k: round(float(v), 6) for k, v in target_weights.items()},
        "actions": actions,
    }


def step_etf_paper_account(
    account_id: str,
    *,
    db_path: Path = DEFAULT_DB_PATH,
    start_date: Optional[str] = None,
    up_to_date: Optional[str] = None,
    default_bootstrap_days: int = 20,
    preloaded_bars: Optional[Tuple[Dict[str, List[DailyBar]], Dict[str, str]]] = None,
    preloaded_chan: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
) -> Dict[str, Any]:
    """Incrementally & idempotently step one 5-tranche ETF rotation paper account to the latest DAY bar.

    If the account has never been stepped yet:
      - Starts from `start_date` if explicitly provided, otherwise `default_bootstrap_days` trading days
        before `up_to_date` (or latest available DAY bar) so all 5 tranches immediately populate live state
        and a meaningful recent shadow NAV curve is established without look-ahead.
    """
    init_default_etf_paper_accounts(db_path=db_path)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_etf_paper_tables(conn)
        acc = conn.execute("SELECT * FROM etf_paper_accounts WHERE id = ?", (account_id,)).fetchone()
        if acc is None:
            raise ValueError(f"ETF 模拟盘账户不存在: {account_id}")
        cfg = json.loads(acc["config_json"])

    if preloaded_bars is None:
        all_bars, all_names = load_tracked_index_daily_bars(codes=None, db_path=db_path)
    else:
        all_bars, all_names = preloaded_bars

    bench_code = str(cfg.get("benchmark_code") or "000300.SH")
    pool_codes = [c for c in CURATED_SECTOR_POOL if c in all_bars]
    pool_bars = {c: all_bars[c] for c in pool_codes}
    if not pool_bars:
        return {
            "account_id": account_id,
            "days_processed": 0,
            "last_processed_date": acc["last_processed_date"],
            "rebalances_executed": 0,
            "message": "数据库缺少追踪指数日线行情。",
        }

    bench_bars = all_bars.get(bench_code, [])
    bench_by_date = {b.date: b for b in bench_bars}

    # Build strict causal score matrix over all pool bars
    use_chan = bool(cfg.get("use_chan_veto")) or ("chan" in str(cfg.get("strategy_type") or ""))
    # Determine effective step date range first so Chan replay only needs ~300 warm-up bars prior to step start
    all_raw_dates = sorted({b.date for blist in pool_bars.values() for b in blist})
    if up_to_date:
        end_d = up_to_date.replace("/", "-")[:10]
        all_raw_dates = [d for d in all_raw_dates if d <= end_d]
    if not all_raw_dates:
        return {
            "account_id": account_id,
            "days_processed": 0,
            "last_processed_date": acc["last_processed_date"],
            "rebalances_executed": 0,
        }

    last_processed = acc["last_processed_date"]
    if last_processed is None:
        if start_date:
            eff_start = start_date.replace("/", "-")[:10]
        else:
            warm_idx = min(len(all_raw_dates) - 1, max(45, len(all_raw_dates) - max(1, int(default_bootstrap_days))))
            eff_start = all_raw_dates[warm_idx]
        step_dates = [d for d in all_raw_dates if d >= eff_start]
    else:
        eff_start = acc["start_date"] or last_processed
        step_dates = [d for d in all_raw_dates if d > last_processed]

    if not step_dates:
        return {
            "account_id": account_id,
            "days_processed": 0,
            "last_processed_date": last_processed,
            "rebalances_executed": 0,
        }

    chan_signals = None
    if use_chan:
        if preloaded_chan is not None:
            chan_signals = preloaded_chan
        else:
            # Slice at least 300 daily warm-up bars before step_dates[0] for fast, converged daily Chan replay
            first_idx = all_raw_dates.index(step_dates[0])
            chan_start_d = all_raw_dates[max(0, first_idx - 300)]
            chan_signals = {
                c: compute_causal_daily_chan_signals([b for b in blist if b.date >= chan_start_d])
                for c, blist in pool_bars.items()
            }

    all_dates, sc_mat, abs_mat, vol_mat = build_score_matrix(
        pool_bars,
        strategy_type=str(cfg.get("strategy_type") or "multi_mom"),
        chan_signals_by_code=chan_signals,
        abs_ma_days=int(cfg.get("abs_ma_days") or 20),
    )

    # Build fast bar lookup
    bar_map: Dict[str, Dict[str, DailyBar]] = {
        c: {b.date: b for b in blist} for c, blist in pool_bars.items()
    }

    n_tranches = max(1, int(cfg.get("n_tranches") or 5))
    top_k = int(cfg.get("top_k") or 3)
    buf = int(cfg.get("hold_rank_buffer") or 5)
    abs_filter = bool(cfg.get("absolute_trend_filter", True))
    sizing_mode = str(cfg.get("sizing_mode") or "inv_vol")
    comm_rate = float(cfg.get("commission_rate", 0.00015))
    slip_bps = float(cfg.get("slippage_bps", 3.0))
    init_cap = float(acc["initial_capital"])

    now = _now_iso()
    rebalances_executed = 0

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_etf_paper_tables(conn)

        tr_rows = conn.execute(
            "SELECT * FROM etf_paper_tranches WHERE account_id = ? ORDER BY tranche_id ASC",
            (account_id,),
        ).fetchall()
        tranches: Dict[int, Dict[str, Any]] = {
            int(r["tranche_id"]): {
                "cash": float(r["cash"]),
                "holdings": {k: float(v) for k, v in json.loads(r["holdings_json"] or "{}").items()},
                "last_rebalance_date": r["last_rebalance_date"],
            }
            for r in tr_rows
        }
        day_counter = int(acc["trading_day_counter"] or 0)
        pending_plan = json.loads(acc["pending_plan_json"]) if acc["pending_plan_json"] else None

        # Retrieve historical peak & benchmark/EW baselines from existing daily_nav
        prev_nav_rows = conn.execute(
            "SELECT date, nav, benchmark_close, benchmark_nav, ew_nav FROM etf_paper_daily_nav WHERE account_id = ? ORDER BY date ASC",
            (account_id,),
        ).fetchall()
        peak_nav = max([float(r["nav"]) for r in prev_nav_rows], default=1.0)
        prev_nav = float(prev_nav_rows[-1]["nav"]) if prev_nav_rows else 1.0
        bench_base = None
        for r in prev_nav_rows:
            if r["benchmark_close"] is not None and float(r["benchmark_close"]) > 0:
                bench_base = float(r["benchmark_close"])
                break

        # Equal-weight 26-sector benchmark baseline on account start_date
        ew_start_date = eff_start
        ew_init_px: Dict[str, float] = {}
        for c in pool_codes:
            # Find first bar on or before ew_start_date (or on ew_start_date)
            b = bar_map[c].get(ew_start_date)
            if b is not None and b.close > 0:
                ew_init_px[c] = b.close
        if not ew_init_px and step_dates:
            for c in pool_codes:
                b = bar_map[c].get(step_dates[0])
                if b is not None and b.close > 0:
                    ew_init_px[c] = b.close

        # Track rolling last-known close prices for mark-to-market on holidays/suspensions
        last_close: Dict[str, float] = {}
        for c in pool_codes:
            for b in pool_bars[c]:
                if b.date < step_dates[0]:
                    last_close[c] = b.close
                else:
                    break

        for d in step_dates:
            open_px_d: Dict[str, float] = {}
            close_px_d: Dict[str, float] = {}
            for c in pool_codes:
                b = bar_map[c].get(d)
                if b is not None:
                    if b.open > 0:
                        open_px_d[c] = b.open
                    if b.close > 0:
                        close_px_d[c] = b.close
                        last_close[c] = b.close
                elif c in last_close:
                    close_px_d[c] = last_close[c]

            # 1. Execute yesterday's pending rebalance plan strictly at today's OPEN
            if pending_plan is not None:
                tid = int(pending_plan["tranche_id"])
                sig_d = str(pending_plan["signal_date"])
                tgt_w = {k: float(v) for k, v in (pending_plan.get("target_weights") or {}).items()}
                tr = tranches[tid]
                new_cash, new_h, executed_trades = _execute_tranche_rebalance(
                    cash=tr["cash"],
                    holdings=tr["holdings"],
                    target_weights=tgt_w,
                    open_prices=open_px_d,
                    last_close_prices=last_close,
                    commission_rate=comm_rate,
                    slippage_bps=slip_bps,
                    scores_d=sc_mat.get(sig_d, {}),
                    names_by_code=all_names,
                )
                tr["cash"] = new_cash
                tr["holdings"] = new_h
                tr["last_rebalance_date"] = d
                for t in executed_trades:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO etf_paper_rebalances (
                            account_id, tranche_id, signal_date, exec_date,
                            code, name, etf_code, etf_name, side,
                            exec_price, delta_shares, notional, fee,
                            target_weight, score, reason, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            account_id,
                            tid,
                            sig_d,
                            d,
                            t["code"],
                            t["name"],
                            t["etf_code"],
                            t["etf_name"],
                            t["side"],
                            t["exec_price"],
                            t["delta_shares"],
                            t["notional"],
                            t["fee"],
                            t["target_weight"],
                            t["score"],
                            t["reason"],
                            now,
                        ),
                    )
                    rebalances_executed += 1
                pending_plan = None

            # 2. Mark-to-market all 5 tranches at today's CLOSE & record daily NAV
            tot_cash = 0.0
            tot_mv = 0.0
            agg_holdings: Dict[str, float] = {}
            for tid, tr in tranches.items():
                eq_t, mv_t = _compute_tranche_equity(tr["cash"], tr["holdings"], close_px_d)
                tot_cash += tr["cash"]
                tot_mv += mv_t
                for c, sh in tr["holdings"].items():
                    if sh > 1e-9:
                        agg_holdings[c] = agg_holdings.get(c, 0.0) + sh

            tot_eq = tot_cash + tot_mv
            nav = (tot_eq / init_cap) if init_cap > 0 else 1.0
            d_ret = (nav / prev_nav - 1.0) if (day_counter > 0 or prev_nav_rows) else 0.0
            prev_nav = nav
            peak_nav = max(peak_nav, nav)
            dd = (nav - peak_nav) / peak_nav if peak_nav > 0 else 0.0
            exposure = (tot_mv / tot_eq) if tot_eq > 0 else 0.0

            b_bar = bench_by_date.get(d)
            b_close = float(b_bar.close) if (b_bar is not None and b_bar.close > 0) else None
            if b_close is not None and bench_base is None:
                bench_base = b_close
            b_nav = (b_close / bench_base) if (b_close is not None and bench_base is not None and bench_base > 0) else None

            ew_nav = None
            if ew_init_px:
                ratios = [close_px_d.get(c, ew_init_px[c]) / ew_init_px[c] for c in ew_init_px]
                ew_nav = float(np.mean(ratios)) if ratios else None

            conn.execute(
                """
                INSERT OR REPLACE INTO etf_paper_daily_nav (
                    account_id, date, equity, cash, market_value, exposure,
                    n_holdings, nav, daily_return, drawdown,
                    benchmark_close, benchmark_nav, ew_nav, holdings_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    account_id,
                    d,
                    round(tot_eq, 2),
                    round(tot_cash, 2),
                    round(tot_mv, 2),
                    round(exposure, 4),
                    len(agg_holdings),
                    round(nav, 6),
                    round(d_ret, 6),
                    round(dd, 6),
                    round(b_close, 4) if b_close is not None else None,
                    round(b_nav, 6) if b_nav is not None else None,
                    round(ew_nav, 6) if ew_nav is not None else None,
                    json.dumps({k: round(v, 4) for k, v in sorted(agg_holdings.items())}),
                ),
            )

            # 3. At CLOSE of day `d`, schedule next-open rebalance for active tranche `(day_counter % n_tranches)`
            active_tid = day_counter % n_tranches
            active_tr = tranches[active_tid]
            tgt_w, _ranked = _select_tranche_target_weights(
                scores_d=sc_mat.get(d, {}),
                abs_ok_d=abs_mat.get(d, {}),
                vols_d=vol_mat.get(d, {}),
                current_holdings=active_tr["holdings"],
                top_k=top_k,
                hold_rank_buffer=buf,
                absolute_trend_filter=abs_filter,
                sizing_mode=sizing_mode,
            )
            pending_plan = _build_pending_plan_payload(
                signal_date=d,
                tranche_id=active_tid,
                cash=active_tr["cash"],
                holdings=active_tr["holdings"],
                target_weights=tgt_w,
                close_prices=close_px_d,
                scores_d=sc_mat.get(d, {}),
                vols_d=vol_mat.get(d, {}),
                names_by_code=all_names,
            )
            day_counter += 1

        # Persist updated tranches & account header
        for tid, tr in tranches.items():
            conn.execute(
                """
                UPDATE etf_paper_tranches
                SET cash = ?, holdings_json = ?, last_rebalance_date = ?, updated_at = ?
                WHERE account_id = ? AND tranche_id = ?
                """,
                (
                    round(tr["cash"], 4),
                    json.dumps({k: round(v, 6) for k, v in sorted(tr["holdings"].items())}),
                    tr["last_rebalance_date"],
                    now,
                    account_id,
                    tid,
                ),
            )
        conn.execute(
            """
            UPDATE etf_paper_accounts
            SET start_date = COALESCE(start_date, ?),
                last_processed_date = ?,
                trading_day_counter = ?,
                pending_plan_json = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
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
        "pending_tranche": pending_plan["tranche_id"] if pending_plan else None,
    }


def step_all_etf_paper_accounts(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    account_id: Optional[str] = None,
    start_date: Optional[str] = None,
    up_to_date: Optional[str] = None,
    default_bootstrap_days: int = 20,
) -> List[Dict[str, Any]]:
    """Initialize defaults if missing and step all (or one) ETF rotation paper accounts."""
    init_default_etf_paper_accounts(db_path=db_path)
    with sqlite3.connect(db_path) as conn:
        if account_id:
            acc_ids = [account_id]
        else:
            acc_ids = [str(r[0]) for r in conn.execute("SELECT id FROM etf_paper_accounts ORDER BY id").fetchall()]

    # Load daily bars once across all accounts
    preloaded_bars = load_tracked_index_daily_bars(codes=None, db_path=db_path)
    all_bars, _ = preloaded_bars
    pool_bars = {c: all_bars[c] for c in CURATED_SECTOR_POOL if c in all_bars}

    # Let each account compute its own minimal warm-up Chan window if needed (fast < 1s per step)
    return [
        step_etf_paper_account(
            aid,
            db_path=db_path,
            start_date=start_date,
            up_to_date=up_to_date,
            default_bootstrap_days=default_bootstrap_days,
            preloaded_bars=preloaded_bars,
            preloaded_chan=None,
        )
        for aid in acc_ids
    ]
