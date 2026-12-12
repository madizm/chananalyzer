"""Web dashboard payload builder for Chan BSP Paper Trading tracker (`/paper`)."""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

import numpy as np

from Debug.bsp_paper_trading import (
    DEFAULT_DB_PATH,
    ensure_paper_tables,
    init_default_paper_accounts,
)
from web.signal_payload import build_market_regime_status


def _chart_url(code: str) -> str:
    end_dt = datetime.now()
    begin_dt = end_dt - timedelta(days=120)
    params = {
        "code": str(code or ""),
        "lv": "30m",
        "data_src": "CACHE_DB",
        "x_range": "500",
        "begin": begin_dt.date().isoformat(),
        "end": end_dt.date().isoformat(),
    }
    return f"/chart?{urlencode(params)}"


def _norm_date(value: Any) -> str:
    return str(value or "").strip().replace("/", "-")[:10]


def _safe_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _compute_account_kpis(
    acc: Dict[str, Any],
    cfg: Dict[str, Any],
    open_positions: List[Dict[str, Any]],
    trades: List[Dict[str, Any]],
    daily_nav: List[Dict[str, Any]],
) -> Dict[str, Any]:
    init_cap = float(acc["initial_capital"])
    cash = float(acc["cash"])
    mv = sum(float(p["shares"]) * float(p["last_price"]) for p in open_positions)
    equity = cash + mv
    total_return = (equity / init_cap - 1.0) if init_cap > 0 else 0.0
    exposure = (mv / equity) if equity > 0 else 0.0

    # Benchmark & drawdown / Sharpe from daily_nav
    max_dd = min([float(pt["drawdown"]) for pt in daily_nav], default=0.0)
    bench_navs = [float(pt["benchmark_nav"]) for pt in daily_nav if pt.get("benchmark_nav") is not None]
    bench_ret = (bench_navs[-1] - 1.0) if bench_navs else None
    excess_ret = (total_return - bench_ret) if bench_ret is not None else None

    sharpe = 0.0
    if len(daily_nav) >= 3:
        rets = np.array([float(pt["daily_return"]) for pt in daily_nav], dtype=float)
        std = float(np.std(rets, ddof=1))
        if std > 1e-12:
            sharpe = float((np.mean(rets) / std) * math.sqrt(252.0))

    # Industry concentration now
    ind_cnt: Dict[str, int] = {}
    ind_mv: Dict[str, float] = {}
    for p in open_positions:
        ind = str(p.get("industry") or "").strip()
        if ind:
            ind_cnt[ind] = ind_cnt.get(ind, 0) + 1
            ind_mv[ind] = ind_mv.get(ind, 0.0) + float(p["shares"]) * float(p["last_price"])
    cur_max_ind_pos = max(ind_cnt.values(), default=0)
    cur_max_ind_wt = (max(ind_mv.values()) / equity) if (equity > 0 and ind_mv) else 0.0

    # Trade stats + rolling 20-trade calibration check
    n_trades = len(trades)
    wins = [t for t in trades if float(t["net_pnl"]) > 0]
    losses = [t for t in trades if float(t["net_pnl"]) <= 0]
    win_rate = (len(wins) / n_trades) if n_trades > 0 else None
    sum_win = sum(float(t["net_pnl"]) for t in wins)
    sum_loss = abs(sum(float(t["net_pnl"]) for t in losses))
    profit_factor = (sum_win / sum_loss) if sum_loss > 1e-9 else (None if n_trades == 0 else 99.0)

    recent_20 = trades[:20]  # trades ordered newest first
    recent20_win_rate = (
        sum(1 for t in recent_20 if float(t["net_pnl"]) > 0) / float(len(recent_20))
        if len(recent_20) >= 5
        else None
    )

    slips = [float(t["slippage_bps"]) for t in trades if t.get("slippage_bps") is not None]
    avg_slippage_bps = (sum(slips) / len(slips)) if slips else None

    # Signal drift audit across positions + trades
    audited_vals = [
        int(x["signal_retained"])
        for x in (*open_positions, *trades)
        if x.get("signal_retained") is not None
    ]
    drift_audited_count = len(audited_vals)
    signal_retention_rate = (sum(audited_vals) / drift_audited_count) if drift_audited_count > 0 else None

    # Retrain warning heuristic when enough live samples accumulate
    retrain_alert = None
    if len(recent_20) >= 15 and recent20_win_rate is not None and recent20_win_rate < 0.35:
        retrain_alert = f"近{len(recent_20)}笔真实胜率降至 {recent20_win_rate:.1%}（低于35%警戒线），建议触发滚动重训。"
    elif drift_audited_count >= 10 and signal_retention_rate is not None and signal_retention_rate < 0.25:
        retrain_alert = f"已审计信号保留率仅 {signal_retention_rate:.1%}，近期市场结构漂移偏高，请重点核查。"

    return {
        "initial_capital": round(init_cap, 2),
        "equity": round(equity, 2),
        "cash": round(cash, 2),
        "market_value": round(mv, 2),
        "total_return": round(total_return, 5),
        "benchmark_return": round(bench_ret, 5) if bench_ret is not None else None,
        "excess_return": round(excess_ret, 5) if excess_ret is not None else None,
        "max_drawdown": round(max_dd, 5),
        "sharpe_ratio": round(sharpe, 3),
        "exposure": round(exposure, 4),
        "open_positions_count": len(open_positions),
        "max_positions": int(cfg.get("max_positions") or 10),
        "cur_max_industry_positions": cur_max_ind_pos,
        "cur_max_industry_weight": round(cur_max_ind_wt, 4),
        "trade_count": n_trades,
        "win_rate": round(win_rate, 4) if win_rate is not None else None,
        "recent20_win_rate": round(recent20_win_rate, 4) if recent20_win_rate is not None else None,
        "profit_factor": round(profit_factor, 3) if profit_factor is not None else None,
        "avg_slippage_bps": round(avg_slippage_bps, 1) if avg_slippage_bps is not None else None,
        "drift_audited_count": drift_audited_count,
        "signal_retention_rate": round(signal_retention_rate, 4) if signal_retention_rate is not None else None,
        "retrain_alert": retrain_alert,
    }


def build_paper_dashboard(
    *,
    account_id: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
    orders_limit: int = 100,
    trades_limit: int = 200,
) -> Dict[str, Any]:
    """Assemble full Paper Trading dashboard payload for `/api/paper/dashboard`."""
    if not Path(db_path).exists():
        return {"available": False, "message": "数据库不存在，请先初始化行情与模拟盘。"}

    init_default_paper_accounts(db_path=db_path)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_paper_tables(conn)
        acc_rows = [dict(r) for r in conn.execute("SELECT * FROM paper_accounts ORDER BY id").fetchall()]
        if not acc_rows:
            return {"available": False, "message": "暂无模拟盘账户。"}

        market_regime = build_market_regime_status(conn)
        latest_date = _norm_date(market_regime.get("latest_time")) if market_regime.get("available") else datetime.now().date().isoformat()

        # Build lightweight account switcher cards
        accounts_summary: List[Dict[str, Any]] = []
        for a in acc_rows:
            aid = a["id"]
            pos_list = conn.execute(
                "SELECT shares, last_price FROM paper_positions WHERE account_id = ? AND status = 'open'", (aid,)
            ).fetchall()
            pend_cnt = conn.execute(
                "SELECT COUNT(*) FROM paper_orders WHERE account_id = ? AND status = 'pending'", (aid,)
            ).fetchone()[0]
            tr_cnt = conn.execute(
                "SELECT COUNT(*) FROM paper_trades WHERE account_id = ?", (aid,)
            ).fetchone()[0]
            mv = sum(float(r["shares"]) * float(r["last_price"]) for r in pos_list)
            eq = float(a["cash"]) + mv
            ret = (eq / float(a["initial_capital"]) - 1.0) if float(a["initial_capital"]) > 0 else 0.0
            accounts_summary.append(
                {
                    "id": aid,
                    "name": a["name"],
                    "description": a["description"],
                    "mode": a["mode"],
                    "equity": round(eq, 2),
                    "total_return": round(ret, 5),
                    "open_positions": len(pos_list),
                    "pending_orders": int(pend_cnt),
                    "trade_count": int(tr_cnt),
                    "last_processed_bar": a["last_processed_bar"],
                }
            )

        selected_acc = next((a for a in acc_rows if a["id"] == account_id), acc_rows[0])
        sel_id = selected_acc["id"]
        cfg = json.loads(selected_acc["config_json"])

        open_positions_raw = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM paper_positions WHERE account_id = ? AND status = 'open' ORDER BY entry_time DESC, id DESC",
                (sel_id,),
            ).fetchall()
        ]
        pending_orders_raw = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM paper_orders
                WHERE account_id = ? AND status = 'pending'
                ORDER BY quality_prob DESC, signal_time DESC, id DESC
                LIMIT ?
                """,
                (sel_id, orders_limit),
            ).fetchall()
        ]
        recent_orders_raw = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM paper_orders
                WHERE account_id = ? AND status != 'pending'
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (sel_id, orders_limit),
            ).fetchall()
        ]
        trades_raw = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM paper_trades
                WHERE account_id = ?
                ORDER BY exit_time DESC, id DESC
                LIMIT ?
                """,
                (sel_id, trades_limit),
            ).fetchall()
        ]
        daily_nav = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM paper_daily_nav WHERE account_id = ? ORDER BY date ASC",
                (sel_id,),
            ).fetchall()
        ]

    # Enrich open positions with live risk telemetry
    trail_stop = _safe_float(cfg.get("trailing_stop"))
    trail_act = float(cfg.get("trailing_activate") or 0.03)
    horizon_bars = int(cfg.get("horizon_bars") or 40)
    enforce_t1 = bool(cfg.get("enforce_t1", True))

    enriched_positions: List[Dict[str, Any]] = []
    for p in open_positions_raw:
        entry_px = float(p["entry_price"])
        last_px = float(p["last_price"])
        shares = float(p["shares"])
        mv = shares * last_px
        unreal_pnl = mv - float(p["entry_cost"])
        unreal_ret = (last_px - entry_px) / max(entry_px, 1e-8)
        hwm = float(p["high_watermark"])
        trailing_active = bool(trail_stop is not None and hwm >= entry_px * (1.0 + trail_act))
        trailing_stop_px = (hwm * (1.0 - trail_stop)) if trailing_active and trail_stop is not None else None
        sl_px = float(p["sl_price"])
        tp_px = float(p["tp_price"])
        t1_sellable = (not enforce_t1) or (latest_date > str(p["entry_date"]))
        enriched_positions.append(
            {
                **p,
                "market_value": round(mv, 2),
                "unrealized_pnl": round(unreal_pnl, 2),
                "unrealized_return": round(unreal_ret, 5),
                "t1_sellable": t1_sellable,
                "trailing_active": trailing_active,
                "trailing_stop_price": round(trailing_stop_px, 3) if trailing_stop_px is not None else None,
                "dist_to_sl": round((last_px - sl_px) / max(last_px, 1e-8), 4),
                "dist_to_tp": round((tp_px - last_px) / max(last_px, 1e-8), 4),
                "horizon_bars": horizon_bars,
                "chart_url": _chart_url(p["code"]),
            }
        )

    pending_orders = [{**o, "chart_url": _chart_url(o["code"])} for o in pending_orders_raw]
    recent_orders = [{**o, "chart_url": _chart_url(o["code"])} for o in recent_orders_raw]
    trades = [{**t, "chart_url": _chart_url(t["code"])} for t in trades_raw]

    kpis = _compute_account_kpis(selected_acc, cfg, open_positions_raw, trades_raw, daily_nav)

    return {
        "available": True,
        "message": "",
        "accounts": accounts_summary,
        "selected_account": {
            "id": sel_id,
            "name": selected_acc["name"],
            "description": selected_acc["description"],
            "mode": selected_acc["mode"],
            "last_processed_bar": selected_acc["last_processed_bar"],
            "last_ingested_run_id": selected_acc["last_ingested_run_id"],
            "config": cfg,
            "kpis": kpis,
        },
        "market_regime": market_regime,
        "daily_nav": daily_nav,
        "pending_orders": pending_orders,
        "recent_orders": recent_orders,
        "open_positions": enriched_positions,
        "trades": trades,
    }
