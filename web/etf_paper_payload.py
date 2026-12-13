"""Web dashboard payload builder for 5-Tranche Sector ETF Rotation Paper Trading (`/api/etf-paper/dashboard`)."""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

import numpy as np

from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from Debug.etf_paper_trading import (
    SECTOR_INDEX_TO_ETF,
    ensure_etf_paper_tables,
    init_default_etf_paper_accounts,
)
from Debug.etf_rotation import (
    CURATED_SECTOR_POOL,
    build_score_matrix,
    compute_causal_daily_chan_signals,
    load_tracked_index_daily_bars,
)


def _day_chart_url(code: str) -> str:
    end_dt = datetime.now()
    begin_dt = end_dt - timedelta(days=365)
    params = {
        "code": str(code or ""),
        "lv": "day",
        "data_src": "CACHE_DB",
        "x_range": "260",
        "begin": begin_dt.date().isoformat(),
        "end": end_dt.date().isoformat(),
    }
    return f"/chart?{urlencode(params)}"


def _compute_etf_kpis(
    acc: Dict[str, Any],
    tranches: List[Dict[str, Any]],
    daily_nav: List[Dict[str, Any]],
    rebalances: List[Dict[str, Any]],
    total_rebalance_count: int,
    total_fees: float,
    latest_close_map: Dict[str, float],
) -> Dict[str, Any]:
    init_cap = float(acc["initial_capital"])
    tot_cash = 0.0
    tot_mv = 0.0
    held_codes = set()
    for tr in tranches:
        tot_cash += float(tr["cash"])
        h = json.loads(tr["holdings_json"] or "{}")
        for c, sh in h.items():
            if float(sh) > 1e-9:
                held_codes.add(c)
                px = latest_close_map.get(c, 0.0)
                tot_mv += float(sh) * px

    equity = tot_cash + tot_mv
    if daily_nav and equity <= 1e-6:
        equity = float(daily_nav[-1]["equity"])
        tot_cash = float(daily_nav[-1]["cash"])
        tot_mv = float(daily_nav[-1]["market_value"])

    total_return = (equity / init_cap - 1.0) if init_cap > 0 else 0.0
    exposure = (tot_mv / equity) if equity > 0 else 0.0
    max_dd = min([float(pt["drawdown"]) for pt in daily_nav], default=0.0)

    bench_navs = [float(pt["benchmark_nav"]) for pt in daily_nav if pt.get("benchmark_nav") is not None]
    bench_ret = (bench_navs[-1] - 1.0) if bench_navs else None
    excess_csi = (total_return - bench_ret) if bench_ret is not None else None

    ew_navs = [float(pt["ew_nav"]) for pt in daily_nav if pt.get("ew_nav") is not None]
    ew_ret = (ew_navs[-1] - 1.0) if ew_navs else None
    excess_ew = (total_return - ew_ret) if ew_ret is not None else None

    sharpe = 0.0
    if len(daily_nav) >= 3:
        rets = np.array([float(pt["daily_return"]) for pt in daily_nav[1:]], dtype=float)
        if len(rets) >= 2:
            sd = float(np.std(rets, ddof=1))
            if sd > 1e-12:
                sharpe = float((np.mean(rets) / sd) * math.sqrt(252.0))

    pending = json.loads(acc["pending_plan_json"]) if acc.get("pending_plan_json") else None
    pending_actions = [
        a for a in (pending.get("actions") or []) if a.get("side") in ("buy", "sell")
    ] if pending else []

    return {
        "initial_capital": round(init_cap, 2),
        "equity": round(equity, 2),
        "cash": round(tot_cash, 2),
        "market_value": round(tot_mv, 2),
        "total_return": round(total_return, 5),
        "benchmark_return": round(bench_ret, 5) if bench_ret is not None else None,
        "excess_vs_csi300": round(excess_csi, 5) if excess_csi is not None else None,
        "ew_return": round(ew_ret, 5) if ew_ret is not None else None,
        "excess_vs_ew": round(excess_ew, 5) if excess_ew is not None else None,
        "max_drawdown": round(max_dd, 5),
        "sharpe_ratio": round(sharpe, 3),
        "exposure": round(exposure, 4),
        "unique_holdings_count": len(held_codes),
        "rebalance_count": int(total_rebalance_count),
        "total_fees": round(total_fees, 2),
        "pending_tranche_id": pending.get("tranche_id") if pending else None,
        "pending_actions_count": len(pending_actions),
        "trading_days": len(daily_nav),
    }


def _build_live_sector_ranking(
    *,
    db_path: Path,
    agg_weights: Dict[str, float],
    use_chan: bool,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Build live 26-sector MultiMom / SharpeMom20 / ChanVeto leaderboard as of latest DAY bar."""
    all_bars, all_names = load_tracked_index_daily_bars(codes=CURATED_SECTOR_POOL, db_path=db_path)
    pool_bars = {c: all_bars[c] for c in CURATED_SECTOR_POOL if c in all_bars}
    if not pool_bars:
        return "", []

    all_dates = sorted({b.date for blist in pool_bars.values() for b in blist})
    if not all_dates:
        return "", []
    last_d = all_dates[-1]

    # Slice recent 320 bars for fast causal Chan veto snapshot
    chan_signals = None
    if use_chan:
        tail_start = all_dates[max(0, len(all_dates) - 320)]
        chan_signals = {
            c: compute_causal_daily_chan_signals([b for b in blist if b.date >= tail_start])
            for c, blist in pool_bars.items()
        }

    _, sc_mm, ab_mm, vol_mm = build_score_matrix(
        pool_bars,
        strategy_type="multi_mom_chan_veto" if use_chan else "multi_mom",
        chan_signals_by_code=chan_signals,
        abs_ma_days=20,
    )
    _, sc_sm, ab_plain, _ = build_score_matrix(
        pool_bars,
        strategy_type="sharpe_mom_20",
        abs_ma_days=20,
    )

    rows: List[Dict[str, Any]] = []
    for c, blist in pool_bars.items():
        latest_b = blist[-1]
        mm_val = sc_mm.get(last_d, {}).get(c, math.nan)
        sm_val = sc_sm.get(last_d, {}).get(c, math.nan)
        v_val = vol_mm.get(last_d, {}).get(c, math.nan)
        pass_ma20 = bool(ab_plain.get(last_d, {}).get(c, False))
        pass_final = bool(ab_mm.get(last_d, {}).get(c, False))
        chan_vetoed = bool(use_chan and pass_ma20 and (not pass_final))
        etf_c, etf_n = SECTOR_INDEX_TO_ETF.get(c, ("", ""))
        rows.append(
            {
                "code": c,
                "name": all_names.get(c, c),
                "etf_code": etf_c,
                "etf_name": etf_n,
                "latest_date": latest_b.date,
                "latest_close": round(float(latest_b.close), 4),
                "multi_mom": round(float(mm_val), 4) if math.isfinite(mm_val) else None,
                "sharpe_mom20": round(float(sm_val), 4) if math.isfinite(sm_val) else None,
                "vol20_ann": round(float(v_val), 4) if math.isfinite(v_val) else None,
                "above_ma20": pass_ma20,
                "chan_vetoed": chan_vetoed,
                "eligible": pass_final,
                "current_weight": round(float(agg_weights.get(c, 0.0)), 4),
                "chart_url": _day_chart_url(c),
            }
        )

    rows.sort(key=lambda r: (r["multi_mom"] is not None, r["multi_mom"] or -1e9), reverse=True)
    for idx, r in enumerate(rows, 1):
        r["rank"] = idx
        if not r["eligible"]:
            r["zone"] = "chan_veto" if r["chan_vetoed"] else "cash_filter"
        elif idx <= 3:
            r["zone"] = "top3_buy"
        elif idx <= 5:
            r["zone"] = "top5_hold"
        else:
            r["zone"] = "watch"
    return last_d, rows


def build_etf_paper_dashboard(
    *,
    account_id: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
    rebalances_limit: int = 120,
    include_ranking: bool = True,
) -> Dict[str, Any]:
    """Assemble full 5-Tranche Sector ETF Rotation Paper Trading dashboard payload."""
    if not Path(db_path).exists():
        return {"available": False, "message": "数据库不存在，请先初始化行情。"}

    init_default_etf_paper_accounts(db_path=db_path)

    all_bars, all_names = load_tracked_index_daily_bars(codes=CURATED_SECTOR_POOL, db_path=db_path)
    latest_close_map = {c: float(blist[-1].close) for c, blist in all_bars.items() if blist}

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_etf_paper_tables(conn)
        acc_rows = [dict(r) for r in conn.execute("SELECT * FROM etf_paper_accounts ORDER BY id").fetchall()]
        # Prefer primary strategy `etf_multimom_invvol_5t` first in tab order & default selection
        acc_rows.sort(key=lambda a: (0 if a["id"] == "etf_multimom_invvol_5t" else 1, a["id"]))
        if not acc_rows:
            return {"available": False, "message": "暂无 ETF 模拟盘账户。"}

        accounts_summary: List[Dict[str, Any]] = []
        for a in acc_rows:
            aid = a["id"]
            trs = [dict(r) for r in conn.execute("SELECT * FROM etf_paper_tranches WHERE account_id = ?", (aid,)).fetchall()]
            tot_cash = sum(float(t["cash"]) for t in trs)
            tot_mv = 0.0
            uniq_c = set()
            for t in trs:
                h = json.loads(t["holdings_json"] or "{}")
                for c, sh in h.items():
                    if float(sh) > 1e-9:
                        uniq_c.add(c)
                        tot_mv += float(sh) * latest_close_map.get(c, 0.0)
            eq = tot_cash + tot_mv
            ret = (eq / float(a["initial_capital"]) - 1.0) if float(a["initial_capital"]) > 0 else 0.0
            reb_cnt = conn.execute("SELECT COUNT(*) FROM etf_paper_rebalances WHERE account_id = ?", (aid,)).fetchone()[0]
            accounts_summary.append(
                {
                    "id": aid,
                    "name": a["name"],
                    "description": a["description"],
                    "equity": round(eq, 2),
                    "total_return": round(ret, 5),
                    "unique_holdings": len(uniq_c),
                    "rebalance_count": int(reb_cnt),
                    "start_date": a["start_date"],
                    "last_processed_date": a["last_processed_date"],
                }
            )

        selected_acc = next((a for a in acc_rows if a["id"] == account_id), acc_rows[0])
        sel_id = selected_acc["id"]
        cfg = json.loads(selected_acc["config_json"])

        tranches_raw = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM etf_paper_tranches WHERE account_id = ? ORDER BY tranche_id ASC",
                (sel_id,),
            ).fetchall()
        ]
        daily_nav = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM etf_paper_daily_nav WHERE account_id = ? ORDER BY date ASC",
                (sel_id,),
            ).fetchall()
        ]
        rebalances_raw = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM etf_paper_rebalances
                WHERE account_id = ?
                ORDER BY exec_date DESC, id DESC
                LIMIT ?
                """,
                (sel_id, rebalances_limit),
            ).fetchall()
        ]
        agg_stats = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(fee), 0.0) FROM etf_paper_rebalances WHERE account_id = ?",
            (sel_id,),
        ).fetchone()
        total_reb_cnt = int(agg_stats[0] or 0)
        total_fees = float(agg_stats[1] or 0.0)

    kpis = _compute_etf_kpis(
        selected_acc,
        tranches_raw,
        daily_nav,
        rebalances_raw,
        total_reb_cnt,
        total_fees,
        latest_close_map,
    )
    tot_equity = max(float(kpis["equity"]), 1e-8)

    # Build consolidated holdings & per-tranche view
    agg_map: Dict[str, Dict[str, Any]] = {}
    tranches_view: List[Dict[str, Any]] = []
    for t in tranches_raw:
        tid = int(t["tranche_id"])
        cash_t = float(t["cash"])
        h_map = {k: float(v) for k, v in json.loads(t["holdings_json"] or "{}").items() if float(v) > 1e-9}
        mv_t = 0.0
        h_items = []
        for c, sh in sorted(h_map.items()):
            px = latest_close_map.get(c, 0.0)
            mv_c = sh * px
            mv_t += mv_c
            etf_c, etf_n = SECTOR_INDEX_TO_ETF.get(c, ("", ""))
            h_items.append(
                {
                    "code": c,
                    "name": all_names.get(c, c),
                    "etf_code": etf_c,
                    "etf_name": etf_n,
                    "shares": round(sh, 2),
                    "market_value": round(mv_c, 2),
                }
            )
            if c not in agg_map:
                agg_map[c] = {
                    "code": c,
                    "name": all_names.get(c, c),
                    "etf_code": etf_c,
                    "etf_name": etf_n,
                    "shares": 0.0,
                    "market_value": 0.0,
                    "last_price": round(px, 4),
                    "tranches": [],
                    "chart_url": _day_chart_url(c),
                }
            agg_map[c]["shares"] += sh
            agg_map[c]["market_value"] += mv_c
            agg_map[c]["tranches"].append(tid)

        eq_t = cash_t + mv_t
        for item in h_items:
            item["weight"] = round(item["market_value"] / max(eq_t, 1e-8), 4)
        tranches_view.append(
            {
                "tranche_id": tid,
                "cash": round(cash_t, 2),
                "market_value": round(mv_t, 2),
                "equity": round(eq_t, 2),
                "exposure": round(mv_t / max(eq_t, 1e-8), 4),
                "last_rebalance_date": t["last_rebalance_date"],
                "holdings": h_items,
            }
        )

    aggregated_holdings = []
    agg_weights: Dict[str, float] = {}
    for c, item in agg_map.items():
        w = item["market_value"] / tot_equity
        agg_weights[c] = w
        aggregated_holdings.append(
            {
                **item,
                "shares": round(item["shares"], 2),
                "market_value": round(item["market_value"], 2),
                "weight": round(w, 4),
            }
        )
    aggregated_holdings.sort(key=lambda x: x["market_value"], reverse=True)

    pending_plan = json.loads(selected_acc["pending_plan_json"]) if selected_acc.get("pending_plan_json") else None
    if pending_plan and pending_plan.get("actions"):
        for act in pending_plan["actions"]:
            act["chart_url"] = _day_chart_url(act["code"])

    recent_rebalances = [{**r, "chart_url": _day_chart_url(r["code"])} for r in rebalances_raw]

    ranking_date, sector_ranking = ("", [])
    if include_ranking:
        use_chan = bool(cfg.get("use_chan_veto")) or ("chan" in str(cfg.get("strategy_type") or ""))
        ranking_date, sector_ranking = _build_live_sector_ranking(
            db_path=db_path,
            agg_weights=agg_weights,
            use_chan=use_chan,
        )

    return {
        "available": True,
        "message": "",
        "accounts": accounts_summary,
        "selected_account": {
            "id": sel_id,
            "name": selected_acc["name"],
            "description": selected_acc["description"],
            "start_date": selected_acc["start_date"],
            "last_processed_date": selected_acc["last_processed_date"],
            "trading_day_counter": int(selected_acc["trading_day_counter"] or 0),
            "config": cfg,
            "kpis": kpis,
        },
        "daily_nav": daily_nav,
        "pending_plan": pending_plan,
        "aggregated_holdings": aggregated_holdings,
        "tranches": tranches_view,
        "recent_rebalances": recent_rebalances,
        "ranking_date": ranking_date,
        "sector_ranking_26": sector_ranking,
    }
