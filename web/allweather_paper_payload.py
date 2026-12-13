"""Web dashboard payload builder for Cross-Asset All-Weather Paper Trading (`/api/allweather-paper/dashboard`)."""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

import numpy as np

from Debug.allweather_paper_trading import (
    SLEEVE_DB_CODES,
    SLEEVE_ETF_META,
    ensure_aw_paper_tables,
    init_default_aw_paper_accounts,
)
from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from web.etf_paper_payload import build_etf_paper_dashboard

ACCOUNT_SORT_ORDER = {
    "aw_global_rp_b4": 0,
    "aw_global_trend_rp_b7": 1,
    "aw_global_chan_b7": 2,
    "aw_domestic_rp_a4": 3,
    "aw_domestic_chan_a6": 4,
}


def _day_chart_url(code: str) -> str:
    if not code or not (code.endswith(".SH") or code.endswith(".SZ")):
        return "/paper?tab=etf"
    end_dt = datetime.now()
    begin_dt = end_dt - timedelta(days=365)
    params = {
        "code": code,
        "lv": "day",
        "data_src": "CACHE_DB",
        "x_range": "260",
        "begin": begin_dt.date().isoformat(),
        "end": end_dt.date().isoformat(),
    }
    return f"/chart?{urlencode(params)}"


def _compute_aw_kpis(
    acc: Dict[str, Any],
    daily_nav: List[Dict[str, Any]],
    total_reb_cnt: int,
    total_fees: float,
) -> Dict[str, Any]:
    init_cap = float(acc["initial_capital"])
    equity = float(acc["equity"])
    total_return = (equity / init_cap - 1.0) if init_cap > 0 else 0.0
    max_dd = min([float(pt["drawdown"]) for pt in daily_nav], default=0.0)

    a_navs = [float(pt["a_sector_nav"]) for pt in daily_nav if pt.get("a_sector_nav") is not None]
    a_ret = (a_navs[-1] - 1.0) if a_navs else None
    csi_navs = [float(pt["csi300_nav"]) for pt in daily_nav if pt.get("csi300_nav") is not None]
    csi_ret = (csi_navs[-1] - 1.0) if csi_navs else None

    sharpe = 0.0
    excess_sharpe = 0.0
    if len(daily_nav) >= 4:
        rets = np.array([float(pt["daily_return"]) for pt in daily_nav[1:]], dtype=float)
        sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
        if sd > 1e-12:
            sharpe = float((np.mean(rets) / sd) * math.sqrt(252.0))
        mmf_vals = [pt.get("mmf_nav") for pt in daily_nav]
        if all(v is not None and float(v) > 0 for v in mmf_vals):
            mmf_arr = np.array([float(v) for v in mmf_vals], dtype=float)
            rf_rets = np.diff(mmf_arr) / mmf_arr[:-1]
            ex_rets = rets - rf_rets
            ex_sd = float(np.std(ex_rets, ddof=1)) if len(ex_rets) > 1 else 0.0
            if ex_sd > 1e-12:
                excess_sharpe = float((np.mean(ex_rets) / ex_sd) * math.sqrt(252.0))

    pending = json.loads(acc["pending_plan_json"]) if acc.get("pending_plan_json") else None
    return {
        "initial_capital": round(init_cap, 2),
        "equity": round(equity, 2),
        "total_return": round(total_return, 5),
        "a_sector_return": round(a_ret, 5) if a_ret is not None else None,
        "csi300_return": round(csi_ret, 5) if csi_ret is not None else None,
        "excess_vs_csi300": round(total_return - csi_ret, 5) if csi_ret is not None else None,
        "max_drawdown": round(max_dd, 5),
        "sharpe_ratio": round(sharpe, 3),
        "excess_sharpe_ratio": round(excess_sharpe, 3),
        "rebalance_count": int(total_reb_cnt),
        "total_fees": round(total_fees, 2),
        "trading_days": len(daily_nav),
        "l1_drift": pending.get("l1_drift") if pending else 0.0,
        "days_until_rebalance": pending.get("days_until_rebalance") if pending else None,
        "will_execute_next_open": bool(pending.get("will_execute_next_open")) if pending else False,
    }


def _build_lookthrough_etf_allocation(
    *,
    macro_weights: Dict[str, float],
    equity: float,
    db_path: Path,
    pending_plan: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Expand `A_Sector_5T` / `A_Dual_5T` / `A_Adapt_5T` macro weight into real underlying A-share tradable sector ETFs + direct cross-asset ETFs."""
    rows: List[Dict[str, Any]] = []

    # Direct non-A-sector ETFs (Gold, 10Y Bond, S&P 500, etc.)
    for sleeve, w in macro_weights.items():
        if sleeve in ("A_Sector_5T", "A_Dual_5T", "A_Adapt_5T") or w <= 1e-4:
            continue
        etf_c, etf_n = SLEEVE_ETF_META.get(sleeve, (sleeve, sleeve))
        rows.append(
            {
                "category": "跨资产核心防御/海外",
                "sleeve": sleeve,
                "etf_code": etf_c,
                "etf_name": etf_n,
                "underlying_name": etf_n,
                "weight": round(float(w), 4),
                "notional": round(float(w) * equity, 2),
                "chart_url": _day_chart_url(etf_c),
            }
        )

    # Expand `A_Sector_5T` / `A_Dual_5T` / `A_Adapt_5T` weight
    a_wt = float(macro_weights.get("A_Sector_5T", 0.0))
    a_dual_wt = float(macro_weights.get("A_Dual_5T", 0.0))
    a_adapt_wt = float(macro_weights.get("A_Adapt_5T", 0.0))
    is_adapt = a_adapt_wt > 1e-4
    is_dual = is_adapt or (a_dual_wt > 1e-4)
    eff_a_sleeve = "A_Adapt_5T" if is_adapt else ("A_Dual_5T" if a_dual_wt > 1e-4 else "A_Sector_5T")
    eff_a_total = a_adapt_wt if is_adapt else (a_dual_wt if a_dual_wt > 1e-4 else a_wt)

    if eff_a_total > 1e-4:
        default_lf = 0.0 if is_adapt else 0.25
        left_frac = float((pending_plan or {}).get("dual_left_weight", default_lf)) if is_dual else 0.0
        right_pct_i = int(round((1.0 - left_frac) * 100))
        left_pct_i = int(round(left_frac * 100))
        right_wt = eff_a_total * (1.0 - left_frac)
        left_wt = eff_a_total * left_frac
        cash_total = 0.0

        # 1) Right-side 5-Tranche MultiMom leg
        etf_dash = build_etf_paper_dashboard(
            account_id="etf_multimom_invvol_5t",
            db_path=db_path,
            include_ranking=False,
        )
        holdings = etf_dash.get("aggregated_holdings") or [] if etf_dash.get("available") else []
        r_label = f"A股自适应双擎·右侧动量({right_pct_i}%)" if is_adapt else (f"A股双擎·右侧动量({right_pct_i}%)" if is_dual else "A股5份行业轮动穿透")
        if holdings:
            invested_sum = sum(float(h.get("weight") or 0.0) for h in holdings)
            for h in holdings:
                hw = float(h.get("weight") or 0.0)
                eff_w = right_wt * hw
                if eff_w <= 1e-4:
                    continue
                rows.append(
                    {
                        "category": r_label,
                        "sleeve": eff_a_sleeve,
                        "etf_code": h.get("etf_code") or h.get("code"),
                        "etf_name": h.get("etf_name") or h.get("name"),
                        "underlying_name": f"{h.get('name')} ({h.get('code')})",
                        "weight": round(eff_w, 4),
                        "notional": round(eff_w * equity, 2),
                        "chart_url": _day_chart_url(h.get("code") or ""),
                    }
                )
            cash_total += right_wt * max(0.0, 1.0 - invested_sum)
        else:
            rows.append(
                {
                    "category": r_label,
                    "sleeve": eff_a_sleeve,
                    "etf_code": "A股行业轮动",
                    "etf_name": "请先推进「行业ETF轮动」以穿透成分",
                    "underlying_name": "MultiMom + InvVol 5-Tranche",
                    "weight": round(right_wt, 4),
                    "notional": round(right_wt * equity, 2),
                    "chart_url": "/paper?tab=etf",
                }
            )

        # 2) Left-side 5-Tranche Weekly Bottom-Divergence leg (for `A_Dual_5T` / `A_Adapt_5T`)
        if is_dual and left_wt > 1e-4:
            left_holdings = (pending_plan or {}).get("dual_left_holdings") or []
            left_invested = 0.0
            l_label = f"A股自适应双擎·左侧周底背离({left_pct_i}%)" if is_adapt else f"A股双擎·左侧周底背离({left_pct_i}%)"
            for lh in left_holdings:
                lhw = float(lh.get("weight") or 0.0)
                left_invested += lhw
                eff_w = left_wt * lhw
                if eff_w <= 1e-4:
                    continue
                div_s = f"周底背离={lh.get('wk_bot_div_deg', 0.0):.2f}"
                rows.append(
                    {
                        "category": l_label,
                        "sleeve": eff_a_sleeve,
                        "etf_code": lh.get("etf_code") or lh.get("code"),
                        "etf_name": lh.get("etf_name") or lh.get("name"),
                        "underlying_name": f"{lh.get('name')} ({lh.get('code')}, {div_s})",
                        "weight": round(eff_w, 4),
                        "notional": round(eff_w * equity, 2),
                        "chart_url": _day_chart_url(lh.get("code") or ""),
                    }
                )
            cash_total += left_wt * max(0.0, 1.0 - left_invested)

        if cash_total > 0.005:
            rows.append(
                {
                    "category": "A股双擎空仓防御现金" if is_dual else "A股轮动空仓现金",
                    "sleeve": eff_a_sleeve,
                    "etf_code": "511880.SH",
                    "etf_name": "银华日利ETF(或现金)",
                    "underlying_name": "A股未满仓防御槽位（右侧+左侧空仓合并）" if is_dual else "A股轮动未满仓防御槽位",
                    "weight": round(cash_total, 4),
                    "notional": round(cash_total * equity, 2),
                    "chart_url": _day_chart_url("511880.SH"),
                }
            )

    rows.sort(key=lambda r: r["weight"], reverse=True)
    return rows


def build_aw_paper_dashboard(
    *,
    account_id: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
    rebalances_limit: int = 80,
) -> Dict[str, Any]:
    """Assemble full Cross-Asset All-Weather Paper Trading dashboard payload."""
    if not Path(db_path).exists():
        return {"available": False, "message": "数据库不存在，请先初始化行情。"}

    init_default_aw_paper_accounts(db_path=db_path)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_aw_paper_tables(conn)
        acc_rows = [dict(r) for r in conn.execute("SELECT * FROM aw_paper_accounts").fetchall()]
        if not acc_rows:
            return {"available": False, "message": "暂无全天候模拟盘账户。"}
        acc_rows.sort(key=lambda a: (ACCOUNT_SORT_ORDER.get(a["id"], 99), a["id"]))

        accounts_summary = []
        for a in acc_rows:
            eq = float(a["equity"])
            init_c = float(a["initial_capital"])
            ret = (eq / init_c - 1.0) if init_c > 0 else 0.0
            reb_cnt = conn.execute("SELECT COUNT(*) FROM aw_paper_rebalances WHERE account_id = ?", (a["id"],)).fetchone()[0]
            accounts_summary.append(
                {
                    "id": a["id"],
                    "name": a["name"],
                    "description": a["description"],
                    "equity": round(eq, 2),
                    "total_return": round(ret, 5),
                    "rebalance_count": int(reb_cnt),
                    "start_date": a["start_date"],
                    "last_processed_date": a["last_processed_date"],
                }
            )

        sel = next((a for a in acc_rows if a["id"] == account_id), acc_rows[0])
        sel_id = sel["id"]
        cfg = json.loads(sel["config_json"])
        cur_weights = {k: float(v) for k, v in json.loads(sel["weights_json"] or "{}").items()}

        daily_nav = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM aw_paper_daily_nav WHERE account_id = ? ORDER BY date ASC",
                (sel_id,),
            ).fetchall()
        ]
        rebalances_raw = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM aw_paper_rebalances
                WHERE account_id = ?
                ORDER BY exec_date DESC, id DESC
                LIMIT ?
                """,
                (sel_id, rebalances_limit),
            ).fetchall()
        ]
        agg = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(fee), 0.0) FROM aw_paper_rebalances WHERE account_id = ?",
            (sel_id,),
        ).fetchone()
        total_reb_cnt = int(agg[0] or 0)
        total_fees = float(agg[1] or 0.0)

    kpis = _compute_aw_kpis(sel, daily_nav, total_reb_cnt, total_fees)
    pending_plan = json.loads(sel["pending_plan_json"]) if sel.get("pending_plan_json") else None
    if pending_plan and pending_plan.get("actions"):
        for act in pending_plan["actions"]:
            act["chart_url"] = _day_chart_url(act.get("etf_code") or "")
    if pending_plan and pending_plan.get("dual_left_holdings"):
        for lh in pending_plan["dual_left_holdings"]:
            lh["chart_url"] = _day_chart_url(lh.get("code") or "")

    # Use live current weights if initialized, else target weights from pending plan
    eff_macro_w = cur_weights if cur_weights else ((pending_plan or {}).get("target_weights") or {})
    lookthrough = _build_lookthrough_etf_allocation(
        macro_weights=eff_macro_w,
        equity=float(kpis["equity"]),
        db_path=db_path,
        pending_plan=pending_plan,
    )

    recent_rebalances = [
        {**r, "chart_url": _day_chart_url(r.get("etf_code") or "")}
        for r in rebalances_raw
    ]

    return {
        "available": True,
        "message": "",
        "accounts": accounts_summary,
        "selected_account": {
            "id": sel_id,
            "name": sel["name"],
            "description": sel["description"],
            "start_date": sel["start_date"],
            "last_processed_date": sel["last_processed_date"],
            "config": cfg,
            "kpis": kpis,
        },
        "daily_nav": daily_nav,
        "pending_plan": pending_plan,
        "chan_breadth": (pending_plan or {}).get("chan_breadth"),
        "lookthrough_etfs": lookthrough,
        "recent_rebalances": recent_rebalances,
    }
