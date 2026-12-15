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
    "aw_pure_chan_b2_ratchet": 5,
    "aw_pure_chan_dual_div": 6,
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
    _a_sleeves = ("A_Sector_5T", "A_Dual_5T", "A_Adapt_5T", "A_Hybrid_v3", "A_PureChan_S6", "A_PureChan_B2R")
    for sleeve, w in macro_weights.items():
        if sleeve in _a_sleeves or w <= 1e-4:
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

    # Expand Pure-Chan Dual-Level Event-Driven sleeves (`A_PureChan_S6` / `A_PureChan_B2R`)
    for pure_sl in ("A_PureChan_B2R", "A_PureChan_S6"):
        pure_chan_wt = float(macro_weights.get(pure_sl, 0.0))
        if pure_chan_wt <= 1e-4:
            continue
        ce = (pending_plan or {}).get("chan_event") or {}
        pos_list = ce.get("positions") or []
        inv_sum = 0.0
        sl_prefix = "纯缠论B2锁底" if pure_sl == "A_PureChan_B2R" else "纯缠论事件"
        for p in pos_list:
            pw = float(p.get("weight") or 0.0)
            eff_w = pure_chan_wt * pw
            if eff_w <= 1e-4:
                continue
            inv_sum += pw
            tag = p.get("entry_tag", "B1")
            stop_p = p.get("stop_price")
            ep = p.get("entry_price")
            hd = p.get("hold_days", 0)
            act = p.get("next_action", "HOLD")
            act_txt = f" · ⚡次日{act}" if act != "HOLD" else ""
            stop_lbl = "追踪止损" if (pure_sl == "A_PureChan_B2R" and stop_p and ep and float(stop_p) >= float(ep) - 1e-6) else "止损"
            rows.append(
                {
                    "category": f"{sl_prefix}·{tag}持仓({p.get('stage', '100%')})",
                    "sleeve": pure_sl,
                    "etf_code": p.get("etf_code") or p.get("code"),
                    "etf_name": p.get("etf_name") or p.get("name"),
                    "underlying_name": f"{p.get('name')} ({p.get('code')}) | 成本 {ep} · {stop_lbl} {stop_p} · 持{hd}日{act_txt}",
                    "weight": round(eff_w, 4),
                    "notional": round(eff_w * equity, 2),
                    "chart_url": _day_chart_url(p.get("code") or ""),
                }
            )
        idle_w = pure_chan_wt * max(0.0, 1.0 - inv_sum)
        if idle_w > 0.005:
            rows.append(
                {
                    "category": f"{sl_prefix}·闲置席位停泊",
                    "sleeve": pure_sl,
                    "etf_code": "511260.SH",
                    "etf_name": "10年国债ETF",
                    "underlying_name": "未触发买点或止损/锁底止盈后腾出席位自动停泊10年国债",
                    "weight": round(idle_w, 4),
                    "notional": round(idle_w * equity, 2),
                    "chart_url": _day_chart_url("511260.SH"),
                }
            )

    # Expand `A_Sector_5T` / `A_Dual_5T` / `A_Adapt_5T` / `A_Hybrid_v3` weight
    a_wt = float(macro_weights.get("A_Sector_5T", 0.0))
    a_dual_wt = float(macro_weights.get("A_Dual_5T", 0.0))
    a_adapt_wt = float(macro_weights.get("A_Adapt_5T", 0.0))
    a_hyb_wt = float(macro_weights.get("A_Hybrid_v3", 0.0))
    is_hybrid = a_hyb_wt > 1e-4
    is_adapt = is_hybrid or (a_adapt_wt > 1e-4)
    is_dual = is_adapt or (a_dual_wt > 1e-4)
    eff_a_sleeve = "A_Hybrid_v3" if is_hybrid else ("A_Adapt_5T" if a_adapt_wt > 1e-4 else ("A_Dual_5T" if a_dual_wt > 1e-4 else "A_Sector_5T"))
    eff_a_total = a_hyb_wt if is_hybrid else (a_adapt_wt if a_adapt_wt > 1e-4 else (a_dual_wt if a_dual_wt > 1e-4 else a_wt))

    if eff_a_total > 1e-4:
        b2_frac = float((pending_plan or {}).get("dual_b2_weight", 0.25)) if is_hybrid else 0.0
        adapt_total = eff_a_total * (1.0 - b2_frac)
        b2_total = eff_a_total * b2_frac

        default_lf = 0.0 if is_adapt else 0.25
        left_frac = float((pending_plan or {}).get("dual_left_weight", default_lf)) if is_dual else 0.0
        right_pct_i = int(round((1.0 - left_frac) * 100))
        left_pct_i = int(round(left_frac * 100))
        right_wt = adapt_total * (1.0 - left_frac)
        left_wt = adapt_total * left_frac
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

        # 3) Third-wing: Event-Driven Dual-Level B2 Resonance with Falsification Stop (for `A_Hybrid_v3`)
        if is_hybrid and b2_total > 1e-4:
            ce = (pending_plan or {}).get("chan_event") or {}
            b2_pos = ce.get("positions") or []
            b2_inv = 0.0
            b2_pct_i = int(round(b2_frac * 100))
            for p in b2_pos:
                pw = float(p.get("weight") or 0.0)
                eff_w = b2_total * pw
                if eff_w <= 1e-4:
                    continue
                b2_inv += pw
                stop_p = p.get("stop_price")
                ep = p.get("entry_price")
                hd = p.get("hold_days", 0)
                rows.append(
                    {
                        "category": f"A股三擎·周×日B2共振({b2_pct_i}%)",
                        "sleeve": eff_a_sleeve,
                        "etf_code": p.get("etf_code") or p.get("code"),
                        "etf_name": p.get("etf_name") or p.get("name"),
                        "underlying_name": f"{p.get('name')} ({p.get('code')}) | 成本 {ep} · 止损 {stop_p} · 持{hd}日",
                        "weight": round(eff_w, 4),
                        "notional": round(eff_w * equity, 2),
                        "chart_url": _day_chart_url(p.get("code") or ""),
                    }
                )
            b2_idle = b2_total * max(0.0, 1.0 - b2_inv)
            if b2_idle > 0.005:
                rows.append(
                    {
                        "category": f"A股三擎·B2闲置停泊国债({b2_pct_i}%)",
                        "sleeve": eff_a_sleeve,
                        "etf_code": "511260.SH",
                        "etf_name": "10年国债ETF",
                        "underlying_name": "B2大底共振未满仓席位自动停泊10年国债",
                        "weight": round(b2_idle, 4),
                        "notional": round(b2_idle * equity, 2),
                        "chart_url": _day_chart_url("511260.SH"),
                    }
                )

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
    if pending_plan and pending_plan.get("chan_event"):
        ce = pending_plan["chan_event"]
        for p in ce.get("positions") or []:
            p["chart_url"] = _day_chart_url(p.get("code") or "")
        for p in ce.get("new_entries") or []:
            p["chart_url"] = _day_chart_url(p.get("code") or "")

    # Use live current weights if initialized, else target weights from pending plan
    eff_macro_w = cur_weights if cur_weights else ((pending_plan or {}).get("target_weights") or {})
    lookthrough = _build_lookthrough_etf_allocation(
        macro_weights=eff_macro_w,
        equity=float(kpis["equity"]),
        db_path=db_path,
        pending_plan=pending_plan,
    )

    def _reb_chart_code(r: Dict[str, Any]) -> str:
        sl = str(r.get("sleeve") or "")
        tok = sl.split(" ", 1)[0]
        if tok.endswith(".SH") or tok.endswith(".SZ"):
            return tok
        return str(r.get("etf_code") or "")

    recent_rebalances = [
        {**r, "chart_url": _day_chart_url(_reb_chart_code(r))}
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
