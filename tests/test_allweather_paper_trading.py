"""Unit tests for Cross-Asset All-Weather Shadow Paper Trading engine & web dashboard payload."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from Debug.allweather_paper_trading import (
    init_default_aw_paper_accounts,
    reset_aw_paper_account,
    step_aw_paper_account,
)
from web.allweather_paper_payload import build_aw_paper_dashboard


def _make_dates(n: int = 130, start: str = "2026-01-05") -> list[str]:
    d0 = datetime.strptime(start, "%Y-%m-%d")
    out = []
    cur = d0
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return out


def _make_synthetic_nav_maps(dates: list[str]) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(123)
    n = len(dates)
    a_r = 0.0008 + rng.normal(0.0, 0.015, size=n)
    sp_r = 0.0005 + rng.normal(0.0, 0.011, size=n)
    g_r = 0.0004 + rng.normal(0.0, 0.009, size=n)
    b_r = 0.0002 + rng.normal(0.0, 0.002, size=n)
    mmf_r = np.full(n, 0.00008)
    csi_r = 0.0001 + rng.normal(0.0, 0.012, size=n)

    def _to_map(rets):
        nav = np.cumprod(1.0 + rets)
        return {d: float(nav[i]) for i, d in enumerate(dates)}

    a_dual_r = 0.75 * a_r + 0.25 * (0.0004 + rng.normal(0.0, 0.008, size=n))
    a_chan_r = 0.0006 + rng.normal(0.0, 0.010, size=n)
    a_hyb_r = 0.75 * a_dual_r + 0.25 * a_chan_r
    return {
        "A_Sector_5T": _to_map(a_r),
        "A_Dual_5T": _to_map(a_dual_r),
        "A_Adapt_5T": _to_map(a_dual_r),
        "A_Hybrid_v3": _to_map(a_hyb_r),
        "A_PureChan_S6": _to_map(a_chan_r),
        "A_PureChan_B2R": _to_map(a_chan_r),
        "US_SP500": _to_map(sp_r),
        "Gold": _to_map(g_r),
        "Bond_10Y": _to_map(b_r),
        "Cash_MMF": _to_map(mmf_r),
        "CN_CSI300": _to_map(csi_r),
    }


def test_aw_paper_init_step_idempotency_bond_cap_and_reset(tmp_path: Path):
    db_path = tmp_path / "aw_paper.db"
    dates = _make_dates(130)
    nav_maps = _make_synthetic_nav_maps(dates)

    created1 = init_default_aw_paper_accounts(db_path=db_path)
    assert set(created1) == {
        "aw_global_rp_b4",
        "aw_domestic_rp_a4",
        "aw_global_trend_rp_b7",
        "aw_global_chan_b7",
        "aw_domestic_chan_a6",
        "aw_pure_chan_b2_ratchet",
        "aw_pure_chan_dual_div",
    }
    assert init_default_aw_paper_accounts(db_path=db_path) == []

    # Step B4 over dates[70..100]
    r1 = step_aw_paper_account(
        "aw_global_rp_b4",
        db_path=db_path,
        start_date=dates[70],
        up_to_date=dates[100],
        preloaded_nav_maps=nav_maps,
    )
    assert r1["days_processed"] == 31
    assert r1["rebalances_executed"] >= 4

    # Idempotent repeat -> 0 days & 0 rebalances
    r1_dup = step_aw_paper_account(
        "aw_global_rp_b4",
        db_path=db_path,
        up_to_date=dates[100],
        preloaded_nav_maps=nav_maps,
    )
    assert r1_dup["days_processed"] == 0
    assert r1_dup["rebalances_executed"] == 0

    # Continue stepping dates[101..129]
    r2 = step_aw_paper_account(
        "aw_global_rp_b4",
        db_path=db_path,
        up_to_date=dates[129],
        preloaded_nav_maps=nav_maps,
    )
    assert r2["days_processed"] == 29

    # Create minimal stock_info / kline_data so dashboard payload builds cleanly
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS stock_info (code TEXT PRIMARY KEY, name TEXT, industry TEXT, area TEXT);
            CREATE TABLE IF NOT EXISTS kline_data (
                code TEXT, kl_type TEXT, date TEXT, timestamp TEXT,
                open REAL, high REAL, low REAL, close REAL, volume REAL, amount REAL
            );
            """
        )

    dash = build_aw_paper_dashboard(account_id="aw_global_rp_b4", db_path=db_path)
    assert dash["available"] is True
    assert dash["accounts"][0]["id"] == "aw_global_rp_b4"
    assert dash["selected_account"]["kpis"]["trading_days"] == 60
    # Target Bond_10Y weight must respect <= 40% cap on B4
    plan = dash["pending_plan"]
    assert plan is not None
    assert plan["target_weights"]["Bond_10Y"] <= 0.400001
    assert sum(plan["target_weights"].values()) == pytest.approx(1.0, abs=1e-4)
    # Look-through weights must sum cleanly to ~1.0
    assert sum(r["weight"] for r in dash["lookthrough_etfs"]) == pytest.approx(1.0, abs=0.01)

    # Order sheet markdown generation works cleanly and scales notional to custom capital
    from scripts.run_daily_allweather_sync import build_daily_order_sheet_markdown

    md = build_daily_order_sheet_markdown(db_path=db_path, account_id="aw_global_rp_b4", capital=500_000.0)
    assert "511260.SH" in md and "513500.SH" in md and "518880.SH" in md
    assert "¥500,000" in md

    # Reset works cleanly
    reset_aw_paper_account("aw_global_rp_b4", db_path=db_path)
    dash_reset = build_aw_paper_dashboard(account_id="aw_global_rp_b4", db_path=db_path)
    assert dash_reset["selected_account"]["kpis"]["trading_days"] == 0
    assert dash_reset["selected_account"]["kpis"]["equity"] == pytest.approx(1_000_000.0)


def test_aw_chan_grand_synthesis_top_div_trim_and_dual_lookthrough(tmp_path: Path):
    db_path = tmp_path / "aw_chan_paper.db"
    dates = _make_dates(130)
    nav_maps = _make_synthetic_nav_maps(dates)

    # Inject synthetic macro weekly top-divergence on US_SP500 + 26-sector breadth on final day
    last_d = dates[-1]
    macro_sigs = {
        "A_Adapt_5T": {d: {"wk_top_div_deg": 0.15} for d in dates},
        "A_Hybrid_v3": {d: {"wk_top_div_deg": 0.15} for d in dates},
        "US_SP500": {d: {"wk_top_div_deg": 0.72 if d == last_d else 0.0} for d in dates},
        "Gold": {d: {"wk_top_div_deg": 0.0} for d in dates},
    }
    breadth_by_date = {
        d: {
            "n_sectors": 26.0,
            "pct_wk_bot_div": 0.20 if d == last_d else 0.05,
            "pct_wk_top_div": 0.25 if d == last_d else 0.05,
            "pct_wk_above_zg": 0.30,
            "pct_wk_below_zd": 0.20,
            "net_wk_zs_breadth": 0.10,
        }
        for d in dates
    }
    left_holdings = [
        {
            "code": "000991.SH",
            "name": "全指医药",
            "etf_code": "159938.SZ",
            "etf_name": "医药卫生ETF",
            "weight": 0.60,
            "wk_bot_div_deg": 0.52,
        }
    ]
    chan_event_details = {
        "A_Hybrid_v3": {
            "latest_date": last_d,
            "positions": [
                {
                    "code": "399967.SZ",
                    "name": "中证军工",
                    "etf_code": "512660.SH",
                    "etf_name": "军工ETF",
                    "weight": 0.3333,
                    "entry_tag": "B2",
                    "entry_date": dates[-10],
                    "entry_price": 1.10,
                    "stop_price": 1.02,
                    "close": 1.18,
                    "hold_days": 10,
                    "stage": "100%",
                    "next_action": "HOLD",
                }
            ],
            "new_entries": [],
            "idle_weight": 0.6667,
        },
        "A_PureChan_S6": {
            "latest_date": last_d,
            "positions": [
                {
                    "code": "399967.SZ",
                    "name": "中证军工",
                    "etf_code": "512660.SH",
                    "etf_name": "军工ETF",
                    "weight": 0.3333,
                    "entry_tag": "B2",
                    "entry_date": dates[-10],
                    "entry_price": 1.10,
                    "stop_price": 1.02,
                    "close": 1.18,
                    "hold_days": 10,
                    "stage": "100%",
                    "next_action": "HOLD",
                }
            ],
            "new_entries": [],
            "idle_weight": 0.6667,
        },
        "A_PureChan_B2R": {
            "latest_date": last_d,
            "positions": [
                {
                    "code": "399967.SZ",
                    "name": "中证军工",
                    "etf_code": "512660.SH",
                    "etf_name": "军工ETF",
                    "weight": 0.3333,
                    "entry_tag": "B2",
                    "entry_date": dates[-10],
                    "entry_price": 1.10,
                    "stop_price": 1.15,
                    "close": 1.22,
                    "hold_days": 10,
                    "stage": "100%",
                    "next_action": "HOLD",
                }
            ],
            "new_entries": [],
            "idle_weight": 0.6667,
            "trade_events": [
                {
                    "signal_date": dates[-11],
                    "exec_date": dates[-10],
                    "code": "399967.SZ",
                    "name": "中证军工",
                    "etf_code": "512660.SH",
                    "etf_name": "军工ETF",
                    "side": "buy",
                    "prev_weight": 0.0,
                    "target_weight": 0.3333,
                    "delta_weight": 0.3333,
                    "reason": "[B2] 周+日大底共振买入 (结构止损 1.02)",
                }
            ],
        },
    }

    r_b7c = step_aw_paper_account(
        "aw_global_chan_b7",
        db_path=db_path,
        start_date=dates[75],
        up_to_date=last_d,
        preloaded_nav_maps=nav_maps,
        preloaded_macro_sigs=macro_sigs,
        preloaded_dual_left_holdings=left_holdings,
        preloaded_breadth_by_date=breadth_by_date,
        preloaded_chan_event_details=chan_event_details,
    )
    r_a6c = step_aw_paper_account(
        "aw_domestic_chan_a6",
        db_path=db_path,
        start_date=dates[75],
        up_to_date=last_d,
        preloaded_nav_maps=nav_maps,
        preloaded_macro_sigs=macro_sigs,
        preloaded_dual_left_holdings=left_holdings,
        preloaded_breadth_by_date=breadth_by_date,
        preloaded_chan_event_details=chan_event_details,
    )
    r_pc = step_aw_paper_account(
        "aw_pure_chan_dual_div",
        db_path=db_path,
        start_date=dates[75],
        up_to_date=last_d,
        preloaded_nav_maps=nav_maps,
        preloaded_macro_sigs=macro_sigs,
        preloaded_dual_left_holdings=left_holdings,
        preloaded_breadth_by_date=breadth_by_date,
        preloaded_chan_event_details=chan_event_details,
    )
    r_b2r = step_aw_paper_account(
        "aw_pure_chan_b2_ratchet",
        db_path=db_path,
        start_date=dates[75],
        up_to_date=last_d,
        preloaded_nav_maps=nav_maps,
        preloaded_macro_sigs=macro_sigs,
        preloaded_dual_left_holdings=left_holdings,
        preloaded_breadth_by_date=breadth_by_date,
        preloaded_chan_event_details=chan_event_details,
    )
    assert r_b7c["days_processed"] == 55
    assert r_a6c["days_processed"] == 55
    assert r_pc["days_processed"] == 55
    assert r_b2r["days_processed"] == 55

    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS stock_info (code TEXT PRIMARY KEY, name TEXT, industry TEXT, area TEXT);
            CREATE TABLE IF NOT EXISTS kline_data (
                code TEXT, kl_type TEXT, date TEXT, timestamp TEXT,
                open REAL, high REAL, low REAL, close REAL, volume REAL, amount REAL
            );
            """
        )

    dash = build_aw_paper_dashboard(account_id="aw_global_chan_b7", db_path=db_path)
    assert dash["available"] is True
    plan = dash["pending_plan"]
    assert plan is not None
    sp_act = next(a for a in plan["actions"] if a["sleeve"] == "US_SP500")
    assert sp_act["wk_top_div_deg"] == pytest.approx(0.72)
    assert sp_act["wk_top_triggered"] is True
    assert sum(plan["target_weights"].values()) == pytest.approx(1.0, abs=1e-4)

    # Direction 5 Breadth Thermometer snapshot verified (`1.5 * 0.20 = 0.30` adaptive left weight; `0.25 >= 0.20` triggered)
    cb = dash["chan_breadth"]
    assert cb is not None
    assert cb["adaptive_left_weight"] == pytest.approx(0.30)
    assert cb["top_breadth_triggered"] is True
    assert cb["zs_below_triggered"] is False
    assert plan["dual_left_holdings"][0]["chart_url"].startswith("/chart?")

    # Look-through includes both the left-side WkBotDiv ETF and the B2 resonance event ETF, summing cleanly to ~1.0
    lt_codes = {r["etf_code"] for r in dash["lookthrough_etfs"]}
    assert "159938.SZ" in lt_codes
    assert "512660.SH" in lt_codes
    assert plan["chan_event"]["positions"][0]["chart_url"].startswith("/chart?")
    assert sum(r["weight"] for r in dash["lookthrough_etfs"]) == pytest.approx(1.0, abs=0.02)

    # Pure-Chan standalone accounts (`B12_S6` & `B2_SubTopRatchet`) show held B2 ETF + ratcheted stop + idle 10Y Treasury
    dash_pc = build_aw_paper_dashboard(account_id="aw_pure_chan_dual_div", db_path=db_path)
    assert dash_pc["available"] is True
    pc_codes = {r["etf_code"] for r in dash_pc["lookthrough_etfs"]}
    assert "512660.SH" in pc_codes and "511260.SH" in pc_codes
    assert sum(r["weight"] for r in dash_pc["lookthrough_etfs"]) == pytest.approx(1.0, abs=0.01)

    dash_b2r = build_aw_paper_dashboard(account_id="aw_pure_chan_b2_ratchet", db_path=db_path)
    assert dash_b2r["available"] is True
    b2r_codes = {r["etf_code"] for r in dash_b2r["lookthrough_etfs"]}
    assert "512660.SH" in b2r_codes and "511260.SH" in b2r_codes
    assert any("追踪止损 1.15" in r["underlying_name"] for r in dash_b2r["lookthrough_etfs"])
    assert sum(r["weight"] for r in dash_b2r["lookthrough_etfs"]) == pytest.approx(1.0, abs=0.01)
    assert len(dash_b2r["recent_rebalances"]) == 1
    assert dash_b2r["recent_rebalances"][0]["etf_code"] == "512660.SH"
    assert "大底共振买入" in dash_b2r["recent_rebalances"][0]["reason"]
    assert "code=399967.SZ" in dash_b2r["recent_rebalances"][0]["chart_url"]

    from scripts.run_daily_allweather_sync import build_daily_order_sheet_markdown

    md = build_daily_order_sheet_markdown(db_path=db_path, account_id="aw_global_chan_b7", capital=800_000.0)
    assert "周顶背离切债" in md
    assert "26 行业横截面缠论结构宽度温度计" in md
    assert "159938.SZ" in md
    assert "左侧周线底背离" in md
