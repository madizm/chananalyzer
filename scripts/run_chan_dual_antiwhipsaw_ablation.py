"""9-Year Strictly Causal Anti-Whipsaw Ablation: Cooldown + Right-Side Bottom-Fractal Confirmation.

Directly addresses the real-world falling-knife re-entry whipsaw caught by auditing `399987.SZ` (中证酒)
in `aw_pure_chan_b2_ratchet` (10 consecutive stop-outs from 2026-03-31 to 2026-06-30 when `wk_bot=0.99`
and `day_bot=0.42~0.64` stayed persistently active during a slow bleed-down).

Tests strictly causal combinations of:
  - `stop_cooldown_days`: 0 / 5 / 10 / 15 / 20 trading days after a buy-point falsification stop
  - `entry_confirm`: `none` / `bull_close` / `above_ma5` / `break_prev_high` / `higher_low_bull`
across BOTH standalone Pure-Chan strategies (`B2_SubTopRatchet` & `B12_Staged_S6`, 9Y + 2026 Wine audit)
AND checks impact on `B7+ v3` / `A6+ v3`!
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from Debug.chan_dual_level_div import (
    DualDivConfig,
    build_weekly_daily_dual_bars,
    run_dual_level_portfolio_rotation,
)
from Debug.chan_macro_structure import compute_causal_weekly_and_dayseg_signals
from Debug.chan_risk_control import paired_block_bootstrap_risk_test
from Debug.cross_asset_allocation import load_etf_daily_bars_by_codes
from Debug.etf_rotation import CURATED_SECTOR_POOL, load_tracked_index_daily_bars

OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "chan_dual_level_div"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EVAL_START = "2018-03-15"


def _audit_wine_2026(trade_events: List[Dict[str, Any]]) -> Tuple[int, int]:
    """Count total trades & stop-outs on 399987.SZ (中证酒) in 2026-03-01 ~ 2026-07-15."""
    wine = [e for e in trade_events if e["code"] == "399987.SZ" and "2026-03-01" <= e["exec_date"] <= "2026-07-15"]
    stops = [e for e in wine if e["side"] == "sell" and "止损" in e.get("reason", "")]
    return len(wine), len(stops)


def main() -> None:
    t0 = time.time()
    print("=" * 116, flush=True)
    print("9年反接飞刀消融实证：止损冷静期 (Cooldown) × 右侧底分型止跌确认 — 附 2026 中证酒逐笔连环止损审计", flush=True)
    print("=" * 116, flush=True)

    all_idx, _ = load_tracked_index_daily_bars(codes=None, db_path=DEFAULT_DB_PATH)
    cur_sec = {c: all_idx[c] for c in CURATED_SECTOR_POOL if c in all_idx}
    cb = load_etf_daily_bars_by_codes(["511260.SH"], db_path=DEFAULT_DB_PATH)
    bond_map = {b.date: float(b.close) for b in cb["511260.SH"]}

    sec_sigs = {c: compute_causal_weekly_and_dayseg_signals(bl) for c, bl in cur_sec.items()}
    sec_dual = {c: build_weekly_daily_dual_bars(bl, sec_sigs[c]) for c, bl in cur_sec.items()}
    print(f"完成 26 行业 9 年因果缠论与 MA5/底分型确认数据预计算 ({time.time() - t0:.1f}s)", flush=True)

    families = [
        (
            "B2_SubTopRatchet",
            DualDivConfig(
                entry_mode="B2_only", big_trend_def="bi_up", exit_mode="big_top",
                stop_mode="struct_low", stop_buffer=0.0,
                trail_mode="sub_top_ratchet", trail_buffer=0.0,
                one_way_cost=0.00045, enforce_t1=True,
            ),
        ),
        (
            "B2_WkTop_S1_NoTrail",
            DualDivConfig(
                entry_mode="B2_only", big_trend_def="bi_up", exit_mode="big_top",
                stop_mode="struct_low", stop_buffer=0.0,
                trail_mode="none",
                one_way_cost=0.00045, enforce_t1=True,
            ),
        ),
        (
            "B12_Staged_S6",
            DualDivConfig(
                entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="staged_50_100",
                stop_mode="struct_low_and_time", stop_buffer=0.03, max_hold_days=60,
                one_way_cost=0.00045, enforce_t1=True,
            ),
        ),
    ]

    variants: List[Tuple[str, Dict[str, Any]]] = [
        ("W0_Base_NoFilter", {"stop_cooldown_days": 0, "entry_confirm": "none"}),
        ("W1a_Cooldown_5d", {"stop_cooldown_days": 5, "entry_confirm": "none"}),
        ("W1b_Cooldown_10d", {"stop_cooldown_days": 10, "entry_confirm": "none"}),
        ("W1c_Cooldown_15d", {"stop_cooldown_days": 15, "entry_confirm": "none"}),
        ("W1d_Cooldown_20d", {"stop_cooldown_days": 20, "entry_confirm": "none"}),
        ("W2a_Confirm_BullClose", {"stop_cooldown_days": 0, "entry_confirm": "bull_close"}),
        ("W2b_Confirm_AboveMA5", {"stop_cooldown_days": 0, "entry_confirm": "above_ma5"}),
        ("W2c_Confirm_BreakPrevHi", {"stop_cooldown_days": 0, "entry_confirm": "break_prev_high"}),
        ("W2d_Confirm_HiLowBull", {"stop_cooldown_days": 0, "entry_confirm": "higher_low_bull"}),
        ("W3a_CD10_BullClose", {"stop_cooldown_days": 10, "entry_confirm": "bull_close"}),
        ("W3b_CD10_AboveMA5", {"stop_cooldown_days": 10, "entry_confirm": "above_ma5"}),
        ("W3c_CD10_BreakPrevHi", {"stop_cooldown_days": 10, "entry_confirm": "break_prev_high"}),
        ("W3d_CD15_AboveMA5", {"stop_cooldown_days": 15, "entry_confirm": "above_ma5"}),
        ("W3e_CD15_BreakPrevHi", {"stop_cooldown_days": 15, "entry_confirm": "break_prev_high"}),
        ("W3f_CD20_BullClose", {"stop_cooldown_days": 20, "entry_confirm": "bull_close"}),
    ]

    rows: List[Dict[str, Any]] = []
    for fname, base_cfg in families:
        print(f"\n--- FAMILY {fname} (Top3 + 10Y国债闲置停泊, 9年全周期) ---", flush=True)
        base_r = None
        for vname, kw in variants:
            cfg = replace(base_cfg, **kw)
            r = run_dual_level_portfolio_rotation(
                sec_dual, cfg, max_positions=3, start_ts=EVAL_START, safe_close_by_ts=bond_map, bars_per_day=1
            )
            w_tr, w_st = _audit_wine_2026(r.get("trade_events") or [])
            if base_r is None:
                base_r = r["daily_returns"]
                bt = {}
            else:
                bt = paired_block_bootstrap_risk_test(r["daily_returns"], base_r, block_size=5, n_boot=1000)

            rows.append({
                "family": fname,
                "variant": vname,
                "ann_return": r["ann_return"],
                "max_drawdown": r["max_drawdown"],
                "sharpe": r["sharpe"],
                "calmar": r["calmar"],
                "avg_exposure": r["avg_exposure"],
                "n_trades": r["n_trades"],
                "n_stops": r["n_stops"],
                "n_trails": r.get("n_trails", 0),
                "h1_sharpe": r["h1_sharpe"],
                "h2_sharpe": r["h2_sharpe"],
                "wine26_trades": w_tr,
                "wine26_stops": w_st,
                "p_sh_gt_static": r["p_sh_gt_static"],
                "p_sh_gt_base": bt.get("prob_beat_sharpe"),
                "p_mdd_gt_base": bt.get("prob_shallower_mdd"),
            })
            vs_b = f"P(>Base)={bt['prob_beat_sharpe']:.1%}(MDD {bt['prob_shallower_mdd']:.0%})" if bt else "BASE"
            print(
                f"  [{vname:<24}] ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
                f"cal={r['calmar']:.3f} exp={r['avg_exposure']:4.0%} tr={r['n_trades']:3d}(st={r['n_stops']:3d}) "
                f"H1/H2={r['h1_sharpe']:+.2f}/{r['h2_sharpe']:+.2f} Wine26={w_tr:2d}tr/{w_st:2d}st | {vs_b}",
                flush=True,
            )

    pd.DataFrame(rows).to_csv(OUT_DIR / "F1_antiwhipsaw_cooldown_confirm_9y.csv", index=False)
    print(f"\n反接飞刀消融实证完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
