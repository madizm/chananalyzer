"""9-Year Orthogonal Buy/Sell Optimization Ablation for `aw_pure_chan_dual_div` (`B12_Staged_S6`).

Tests the 4 exact structural weaknesses identified by auditing `aw_pure_chan_dual_div`'s live trade ledger:
  Axis 1 (Anti-Whipsaw Re-Entry): `reentry_mode` in `{"div_reset", "new_bi"}`
  Axis 2 (Filter Fake `B1`):
    - Block `B1` during weekly top-divergence exhaustion (`b1_block_big_top_thr=0.30`)
    - Block `B1` below Weekly ZhongShu Low `ZD_W` (`b1_require_not_below_zd=True`)
    - Stricter `B1` daily divergence (`b1_sub_bot_thr=0.50`)
    - Separate tighter `0%` stop buffer for `B2` inside `B1+B2` (`b2_stop_buffer=0.0`)
  Axis 3 (Profit-Aware Time Stop): Only trigger 60D time falsification when unrealized gain <= `0%` or `+5%`
  Axis 4 (Exit Upgrade): Replace/combine `staged_50_100` with `big_top + sub_top_ratchet` (zero early half-sell!)

Evaluates every single-axis ablation AND clean multi-axis combinations over full 9Y (2018-03 ~ 2026-12)
AND 2.2Y live `/paper` window, with strict Paired Block Bootstrap directly against `B0_Live_B12_S6`!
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


def main() -> None:
    t0 = time.time()
    print("=" * 118, flush=True)
    print("aw_pure_chan_dual_div (B12_Staged_S6) 买卖点四维正交优化消融实证 (9年全周期 + 2.2年实盘窗口)", flush=True)
    print("=" * 118, flush=True)

    all_idx, _ = load_tracked_index_daily_bars(codes=None, db_path=DEFAULT_DB_PATH)
    cur_sec = {c: all_idx[c] for c in CURATED_SECTOR_POOL if c in all_idx}
    cb = load_etf_daily_bars_by_codes(["511260.SH"], db_path=DEFAULT_DB_PATH)
    bond_map = {b.date: float(b.close) for b in cb["511260.SH"]}

    sec_sigs_9y = {c: compute_causal_weekly_and_dayseg_signals(bl) for c, bl in cur_sec.items()}
    sec_dual_9y = {c: build_weekly_daily_dual_bars(bl, sec_sigs_9y[c]) for c, bl in cur_sec.items()}

    raw_d = sorted(b.date for b in all_idx["000300.SH"])
    s0_live = raw_d[max(45, len(raw_d) - 550)]
    c0_live = raw_d[max(0, len(raw_d) - 750)]
    sec_sigs_lv = {c: compute_causal_weekly_and_dayseg_signals([b for b in bl if b.date >= c0_live]) for c, bl in cur_sec.items()}
    sec_dual_lv = {c: build_weekly_daily_dual_bars([b for b in bl if b.date >= c0_live], sec_sigs_lv[c], start_date=s0_live) for c, bl in cur_sec.items()}
    print(f"完成 26 行业 9 年 + 2.2 年实盘窗口缠论结构预计算 ({time.time() - t0:.1f}s)", flush=True)

    base_cfg = DualDivConfig(
        entry_mode="B1_and_B2",
        big_trend_def="bi_up",
        exit_mode="staged_50_100",
        stop_mode="struct_low_and_time",
        stop_buffer=0.03,
        max_hold_days=60,
        one_way_cost=0.00045,
        enforce_t1=True,
    )

    specs: List[Tuple[str, str, Dict[str, Any]]] = [
        ("B0_Live_B12_Staged_S6", "BASE", {}),
        # Axis 1: Structural Re-Entry Anti-Whipsaw
        ("A1a_ReEntry_DivReset", "Axis1", {"reentry_mode": "div_reset"}),
        ("A1b_ReEntry_NewDownBi", "Axis1", {"reentry_mode": "new_bi"}),
        # Axis 2: Filter Fake B1 Entries
        ("A2a_B1_BlockWkTop30", "Axis2", {"b1_block_big_top_thr": 0.30}),
        ("A2b_B1_NotBelowZD", "Axis2", {"b1_require_not_below_zd": True}),
        ("A2c_B1_BlockTop_And_NotZD", "Axis2", {"b1_block_big_top_thr": 0.30, "b1_require_not_below_zd": True}),
        ("A2d_B1_StrictSubBot50", "Axis2", {"b1_sub_bot_thr": 0.50}),
        ("A2e_B2_TightStop0", "Axis2", {"b2_stop_buffer": 0.0}),
        # Axis 3: Profit-Aware Time Stop (don't kill winners at 60D!)
        ("A3a_TimeStop_OnlyLoss", "Axis3", {"time_stop_max_gain": 0.0}),
        ("A3b_TimeStop_GainLe5pct", "Axis3", {"time_stop_max_gain": 0.05}),
        ("A3c_NoTimeStop_OnlyLow3", "Axis3", {"stop_mode": "struct_low"}),
        # Axis 4: Exit Upgrade (replace staged half-sell with sub_top_ratchet!)
        ("A4a_ExWkTop_Ratchet0_Low3", "Axis4", {"exit_mode": "big_top", "stop_mode": "struct_low", "trail_mode": "sub_top_ratchet", "trail_buffer": 0.0}),
        ("A4b_ExWkTop_Ratchet0_Low0", "Axis4", {"exit_mode": "big_top", "stop_mode": "struct_low", "stop_buffer": 0.0, "trail_mode": "sub_top_ratchet", "trail_buffer": 0.0}),
        ("A4c_ExWkTop_Ratchet3_Low3", "Axis4", {"exit_mode": "big_top", "stop_mode": "struct_low", "trail_mode": "sub_top_ratchet", "trail_buffer": 0.03}),
        # Clean Multi-Axis Combinations
        ("C1_DivRes_B1Filter", "Combo", {"reentry_mode": "div_reset", "b1_block_big_top_thr": 0.30, "b1_require_not_below_zd": True}),
        ("C2_DivRes_B1Filt_TimeLoss", "Combo", {"reentry_mode": "div_reset", "b1_block_big_top_thr": 0.30, "b1_require_not_below_zd": True, "time_stop_max_gain": 0.0}),
        ("C3_NewBi_B1Filt_TimeLoss", "Combo", {"reentry_mode": "new_bi", "b1_block_big_top_thr": 0.30, "b1_require_not_below_zd": True, "time_stop_max_gain": 0.0}),
        ("C4_B12_Ratchet0_DivRes_Low0", "Combo", {"exit_mode": "big_top", "stop_mode": "struct_low", "stop_buffer": 0.0, "reentry_mode": "div_reset", "trail_mode": "sub_top_ratchet", "trail_buffer": 0.0}),
        ("C5_B12_Ratchet0_DivRes_B1Filt", "Combo", {"exit_mode": "big_top", "stop_mode": "struct_low", "stop_buffer": 0.0, "reentry_mode": "div_reset", "trail_mode": "sub_top_ratchet", "trail_buffer": 0.0, "b1_block_big_top_thr": 0.30, "b1_require_not_below_zd": True}),
        ("C6_B12_Ratchet0_NewBi_B1Filt", "Combo", {"exit_mode": "big_top", "stop_mode": "struct_low", "stop_buffer": 0.0, "reentry_mode": "new_bi", "trail_mode": "sub_top_ratchet", "trail_buffer": 0.0, "b1_block_big_top_thr": 0.30, "b1_require_not_below_zd": True}),
        ("C7_B12_Ratchet0_DivRes_B1Str50", "Combo", {"exit_mode": "big_top", "stop_mode": "struct_low", "stop_buffer": 0.0, "reentry_mode": "div_reset", "trail_mode": "sub_top_ratchet", "trail_buffer": 0.0, "b1_block_big_top_thr": 0.30, "b1_require_not_below_zd": True, "b1_sub_bot_thr": 0.50}),
        ("C8_B12_Ratchet0_DivRes_Low3", "Combo", {"exit_mode": "big_top", "stop_mode": "struct_low", "stop_buffer": 0.03, "b2_stop_buffer": 0.0, "reentry_mode": "div_reset", "trail_mode": "sub_top_ratchet", "trail_buffer": 0.0, "b1_block_big_top_thr": 0.30, "b1_require_not_below_zd": True}),
    ]

    rows: List[Dict[str, Any]] = []
    base_r = None
    for sname, grp, kw in specs:
        cfg = replace(base_cfg, **kw)
        r9 = run_dual_level_portfolio_rotation(
            sec_dual_9y, cfg, max_positions=3, start_ts=EVAL_START, safe_close_by_ts=bond_map, bars_per_day=1
        )
        rlv = run_dual_level_portfolio_rotation(
            sec_dual_lv, cfg, max_positions=3, start_ts=s0_live, safe_close_by_ts=bond_map, bars_per_day=1
        )
        if base_r is None:
            base_r = r9["daily_returns"]
            bt = {}
        else:
            bt = paired_block_bootstrap_risk_test(r9["daily_returns"], base_r, block_size=5, n_boot=1000)

        rows.append({
            "group": grp,
            "variant": sname,
            "ann_9y": r9["ann_return"],
            "mdd_9y": r9["max_drawdown"],
            "sh_9y": r9["sharpe"],
            "cal_9y": r9["calmar"],
            "exp_9y": r9["avg_exposure"],
            "tr_9y": r9["n_trades"],
            "st_9y": r9["n_stops"],
            "tl_9y": r9.get("n_trails", 0),
            "h1_sh": r9["h1_sharpe"],
            "h2_sh": r9["h2_sharpe"],
            "live_2y_ann": rlv["ann_return"],
            "live_2y_mdd": rlv["max_drawdown"],
            "live_2y_sh": rlv["sharpe"],
            "live_2y_tr": rlv["n_trades"],
            "p_sh_gt_static": r9["p_sh_gt_static"],
            "p_sh_gt_base": bt.get("prob_beat_sharpe"),
            "p_mdd_gt_base": bt.get("prob_shallower_mdd"),
        })
        ps = f"P(>B)={bt['prob_beat_sharpe']:.0%}(MDD {bt['prob_shallower_mdd']:.0%})" if bt else "LIVE_BASE"
        print(
            f"  [{grp:<5}] [{sname:<31}] 9Y: ann={r9['ann_return']:+6.2%} mdd={r9['max_drawdown']:+6.2%} "
            f"sh={r9['sharpe']:+.3f} cal={r9['calmar']:.3f} exp={r9['avg_exposure']:3.0%} tr={r9['n_trades']:3d}(st={r9['n_stops']:3d}) "
            f"H1/H2={r9['h1_sharpe']:+.2f}/{r9['h2_sharpe']:+.2f} | 2Y: ann={rlv['ann_return']:+6.2%} sh={rlv['sharpe']:+.2f} tr={rlv['n_trades']:3d} | {ps}",
            flush=True,
        )

    pd.DataFrame(rows).to_csv(OUT_DIR / "G1_b12_optimization_ablation_9y.csv", index=False)
    print(f"\nB12 四维买卖点优化消融完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
