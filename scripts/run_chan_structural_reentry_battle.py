"""9-Year Head-to-Head: Pure Structural Chan Re-Entry (`new_bi` / `div_reset` / `bi_flip_reset` / `max_stop_dist`)
vs Fixed Time Cooldown (`CD=15d`) on `B2_SubTopRatchet` & `B2_WkTop_S1_NoTrail` + 2.2Y Live `/paper` Wine Audit.

Directly measures:
  1. 9Y full-cycle Ann, MDD, Sharpe, Calmar, H1/H2, Bootstrap P(>Base)
  2. Average entry structural stop distance `(entry_px - stop_px) / entry_px` (testing whether cooldown widens stops!)
  3. Exact 2.2Y live `/paper` window performance & 2026 `399987.SZ` (中证酒) trade/stop counts!
"""
from __future__ import annotations

import re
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

_STOP_RE = re.compile(r"结构止损\s+([0-9.]+)")


def _avg_entry_stop_dist(events: List[Dict[str, Any]]) -> float:
    dists = []
    for ev in events:
        if ev.get("side") != "buy":
            continue
        ep = float(ev.get("exec_price") or 0.0)
        m = _STOP_RE.search(str(ev.get("reason") or ""))
        if ep > 0 and m:
            sp = float(m.group(1))
            dists.append((ep - sp) / ep)
    return float(np.mean(dists)) if dists else 0.0


def _wine_stats(events: List[Dict[str, Any]]) -> Tuple[int, int]:
    w = [e for e in events if e["code"] == "399987.SZ" and "2026-03-01" <= e["exec_date"] <= "2026-07-15"]
    st = [e for e in w if e["side"] == "sell" and "止损" in e.get("reason", "")]
    return len(w), len(st)


def main() -> None:
    t0 = time.time()
    print("=" * 120, flush=True)
    print("纯缠论结构重入 (新下跌笔 / 背离重置 / 笔反转 / 紧止损距上限) vs 固定冷静期 15D — 9年全周期 + 2026实盘窗口实证", flush=True)
    print("=" * 120, flush=True)

    all_idx, _ = load_tracked_index_daily_bars(codes=None, db_path=DEFAULT_DB_PATH)
    cur_sec = {c: all_idx[c] for c in CURATED_SECTOR_POOL if c in all_idx}
    cb = load_etf_daily_bars_by_codes(["511260.SH"], db_path=DEFAULT_DB_PATH)
    bond_map = {b.date: float(b.close) for b in cb["511260.SH"]}

    sec_sigs_9y = {c: compute_causal_weekly_and_dayseg_signals(bl) for c, bl in cur_sec.items()}
    sec_dual_9y = {c: build_weekly_daily_dual_bars(bl, sec_sigs_9y[c]) for c, bl in cur_sec.items()}

    # Live `/paper` 2.2Y window (exact parity with build_all_sleeve_context)
    raw_d = sorted(b.date for b in all_idx["000300.SH"])
    s0_live = raw_d[max(45, len(raw_d) - 550)]
    c0_live = raw_d[max(0, len(raw_d) - 750)]
    sec_sigs_lv = {c: compute_causal_weekly_and_dayseg_signals([b for b in bl if b.date >= c0_live]) for c, bl in cur_sec.items()}
    sec_dual_lv = {c: build_weekly_daily_dual_bars([b for b in bl if b.date >= c0_live], sec_sigs_lv[c], start_date=s0_live) for c, bl in cur_sec.items()}
    print(f"完成 9 年 + 2.2 年实盘窗口缠论结构预计算 ({time.time() - t0:.1f}s)", flush=True)

    base_b2r = DualDivConfig(
        entry_mode="B2_only", big_trend_def="bi_up", exit_mode="big_top",
        stop_mode="struct_low", stop_buffer=0.0,
        trail_mode="sub_top_ratchet", trail_buffer=0.0,
        one_way_cost=0.00045, enforce_t1=True,
    )
    base_b2_nt = DualDivConfig(
        entry_mode="B2_only", big_trend_def="bi_up", exit_mode="big_top",
        stop_mode="struct_low", stop_buffer=0.0,
        trail_mode="none",
        one_way_cost=0.00045, enforce_t1=True,
    )

    specs: List[Tuple[str, Dict[str, Any]]] = [
        ("R0_Base_NoGate", {}),
        ("R1_Struct_NewDownBi", {"reentry_mode": "new_bi"}),
        ("R2_Struct_DivReset", {"reentry_mode": "div_reset"}),
        ("R3_Struct_BiFlipReset", {"reentry_mode": "bi_flip_reset"}),
        ("R4_MaxStopDist_4pct", {"max_stop_dist_pct": 0.04}),
        ("R5_MaxStopDist_5pct", {"max_stop_dist_pct": 0.05}),
        ("R6_NewBi_MaxStop5pct", {"reentry_mode": "new_bi", "max_stop_dist_pct": 0.05}),
        ("R7_DivReset_MaxStop5pct", {"reentry_mode": "div_reset", "max_stop_dist_pct": 0.05}),
        ("R8_BiFlip_MaxStop5pct", {"reentry_mode": "bi_flip_reset", "max_stop_dist_pct": 0.05}),
        ("R9_Time_Cooldown15d", {"stop_cooldown_days": 15}),
        ("R10_CD15_MaxStop5pct", {"stop_cooldown_days": 15, "max_stop_dist_pct": 0.05}),
        ("R11_CD10_NewBi", {"stop_cooldown_days": 10, "reentry_mode": "new_bi"}),
    ]

    rows: List[Dict[str, Any]] = []
    for fname, bcfg in (("B2_SubTopRatchet", base_b2r), ("B2_WkTop_S1_NoTrail", base_b2_nt)):
        print(f"\n--- FAMILY {fname} (Top3 + 10Y国债, 9年全周期 + 2.2年实盘中证酒审计) ---", flush=True)
        base_r = None
        for sname, kw in specs:
            cfg = replace(bcfg, **kw)
            r9 = run_dual_level_portfolio_rotation(
                sec_dual_9y, cfg, max_positions=3, start_ts=EVAL_START, safe_close_by_ts=bond_map, bars_per_day=1
            )
            rlv = run_dual_level_portfolio_rotation(
                sec_dual_lv, cfg, max_positions=3, start_ts=s0_live, safe_close_by_ts=bond_map, bars_per_day=1
            )
            avg_sd = _avg_entry_stop_dist(r9.get("trade_events") or [])
            w_tr, w_st = _wine_stats(rlv.get("trade_events") or [])
            if base_r is None:
                base_r = r9["daily_returns"]
                bt = {}
            else:
                bt = paired_block_bootstrap_risk_test(r9["daily_returns"], base_r, block_size=5, n_boot=1000)

            rows.append({
                "family": fname,
                "variant": sname,
                "ann_9y": r9["ann_return"],
                "mdd_9y": r9["max_drawdown"],
                "sh_9y": r9["sharpe"],
                "cal_9y": r9["calmar"],
                "h1_sh": r9["h1_sharpe"],
                "h2_sh": r9["h2_sharpe"],
                "tr_9y": r9["n_trades"],
                "st_9y": r9["n_stops"],
                "avg_stop_dist": round(avg_sd, 4),
                "live_2y_ann": rlv["ann_return"],
                "live_2y_mdd": rlv["max_drawdown"],
                "live_2y_sh": rlv["sharpe"],
                "live_wine26_tr": w_tr,
                "live_wine26_st": w_st,
                "p_sh_gt_base": bt.get("prob_beat_sharpe"),
                "p_mdd_gt_base": bt.get("prob_shallower_mdd"),
            })
            ps = f"P(>B)={bt['prob_beat_sharpe']:.0%}(MDD {bt['prob_shallower_mdd']:.0%})" if bt else "BASE"
            print(
                f"  [{sname:<24}] 9Y: ann={r9['ann_return']:+6.2%} mdd={r9['max_drawdown']:+6.2%} sh={r9['sharpe']:+.3f} "
                f"cal={r9['calmar']:.3f} H1/H2={r9['h1_sharpe']:+.2f}/{r9['h2_sharpe']:+.2f} tr={r9['n_trades']:3d}(st={r9['n_stops']:3d}) "
                f"avgStopD={avg_sd:4.1%} | 2Y: sh={rlv['sharpe']:+.2f} Wine={w_tr:2d}tr/{w_st:2d}st | {ps}",
                flush=True,
            )

    pd.DataFrame(rows).to_csv(OUT_DIR / "F2_structural_reentry_vs_cooldown_9y.csv", index=False)
    print(f"\n纯结构重入 vs 固定冷静期对比完成 ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
