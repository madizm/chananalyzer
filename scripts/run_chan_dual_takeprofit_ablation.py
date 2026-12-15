"""9-Year Strictly Causal Take-Profit / Trailing-Stop Ablation for Dual-Level Chan Divergence Strategies.

Tests 6 orthogonal profit-protection / trailing take-profit mechanisms on BOTH live Pure-Chan Top-3 sleeves
(with `Bond_10Y` idle parking, strict zero look-ahead `T close -> T+1 open`, zero leverage `sum(w)<=1.0`):
  - Family A: `Chan_B12_Staged_S6_Top3_Bond10Y` (`+12.41% / MDD -25.70% / Sh +0.701 / Calmar 0.483`)
  - Family B: `Chan_B2_WkTop_S1_Top3_Bond10Y`   (`+11.33% / MDD -29.77% / Sh +0.665 / Calmar 0.380`)

Mechanisms tested against `T0_Baseline` (with paired block bootstrap `P(Sh>Base)` & `P(MDD<Base)` + H1/H2):
  1. `T1_Breakeven`       (+8% / +12% MFE -> raise stop floor to entry price)
  2. `T2_StructRatchet`   (+8% MFE -> monotonically ratchet stop up with causal 10D structural low, 0% / -3% buf)
  3. `T3_Chandelier`      (+8% MFE -> peak_close - 2.5*ATR20 / 3.0*ATR20)
  4. `T4_MA20_Trail`      (+8% / +12% MFE -> exit if close < MA20)
  5. `T5_PeakDD`          (+10% MFE -> exit on -10% / -12% pullback from peak_close)
  6. `T6_SubTopRatchet`   (Pure Chan: once daily top divergence >= 0.35 fires, ratchet stop to max(entry, struct_low))

Part 3 also tests whether the top trailing candidates improve `B7+ v3` (`+1.943`) and `A6+ v3` (`+1.772`)!
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from Debug.chan_breadth import (
    build_breadth_adaptive_dual_nav,
    compute_cross_sectional_chan_breadth,
    make_breadth_enhanced_allweather_fn,
)
from Debug.chan_dual_level_div import (
    DualDivConfig,
    build_weekly_daily_dual_bars,
    run_dual_level_portfolio_rotation,
)
from Debug.chan_macro_structure import compute_causal_weekly_and_dayseg_signals
from Debug.chan_nested_allweather import (
    build_nested_wk_bot_div_matrices,
    make_chan_top_div_allweather_fn,
    run_5tranche_contrarian_sleeve,
)
from Debug.chan_risk_control import (
    paired_block_bootstrap_risk_test,
    run_5tranche_chan_risk_backtest,
)
from Debug.cross_asset_allocation import (
    align_sleeve_nav_series,
    load_etf_daily_bars_by_codes,
    make_trend_protected_risk_parity_fn,
    precompute_sleeve_signals,
    simulate_causal_multi_asset_portfolio,
)
from Debug.etf_rotation import (
    CURATED_SECTOR_POOL,
    DailyBar,
    build_score_matrix,
    load_tracked_index_daily_bars,
)

OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "chan_dual_level_div"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EVAL_START = "2018-03-15"
EVAL_END = "2026-12-11"


def _nav_to_bars(dates: Sequence[str], nav: Sequence[float]) -> List[DailyBar]:
    return [
        DailyBar(date=d, open=float(v), high=float(v), low=float(v), close=float(v))
        for d, v in zip(dates, nav)
    ]


def main() -> None:
    t0 = time.time()
    print("=" * 114, flush=True)
    print("9年止盈与移动止损全量消融实证 (周线×日线 Top3 + 国债闲置停泊) — 挑战现役 B12_S6 / B2_S1 & B7+/A6+ v3", flush=True)
    print("=" * 114, flush=True)

    all_idx, _ = load_tracked_index_daily_bars(codes=None, db_path=DEFAULT_DB_PATH)
    cur_sec = {c: all_idx[c] for c in CURATED_SECTOR_POOL if c in all_idx}
    bench = all_idx["000300.SH"]
    eval_dates = sorted(b.date for b in bench if EVAL_START <= b.date <= EVAL_END)

    cb = load_etf_daily_bars_by_codes(["513500.SH", "518880.SH", "511260.SH", "511880.SH"], db_path=DEFAULT_DB_PATH)
    bond_map = {b.date: float(b.close) for b in cb["511260.SH"]}

    sec_sigs = {c: compute_causal_weekly_and_dayseg_signals(bl) for c, bl in cur_sec.items()}
    sec_dual = {c: build_weekly_daily_dual_bars(bl, sec_sigs[c]) for c, bl in cur_sec.items()}
    sp500_sigs = compute_causal_weekly_and_dayseg_signals(cb["513500.SH"])
    gold_sigs = compute_causal_weekly_and_dayseg_signals(cb["518880.SH"])
    breadth = compute_cross_sectional_chan_breadth(sec_sigs, div_thr=0.35, min_active_sectors=20)
    print(f"完成 26 行业 + 跨资产 9年因果缠论与 MA20/ATR20 预计算 ({time.time() - t0:.1f}s)", flush=True)

    base_b12_s6 = DualDivConfig(
        entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="staged_50_100",
        stop_mode="struct_low_and_time", stop_buffer=0.03, max_hold_days=60,
        one_way_cost=0.00045, enforce_t1=True,
    )
    base_b2_s1 = DualDivConfig(
        entry_mode="B2_only", big_trend_def="bi_up", exit_mode="big_top",
        stop_mode="struct_low", stop_buffer=0.0,
        one_way_cost=0.00045, enforce_t1=True,
    )

    trail_variants: List[Tuple[str, Dict[str, Any]]] = [
        ("T0_Baseline_NoTrail", {"trail_mode": "none"}),
        ("T1a_Breakeven_8pct", {"trail_mode": "breakeven", "trail_activate_gain": 0.08}),
        ("T1b_Breakeven_12pct", {"trail_mode": "breakeven", "trail_activate_gain": 0.12}),
        ("T2a_StructRatchet_8pct_0b", {"trail_mode": "struct_ratchet", "trail_activate_gain": 0.08, "trail_buffer": 0.0}),
        ("T2b_StructRatchet_8pct_3b", {"trail_mode": "struct_ratchet", "trail_activate_gain": 0.08, "trail_buffer": 0.03}),
        ("T2c_StructRatchet_12pct_3b", {"trail_mode": "struct_ratchet", "trail_activate_gain": 0.12, "trail_buffer": 0.03}),
        ("T3a_Chandelier_2.5ATR", {"trail_mode": "chandelier", "trail_activate_gain": 0.08, "trail_atr_mult": 2.5}),
        ("T3b_Chandelier_3.0ATR", {"trail_mode": "chandelier", "trail_activate_gain": 0.08, "trail_atr_mult": 3.0}),
        ("T4a_MA20_Trail_8pct", {"trail_mode": "ma20", "trail_activate_gain": 0.08}),
        ("T4b_MA20_Trail_12pct", {"trail_mode": "ma20", "trail_activate_gain": 0.12}),
        ("T5a_PeakDD_10pct", {"trail_mode": "peak_dd", "trail_activate_gain": 0.10, "trail_dd_pct": 0.10}),
        ("T5b_PeakDD_12pct", {"trail_mode": "peak_dd", "trail_activate_gain": 0.12, "trail_dd_pct": 0.12}),
        ("T6a_SubTopRatchet_0b", {"trail_mode": "sub_top_ratchet", "trail_buffer": 0.0}),
        ("T6b_SubTopRatchet_3b", {"trail_mode": "sub_top_ratchet", "trail_buffer": 0.03}),
    ]

    all_rows: List[Dict[str, Any]] = []
    res_store: Dict[str, Dict[str, Any]] = {}

    for fam_name, base_cfg in (("B12_Staged_S6", base_b12_s6), ("B2_WkTop_S1", base_b2_s1)):
        print(f"\n--- FAMILY {fam_name} (Top3 + 10Y国债闲置停泊, 9年全周期) ---", flush=True)
        base_r = None
        for tname, kw in trail_variants:
            cfg = replace(base_cfg, **kw)
            r = run_dual_level_portfolio_rotation(
                sec_dual, cfg, max_positions=3, start_ts=EVAL_START, safe_close_by_ts=bond_map, bars_per_day=1
            )
            key = f"{fam_name}__{tname}"
            res_store[key] = r
            if base_r is None:
                base_r = r["daily_returns"]
                bt = {}
            else:
                bt = paired_block_bootstrap_risk_test(r["daily_returns"], base_r, block_size=5, n_boot=1000)

            row = {
                "family": fam_name,
                "trail_variant": tname,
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
                "p_sh_gt_static": r["p_sh_gt_static"],
                "p_sh_gt_base": bt.get("prob_beat_sharpe"),
                "p_mdd_gt_base": bt.get("prob_shallower_mdd"),
            }
            all_rows.append(row)
            vs_b = f"P(>Base)={bt['prob_beat_sharpe']:.1%}(MDD {bt['prob_shallower_mdd']:.0%})" if bt else "BASE"
            print(
                f"  [{tname:<27}] ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
                f"cal={r['calmar']:.3f} exp={r['avg_exposure']:4.0%} tr={r['n_trades']:3d}(st={r['n_stops']:3d}/tl={r.get('n_trails',0):3d}) "
                f"H1/H2={r['h1_sharpe']:+.2f}/{r['h2_sharpe']:+.2f} | {vs_b}",
                flush=True,
            )

    df_tp = pd.DataFrame(all_rows)
    df_tp.to_csv(OUT_DIR / "E1_takeprofit_trailing_ablation_9y.csv", index=False)

    # ==================== PART 2: Test Top B2_WkTop_S1 Trailing Candidates inside B7+ v3 & A6+ v3 ====================
    print("\n--- PART 2: 最优追踪止盈 B2 子仓接入全天候 vs 现役 B7+ v3 (+1.943) & A6+ v3 (+1.772) ---", flush=True)
    b2_df = df_tp[(df_tp["family"] == "B2_WkTop_S1") & (df_tp["trail_variant"] != "T0_Baseline_NoTrail")].copy()
    top_b2_vars = list(b2_df.sort_values("sharpe", ascending=False)["trail_variant"].head(4))

    _, sc_mm, ab_mm, v_mm = build_score_matrix(cur_sec, strategy_type="multi_mom", abs_ma_days=20)
    mm_5t = run_5tranche_chan_risk_backtest(
        bars_by_code=cur_sec, scores_by_date=sc_mm, abs_ok_by_date=ab_mm, vols_by_date=v_mm,
        benchmark_bars=bench, eval_dates=eval_dates,
    )
    mm_map = dict(zip(mm_5t["common_dates"], np.concatenate([[1.0], np.cumprod(1.0 + mm_5t["daily_returns"])])))
    sc_b, ab_b, v_b = build_nested_wk_bot_div_matrices(cur_sec, sec_sigs, nest_mode="raw", wk_div_thr=0.35)
    bot_5t = run_5tranche_contrarian_sleeve(
        bars_by_code=cur_sec, scores_by_date=sc_b, abs_ok_by_date=ab_b, vols_by_date=v_b,
        benchmark_bars=bench, eval_dates=eval_dates, rebalance_freq_days=10,
    )
    bot_map = dict(zip(bot_5t["common_dates"], bot_5t["nav"]))

    cd = sorted(set(mm_map) & set(bot_map) & set(breadth) & set(res_store["B2_WkTop_S1__T0_Baseline_NoTrail"]["dates"]))
    mm_al = np.array([mm_map[d] for d in cd], dtype=np.float64)
    bot_al = np.array([bot_map[d] for d in cd], dtype=np.float64)
    adapt_nav, adapt_r, _ = build_breadth_adaptive_dual_nav(
        common_dates=cd, mm_nav=mm_al / mm_al[0], bot_nav=bot_al / bot_al[0], breadth_by_date=breadth,
        scale_mult=1.5, max_left_weight=0.40, min_left_weight=0.0, one_way_cost=0.00045,
    )

    test_b2_keys = ["T0_Baseline_NoTrail"] + top_b2_vars
    full_navs: Dict[str, Dict[str, float]] = {
        "US_SP500": {b.date: float(b.close) for b in cb["513500.SH"]},
        "Gold": {b.date: float(b.close) for b in cb["518880.SH"]},
        "Bond_10Y": {b.date: float(b.close) for b in cb["511260.SH"]},
        "Cash_MMF": {b.date: float(b.close) for b in cb["511880.SH"]},
    }
    a_sigs: Dict[str, Dict[str, Dict[str, float]]] = {}
    for tv in test_b2_keys:
        r_b2 = res_store[f"B2_WkTop_S1__{tv}"]
        b2_mp = dict(zip(r_b2["dates"], r_b2["daily_nav"]))
        b2_al = np.array([b2_mp[d] for d in cd], dtype=np.float64)
        b2_r = np.diff(b2_al) / b2_al[:-1]
        hr = 0.75 * adapt_r + 0.25 * b2_r
        hn = np.concatenate([[1.0], np.cumprod(1.0 + hr)])
        skey = f"A_V3_{tv}"
        full_navs[skey] = {d: float(hn[i]) for i, d in enumerate(cd)}
        a_sigs[skey] = compute_causal_weekly_and_dayseg_signals(_nav_to_bars(cd, hn))

    common_d, aligned = align_sleeve_nav_series(full_navs, start_date=cd[0], end_date=EVAL_END)
    rf = np.diff(aligned["Cash_MMF"]) / aligned["Cash_MMF"][:-1]
    vol60, tr60, _ = precompute_sleeve_signals(full_navs, vol_window=60, trend_ma_days=60)

    aw_rows: List[Dict[str, Any]] = []
    for fam, inc_us in (("B7_Global", True), ("A6_Domestic", False)):
        ref_r = None
        for tv in test_b2_keys:
            skey = f"A_V3_{tv}"
            off = [skey, "US_SP500", "Gold"] if inc_us else [skey, "Gold"]
            cap = 0.40 if inc_us else 0.45
            base = make_trend_protected_risk_parity_fn(
                offensive_sleeves=off, safe_haven_sleeve="Bond_10Y",
                full_vol_series=vol60, full_trend_ok=tr60, max_safe_base_weight=cap,
            )
            sm = {skey: a_sigs[skey], "Gold": gold_sigs}
            if inc_us:
                sm["US_SP500"] = sp500_sigs
            wk = make_chan_top_div_allweather_fn(
                base_weight_fn=base, offensive_sleeves=off, safe_haven_sleeve="Bond_10Y",
                macro_sigs_by_sleeve=sm, wk_top_thr=0.55, trim_frac=0.40,
            )
            fn = make_breadth_enhanced_allweather_fn(
                base_weight_fn=wk, a_share_sleeve=skey, safe_haven_sleeve="Bond_10Y",
                breadth_by_date=breadth, top_breadth_thr=0.20, trim_frac=0.40,
                zs_below_thr=0.50, zs_trim_frac=0.35,
            )
            r = simulate_causal_multi_asset_portfolio(dates=common_d, sleeve_navs=aligned, weight_schedule_fn=fn, rebalance_freq_days=10, one_way_cost=0.00045)
            r3x = simulate_causal_multi_asset_portfolio(dates=common_d, sleeve_navs=aligned, weight_schedule_fn=fn, rebalance_freq_days=10, one_way_cost=0.00115)
            ex_r = r["daily_returns"] - rf
            ex_sh = float((np.mean(ex_r) / max(np.std(ex_r, ddof=1), 1e-12)) * math.sqrt(252.0))
            if ref_r is None:
                ref_r = r["daily_returns"]
                bt = {}
            else:
                bt = paired_block_bootstrap_risk_test(r["daily_returns"], ref_r, block_size=5, n_boot=1000)
            aw_rows.append({
                "family": fam,
                "trail_variant": tv,
                "ann_return": r["ann_return"],
                "max_drawdown": r["max_drawdown"],
                "sharpe": r["sharpe"],
                "excess_sharpe": round(ex_sh, 3),
                "calmar": r["calmar"],
                "h1_sharpe": r["h1_sharpe"],
                "h2_sharpe": r["h2_sharpe"],
                "cost3x_ann": r3x["ann_return"],
                "p_sh_gt_v3": bt.get("prob_beat_sharpe"),
                "p_mdd_gt_v3": bt.get("prob_shallower_mdd"),
            })
            ps = f"P(>v3)={bt['prob_beat_sharpe']:.1%}(MDD {bt['prob_shallower_mdd']:.0%})" if bt else "LIVE_V3"
            print(
                f"  [{fam:<11} {tv:<26}] ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
                f"exSh={ex_sh:+.3f} cal={r['calmar']:.2f} H1/H2={r['h1_sharpe']:+.2f}/{r['h2_sharpe']:+.2f} "
                f"3x={r3x['ann_return']:+5.2%} | {ps}",
                flush=True,
            )

    pd.DataFrame(aw_rows).to_csv(OUT_DIR / "E2_takeprofit_allweather_battle_9y.csv", index=False)
    print(f"\n止盈/追踪止损消融实证全部完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
