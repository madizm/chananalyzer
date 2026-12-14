"""9-Year Upgrade Battle: Dual-Level Divergence + Buy-Point Falsification Stop
vs Live Direction-5 Champions (`A_Adapt_5T`, `B7+ v2`, `A6+ v2`).

Strictly causal (T close -> T+1 open, zero leverage sum(w)<=1.0, exact ETF costs + 3x stress):
  Part 1: Pure-Chan Event-Driven Top-K Sensitivity (`Top3 / Top4 / Top5`, `Cash0` vs `Bond_10Y` idle parking)
  Part 2: A-Share Breadth-Adaptive Dual-Engine Upgrade Battle vs `Pure MultiMom` & Live `A_Adapt_5T`
  Part 3: Cross-Asset All-Weather Battle vs Live `B7+ v2` & `A6+ v2` (including 100% Pure-Chan A-share sleeve!)
"""
from __future__ import annotations

import math
import sys
import time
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


def _metrics(nav: np.ndarray, rets: np.ndarray) -> Dict[str, float]:
    yrs = max(len(nav) / 252.0, 1e-4)
    ann = float(nav[-1] ** (1.0 / yrs) - 1.0)
    mdd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0))
    sh = float((np.mean(rets) / max(np.std(rets, ddof=1), 1e-12)) * math.sqrt(252.0))
    cal = ann / max(abs(mdd), 1e-6)
    mid = len(rets) // 2
    h1 = float((np.mean(rets[:mid]) / max(np.std(rets[:mid], ddof=1), 1e-12)) * math.sqrt(252.0))
    h2 = float((np.mean(rets[mid:]) / max(np.std(rets[mid:], ddof=1), 1e-12)) * math.sqrt(252.0))
    return {"ann": ann, "mdd": mdd, "sh": sh, "cal": cal, "h1": h1, "h2": h2}


def main() -> None:
    t0 = time.time()
    print("=" * 112, flush=True)
    print("9年正面升级擂台：纯缠论双级别证伪止损 (Bond停泊/TopK稳定性) × 宽度自适应双擎 × 全天候 B7+/A6+ v2", flush=True)
    print("=" * 112, flush=True)

    all_idx, _ = load_tracked_index_daily_bars(codes=None, db_path=DEFAULT_DB_PATH)
    cur_sec = {c: all_idx[c] for c in CURATED_SECTOR_POOL if c in all_idx}
    bench = all_idx["000300.SH"]
    eval_dates = sorted(b.date for b in bench if EVAL_START <= b.date <= EVAL_END)

    cb = load_etf_daily_bars_by_codes(["513500.SH", "518880.SH", "511260.SH", "511880.SH"], db_path=DEFAULT_DB_PATH)
    bond_map = {b.date: float(b.close) for b in cb["511260.SH"]}

    # Precompute causal weekly/daily Chan signals for 26 sectors + SP500 + Gold
    sec_sigs = {c: compute_causal_weekly_and_dayseg_signals(bl) for c, bl in cur_sec.items()}
    sec_dual = {c: build_weekly_daily_dual_bars(bl, sec_sigs[c]) for c, bl in cur_sec.items()}
    sp500_sigs = compute_causal_weekly_and_dayseg_signals(cb["513500.SH"])
    gold_sigs = compute_causal_weekly_and_dayseg_signals(cb["518880.SH"])
    breadth = compute_cross_sectional_chan_breadth(sec_sigs, div_thr=0.35, min_active_sectors=20)
    print(f"完成 26 行业 + 跨资产 9 年因果缠论与宽度预计算 ({time.time() - t0:.1f}s)", flush=True)

    # ==================== PART 1: Pure-Chan Standalone Top-K & Bond10Y Sensitivity ====================
    print("\n--- PART 1: 纯 100% 缠论事件驱动组合 — Top-K 稳定性 & 10年国债闲置停泊 ---", flush=True)
    cfg_b12_s6 = DualDivConfig(
        entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="staged_50_100",
        stop_mode="struct_low_and_time", stop_buffer=0.03, max_hold_days=60,
        one_way_cost=0.00045, enforce_t1=True,
    )
    cfg_b2_s1 = DualDivConfig(
        entry_mode="B2_only", big_trend_def="bi_up", exit_mode="big_top",
        stop_mode="struct_low", stop_buffer=0.0,
        one_way_cost=0.00045, enforce_t1=True,
    )
    cfg_b12_s2 = DualDivConfig(
        entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="sub_top",
        stop_mode="struct_low", stop_buffer=0.03,
        one_way_cost=0.00045, enforce_t1=True,
    )

    p1_specs = [
        ("Chan_B12_Staged_S6_Top3_Cash0", cfg_b12_s6, 3, None),
        ("Chan_B12_Staged_S6_Top3_Bond10Y", cfg_b12_s6, 3, bond_map),
        ("Chan_B12_Staged_S6_Top4_Cash0", cfg_b12_s6, 4, None),
        ("Chan_B12_Staged_S6_Top4_Bond10Y", cfg_b12_s6, 4, bond_map),
        ("Chan_B12_Staged_S6_Top5_Cash0", cfg_b12_s6, 5, None),
        ("Chan_B12_Staged_S6_Top5_Bond10Y", cfg_b12_s6, 5, bond_map),
        ("Chan_B2_WkTop_S1_Top3_Cash0", cfg_b2_s1, 3, None),
        ("Chan_B2_WkTop_S1_Top3_Bond10Y", cfg_b2_s1, 3, bond_map),
        ("Chan_B2_WkTop_S1_Top4_Bond10Y", cfg_b2_s1, 4, bond_map),
        ("Chan_B12_DayTop_S2_Top3_Bond10Y", cfg_b12_s2, 3, bond_map),
    ]
    p1_rows: List[Dict[str, Any]] = []
    p1_res: Dict[str, Dict[str, Any]] = {}
    for name, cfg, k, safe in p1_specs:
        r = run_dual_level_portfolio_rotation(sec_dual, cfg, max_positions=k, start_ts=EVAL_START, safe_close_by_ts=safe, bars_per_day=1)
        p1_res[name] = r
        p1_rows.append({
            "strategy": name,
            "max_pos": k,
            "idle": "Bond10Y" if safe else "Cash0",
            "ann_return": r["ann_return"],
            "max_drawdown": r["max_drawdown"],
            "sharpe": r["sharpe"],
            "calmar": r["calmar"],
            "avg_exposure": r["avg_exposure"],
            "n_trades": r["n_trades"],
            "n_stops": r["n_stops"],
            "h1_sharpe": r["h1_sharpe"],
            "h2_sharpe": r["h2_sharpe"],
            "diff_ann_vs_static": r["diff_ann_vs_static"],
            "diff_mdd_vs_static": r["diff_mdd_vs_static"],
            "p_sh_gt_static": r["p_sh_gt_static"],
        })
        print(
            f"  [{name:<33}] ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
            f"cal={r['calmar']:.3f} exp={r['avg_exposure']:4.0%} tr={r['n_trades']:3d}(st={r['n_stops']:3d}) "
            f"H1/H2={r['h1_sharpe']:+.2f}/{r['h2_sharpe']:+.2f} | vsStatic(ΔAnn={r['diff_ann_vs_static']:+5.2%}, P={r['p_sh_gt_static']:.1%})",
            flush=True,
        )
    pd.DataFrame(p1_rows).to_csv(OUT_DIR / "D1_pure_chan_topk_bond_9y.csv", index=False)

    # ==================== PART 2: A-Share Breadth-Adaptive Dual-Engine Battle ====================
    print("\n--- PART 2: A股宽度自适应双擎擂台 — 挑战现役冠军 A_Adapt_5T (+14.24% / Sh +0.694) ---", flush=True)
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

    c_b12_c_map = dict(zip(p1_res["Chan_B12_Staged_S6_Top3_Cash0"]["dates"], p1_res["Chan_B12_Staged_S6_Top3_Cash0"]["daily_nav"]))
    c_b12_b_map = dict(zip(p1_res["Chan_B12_Staged_S6_Top3_Bond10Y"]["dates"], p1_res["Chan_B12_Staged_S6_Top3_Bond10Y"]["daily_nav"]))
    c_b2_b_map = dict(zip(p1_res["Chan_B2_WkTop_S1_Top3_Bond10Y"]["dates"], p1_res["Chan_B2_WkTop_S1_Top3_Bond10Y"]["daily_nav"]))
    c_b12_t4_b_map = dict(zip(p1_res["Chan_B12_Staged_S6_Top4_Bond10Y"]["dates"], p1_res["Chan_B12_Staged_S6_Top4_Bond10Y"]["daily_nav"]))

    cd = sorted(set(mm_map) & set(bot_map) & set(c_b12_c_map) & set(c_b12_b_map) & set(c_b2_b_map) & set(breadth))
    mm_al = np.array([mm_map[d] for d in cd], dtype=np.float64)
    mm_al = mm_al / mm_al[0]
    mm_r = np.diff(mm_al) / mm_al[:-1]

    bot_al = np.array([bot_map[d] for d in cd], dtype=np.float64)
    bot_al = bot_al / bot_al[0]

    def _al(mp: Dict[str, float]) -> np.ndarray:
        a = np.array([mp[d] for d in cd], dtype=np.float64)
        return a / a[0]

    b12_c_al = _al(c_b12_c_map)
    b12_b_al = _al(c_b12_b_map)
    b2_b_al = _al(c_b2_b_map)
    b12_t4_b_al = _al(c_b12_t4_b_map)

    # Live champion A_Adapt_5T
    live_nav, live_r, live_wl = build_breadth_adaptive_dual_nav(
        common_dates=cd, mm_nav=mm_al, bot_nav=bot_al, breadth_by_date=breadth,
        scale_mult=1.5, max_left_weight=0.40, min_left_weight=0.0, one_way_cost=0.00045,
    )

    # Candidates
    cands_p2: List[Tuple[str, np.ndarray, np.ndarray, float]] = [
        ("A0_Pure_MultiMom_5T", mm_al, mm_r, 0.0),
        ("A1_LiveChamp_A_Adapt_5T", live_nav, live_r, float(np.mean(live_wl))),
        ("A2_PureChan_B12_S6_Top3_Bond", b12_b_al, np.diff(b12_b_al) / b12_b_al[:-1], 1.0),
        ("A3_PureChan_B12_S6_Top4_Bond", b12_t4_b_al, np.diff(b12_t4_b_al) / b12_t4_b_al[:-1], 1.0),
    ]

    # Breadth-adaptive swaps & floors & 3-wing hybrids
    for cname, left_nav, sc, min_w, max_w in (
        ("U1_Adapt_B12S6Cash_0_40", b12_c_al, 1.5, 0.0, 0.40),
        ("U2_Adapt_B12S6Bond_0_40", b12_b_al, 1.5, 0.0, 0.40),
        ("U3_Adapt_B12S6Bond_20_45", b12_b_al, 1.5, 0.20, 0.45),
        ("U4_Adapt_B12S6Bond_30_50", b12_b_al, 1.5, 0.30, 0.50),
        ("U5_Adapt_B2S1Bond_0_40", b2_b_al, 1.5, 0.0, 0.40),
        ("U6_Adapt_B2S1Bond_20_45", b2_b_al, 1.5, 0.20, 0.45),
    ):
        nv, rt, wl = build_breadth_adaptive_dual_nav(
            common_dates=cd, mm_nav=mm_al, bot_nav=left_nav, breadth_by_date=breadth,
            scale_mult=sc, max_left_weight=max_w, min_left_weight=min_w, one_way_cost=0.00045,
        )
        cands_p2.append((cname, nv, rt, float(np.mean(wl))))

    # 3-Wing Hybrid: Keep A_Adapt_5T intact + blend 25% / 35% Pure-Chan B12_S6_Bond (zero timing params!)
    b12_b_r = np.diff(b12_b_al) / b12_b_al[:-1]
    b12_t4_r = np.diff(b12_t4_b_al) / b12_t4_b_al[:-1]
    b2_b_r = np.diff(b2_b_al) / b2_b_al[:-1]
    for cname, w_chan, cr in (
        ("H1_75_Adapt5T_25_B12S6Bond", 0.25, b12_b_r),
        ("H2_65_Adapt5T_35_B12S6Bond", 0.35, b12_b_r),
        ("H3_50_Adapt5T_50_B12S6Bond", 0.50, b12_b_r),
        ("H4_70_Adapt5T_30_B12S6T4Bond", 0.30, b12_t4_r),
        ("H5_75_Adapt5T_25_B2S1Bond", 0.25, b2_b_r),
    ):
        hr = (1.0 - w_chan) * live_r + w_chan * cr
        hnav = np.concatenate([[1.0], np.cumprod(1.0 + hr)])
        cands_p2.append((cname, hnav, hr, w_chan))

    p2_rows: List[Dict[str, Any]] = []
    p2_nav_map: Dict[str, np.ndarray] = {}
    for cname, nv, rt, avg_wl in cands_p2:
        p2_nav_map[cname] = nv
        m = _metrics(nv, rt)
        corr_live = float(np.corrcoef(rt, live_r)[0, 1]) if cname != "A1_LiveChamp_A_Adapt_5T" else 1.0
        bt_mm = paired_block_bootstrap_risk_test(rt, mm_r, block_size=5, n_boot=1000) if cname != "A0_Pure_MultiMom_5T" else {}
        bt_live = paired_block_bootstrap_risk_test(rt, live_r, block_size=5, n_boot=1000) if cname != "A1_LiveChamp_A_Adapt_5T" else {}
        p2_rows.append({
            "strategy": cname,
            "ann_return": round(m["ann"], 5),
            "max_drawdown": round(m["mdd"], 5),
            "sharpe": round(m["sh"], 3),
            "calmar": round(m["cal"], 3),
            "h1_sharpe": round(m["h1"], 3),
            "h2_sharpe": round(m["h2"], 3),
            "avg_chan_w": round(avg_wl, 3),
            "corr_with_live": round(corr_live, 3),
            "p_sh_gt_mm": bt_mm.get("prob_beat_sharpe"),
            "p_sh_gt_live": bt_live.get("prob_beat_sharpe"),
            "p_mdd_gt_live": bt_live.get("prob_shallower_mdd"),
        })
        p_lv = f"P(>Live)={bt_live['prob_beat_sharpe']:.1%}(MDD {bt_live['prob_shallower_mdd']:.0%})" if bt_live else "LIVE_CHAMP"
        print(
            f"  [{cname:<29}] ann={m['ann']:+6.2%} mdd={m['mdd']:+6.2%} sh={m['sh']:+.3f} cal={m['cal']:.3f} "
            f"H1/H2={m['h1']:+.2f}/{m['h2']:+.2f} corr={corr_live:+.2f} | {p_lv}",
            flush=True,
        )
    pd.DataFrame(p2_rows).to_csv(OUT_DIR / "D2_a_share_dual_upgrade_battle_9y.csv", index=False)

    # ==================== PART 3: Cross-Asset All-Weather Battle vs Live B7+ v2 & A6+ v2 ====================
    print("\n--- PART 3: 跨资产全天候正面挑战 vs 现役 B7+ v2 & A6+ v2 ---", flush=True)
    a_sleeves = {
        "A_LiveAdapt": p2_nav_map["A1_LiveChamp_A_Adapt_5T"],
        "A_PureChan": p2_nav_map["A2_PureChan_B12_S6_Top3_Bond"],
        "A_H2_65_35": p2_nav_map["H2_65_Adapt5T_35_B12S6Bond"],
        "A_H3_50_50": p2_nav_map["H3_50_Adapt5T_50_B12S6Bond"],
        "A_U3_Adapt20_45": p2_nav_map["U3_Adapt_B12S6Bond_20_45"],
        "A_H5_B2S1": p2_nav_map["H5_75_Adapt5T_25_B2S1Bond"],
    }
    full_navs: Dict[str, Dict[str, float]] = {
        "US_SP500": {b.date: float(b.close) for b in cb["513500.SH"]},
        "Gold": {b.date: float(b.close) for b in cb["518880.SH"]},
        "Bond_10Y": {b.date: float(b.close) for b in cb["511260.SH"]},
        "Cash_MMF": {b.date: float(b.close) for b in cb["511880.SH"]},
    }
    a_sigs: Dict[str, Dict[str, Dict[str, float]]] = {}
    for k, nv in a_sleeves.items():
        full_navs[k] = {d: float(nv[i]) for i, d in enumerate(cd)}
        a_sigs[k] = compute_causal_weekly_and_dayseg_signals(_nav_to_bars(cd, nv))

    common_d, aligned = align_sleeve_nav_series(full_navs, start_date=cd[0], end_date=EVAL_END)
    rf = np.diff(aligned["Cash_MMF"]) / aligned["Cash_MMF"][:-1]
    vol60, tr60, _ = precompute_sleeve_signals(full_navs, vol_window=60, trend_ma_days=60)

    def _build_aw_v2(a_key: str, *, include_us: bool):
        off = [a_key, "US_SP500", "Gold"] if include_us else [a_key, "Gold"]
        cap = 0.40 if include_us else 0.45
        base = make_trend_protected_risk_parity_fn(
            offensive_sleeves=off, safe_haven_sleeve="Bond_10Y",
            full_vol_series=vol60, full_trend_ok=tr60, max_safe_base_weight=cap,
        )
        sigs_map = {a_key: a_sigs[a_key], "Gold": gold_sigs}
        if include_us:
            sigs_map["US_SP500"] = sp500_sigs
        wk = make_chan_top_div_allweather_fn(
            base_weight_fn=base, offensive_sleeves=off, safe_haven_sleeve="Bond_10Y",
            macro_sigs_by_sleeve=sigs_map, wk_top_thr=0.55, trim_frac=0.40,
        )
        return make_breadth_enhanced_allweather_fn(
            base_weight_fn=wk, a_share_sleeve=a_key, safe_haven_sleeve="Bond_10Y",
            breadth_by_date=breadth, top_breadth_thr=0.20, trim_frac=0.40,
            zs_below_thr=0.50, zs_trim_frac=0.35,
        )

    p3_rows: List[Dict[str, Any]] = []
    for fam, inc_us in (("B7_Global", True), ("A6_Domestic", False)):
        live_ref_r = None
        for a_key, lbl in (
            ("A_LiveAdapt", f"{fam}_LiveV2_Adapt5T"),
            ("A_PureChan", f"{fam}_PureChan_NoMultiMom"),
            ("A_H2_65_35", f"{fam}_Hybrid_65Adapt_35Chan"),
            ("A_H3_50_50", f"{fam}_Hybrid_50Adapt_50Chan"),
            ("A_U3_Adapt20_45", f"{fam}_AdaptChan_20_45"),
            ("A_H5_B2S1", f"{fam}_Hybrid_75Adapt_25B2S1"),
        ):
            fn = _build_aw_v2(a_key, include_us=inc_us)
            r = simulate_causal_multi_asset_portfolio(dates=common_d, sleeve_navs=aligned, weight_schedule_fn=fn, rebalance_freq_days=10, one_way_cost=0.00045)
            r3x = simulate_causal_multi_asset_portfolio(dates=common_d, sleeve_navs=aligned, weight_schedule_fn=fn, rebalance_freq_days=10, one_way_cost=0.00115)
            ex_r = r["daily_returns"] - rf
            ex_sh = float((np.mean(ex_r) / max(np.std(ex_r, ddof=1), 1e-12)) * math.sqrt(252.0))
            if live_ref_r is None:
                live_ref_r = r["daily_returns"]
                bt = {}
            else:
                bt = paired_block_bootstrap_risk_test(r["daily_returns"], live_ref_r, block_size=5, n_boot=1000)
            p3_rows.append({
                "family": fam,
                "strategy": lbl,
                "ann_return": r["ann_return"],
                "max_drawdown": r["max_drawdown"],
                "sharpe": r["sharpe"],
                "excess_sharpe": round(ex_sh, 3),
                "calmar": r["calmar"],
                "worst_year": r["worst_year"],
                "pos_years": f"{r['pos_years']}/{r['total_years']}",
                "h1_sharpe": r["h1_sharpe"],
                "h2_sharpe": r["h2_sharpe"],
                "cost3x_ann": r3x["ann_return"],
                "p_sh_gt_live": bt.get("prob_beat_sharpe"),
                "p_mdd_gt_live": bt.get("prob_shallower_mdd"),
            })
            ps = f"P(>LiveV2)={bt['prob_beat_sharpe']:.1%}(MDD {bt['prob_shallower_mdd']:.0%})" if bt else "LIVE_V2"
            print(
                f"  [{lbl:<32}] ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
                f"exSh={ex_sh:+.3f} cal={r['calmar']:.2f} wYr={r['worst_year']:+5.1%} H1/H2={r['h1_sharpe']:+.2f}/{r['h2_sharpe']:+.2f} "
                f"3x={r3x['ann_return']:+5.2%} | {ps}",
                flush=True,
            )
    pd.DataFrame(p3_rows).to_csv(OUT_DIR / "D3_allweather_upgrade_battle_9y.csv", index=False)
    print(f"\n升级擂台全部完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
