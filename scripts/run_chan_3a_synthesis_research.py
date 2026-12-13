"""Direction 3A (`K_WEEK` × `K_DAY` Multi-Level Nesting) + Grand All-Weather Synthesis (2018-2026, 9Y).

Runs three strictly causal 9-year empirical audits:
  Part 1 — Direction 3A Nested Contrarian Sleeve (`WkBotDiv` × `K_DAY` confirmation):
    - Tests 5 nested confirmation modes (`raw`, `day_chan_buy`, `day_bi_up_or_buy`, `day_ma5`, `day_ma10`)
      and 4 divergence thresholds (`0.25, 0.35, 0.45, 0.55`) using 5-Tranche overlapping rebalancing.
    - Runs 200-seed fixed-slot random permutation test to verify genuine cross-sectional contrarian Alpha!
  Part 2 — Dual-Engine A-Share Sector Rotation (`Right-Side MultiMom` × `Left-Side WkBotDiv / 3A Nested`):
    - Compares blends (`85/15`, `75/25`, `70/30`) against BOTH `Pure MultiMom` AND Same-Exposure Static Cash!
  Part 3 — Grand All-Weather Synthesis (`B4`, `B7`, `A4`, `A6` × Dual-Engine A-Share × Weekly/3A-Nested Top-Div Trim):
    - Tests upgrading the A-share sleeve & adding Weekly vs 3A-Nested Top-Div Bond-Switch across all 4 shells,
      audited with Excess Sharpe (over `511880.SH` MMF), H1/H2 split, 3x slippage, and 1,000-resample paired bootstrap!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from Debug.chan_macro_structure import compute_causal_weekly_and_dayseg_signals
from Debug.chan_nested_allweather import (
    build_nested_wk_bot_div_matrices,
    make_chan_top_div_allweather_fn,
    run_5tranche_contrarian_sleeve,
)
from Debug.chan_risk_control import paired_block_bootstrap_risk_test, run_5tranche_chan_risk_backtest
from Debug.cross_asset_allocation import (
    align_sleeve_nav_series,
    load_etf_daily_bars_by_codes,
    make_causal_risk_parity_fn,
    make_trend_protected_risk_parity_fn,
    precompute_sleeve_signals,
    simulate_causal_multi_asset_portfolio,
)
from Debug.etf_rotation import (
    CURATED_SECTOR_POOL,
    DailyBar,
    build_score_matrix,
    load_tracked_index_daily_bars,
    run_rotation_permutation_test,
)

OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "chan_3a_synthesis_9y"
EVAL_START = "2018-03-15"
EVAL_END = "2026-12-11"


def _nav_to_bars(dates: List[str], nav: np.ndarray) -> List[DailyBar]:
    return [
        DailyBar(
            date=d,
            open=float(nav[i - 1]) if i > 0 else float(nav[i]),
            high=max(float(nav[i - 1]) if i > 0 else float(nav[i]), float(nav[i])),
            low=min(float(nav[i - 1]) if i > 0 else float(nav[i]), float(nav[i])),
            close=float(nav[i]),
            volume=1.0,
        )
        for i, d in enumerate(dates)
    ]


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 96, flush=True)
    print("方向 3A（周线 × 日线区间套）+ 跨资产全天候终极合体 9 年全周期实证 (2018-03 ~ 2026-12)", flush=True)
    print("=" * 96, flush=True)

    # 1. Load 26 sectors + cross-asset ETFs & compute strictly causal Weekly + Daily-Seg Chan signals
    all_idx, _ = load_tracked_index_daily_bars(codes=None, db_path=DEFAULT_DB_PATH)
    cur_sec = {c: all_idx[c] for c in CURATED_SECTOR_POOL if c in all_idx}
    bench = all_idx["000300.SH"]
    eval_dates = sorted(b.date for b in bench if EVAL_START <= b.date <= EVAL_END)

    cb = load_etf_daily_bars_by_codes(["518880.SH", "513500.SH", "511260.SH", "511880.SH", "510300.SH"], db_path=DEFAULT_DB_PATH)

    tc = time.time()
    sec_sigs = {c: compute_causal_weekly_and_dayseg_signals(bl) for c, bl in cur_sec.items()}
    gold_sigs = compute_causal_weekly_and_dayseg_signals(cb["518880.SH"])
    sp500_sigs = compute_causal_weekly_and_dayseg_signals(cb["513500.SH"])
    print(f"完成 26 行业 + 黄金/标普 9年因果周线/日线结构回放 ({time.time() - tc:.1f}s)", flush=True)

    # Baseline Right-Side Momentum 5-Tranche (`MultiMom + InvVol`)
    _, sc_mm, ab_mm, vol_mm = build_score_matrix(cur_sec, strategy_type="multi_mom", abs_ma_days=20)
    mm_5t = run_5tranche_chan_risk_backtest(
        bars_by_code=cur_sec,
        scores_by_date=sc_mm,
        abs_ok_by_date=ab_mm,
        vols_by_date=vol_mm,
        benchmark_bars=bench,
        eval_dates=eval_dates,
    )
    mm_dates = mm_5t["common_dates"]
    mm_nav = np.concatenate([[1.0], np.cumprod(1.0 + mm_5t["daily_returns"])])
    mm_rets = mm_5t["daily_returns"]

    # ==================== PART 1: Direction 3A Nested Contrarian Sleeve ====================
    print("\n" + "=" * 96, flush=True)
    print("PART 1 (方向3A): 周线底背离 × 日线区间套 (5-Tranche 错峰消运气 + 200种子随机置换检验)", flush=True)
    print("=" * 96, flush=True)

    p1_rows: List[Dict[str, Any]] = []
    contrarian_cache: Dict[str, Dict[str, Any]] = {}

    # 1a. Nested modes at `wk_div_thr = 0.35`
    for mode in ("raw", "day_chan_buy", "day_bi_up_or_buy", "day_ma5", "day_ma10"):
        sc_b, ab_b, v_b = build_nested_wk_bot_div_matrices(cur_sec, sec_sigs, nest_mode=mode, wk_div_thr=0.35)
        res = run_5tranche_contrarian_sleeve(
            bars_by_code=cur_sec,
            scores_by_date=sc_b,
            abs_ok_by_date=ab_b,
            vols_by_date=v_b,
            benchmark_bars=bench,
            eval_dates=eval_dates,
            rebalance_freq_days=10,
        )
        contrarian_cache[mode] = res
        # Align returns to MultiMom common dates for correlation
        c_dates = sorted(set(mm_dates) & set(res["common_dates"]))
        m_map = dict(zip(mm_dates, mm_nav))
        r_map = dict(zip(res["common_dates"], res["nav"]))
        mr = np.diff([m_map[d] for d in c_dates]) / np.array([m_map[d] for d in c_dates[:-1]])
        rr = np.diff([r_map[d] for d in c_dates]) / np.array([r_map[d] for d in c_dates[:-1]])
        corr = float(np.corrcoef(mr, rr)[0, 1])

        # 200-seed fixed-slot random permutation on first phase (isolates pure cross-sectional selection Alpha!)
        perm = run_rotation_permutation_test(
            bars_by_code=cur_sec,
            ml_result=res["first_phase_res"],
            cfg=res["first_phase_cfg"],
            benchmark_bars=bench,
            n_seeds=200,
        )
        p1_rows.append(
            {
                "nest_mode": mode,
                "wk_div_thr": 0.35,
                "total_return": res["total_return"],
                "ann_return": res["ann_return"],
                "max_drawdown": res["max_drawdown"],
                "sharpe": res["sharpe"],
                "calmar": res["calmar"],
                "avg_exposure": res["avg_exposure"],
                "phase_min_ann": res["phase_min_ann"],
                "phase_max_ann": res["phase_max_ann"],
                "corr_with_multimom": round(corr, 3),
                "perm_alpha_1ph": perm.get("selection_alpha"),
                "perm_p_value": perm.get("perm_p_value"),
            }
        )
        print(
            f"  [3A_{mode:<17}] tot={res['total_return']:+6.1%} ann={res['ann_return']:+6.2%} "
            f"mdd={res['max_drawdown']:+6.2%} sh={res['sharpe']:+.3f} cal={res['calmar']:.3f} "
            f"exp={res['avg_exposure']:4.0%} ph=[{res['phase_min_ann']:+.1%}..{res['phase_max_ann']:+.1%}] "
            f"corrMM={corr:+.3f} | 200Perm Alpha={perm['selection_alpha']:+.1%} p={perm['perm_p_value']:.3f}",
            flush=True,
        )

    # 1b. Weekly divergence threshold plateau (`raw` mode: 0.25, 0.35, 0.45, 0.55)
    print("\n--- 1B. 周线底背离阈值高原检验 (5-Tranche, raw mode) ---", flush=True)
    for thr in (0.25, 0.35, 0.45, 0.55):
        sc_b, ab_b, v_b = build_nested_wk_bot_div_matrices(cur_sec, sec_sigs, nest_mode="raw", wk_div_thr=thr)
        res = run_5tranche_contrarian_sleeve(
            bars_by_code=cur_sec, scores_by_date=sc_b, abs_ok_by_date=ab_b, vols_by_date=v_b,
            benchmark_bars=bench, eval_dates=eval_dates, rebalance_freq_days=10,
        )
        print(
            f"  thr={thr:.2f}: tot={res['total_return']:+6.1%} ann={res['ann_return']:+6.2%} "
            f"mdd={res['max_drawdown']:+6.2%} sh={res['sharpe']:+.3f} cal={res['calmar']:.3f} "
            f"exp={res['avg_exposure']:4.0%} ph=[{res['phase_min_ann']:+.1%}..{res['phase_max_ann']:+.1%}]",
            flush=True,
        )
    pd.DataFrame(p1_rows).to_csv(OUT_DIR / "part1_3a_nested_contrarian_9y.csv", index=False)

    # Pick best nested mode by Sharpe (excluding `raw`) for Part 2 comparison
    nested_candidates = [m for m in ("day_chan_buy", "day_bi_up_or_buy", "day_ma5", "day_ma10")]
    best_nested_mode = max(nested_candidates, key=lambda m: contrarian_cache[m]["sharpe"])
    print(f"\n  >> 最佳 3A 日线确认子模式: {best_nested_mode} (Sharpe={contrarian_cache[best_nested_mode]['sharpe']:+.3f}) vs raw (Sharpe={contrarian_cache['raw']['sharpe']:+.3f})", flush=True)

    # ==================== PART 2: Dual-Engine A-Share Equity Sleeve ====================
    print("\n" + "=" * 96, flush=True)
    print("PART 2: A股权益双擎（右侧 MultiMom × 左侧周线底背离/3A区间套）vs 等仓位静态现金酸测", flush=True)
    print("=" * 96, flush=True)

    p2_rows: List[Dict[str, Any]] = []
    dual_nav_maps: Dict[str, Tuple[List[str], np.ndarray]] = {}

    for label, cmode, w_left in (
        ("E0_Pure_MultiMom_5T", None, 0.0),
        ("E1_Dual_80MM_20RawBot", "raw", 0.20),
        ("E2_Dual_75MM_25RawBot", "raw", 0.25),
        ("E3_Dual_70MM_30RawBot", "raw", 0.30),
        (f"E4_Dual_75MM_25_{best_nested_mode}", best_nested_mode, 0.25),
        ("E5_Dual_75MM_25_day_chan_buy", "day_chan_buy", 0.25),
    ):
        if cmode is None:
            cd = mm_dates
            bl_nav = mm_nav
            bl_rets = mm_rets
            eff_exp = mm_5t["avg_exposure"]
        else:
            cres = contrarian_cache[cmode]
            cd = sorted(set(mm_dates) & set(cres["common_dates"]))
            m_map = dict(zip(mm_dates, mm_nav))
            r_map = dict(zip(cres["common_dates"], cres["nav"]))
            mr = np.diff([m_map[d] for d in cd]) / np.array([m_map[d] for d in cd[:-1]])
            rr = np.diff([r_map[d] for d in cd]) / np.array([r_map[d] for d in cd[:-1]])
            bl_rets = (1.0 - w_left) * mr + w_left * rr
            bl_nav = np.concatenate([[1.0], np.cumprod(1.0 + bl_rets)])
            eff_exp = (1.0 - w_left) * mm_5t["avg_exposure"] + w_left * cres["avg_exposure"]

        dual_nav_maps[label] = (cd, bl_nav)
        yrs = len(cd) / 252.0
        tot = float(bl_nav[-1] - 1.0)
        ann = float((1.0 + tot) ** (1.0 / yrs) - 1.0)
        mdd = float(np.min(bl_nav / np.maximum.accumulate(bl_nav) - 1.0))
        sh = float((np.mean(bl_rets) / max(np.std(bl_rets, ddof=1), 1e-12)) * math.sqrt(252.0))
        cal = ann / max(abs(mdd), 1e-6)

        # Same-exposure static cash acid test on exact same common dates
        m_map = dict(zip(mm_dates, mm_nav))
        mr_al = np.diff([m_map[d] for d in cd]) / np.array([m_map[d] for d in cd[:-1]])
        k_exp = eff_exp / max(mm_5t["avg_exposure"], 1e-8)
        sc_rets = k_exp * mr_al
        sc_nav = np.concatenate([[1.0], np.cumprod(1.0 + sc_rets)])
        sc_ann = float(sc_nav[-1] ** (1.0 / yrs) - 1.0)
        sc_mdd = float(np.min(sc_nav / np.maximum.accumulate(sc_nav) - 1.0))
        boot = paired_block_bootstrap_risk_test(bl_rets, mr_al, block_size=5, n_boot=1000) if cmode is not None else {}

        p2_rows.append(
            {
                "strategy": label,
                "ann_return": round(ann, 5),
                "max_drawdown": round(mdd, 5),
                "sharpe": round(sh, 3),
                "calmar": round(cal, 3),
                "avg_exposure": round(eff_exp, 4),
                "static_cash_ann": round(sc_ann, 5),
                "static_cash_mdd": round(sc_mdd, 5),
                "diff_ann_vs_static": round(ann - sc_ann, 5),
                "diff_mdd_vs_static": round(mdd - sc_mdd, 5),
                "p_sh_gt_mm": boot.get("prob_beat_sharpe"),
                "p_cal_gt_mm": boot.get("prob_beat_calmar"),
            }
        )
        p_s = f"P(Sh>MM)={boot['prob_beat_sharpe']:.1%} P(Cal>MM)={boot['prob_beat_calmar']:.1%}" if boot else "BASELINE"
        print(
            f"  [{label:<30}] ann={ann:+6.2%} mdd={mdd:+6.2%} sh={sh:+.3f} cal={cal:.3f} exp={eff_exp:4.0%} | "
            f"vsStaticCash(ΔAnn={ann-sc_ann:+5.2%}, ΔMDD={mdd-sc_mdd:+5.2%}) | {p_s}",
            flush=True,
        )
    pd.DataFrame(p2_rows).to_csv(OUT_DIR / "part2_dual_engine_ashare_9y.csv", index=False)

    # ==================== PART 3: Grand All-Weather Synthesis ====================
    print("\n" + "=" * 96, flush=True)
    print("PART 3: 跨资产全天候终极合体检验 (B4 / B7 / A4 / A6 × 双擎A股 × 周线/3A嵌套顶背离切债)", flush=True)
    print("=" * 96, flush=True)

    # Choose the strongest dual-engine A-share sleeve (`E2_Dual_75MM_25RawBot`, plus compare `E4` if nested won)
    best_dual_key = max(("E2_Dual_75MM_25RawBot", f"E4_Dual_75MM_25_{best_nested_mode}"), key=lambda k: next(r["sharpe"] for r in p2_rows if r["strategy"] == k))
    d_dates, d_nav = dual_nav_maps[best_dual_key]
    print(f"  >> 选用双擎 A 股权益子仓: {best_dual_key}", flush=True)

    a_orig_sigs = compute_causal_weekly_and_dayseg_signals(_nav_to_bars(mm_dates, mm_nav))
    a_dual_sigs = compute_causal_weekly_and_dayseg_signals(_nav_to_bars(d_dates, d_nav))

    full_navs = {
        "A_Orig": {d: float(mm_nav[i]) for i, d in enumerate(mm_dates)},
        "A_Dual": {d: float(d_nav[i]) for i, d in enumerate(d_dates)},
        "US_SP500": {b.date: float(b.close) for b in cb["513500.SH"]},
        "Gold": {b.date: float(b.close) for b in cb["518880.SH"]},
        "Bond_10Y": {b.date: float(b.close) for b in cb["511260.SH"]},
        "Cash_MMF": {b.date: float(b.close) for b in cb["511880.SH"]},
    }
    common_d, aligned = align_sleeve_nav_series(full_navs, start_date=d_dates[0], end_date=EVAL_END)
    rf = np.diff(aligned["Cash_MMF"]) / aligned["Cash_MMF"][:-1]
    vol60, tr60, _ = precompute_sleeve_signals(full_navs, vol_window=60, trend_ma_days=60)

    sigs_orig = {"A_Orig": a_orig_sigs, "US_SP500": sp500_sigs, "Gold": gold_sigs}
    sigs_dual = {"A_Dual": a_dual_sigs, "US_SP500": sp500_sigs, "Gold": gold_sigs}

    # Build 4 families cleanly
    b4_orig = make_causal_risk_parity_fn(sleeves=["A_Orig", "US_SP500", "Gold", "Bond_10Y"], full_vol_series=vol60, max_weight_by_sleeve={"Bond_10Y": 0.40})
    b4_dual = make_causal_risk_parity_fn(sleeves=["A_Dual", "US_SP500", "Gold", "Bond_10Y"], full_vol_series=vol60, max_weight_by_sleeve={"Bond_10Y": 0.40})

    b7_orig = make_trend_protected_risk_parity_fn(offensive_sleeves=["A_Orig", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", full_vol_series=vol60, full_trend_ok=tr60, max_safe_base_weight=0.40)
    b7_dual = make_trend_protected_risk_parity_fn(offensive_sleeves=["A_Dual", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", full_vol_series=vol60, full_trend_ok=tr60, max_safe_base_weight=0.40)

    a4_orig = make_causal_risk_parity_fn(sleeves=["A_Orig", "Gold", "Bond_10Y"], full_vol_series=vol60, max_weight_by_sleeve={"Bond_10Y": 0.45})
    a4_dual = make_causal_risk_parity_fn(sleeves=["A_Dual", "Gold", "Bond_10Y"], full_vol_series=vol60, max_weight_by_sleeve={"Bond_10Y": 0.45})

    a6_orig = make_trend_protected_risk_parity_fn(offensive_sleeves=["A_Orig", "Gold"], safe_haven_sleeve="Bond_10Y", full_vol_series=vol60, full_trend_ok=tr60, max_safe_base_weight=0.45)
    a6_dual = make_trend_protected_risk_parity_fn(offensive_sleeves=["A_Dual", "Gold"], safe_haven_sleeve="Bond_10Y", full_vol_series=vol60, full_trend_ok=tr60, max_safe_base_weight=0.45)

    p3_specs = [
        # Family 1: Global Risk Parity B4
        ("G0_B4_Original", "B4", b4_orig, 20, None),
        ("G1_B4_DualEngineA", "B4", b4_dual, 20, "G0_B4_Original"),
        ("G2_B4_DualA_WkTop55", "B4", make_chan_top_div_allweather_fn(base_weight_fn=b4_dual, offensive_sleeves=["A_Dual", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", macro_sigs_by_sleeve=sigs_dual, wk_top_thr=0.55, trim_frac=0.40, require_daily_confirm=False), 10, "G0_B4_Original"),
        ("G3_B4_DualA_3ANestTop45", "B4", make_chan_top_div_allweather_fn(base_weight_fn=b4_dual, offensive_sleeves=["A_Dual", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", macro_sigs_by_sleeve=sigs_dual, wk_top_thr=0.45, trim_frac=0.40, require_daily_confirm=True), 10, "G0_B4_Original"),
        # Family 2: Global Trend-Protected B7
        ("T0_B7_Original", "B7", b7_orig, 10, None),
        ("T1_B7_DualEngineA", "B7", b7_dual, 10, "T0_B7_Original"),
        ("T2_B7_DualA_WkTop55", "B7", make_chan_top_div_allweather_fn(base_weight_fn=b7_dual, offensive_sleeves=["A_Dual", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", macro_sigs_by_sleeve=sigs_dual, wk_top_thr=0.55, trim_frac=0.40, require_daily_confirm=False), 10, "T0_B7_Original"),
        ("T3_B7_DualA_3ANestTop45", "B7", make_chan_top_div_allweather_fn(base_weight_fn=b7_dual, offensive_sleeves=["A_Dual", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", macro_sigs_by_sleeve=sigs_dual, wk_top_thr=0.45, trim_frac=0.40, require_daily_confirm=True), 10, "T0_B7_Original"),
        # Family 3: Domestic Risk Parity A4
        ("D0_A4_Original", "A4", a4_orig, 20, None),
        ("D1_A4_DualEngineA", "A4", a4_dual, 20, "D0_A4_Original"),
        ("D2_A4_DualA_WkTop55", "A4", make_chan_top_div_allweather_fn(base_weight_fn=a4_dual, offensive_sleeves=["A_Dual", "Gold"], safe_haven_sleeve="Bond_10Y", macro_sigs_by_sleeve=sigs_dual, wk_top_thr=0.55, trim_frac=0.40, require_daily_confirm=False), 10, "D0_A4_Original"),
        # Family 4: Domestic Trend-Protected A6
        ("D3_A6_Original", "A6", a6_orig, 10, None),
        ("D4_A6_DualEngineA", "A6", a6_dual, 10, "D3_A6_Original"),
        ("D5_A6_DualA_WkTop55", "A6", make_chan_top_div_allweather_fn(base_weight_fn=a6_dual, offensive_sleeves=["A_Dual", "Gold"], safe_haven_sleeve="Bond_10Y", macro_sigs_by_sleeve=sigs_dual, wk_top_thr=0.55, trim_frac=0.40, require_daily_confirm=False), 10, "D3_A6_Original"),
    ]

    p3_rows: List[Dict[str, Any]] = []
    p3_cache: Dict[str, Dict[str, Any]] = {}
    p3_yearly: List[Dict[str, Any]] = []

    for name, fam, fn, freq, ref_name in p3_specs:
        r = simulate_causal_multi_asset_portfolio(dates=common_d, sleeve_navs=aligned, weight_schedule_fn=fn, rebalance_freq_days=freq, one_way_cost=0.00045)
        r3x = simulate_causal_multi_asset_portfolio(dates=common_d, sleeve_navs=aligned, weight_schedule_fn=fn, rebalance_freq_days=freq, one_way_cost=0.00115)
        p3_cache[name] = r
        ex_r = r["daily_returns"] - rf
        ex_sh = float((np.mean(ex_r) / max(np.std(ex_r, ddof=1), 1e-12)) * math.sqrt(252.0))
        bt = paired_block_bootstrap_risk_test(r["daily_returns"], p3_cache[ref_name]["daily_returns"], block_size=5, n_boot=1000) if ref_name else {}
        p3_rows.append(
            {
                "family": fam,
                "strategy": name,
                "total_return": r["total_return"],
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
                "p_sh_gt_orig": bt.get("prob_beat_sharpe"),
                "p_cal_gt_orig": bt.get("prob_beat_calmar"),
                "p_mdd_gt_orig": bt.get("prob_shallower_mdd"),
            }
        )
        p3_yearly.append({"strategy": name, **r["by_year"]})
        vs_s = f"P(Sh>Orig)={bt['prob_beat_sharpe']:.1%} P(Cal)={bt['prob_beat_calmar']:.1%} P(MDD)={bt['prob_shallower_mdd']:.1%}" if bt else f"ORIG_{fam}"
        print(
            f"  [{name:<24}] ann={r['ann_return']:+6.2%} (tot={r['total_return']:+6.1%}) mdd={r['max_drawdown']:+6.2%} "
            f"sh={r['sharpe']:+.3f} exSh={ex_sh:+.3f} cal={r['calmar']:.2f} worstYr={r['worst_year']:+5.1%} "
            f"H1/H2={r['h1_sharpe']:+.2f}/{r['h2_sharpe']:+.2f} 3x={r3x['ann_return']:+5.2%} | {vs_s}",
            flush=True,
        )

    pd.DataFrame(p3_rows).to_csv(OUT_DIR / "part3_grand_synthesis_9y.csv", index=False)
    pd.DataFrame(p3_yearly).to_csv(OUT_DIR / "part3_grand_synthesis_yearly.csv", index=False)
    print(f"\n方向 3A + 全天候终极合体 9 年实证全部完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
