"""Direction 5: 9-Year Cross-Sectional 26-Sector Chan Structure Breadth Thermometer Research (2018-03 ~ 2026-12).

Part 1: Macro Forward Return & Drawdown Predictive Audit (20D / 60D / 120D, Full 9Y + H1/H2 Spearman & Buckets)
        on BOTH `CSI300` (`000300.SH`) and `A_Sector_5T` (`MultiMom+InvVol 5-Tranche`).
Part 2: Standalone A-Share Macro Timing & Breadth-Adaptive Dual-Engine (`A_AdaptDual`) vs Same-Exposure
        Static Bond/Cash Acid Test.
Part 3: Grand All-Weather Upgrade Battle (`B4 / B7 / A4 / A6`) directly against BOTH `Original` AND our
        current live `/paper` champions (`B7+ = DualA + WkTop55` & `A6+ = DualA + WkTop55`).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from Debug.chan_breadth import (
    build_breadth_adaptive_dual_nav,
    compute_cross_sectional_chan_breadth,
    make_breadth_enhanced_allweather_fn,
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
)

OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "chan_breadth_9y"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EVAL_START = "2018-03-15"
EVAL_END = "2026-12-11"


def _nav_to_bars(dates: Sequence[str], nav: Sequence[float]) -> List[DailyBar]:
    return [
        DailyBar(date=d, open=float(v), high=float(v), low=float(v), close=float(v))
        for d, v in zip(dates, nav)
    ]


def _sim_daily_switch(
    dates: Sequence[str],
    asset_nav: np.ndarray,
    safe_nav: np.ndarray,
    weights: Sequence[float],
    one_way_cost: float = 0.00045,
) -> Dict[str, Any]:
    """Strictly causal day `i` close decision -> day `i+1` return with exact Same-Exposure Static Bond Acid Test."""
    a_r = np.diff(asset_nav) / asset_nav[:-1]
    s_r = np.diff(safe_nav) / safe_nav[:-1]
    n = len(a_r)
    rets = np.zeros(n, dtype=np.float64)
    cur_w = float(np.clip(weights[0], 0.0, 1.0))
    ws = []
    n_tr = 0
    for i in range(n):
        tgt_w = float(np.clip(weights[i], 0.0, 1.0))
        dw = abs(tgt_w - cur_w)
        cost = 0.0
        if dw >= 0.05:
            cost = 2.0 * dw * one_way_cost
            cur_w = tgt_w
            n_tr += 1
        ws.append(cur_w)
        rets[i] = cur_w * a_r[i] + (1.0 - cur_w) * s_r[i] - cost

    nav = np.concatenate([[1.0], np.cumprod(1.0 + rets)])
    yrs = len(dates) / 252.0
    ann = float(nav[-1] ** (1.0 / yrs) - 1.0)
    mdd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0))
    sh = float((np.mean(rets) / max(np.std(rets, ddof=1), 1e-12)) * math.sqrt(252.0))
    avg_w = float(np.mean(ws))

    st_r = avg_w * a_r + (1.0 - avg_w) * s_r
    st_nav = np.concatenate([[1.0], np.cumprod(1.0 + st_r)])
    st_ann = float(st_nav[-1] ** (1.0 / yrs) - 1.0)
    st_mdd = float(np.min(st_nav / np.maximum.accumulate(st_nav) - 1.0))
    st_sh = float((np.mean(st_r) / max(np.std(st_r, ddof=1), 1e-12)) * math.sqrt(252.0))
    bt = paired_block_bootstrap_risk_test(rets, st_r, block_size=5, n_boot=1000)

    mid = n // 2
    h1_sh = float((np.mean(rets[:mid]) / max(np.std(rets[:mid], ddof=1), 1e-12)) * math.sqrt(252.0))
    h2_sh = float((np.mean(rets[mid:]) / max(np.std(rets[mid:], ddof=1), 1e-12)) * math.sqrt(252.0))

    return {
        "ann_return": round(ann, 5),
        "max_drawdown": round(mdd, 5),
        "sharpe": round(sh, 3),
        "calmar": round(ann / max(abs(mdd), 1e-6), 3),
        "avg_exposure": round(avg_w, 4),
        "n_trades": n_tr,
        "h1_sharpe": round(h1_sh, 3),
        "h2_sharpe": round(h2_sh, 3),
        "static_ann": round(st_ann, 5),
        "static_mdd": round(st_mdd, 5),
        "static_sharpe": round(st_sh, 3),
        "diff_ann_vs_static": round(ann - st_ann, 5),
        "diff_mdd_vs_static": round(mdd - st_mdd, 5),
        "diff_sh_vs_static": round(sh - st_sh, 3),
        "p_sh_gt_static": bt.get("prob_beat_sharpe"),
    }


def main() -> None:
    t0 = time.time()
    print("=" * 100, flush=True)
    print("方向 5：26 行业横截面缠论结构宽度温度计 9 年全周期实证 (2018-03 ~ 2026-12)", flush=True)
    print("=" * 100, flush=True)

    all_idx, _ = load_tracked_index_daily_bars(codes=None, db_path=DEFAULT_DB_PATH)
    cur_sec = {c: all_idx[c] for c in CURATED_SECTOR_POOL if c in all_idx}
    bench = all_idx["000300.SH"]
    eval_dates = sorted(b.date for b in bench if EVAL_START <= b.date <= EVAL_END)

    # 1. Causal 9Y weekly/daily Chan signals for all 26 sectors + SP500 + Gold
    sec_sigs = {c: compute_causal_weekly_and_dayseg_signals(bl) for c, bl in cur_sec.items()}
    cb = load_etf_daily_bars_by_codes(["513500.SH", "518880.SH", "511260.SH", "511880.SH"], db_path=DEFAULT_DB_PATH)
    sp500_sigs = compute_causal_weekly_and_dayseg_signals(cb["513500.SH"])
    gold_sigs = compute_causal_weekly_and_dayseg_signals(cb["518880.SH"])

    breadth = compute_cross_sectional_chan_breadth(sec_sigs, div_thr=0.35, min_active_sectors=20)
    print(f"完成 26 行业 + 宏观资产 9年因果缠论回放及横截面宽度聚合 ({time.time() - t0:.1f}s, {len(breadth)} 交易日)", flush=True)

    # Build baseline 5-Tranche MultiMom (`A_Sector_5T`) and 5-Tranche WkBotDiv (`A_Bot_5T`)
    _, sc_mm, ab_mm, v_mm = build_score_matrix(cur_sec, strategy_type="multi_mom", abs_ma_days=20)
    mm_5t = run_5tranche_chan_risk_backtest(
        bars_by_code=cur_sec, scores_by_date=sc_mm, abs_ok_by_date=ab_mm, vols_by_date=v_mm,
        benchmark_bars=bench, eval_dates=eval_dates,
    )
    mm_dates = mm_5t["common_dates"]
    mm_nav = np.concatenate([[1.0], np.cumprod(1.0 + mm_5t["daily_returns"])])

    sc_b, ab_b, v_b = build_nested_wk_bot_div_matrices(cur_sec, sec_sigs, nest_mode="raw", wk_div_thr=0.35)
    bot_5t = run_5tranche_contrarian_sleeve(
        bars_by_code=cur_sec, scores_by_date=sc_b, abs_ok_by_date=ab_b, vols_by_date=v_b,
        benchmark_bars=bench, eval_dates=eval_dates, rebalance_freq_days=10,
    )

    # ==================== PART 1: 9Y Macro Predictive Audit ====================
    print("\n" + "=" * 100, flush=True)
    print("PART 1: 9年横截面缠论宽度温度计宏观前瞻预测力审计 (CSI300 & A_Sector_5T, 全9年 + H1/H2 Spearman)", flush=True)
    print("=" * 100, flush=True)

    csi_map = {b.date: float(b.close) for b in bench}
    mm_map = dict(zip(mm_dates, mm_nav))
    b_dates = sorted(d for d in breadth.keys() if d in csi_map and d in mm_map and EVAL_START <= d <= EVAL_END)
    csi_arr = np.array([csi_map[d] for d in b_dates], dtype=np.float64)
    mm_arr = np.array([mm_map[d] for d in b_dates], dtype=np.float64)

    metrics_list = (
        "pct_wk_top_div",
        "pct_wk_bot_div",
        "net_wk_div_breadth",
        "pct_wk_above_zg",
        "pct_wk_below_zd",
        "net_wk_zs_breadth",
        "pct_wk_up_bi",
        "pct_day_seg_up",
        "pct_day_top_div",
        "pct_day_bot_div",
    )

    ic_rows: List[Dict[str, Any]] = []
    for target_name, px_arr in (("CSI300", csi_arr), ("A_Sector_5T", mm_arr)):
        print(f"\n--- 目标资产: {target_name} ({b_dates[0]} ~ {b_dates[-1]}, N={len(b_dates)}) ---", flush=True)
        for m in metrics_list:
            vals = np.array([breadth[d][m] for d in b_dates], dtype=np.float64)
            row: Dict[str, Any] = {
                "target": target_name,
                "metric": m,
                "mean": round(float(np.mean(vals)), 4),
                "p90": round(float(np.percentile(vals, 90)), 4),
            }
            for h in (20, 60, 120):
                x = vals[:-h]
                y = px_arr[h:] / px_arr[:-h] - 1.0
                mid = len(x) // 2
                rho_all = float(spearmanr(x, y).statistic) if np.std(x) > 1e-8 else 0.0
                rho_h1 = float(spearmanr(x[:mid], y[:mid]).statistic) if np.std(x[:mid]) > 1e-8 else 0.0
                rho_h2 = float(spearmanr(x[mid:], y[mid:]).statistic) if np.std(x[mid:]) > 1e-8 else 0.0
                row[f"ic_{h}d"] = round(rho_all, 4)
                row[f"ic_{h}d_h1"] = round(rho_h1, 4)
                row[f"ic_{h}d_h2"] = round(rho_h2, 4)
            ic_rows.append(row)
            print(
                f"  {m:<20} mean={row['mean']:.2f} p90={row['p90']:.2f} | "
                f"IC_20D={row['ic_20d']:+.3f}({row['ic_20d_h1']:+.2f}/{row['ic_20d_h2']:+.2f}) | "
                f"IC_60D={row['ic_60d']:+.3f}({row['ic_60d_h1']:+.2f}/{row['ic_60d_h2']:+.2f}) | "
                f"IC_120D={row['ic_120d']:+.3f}({row['ic_120d_h1']:+.2f}/{row['ic_120d_h2']:+.2f})",
                flush=True,
            )
    pd.DataFrame(ic_rows).to_csv(OUT_DIR / "part1_breadth_spearman_ic_9y.csv", index=False)

    # Detailed bucket table for top thermometers on CSI300 & A_Sector_5T (60D forward return + 60D worst drawdown)
    bucket_rows: List[Dict[str, Any]] = []
    bucket_specs = [
        ("pct_wk_top_div", [(0.0, 0.001, "==0%"), (0.001, 0.15, "(0,15%)"), (0.15, 0.25, "[15%,25%)"), (0.25, 1.01, ">=25%")]),
        ("pct_wk_bot_div", [(0.0, 0.001, "==0%"), (0.001, 0.15, "(0,15%)"), (0.15, 0.25, "[15%,25%)"), (0.25, 1.01, ">=25%")]),
        ("pct_wk_below_zd", [(0.0, 0.15, "<15%"), (0.15, 0.35, "[15%,35%)"), (0.35, 0.55, "[35%,55%)"), (0.55, 1.01, ">=55%")]),
        ("net_wk_zs_breadth", [(-1.01, -0.30, "<=-30%"), (-0.30, 0.0, "(-30%,0)"), (0.0, 0.30, "[0,30%)"), (0.30, 1.01, ">=30%")]),
    ]
    print("\n--- 关键温度计分档 60D/120D 前瞻收益 & 60D 最大下行 (CSI300 / A_Sector_5T) ---", flush=True)
    for m, edges in bucket_specs:
        vals = np.array([breadth[d][m] for d in b_dates], dtype=np.float64)
        for lo, hi, lbl in edges:
            idx_list = [i for i in range(len(b_dates) - 120) if lo <= vals[i] < hi]
            if not idx_list:
                continue
            c60 = [csi_arr[i + 60] / csi_arr[i] - 1.0 for i in idx_list]
            c120 = [csi_arr[i + 120] / csi_arr[i] - 1.0 for i in idx_list]
            c_dd60 = [float(np.min(csi_arr[i : i + 61]) / csi_arr[i] - 1.0) for i in idx_list]
            m60 = [mm_arr[i + 60] / mm_arr[i] - 1.0 for i in idx_list]
            m120 = [mm_arr[i + 120] / mm_arr[i] - 1.0 for i in idx_list]
            row = {
                "metric": m,
                "bucket": lbl,
                "n_days": len(idx_list),
                "csi_fwd60": round(float(np.mean(c60)), 5),
                "csi_fwd120": round(float(np.mean(c120)), 5),
                "csi_worst_dd60": round(float(np.mean(c_dd60)), 5),
                "mm_fwd60": round(float(np.mean(m60)), 5),
                "mm_fwd120": round(float(np.mean(m120)), 5),
            }
            bucket_rows.append(row)
            print(
                f"  {m:<18} {lbl:<10} n={len(idx_list):4d} | "
                f"CSI300(+60D={row['csi_fwd60']:+6.2%}, +120D={row['csi_fwd120']:+6.2%}, DD60={row['csi_worst_dd60']:+6.2%}) | "
                f"A_5T(+60D={row['mm_fwd60']:+6.2%}, +120D={row['mm_fwd120']:+6.2%})",
                flush=True,
            )
    pd.DataFrame(bucket_rows).to_csv(OUT_DIR / "part1_breadth_buckets_9y.csv", index=False)

    # ==================== PART 2: Standalone Timing & Breadth-Adaptive Dual Engine ====================
    print("\n" + "=" * 100, flush=True)
    print("PART 2: 独立 A 股宏观宽度择时 & 宽度自适应双擎 vs 等暴露静态国债/现金酸测", flush=True)
    print("=" * 100, flush=True)

    bond_map = {b.date: float(b.close) for b in cb["511260.SH"]}
    p2_dates = sorted(d for d in b_dates if d in bond_map)
    p2_csi = np.array([csi_map[d] for d in p2_dates], dtype=np.float64)
    p2_mm = np.array([mm_map[d] for d in p2_dates], dtype=np.float64)
    p2_bond = np.array([bond_map[d] for d in p2_dates], dtype=np.float64)

    p2_rows: List[Dict[str, Any]] = []
    for tname, tnav in (("CSI300", p2_csi), ("A_Sector_5T", p2_mm)):
        print(f"\n--- 独立宽度择时 ({tname} + Bond_10Y 避险, 9年) ---", flush=True)
        w_specs = [
            ("B0_BuyHold", [1.0 for _ in p2_dates]),
            ("B1_TopBreadth15_Trim40", [0.60 if breadth[d]["pct_wk_top_div"] >= 0.15 else 1.0 for d in p2_dates]),
            ("B2_TopBreadth20_Trim40", [0.60 if breadth[d]["pct_wk_top_div"] >= 0.20 else 1.0 for d in p2_dates]),
            ("B3_BotTop_BreadthTilt", [
                1.0 if breadth[d]["pct_wk_bot_div"] >= 0.15 else (0.40 if breadth[d]["pct_wk_top_div"] >= 0.15 else 0.70)
                for d in p2_dates
            ]),
            ("B4_BelowZD45_Trim50", [0.50 if breadth[d]["pct_wk_below_zd"] >= 0.45 else 1.0 for d in p2_dates]),
            ("B5_DaySeg35_Trim50", [0.50 if breadth[d]["pct_day_seg_up"] < 0.35 else 1.0 for d in p2_dates]),
        ]
        for sname, w_seq in w_specs:
            r = _sim_daily_switch(p2_dates, tnav, p2_bond, w_seq)
            p2_rows.append({"target": tname, "strategy": sname, **r})
            print(
                f"  [{sname:<24}] ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
                f"exp={r['avg_exposure']:4.0%} tr={r['n_trades']:3d} H1/H2={r['h1_sharpe']:+.2f}/{r['h2_sharpe']:+.2f} | "
                f"vsStaticBond(ΔAnn={r['diff_ann_vs_static']:+5.2%}, ΔMDD={r['diff_mdd_vs_static']:+5.2%}, ΔSh={r['diff_sh_vs_static']:+.3f}, P={r['p_sh_gt_static']:.1%})",
                flush=True,
            )
    pd.DataFrame(p2_rows).to_csv(OUT_DIR / "part2_breadth_timing_9y.csv", index=False)

    # Part 2B: Breadth-Adaptive Dual-Engine A-share vs Fixed 75/25 DualEngine vs Pure MultiMom
    print("\n--- 2B. 宽度自适应双擎 A 股 (`A_AdaptDual`) vs 固定 75/25 双擎 (`A_Dual`) vs 纯 MultiMom ---", flush=True)
    cd_dual = sorted(set(mm_dates) & set(bot_5t["common_dates"]) & set(breadth.keys()))
    mm_al = np.array([mm_map[d] for d in cd_dual], dtype=np.float64)
    bot_map = dict(zip(bot_5t["common_dates"], bot_5t["nav"]))
    bot_al = np.array([bot_map[d] for d in cd_dual], dtype=np.float64)
    mm_r_al = np.diff(mm_al) / mm_al[:-1]
    bot_r_al = np.diff(bot_al) / bot_al[:-1]

    # Fixed 75/25 DualEngine
    fixed_dual_r = 0.75 * mm_r_al + 0.25 * bot_r_al
    fixed_dual_nav = np.concatenate([[1.0], np.cumprod(1.0 + fixed_dual_r)])

    adapt_15_nav, adapt_15_r, adapt_15_wl = build_breadth_adaptive_dual_nav(
        common_dates=cd_dual, mm_nav=mm_al, bot_nav=bot_al, breadth_by_date=breadth,
        scale_mult=1.5, max_left_weight=0.40, min_left_weight=0.0, one_way_cost=0.00045,
    )
    adapt_20_nav, adapt_20_r, adapt_20_wl = build_breadth_adaptive_dual_nav(
        common_dates=cd_dual, mm_nav=mm_al, bot_nav=bot_al, breadth_by_date=breadth,
        scale_mult=2.0, max_left_weight=0.45, min_left_weight=0.0, one_way_cost=0.00045,
    )

    dual_cmp_rows: List[Dict[str, Any]] = []
    yrs_d = len(cd_dual) / 252.0
    for lbl, nav_v, rets_v, avg_wl in (
        ("E0_Pure_MultiMom_5T", mm_al / mm_al[0], mm_r_al, 0.0),
        ("E1_Fixed_75MM_25Bot", fixed_dual_nav, fixed_dual_r, 0.25),
        ("E2_AdaptDual_Scale1.5_Cap40", adapt_15_nav, adapt_15_r, float(np.mean(adapt_15_wl))),
        ("E3_AdaptDual_Scale2.0_Cap45", adapt_20_nav, adapt_20_r, float(np.mean(adapt_20_wl))),
    ):
        ann = float(nav_v[-1] ** (1.0 / yrs_d) - 1.0)
        mdd = float(np.min(nav_v / np.maximum.accumulate(nav_v) - 1.0))
        sh = float((np.mean(rets_v) / max(np.std(rets_v, ddof=1), 1e-12)) * math.sqrt(252.0))
        cal = ann / max(abs(mdd), 1e-6)
        eff_exp = (1.0 - avg_wl) * mm_5t["avg_exposure"] + avg_wl * bot_5t["avg_exposure"]
        k_exp = eff_exp / max(mm_5t["avg_exposure"], 1e-8)
        sc_r = k_exp * mm_r_al
        sc_n = np.concatenate([[1.0], np.cumprod(1.0 + sc_r)])
        sc_ann = float(sc_n[-1] ** (1.0 / yrs_d) - 1.0)
        sc_mdd = float(np.min(sc_n / np.maximum.accumulate(sc_n) - 1.0))
        bt_mm = paired_block_bootstrap_risk_test(rets_v, mm_r_al, block_size=5, n_boot=1000) if lbl != "E0_Pure_MultiMom_5T" else {}
        bt_fix = paired_block_bootstrap_risk_test(rets_v, fixed_dual_r, block_size=5, n_boot=1000) if "Adapt" in lbl else {}
        dual_cmp_rows.append(
            {
                "strategy": lbl,
                "ann_return": round(ann, 5),
                "max_drawdown": round(mdd, 5),
                "sharpe": round(sh, 3),
                "calmar": round(cal, 3),
                "avg_left_weight": round(avg_wl, 4),
                "eff_exposure": round(eff_exp, 4),
                "diff_ann_vs_static_cash": round(ann - sc_ann, 5),
                "diff_mdd_vs_static_cash": round(mdd - sc_mdd, 5),
                "p_sh_gt_mm": bt_mm.get("prob_beat_sharpe"),
                "p_sh_gt_fixed_dual": bt_fix.get("prob_beat_sharpe"),
            }
        )
        ex_s = f"P(>Fix)={bt_fix['prob_beat_sharpe']:.1%}" if bt_fix else (f"P(>MM)={bt_mm['prob_beat_sharpe']:.1%}" if bt_mm else "BASE")
        print(
            f"  [{lbl:<28}] ann={ann:+6.2%} mdd={mdd:+6.2%} sh={sh:+.3f} cal={cal:.3f} avgLeft={avg_wl:4.0%} exp={eff_exp:4.0%} | "
            f"vsStaticCash(ΔAnn={ann-sc_ann:+5.2%}, ΔMDD={mdd-sc_mdd:+5.2%}) | {ex_s}",
            flush=True,
        )
    pd.DataFrame(dual_cmp_rows).to_csv(OUT_DIR / "part2b_breadth_adaptive_dual_9y.csv", index=False)

    # ==================== PART 3: Grand All-Weather Upgrade Battle vs Live B7+ / A6+ ====================
    print("\n" + "=" * 100, flush=True)
    print("PART 3: 跨资产全天候正面挑战 — 方向5宽度升级 vs 原版(B4/B7/A4/A6) & 现役冠军(B7+/A6+)", flush=True)
    print("=" * 100, flush=True)

    a_dual_sigs = compute_causal_weekly_and_dayseg_signals(_nav_to_bars(cd_dual, fixed_dual_nav))
    a_adapt_sigs = compute_causal_weekly_and_dayseg_signals(_nav_to_bars(cd_dual, adapt_15_nav))

    full_navs = {
        "A_Orig": {d: float(mm_map[d]) for d in cd_dual},
        "A_Dual": {d: float(fixed_dual_nav[i]) for i, d in enumerate(cd_dual)},
        "A_Adapt": {d: float(adapt_15_nav[i]) for i, d in enumerate(cd_dual)},
        "US_SP500": {b.date: float(b.close) for b in cb["513500.SH"]},
        "Gold": {b.date: float(b.close) for b in cb["518880.SH"]},
        "Bond_10Y": {b.date: float(b.close) for b in cb["511260.SH"]},
        "Cash_MMF": {b.date: float(b.close) for b in cb["511880.SH"]},
    }
    common_d, aligned = align_sleeve_nav_series(full_navs, start_date=cd_dual[0], end_date=EVAL_END)
    rf = np.diff(aligned["Cash_MMF"]) / aligned["Cash_MMF"][:-1]
    vol60, tr60, _ = precompute_sleeve_signals(full_navs, vol_window=60, trend_ma_days=60)

    sigs_dual = {"A_Dual": a_dual_sigs, "US_SP500": sp500_sigs, "Gold": gold_sigs}
    sigs_adapt = {"A_Adapt": a_adapt_sigs, "US_SP500": sp500_sigs, "Gold": gold_sigs}

    # Build Global B7 & Domestic A6 families + B4 & A4 families
    b7_orig = make_trend_protected_risk_parity_fn(offensive_sleeves=["A_Orig", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", full_vol_series=vol60, full_trend_ok=tr60, max_safe_base_weight=0.40)
    b7_dual_base = make_trend_protected_risk_parity_fn(offensive_sleeves=["A_Dual", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", full_vol_series=vol60, full_trend_ok=tr60, max_safe_base_weight=0.40)
    b7_adapt_base = make_trend_protected_risk_parity_fn(offensive_sleeves=["A_Adapt", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", full_vol_series=vol60, full_trend_ok=tr60, max_safe_base_weight=0.40)

    b7_champ = make_chan_top_div_allweather_fn(base_weight_fn=b7_dual_base, offensive_sleeves=["A_Dual", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", macro_sigs_by_sleeve=sigs_dual, wk_top_thr=0.55, trim_frac=0.40)
    b7_adapt_wktop = make_chan_top_div_allweather_fn(base_weight_fn=b7_adapt_base, offensive_sleeves=["A_Adapt", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", macro_sigs_by_sleeve=sigs_adapt, wk_top_thr=0.55, trim_frac=0.40)
    b7_champ_br20 = make_breadth_enhanced_allweather_fn(base_weight_fn=b7_champ, a_share_sleeve="A_Dual", safe_haven_sleeve="Bond_10Y", breadth_by_date=breadth, top_breadth_thr=0.20, trim_frac=0.40)
    b7_champ_br_zs = make_breadth_enhanced_allweather_fn(base_weight_fn=b7_champ, a_share_sleeve="A_Dual", safe_haven_sleeve="Bond_10Y", breadth_by_date=breadth, top_breadth_thr=0.20, trim_frac=0.40, zs_below_thr=0.50, zs_trim_frac=0.35)
    b7_adapt_full = make_breadth_enhanced_allweather_fn(base_weight_fn=b7_adapt_wktop, a_share_sleeve="A_Adapt", safe_haven_sleeve="Bond_10Y", breadth_by_date=breadth, top_breadth_thr=0.20, trim_frac=0.40)
    b7_adapt_full_zs = make_breadth_enhanced_allweather_fn(base_weight_fn=b7_adapt_wktop, a_share_sleeve="A_Adapt", safe_haven_sleeve="Bond_10Y", breadth_by_date=breadth, top_breadth_thr=0.20, trim_frac=0.40, zs_below_thr=0.50, zs_trim_frac=0.35)

    a6_orig = make_trend_protected_risk_parity_fn(offensive_sleeves=["A_Orig", "Gold"], safe_haven_sleeve="Bond_10Y", full_vol_series=vol60, full_trend_ok=tr60, max_safe_base_weight=0.45)
    a6_dual_base = make_trend_protected_risk_parity_fn(offensive_sleeves=["A_Dual", "Gold"], safe_haven_sleeve="Bond_10Y", full_vol_series=vol60, full_trend_ok=tr60, max_safe_base_weight=0.45)
    a6_adapt_base = make_trend_protected_risk_parity_fn(offensive_sleeves=["A_Adapt", "Gold"], safe_haven_sleeve="Bond_10Y", full_vol_series=vol60, full_trend_ok=tr60, max_safe_base_weight=0.45)

    a6_champ = make_chan_top_div_allweather_fn(base_weight_fn=a6_dual_base, offensive_sleeves=["A_Dual", "Gold"], safe_haven_sleeve="Bond_10Y", macro_sigs_by_sleeve=sigs_dual, wk_top_thr=0.55, trim_frac=0.40)
    a6_adapt_wktop = make_chan_top_div_allweather_fn(base_weight_fn=a6_adapt_base, offensive_sleeves=["A_Adapt", "Gold"], safe_haven_sleeve="Bond_10Y", macro_sigs_by_sleeve=sigs_adapt, wk_top_thr=0.55, trim_frac=0.40)
    a6_champ_br20 = make_breadth_enhanced_allweather_fn(base_weight_fn=a6_champ, a_share_sleeve="A_Dual", safe_haven_sleeve="Bond_10Y", breadth_by_date=breadth, top_breadth_thr=0.20, trim_frac=0.40)
    a6_champ_br_zs = make_breadth_enhanced_allweather_fn(base_weight_fn=a6_champ, a_share_sleeve="A_Dual", safe_haven_sleeve="Bond_10Y", breadth_by_date=breadth, top_breadth_thr=0.20, trim_frac=0.40, zs_below_thr=0.50, zs_trim_frac=0.35)
    a6_adapt_full = make_breadth_enhanced_allweather_fn(base_weight_fn=a6_adapt_wktop, a_share_sleeve="A_Adapt", safe_haven_sleeve="Bond_10Y", breadth_by_date=breadth, top_breadth_thr=0.20, trim_frac=0.40)
    a6_adapt_full_zs = make_breadth_enhanced_allweather_fn(base_weight_fn=a6_adapt_wktop, a_share_sleeve="A_Adapt", safe_haven_sleeve="Bond_10Y", breadth_by_date=breadth, top_breadth_thr=0.20, trim_frac=0.40, zs_below_thr=0.50, zs_trim_frac=0.35)

    b4_orig = make_causal_risk_parity_fn(sleeves=["A_Orig", "US_SP500", "Gold", "Bond_10Y"], full_vol_series=vol60, max_weight_by_sleeve={"Bond_10Y": 0.40})
    b4_dual_base = make_causal_risk_parity_fn(sleeves=["A_Dual", "US_SP500", "Gold", "Bond_10Y"], full_vol_series=vol60, max_weight_by_sleeve={"Bond_10Y": 0.40})
    b4_champ = make_chan_top_div_allweather_fn(base_weight_fn=b4_dual_base, offensive_sleeves=["A_Dual", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", macro_sigs_by_sleeve=sigs_dual, wk_top_thr=0.55, trim_frac=0.40)
    b4_champ_br20 = make_breadth_enhanced_allweather_fn(base_weight_fn=b4_champ, a_share_sleeve="A_Dual", safe_haven_sleeve="Bond_10Y", breadth_by_date=breadth, top_breadth_thr=0.20, trim_frac=0.40)
    b4_adapt_base = make_causal_risk_parity_fn(sleeves=["A_Adapt", "US_SP500", "Gold", "Bond_10Y"], full_vol_series=vol60, max_weight_by_sleeve={"Bond_10Y": 0.40})
    b4_adapt_full = make_breadth_enhanced_allweather_fn(
        base_weight_fn=make_chan_top_div_allweather_fn(base_weight_fn=b4_adapt_base, offensive_sleeves=["A_Adapt", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", macro_sigs_by_sleeve=sigs_adapt, wk_top_thr=0.55, trim_frac=0.40),
        a_share_sleeve="A_Adapt", safe_haven_sleeve="Bond_10Y", breadth_by_date=breadth, top_breadth_thr=0.20, trim_frac=0.40,
    )

    p3_specs = [
        # B7 Global Trend-Protected
        ("B7_0_Original", "B7", b7_orig, 10, None, None),
        ("B7_1_LiveChamp_B7+", "B7", b7_champ, 10, "B7_0_Original", None),
        ("B7_2_AdaptDual_WkTop55", "B7", b7_adapt_wktop, 10, "B7_0_Original", "B7_1_LiveChamp_B7+"),
        ("B7_3_Champ_Plus_BrTop20", "B7", b7_champ_br20, 10, "B7_0_Original", "B7_1_LiveChamp_B7+"),
        ("B7_4_Champ_Plus_BrTopZS", "B7", b7_champ_br_zs, 10, "B7_0_Original", "B7_1_LiveChamp_B7+"),
        ("B7_5_AdaptDual_WkTop_Br20", "B7", b7_adapt_full, 10, "B7_0_Original", "B7_1_LiveChamp_B7+"),
        ("B7_6_AdaptDual_Full_BrZS", "B7", b7_adapt_full_zs, 10, "B7_0_Original", "B7_1_LiveChamp_B7+"),
        # A6 Domestic Trend-Protected
        ("A6_0_Original", "A6", a6_orig, 10, None, None),
        ("A6_1_LiveChamp_A6+", "A6", a6_champ, 10, "A6_0_Original", None),
        ("A6_2_AdaptDual_WkTop55", "A6", a6_adapt_wktop, 10, "A6_0_Original", "A6_1_LiveChamp_A6+"),
        ("A6_3_Champ_Plus_BrTop20", "A6", a6_champ_br20, 10, "A6_0_Original", "A6_1_LiveChamp_A6+"),
        ("A6_4_Champ_Plus_BrTopZS", "A6", a6_champ_br_zs, 10, "A6_0_Original", "A6_1_LiveChamp_A6+"),
        ("A6_5_AdaptDual_WkTop_Br20", "A6", a6_adapt_full, 10, "A6_0_Original", "A6_1_LiveChamp_A6+"),
        ("A6_6_AdaptDual_Full_BrZS", "A6", a6_adapt_full_zs, 10, "A6_0_Original", "A6_1_LiveChamp_A6+"),
        # B4 Global Risk Parity
        ("B4_0_Original", "B4", b4_orig, 20, None, None),
        ("B4_1_Champ_B4+", "B4", b4_champ, 10, "B4_0_Original", None),
        ("B4_2_Champ_Plus_BrTop20", "B4", b4_champ_br20, 10, "B4_0_Original", "B4_1_Champ_B4+"),
        ("B4_3_AdaptDual_WkTop_Br20", "B4", b4_adapt_full, 10, "B4_0_Original", "B4_1_Champ_B4+"),
    ]

    p3_rows: List[Dict[str, Any]] = []
    p3_cache: Dict[str, Dict[str, Any]] = {}
    for name, fam, fn, freq, orig_ref, champ_ref in p3_specs:
        r = simulate_causal_multi_asset_portfolio(dates=common_d, sleeve_navs=aligned, weight_schedule_fn=fn, rebalance_freq_days=freq, one_way_cost=0.00045)
        r3x = simulate_causal_multi_asset_portfolio(dates=common_d, sleeve_navs=aligned, weight_schedule_fn=fn, rebalance_freq_days=freq, one_way_cost=0.00115)
        p3_cache[name] = r
        ex_r = r["daily_returns"] - rf
        ex_sh = float((np.mean(ex_r) / max(np.std(ex_r, ddof=1), 1e-12)) * math.sqrt(252.0))
        bt_orig = paired_block_bootstrap_risk_test(r["daily_returns"], p3_cache[orig_ref]["daily_returns"], block_size=5, n_boot=1000) if orig_ref else {}
        bt_ch = paired_block_bootstrap_risk_test(r["daily_returns"], p3_cache[champ_ref]["daily_returns"], block_size=5, n_boot=1000) if champ_ref else {}
        p3_rows.append(
            {
                "family": fam,
                "strategy": name,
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
                "p_sh_gt_orig": bt_orig.get("prob_beat_sharpe"),
                "p_mdd_gt_orig": bt_orig.get("prob_shallower_mdd"),
                "p_sh_gt_champ": bt_ch.get("prob_beat_sharpe"),
                "p_mdd_gt_champ": bt_ch.get("prob_shallower_mdd"),
            }
        )
        vs_o = f"P(>Orig)={bt_orig['prob_beat_sharpe']:.1%}" if bt_orig else "ORIG"
        vs_c = f" P(>Champ)={bt_ch['prob_beat_sharpe']:.1%}" if bt_ch else ""
        print(
            f"  [{name:<25}] ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
            f"exSh={ex_sh:+.3f} cal={r['calmar']:.2f} wYr={r['worst_year']:+5.1%} H1/H2={r['h1_sharpe']:+.2f}/{r['h2_sharpe']:+.2f} "
            f"3x={r3x['ann_return']:+5.2%} | {vs_o}{vs_c}",
            flush=True,
        )

    pd.DataFrame(p3_rows).to_csv(OUT_DIR / "part3_allweather_breadth_battle_9y.csv", index=False)
    print(f"\n方向 5 全周期实证全部完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
