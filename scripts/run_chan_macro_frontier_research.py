"""Directions 1 + 2 Empirical Research Suite (2018-2026, 9-Year Strictly Causal):
Higher-Timeframe Chan Theory (`K_WEEK` + `K_DAY CSeg` + Continuous Divergence Degree)
& Asymmetric Geometric Stops / Trailing ZhongShu Exits.

Runs 3 rigorous, zero-look-ahead 9-year experiments:
  Part 1 (Direction 2): Geometry-driven asymmetric structural trading (`3rd-Buy ZG Stop + Trailing ZD`,
         `Double-ZS / Weekly Bottom Divergence 1st-Buy`, `Combined Asymmetric`) across 8 Macro ETFs
         AND 26 Curated A-Share Sector ETFs — audited with Payoff Ratio + Same-Exposure Buy-and-Hold Acid Test!
  Part 2 (Direction 1): Higher-level Weekly / Daily-Segment Chan structure vs `MA60` inside our validated
         `B7` Global All-Weather portfolio (`A_Sector_5T + US_SP500 + Gold + Bond_10Y`), audited with
         1,000-resample paired block bootstrap + Excess Sharpe over `511880.SH` MMF!
  Part 3 (Direction 1+2): Weekly / Daily-Segment breakout boosts & high-conviction divergence trims on
         9-year 5-Tranche `MultiMom + InvVol` 26-Sector Rotation, with Same-Exposure Static Cash Acid Test!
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
from Debug.chan_macro_structure import (
    AsymmetricChanConfig,
    compute_causal_weekly_and_dayseg_signals,
    run_asymmetric_chan_single_asset_backtest,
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
)

OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "chan_macro_frontier_9y"
EVAL_START = "2018-03-21"
EVAL_END = "2026-12-11"

MACRO_ETFS: Tuple[Tuple[str, str], ...] = (
    ("518880.SH", "Gold"),
    ("513500.SH", "US_SP500"),
    ("513100.SH", "US_Nasdaq"),
    ("159920.SZ", "HK_HSI"),
    ("510300.SH", "CN_CSI300"),
    ("510880.SH", "CN_Dividend"),
    ("511260.SH", "Bond_10Y"),
    ("000905.SH", "CN_CSI500"),
)


def _nav_to_daily_bars(dates: List[str], nav: np.ndarray) -> List[DailyBar]:
    """Convert a daily NAV series into synthetic OHLC DailyBars (for causal Chan replay on `A_Sector_5T`)."""
    out = []
    for i, d in enumerate(dates):
        c = float(nav[i])
        o = float(nav[i - 1]) if i > 0 else c
        hi = max(o, c)
        lo = min(o, c)
        out.append(DailyBar(date=d, open=o, high=hi, low=lo, close=c, volume=1.0))
    return out


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 96, flush=True)
    print("缠论极限探索（方向 1 + 方向 2）：周线/日线线段 + 连续背离度 + 中枢结构非对称追踪 9 年实证", flush=True)
    print("=" * 96, flush=True)

    # 1. Load 26 Sector ETFs + 8 Macro ETFs + MMF
    all_idx_bars, idx_names = load_tracked_index_daily_bars(codes=None, db_path=DEFAULT_DB_PATH)
    cur_sec_bars = {c: all_idx_bars[c] for c in CURATED_SECTOR_POOL if c in all_idx_bars}
    bench_bars = all_idx_bars["000300.SH"]

    cross_codes = [c for c, _ in MACRO_ETFS if c != "000905.SH"] + ["511880.SH"]
    cross_bars = load_etf_daily_bars_by_codes(cross_codes, db_path=DEFAULT_DB_PATH)
    macro_bars: Dict[str, List[DailyBar]] = {}
    for code, label in MACRO_ETFS:
        macro_bars[label] = all_idx_bars[code] if code == "000905.SH" else cross_bars[code]

    # Precompute causal Weekly + Daily-Segment Chan signals for all 26 sectors + 8 macro ETFs
    tc = time.time()
    sec_macro_sigs = {c: compute_causal_weekly_and_dayseg_signals(bl) for c, bl in cur_sec_bars.items()}
    etf_macro_sigs = {lbl: compute_causal_weekly_and_dayseg_signals(bl) for lbl, bl in macro_bars.items()}
    print(f"完成 26 行业 + 8 宏观 ETF 9年逐日因果周线/日线线段回放 ({time.time() - tc:.1f}s)", flush=True)

    # Print signal frequency diagnostics across 26 sectors (2018-03 ~ 2026-12)
    freq_keys = ("wk_above_zg", "wk_below_zd", "wk_buy1", "wk_buy2", "wk_buy3", "wk_sell_any", "seg_above_zg", "seg_below_zd", "seg_buy_bsp", "seg_sell_bsp")
    fcnt = {k: 0 for k in freq_keys}
    fcnt["wk_bot_div>=0.35"] = 0
    fcnt["wk_top_div>=0.45"] = 0
    fcnt["dbl_zs_bot_div>=0.35"] = 0
    fcnt["dbl_zs_top_div>=0.45"] = 0
    tot_d = 0
    for c, cmap in sec_macro_sigs.items():
        for d, s in cmap.items():
            if EVAL_START <= d <= EVAL_END:
                tot_d += 1
                for k in freq_keys:
                    if s.get(k, 0.0) >= 0.5:
                        fcnt[k] += 1
                if s.get("wk_bot_div_deg", 0.0) >= 0.35:
                    fcnt["wk_bot_div>=0.35"] += 1
                if s.get("wk_top_div_deg", 0.0) >= 0.45:
                    fcnt["wk_top_div>=0.45"] += 1
                if s.get("double_zs_bot_div", 0.0) >= 0.35:
                    fcnt["dbl_zs_bot_div>=0.35"] += 1
                if s.get("double_zs_top_div", 0.0) >= 0.45:
                    fcnt["dbl_zs_top_div>=0.45"] += 1
    print("  [大级别缠论事件占比 (26行业×9年)]:", flush=True)
    print("    " + " | ".join(f"{k}={fcnt[k]/max(1,tot_d):.1%}" for k in ("wk_above_zg", "wk_below_zd", "wk_buy3", "wk_bot_div>=0.35", "wk_top_div>=0.45")), flush=True)
    print("    " + " | ".join(f"{k}={fcnt[k]/max(1,tot_d):.1%}" for k in ("seg_above_zg", "seg_below_zd", "seg_buy_bsp", "dbl_zs_bot_div>=0.35", "dbl_zs_top_div>=0.45")), flush=True)

    # ==================== PART 1: Direction 2 Asymmetric Structural Geometry ====================
    print("\n" + "=" * 96, flush=True)
    print("PART 1 (方向2): 非对称结构几何交易（三买ZG止损+ZD追踪 / 趋势背驰一买 / 联合）vs 等仓位买入持有", flush=True)
    print("=" * 96, flush=True)

    asym_modes = [
        ("M1_WkZS_Breakout_TrailZD", AsymmetricChanConfig(mode="weekly_zs_breakout", exit_on_top_div=False)),
        ("M2_3rdBuy_ZG_TrailZD", AsymmetricChanConfig(mode="3rd_buy_zg_trail", exit_on_top_div=False)),
        ("M3_TrendDiv_1stBuy_Left", AsymmetricChanConfig(mode="trend_div_1st_buy", div_threshold=0.35, exit_on_top_div=False)),
        ("M4_Combined_Asym_TrailZD", AsymmetricChanConfig(mode="combined_asym", div_threshold=0.35, exit_on_top_div=False)),
        ("M5_Combined_Asym_TopDivExit", AsymmetricChanConfig(mode="combined_asym", div_threshold=0.35, exit_on_top_div=True, top_div_exit_thr=0.45)),
    ]

    p1_rows: List[Dict[str, Any]] = []
    # 1a. Equal-Weight Portfolio across all 26 Sector ETFs (each sector traded independently by asymmetric Chan rules!)
    print("\n--- 1A. 26 正交行业池等权汇总（每行业独立按非对称结构交易） ---", flush=True)
    for mname, mcfg in asym_modes:
        nav_maps = []
        tot_tr = 0
        all_payoffs, all_wrs, all_exps, all_alphas = [], [], [], []
        for c, bl in cur_sec_bars.items():
            r = run_asymmetric_chan_single_asset_backtest(bl, sec_macro_sigs[c], mcfg, start_date=EVAL_START, end_date=EVAL_END)
            if "error" in r:
                continue
            nav_maps.append(dict(zip(r["dates"], r["nav"])))
            tot_tr += r["n_trades"]
            if r["n_trades"] > 0:
                all_payoffs.append(r["payoff_ratio"])
                all_wrs.append(r["win_rate"])
            all_exps.append(r["avg_exposure"])
            all_alphas.append(r["alpha_vs_same_exp_bh"])
        common_d = sorted(set.intersection(*(set(m.keys()) for m in nav_maps)))
        p_nav = np.array([np.mean([m[d] / m[common_d[0]] for m in nav_maps]) for d in common_d], dtype=np.float64)
        p_rets = np.diff(p_nav) / p_nav[:-1]
        yrs = len(common_d) / 252.0
        p_ann = float(p_nav[-1] ** (1.0 / yrs) - 1.0)
        p_mdd = float(np.min(p_nav / np.maximum.accumulate(p_nav) - 1.0))
        p_sh = float((np.mean(p_rets) / max(np.std(p_rets, ddof=1), 1e-12)) * math.sqrt(252.0))
        avg_exp = float(np.mean(all_exps))
        # Compare vs same-exposure Equal-Weight 26 sectors
        ew_maps = [{b.date: b.close for b in bl} for bl in cur_sec_bars.values()]
        ew_nav = np.array([np.mean([m[d] / m[common_d[0]] for m in ew_maps if d in m and common_d[0] in m]) for d in common_d])
        ew_rets = np.diff(ew_nav) / ew_nav[:-1]
        sc_rets = avg_exp * ew_rets
        sc_nav = np.concatenate([[1.0], np.cumprod(1.0 + sc_rets)])
        sc_ann = float(sc_nav[-1] ** (1.0 / yrs) - 1.0)
        sc_mdd = float(np.min(sc_nav / np.maximum.accumulate(sc_nav) - 1.0))
        sc_sh = float((np.mean(sc_rets) / max(np.std(sc_rets, ddof=1), 1e-12)) * math.sqrt(252.0))

        row = {
            "pool": "Curated_26_Sectors_EW",
            "mode": mname,
            "ann_return": round(p_ann, 5),
            "max_drawdown": round(p_mdd, 5),
            "sharpe": round(p_sh, 3),
            "calmar": round(p_ann / max(abs(p_mdd), 1e-6), 3),
            "avg_exposure": round(avg_exp, 4),
            "total_trades": tot_tr,
            "mean_win_rate": round(float(np.mean(all_wrs)), 4) if all_wrs else 0.0,
            "mean_payoff_ratio": round(float(np.mean(all_payoffs)), 2) if all_payoffs else 0.0,
            "same_exp_bh_ann": round(sc_ann, 5),
            "same_exp_bh_mdd": round(sc_mdd, 5),
            "same_exp_bh_sharpe": round(sc_sh, 3),
            "alpha_vs_same_exp_bh": round(p_ann - sc_ann, 5),
        }
        p1_rows.append(row)
        print(
            f"  [{mname:<28}] ann={p_ann:+6.2%} mdd={p_mdd:+6.2%} sh={p_sh:+.3f} exp={avg_exp:4.0%} "
            f"tr={tot_tr:4d} WR={row['mean_win_rate']:.1%} Payoff={row['mean_payoff_ratio']:.2f}x | "
            f"SameExpBH: ann={sc_ann:+6.2%} mdd={sc_mdd:+6.2%} sh={sc_sh:+.3f} | Alpha={p_ann-sc_ann:+6.2%}",
            flush=True,
        )

    # 1b. Individual 8 Macro ETFs under `M4_Combined_Asym_TrailZD` & `M1_WkZS_Breakout_TrailZD` & `M3_TrendDiv_1stBuy_Left`
    print("\n--- 1B. 8 只宏观宽基/跨资产 ETF 单品种非对称结构测试 (M1周线中枢突破 / M3趋势背驰一买 / M4联合) ---", flush=True)
    for mname, mcfg in (asym_modes[0], asym_modes[2], asym_modes[3]):
        print(f"  >> 模式: {mname}", flush=True)
        for lbl, bl in macro_bars.items():
            r = run_asymmetric_chan_single_asset_backtest(bl, etf_macro_sigs[lbl], mcfg, start_date=EVAL_START, end_date=EVAL_END)
            if "error" in r:
                continue
            p1_rows.append(
                {
                    "pool": f"Macro_{lbl}",
                    "mode": mname,
                    "ann_return": r["ann_return"],
                    "max_drawdown": r["max_drawdown"],
                    "sharpe": r["sharpe"],
                    "calmar": r["calmar"],
                    "avg_exposure": r["avg_exposure"],
                    "total_trades": r["n_trades"],
                    "mean_win_rate": r["win_rate"],
                    "mean_payoff_ratio": r["payoff_ratio"],
                    "same_exp_bh_ann": r["same_exp_bh_ann"],
                    "same_exp_bh_mdd": r["same_exp_bh_mdd"],
                    "same_exp_bh_sharpe": r["same_exp_bh_sharpe"],
                    "alpha_vs_same_exp_bh": r["alpha_vs_same_exp_bh"],
                }
            )
            print(
                f"     {lbl:<12}: ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
                f"exp={r['avg_exposure']:4.0%} tr={r['n_trades']:2d} WR={r['win_rate']:.0%} Payoff={r['payoff_ratio']:.2f}x | "
                f"SameExpBH: ann={r['same_exp_bh_ann']:+6.2%} mdd={r['same_exp_bh_mdd']:+6.2%} sh={r['same_exp_bh_sharpe']:+.3f} | "
                f"Alpha={r['alpha_vs_same_exp_bh']:+6.2%}",
                flush=True,
            )

    # 1c. Continuous Divergence Degree Monotonicity Check (26 sectors × 9 years -> 20D & 60D forward returns!)
    print("\n--- 1C. 连续背离度单调性检验 (26行业×9年: 底背驰/顶背驰程度 vs 未来 20D/60D 远期收益) ---", flush=True)
    div_recs = []
    for c, bl in cur_sec_bars.items():
        d_to_i = {b.date: i for i, b in enumerate(bl)}
        for i, b in enumerate(bl):
            if not (EVAL_START <= b.date <= EVAL_END) or i + 60 >= len(bl):
                continue
            s = sec_macro_sigs[c].get(b.date)
            if not s:
                continue
            r20 = bl[i + 20].close / bl[i + 1].open - 1.0
            r60 = bl[i + 60].close / bl[i + 1].open - 1.0
            div_recs.append((s["wk_bot_div_deg"], s["wk_top_div_deg"], s["double_zs_bot_div"], s["double_zs_top_div"], r20, r60))
    ddf = pd.DataFrame(div_recs, columns=["wk_bot", "wk_top", "dbl_bot", "dbl_top", "r20", "r60"])
    for col, label in (("wk_bot", "周线底背离度"), ("wk_top", "周线顶背离度"), ("dbl_bot", "日线双中枢底背离度"), ("dbl_top", "日线双中枢顶背离度")):
        b0 = ddf[ddf[col] <= 0.0]
        b1 = ddf[(ddf[col] > 0.0) & (ddf[col] < 0.40)]
        b2 = ddf[ddf[col] >= 0.40]
        print(
            f"  {label:<12}: [0] N={len(b0):5d} r20={b0['r20'].mean():+6.2%} r60={b0['r60'].mean():+6.2%} | "
            f"(0,0.4) N={len(b1):4d} r20={b1['r20'].mean():+6.2%} r60={b1['r60'].mean():+6.2%} | "
            f"[>=0.4] N={len(b2):4d} r20={b2['r20'].mean():+6.2%} r60={b2['r60'].mean():+6.2%}",
            flush=True,
        )

    pd.DataFrame(p1_rows).to_csv(OUT_DIR / "part1_asymmetric_chan_9y.csv", index=False)

    # ==================== PART 2: Direction 1 Higher-Level Chan vs MA60 in B7 All-Weather ====================
    print("\n" + "=" * 96, flush=True)
    print("PART 2 (方向1): 大级别缠论（周线/日线线段）vs MA60 — 在全球全天候 B7 架构中的正面决战", flush=True)
    print("=" * 96, flush=True)

    eval_dates_raw = sorted(b.date for b in bench_bars if "2018-03-15" <= b.date <= EVAL_END)
    _, sc_mm, ab_mm, vol_mm = build_score_matrix(cur_sec_bars, strategy_type="multi_mom", abs_ma_days=20)
    a5t = run_5tranche_chan_risk_backtest(
        bars_by_code=cur_sec_bars,
        scores_by_date=sc_mm,
        abs_ok_by_date=ab_mm,
        vols_by_date=vol_mm,
        benchmark_bars=bench_bars,
        eval_dates=eval_dates_raw,
    )
    a_dates = a5t["common_dates"]
    a_nav = np.concatenate([[1.0], np.cumprod(1.0 + a5t["daily_returns"])])
    a_nav_map = {d: float(a_nav[i]) for i, d in enumerate(a_dates)}
    # Run causal Weekly/DaySeg Chan replay on the `A_Sector_5T` strategy NAV curve itself!
    a_sigs = compute_causal_weekly_and_dayseg_signals(_nav_to_daily_bars(a_dates, a_nav))

    full_navs = {
        "A_Sector_5T": a_nav_map,
        "US_SP500": {b.date: float(b.close) for b in macro_bars["US_SP500"]},
        "Gold": {b.date: float(b.close) for b in macro_bars["Gold"]},
        "Bond_10Y": {b.date: float(b.close) for b in macro_bars["Bond_10Y"]},
        "Cash_MMF": {b.date: float(b.close) for b in cross_bars["511880.SH"]},
    }
    common_d, aligned = align_sleeve_nav_series(full_navs, start_date=a_dates[0], end_date=EVAL_END)
    rf_rets = np.diff(aligned["Cash_MMF"]) / aligned["Cash_MMF"][:-1]
    vol60, tr_ma60, _ = precompute_sleeve_signals(full_navs, vol_window=60, trend_ma_days=60)

    off_sigs = {
        "A_Sector_5T": a_sigs,
        "US_SP500": etf_macro_sigs["US_SP500"],
        "Gold": etf_macro_sigs["Gold"],
    }

    # Build alternative macro trend gates for `[A_Sector_5T, US_SP500, Gold]`
    def _gate_from_fn(pred_fn) -> Dict[str, Dict[str, bool]]:
        out_g: Dict[str, Dict[str, bool]] = {}
        for k in ("A_Sector_5T", "US_SP500", "Gold"):
            out_g[k] = {
                d: bool(pred_fn(k, d, off_sigs[k].get(d, {}), tr_ma60[k].get(d, True)))
                for d in common_d
            }
        return out_g

    gate_wk_zd = _gate_from_fn(lambda k, d, s, ma: s.get("wk_below_zd", 0.0) < 0.5)
    gate_seg_zd = _gate_from_fn(lambda k, d, s, ma: s.get("seg_below_zd", 0.0) < 0.5)
    gate_wk_zd_or_sell = _gate_from_fn(lambda k, d, s, ma: (s.get("wk_below_zd", 0.0) < 0.5) and (s.get("wk_sell_any", 0.0) < 0.5))
    gate_ma60_plus_wkbot = _gate_from_fn(
        lambda k, d, s, ma: ma or (s.get("wk_bot_div_deg", 0.0) >= 0.35) or (s.get("wk_buy1", 0.0) >= 0.5) or (s.get("wk_buy2", 0.0) >= 0.5)
    )

    # Custom hybrid with 30% trim on strong weekly top divergence (>=0.50)
    base_b7_fn = make_trend_protected_risk_parity_fn(
        offensive_sleeves=["A_Sector_5T", "US_SP500", "Gold"],
        safe_haven_sleeve="Bond_10Y",
        full_vol_series=vol60,
        full_trend_ok=tr_ma60,
        max_safe_base_weight=0.40,
    )

    def _fn_ma60_plus_wktop_trim(t_idx, dates, snav):
        d = dates[t_idx]
        w = dict(base_b7_fn(t_idx, dates, snav))
        extra_b = 0.0
        for k in ("A_Sector_5T", "US_SP500", "Gold"):
            s = off_sigs[k].get(d, {})
            if s.get("wk_top_div_deg", 0.0) >= 0.50:
                trim = w[k] * 0.30
                w[k] -= trim
                extra_b += trim
        w["Bond_10Y"] = w.get("Bond_10Y", 0.0) + extra_b
        return w

    p2_specs = [
        ("C0_B4_Pure_RP", make_causal_risk_parity_fn(sleeves=["A_Sector_5T", "US_SP500", "Gold", "Bond_10Y"], full_vol_series=vol60, max_weight_by_sleeve={"Bond_10Y": 0.40}), 20),
        ("C1_B7_MA60_Bench", base_b7_fn, 10),
        ("C2_Chan_WkZD_Gate", make_trend_protected_risk_parity_fn(offensive_sleeves=["A_Sector_5T", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", full_vol_series=vol60, full_trend_ok=gate_wk_zd, max_safe_base_weight=0.40), 10),
        ("C3_Chan_SegZD_Gate", make_trend_protected_risk_parity_fn(offensive_sleeves=["A_Sector_5T", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", full_vol_series=vol60, full_trend_ok=gate_seg_zd, max_safe_base_weight=0.40), 10),
        ("C4_Chan_WkZD_Or_Sell", make_trend_protected_risk_parity_fn(offensive_sleeves=["A_Sector_5T", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", full_vol_series=vol60, full_trend_ok=gate_wk_zd_or_sell, max_safe_base_weight=0.40), 10),
        ("C5_MA60_Plus_WkBotDiv", make_trend_protected_risk_parity_fn(offensive_sleeves=["A_Sector_5T", "US_SP500", "Gold"], safe_haven_sleeve="Bond_10Y", full_vol_series=vol60, full_trend_ok=gate_ma60_plus_wkbot, max_safe_base_weight=0.40), 10),
        ("C6_MA60_Plus_WkTopTrim", _fn_ma60_plus_wktop_trim, 10),
    ]

    p2_rows: List[Dict[str, Any]] = []
    p2_cache: Dict[str, Dict[str, Any]] = {}
    for name, fn, freq in p2_specs:
        r = simulate_causal_multi_asset_portfolio(dates=common_d, sleeve_navs=aligned, weight_schedule_fn=fn, rebalance_freq_days=freq)
        p2_cache[name] = r
        ex_r = r["daily_returns"] - rf_rets
        ex_sh = float((np.mean(ex_r) / max(np.std(ex_r, ddof=1), 1e-12)) * math.sqrt(252.0))
        b_vs_b4 = paired_block_bootstrap_risk_test(r["daily_returns"], p2_cache["C0_B4_Pure_RP"]["daily_returns"], block_size=5, n_boot=1000) if name != "C0_B4_Pure_RP" else {}
        b_vs_b7 = paired_block_bootstrap_risk_test(r["daily_returns"], p2_cache["C1_B7_MA60_Bench"]["daily_returns"], block_size=5, n_boot=1000) if name not in ("C0_B4_Pure_RP", "C1_B7_MA60_Bench") else {}
        p2_rows.append(
            {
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
                "p_sh_gt_b4": b_vs_b4.get("prob_beat_sharpe"),
                "p_sh_gt_b7": b_vs_b7.get("prob_beat_sharpe"),
                "p_cal_gt_b7": b_vs_b7.get("prob_beat_calmar"),
                "avg_bond_w": r["avg_weights"].get("Bond_10Y"),
            }
        )
        vs7 = f"P(Sh>B7)={b_vs_b7['prob_beat_sharpe']:.1%} P(Cal>B7)={b_vs_b7['prob_beat_calmar']:.1%}" if b_vs_b7 else ("BENCH_B7" if name == "C1_B7_MA60_Bench" else "BASE_B4")
        print(
            f"  [{name:<24}] ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
            f"exSh={ex_sh:+.3f} cal={r['calmar']:.2f} bondW={r['avg_weights'].get('Bond_10Y',0):.0%} "
            f"H1/H2={r['h1_sharpe']:+.2f}/{r['h2_sharpe']:+.2f} | {vs7}",
            flush=True,
        )
    pd.DataFrame(p2_rows).to_csv(OUT_DIR / "part2_macro_chan_vs_ma60_9y.csv", index=False)

    # ==================== PART 3: Higher-Level Chan Overlay on 26-Sector 5-Tranche Rotation ====================
    print("\n" + "=" * 96, flush=True)
    print("PART 3 (方向1+2): 周线/日线线段结构叠加到 26 行业 5-Tranche MultiMom+InvVol (含等仓位静态现金酸测)", flush=True)
    print("=" * 96, flush=True)

    # Build boosted scores & higher-level risk multiplier matrices
    sc_wk_boost = {
        d: {c: (sc * 1.25 if (sc > 0 and sec_macro_sigs[c].get(d, {}).get("wk_above_zg", 0.0) >= 0.5) else sc) for c, sc in dm.items()}
        for d, dm in sc_mm.items()
    }
    sc_seg_boost = {
        d: {c: (sc * 1.25 if (sc > 0 and sec_macro_sigs[c].get(d, {}).get("seg_above_zg", 0.0) >= 0.5) else sc) for c, sc in dm.items()}
        for d, dm in sc_mm.items()
    }
    rm_wk_zd = {
        d: {c: (0.0 if sec_macro_sigs[c].get(d, {}).get("wk_below_zd", 0.0) >= 0.5 else 1.0) for c in cur_sec_bars}
        for d in sc_mm
    }
    rm_seg_zd = {
        d: {c: (0.0 if sec_macro_sigs[c].get(d, {}).get("seg_below_zd", 0.0) >= 0.5 else 1.0) for c in cur_sec_bars}
        for d in sc_mm
    }
    rm_dbl_top = {
        d: {
            c: (
                0.50
                if (sec_macro_sigs[c].get(d, {}).get("double_zs_top_div", 0.0) >= 0.40 or sec_macro_sigs[c].get(d, {}).get("wk_top_div_deg", 0.0) >= 0.45)
                else 1.0
            )
            for c in cur_sec_bars
        }
        for d in sc_mm
    }

    p3_specs = [
        ("R0_Base_MultiMom_InvVol", sc_mm, None),
        ("R1_Wk_AboveZG_Boost", sc_wk_boost, None),
        ("R2_Seg_AboveZG_Boost", sc_seg_boost, None),
        ("R3_Wk_BelowZD_Exit", sc_mm, rm_wk_zd),
        ("R4_Seg_BelowZD_Exit", sc_mm, rm_seg_zd),
        ("R5_DblZS_WkTopDiv_Trim50", sc_mm, rm_dbl_top),
    ]
    p3_rows: List[Dict[str, Any]] = []
    b_rets = a5t["daily_returns"]
    b_exp = a5t["avg_exposure"]
    yrs_b = len(a5t["common_dates"]) / 252.0

    for rname, sc_use, rm_use in p3_specs:
        res = a5t if rname == "R0_Base_MultiMom_InvVol" else run_5tranche_chan_risk_backtest(
            bars_by_code=cur_sec_bars,
            scores_by_date=sc_use,
            abs_ok_by_date=ab_mm,
            vols_by_date=vol_mm,
            benchmark_bars=bench_bars,
            eval_dates=eval_dates_raw,
            risk_multiplier_by_date=rm_use,
            risk_realloc_mode="cash",
        )
        # Same-exposure static cash acid test
        k = res["avg_exposure"] / max(b_exp, 1e-8)
        s_rets = k * b_rets
        s_nav = np.cumprod(1.0 + s_rets)
        s_ann = float(s_nav[-1] ** (1.0 / yrs_b) - 1.0)
        s_mdd = float(np.min(s_nav / np.maximum.accumulate(s_nav) - 1.0))
        boot = paired_block_bootstrap_risk_test(res["daily_returns"], b_rets, block_size=5, n_boot=1000) if rname != "R0_Base_MultiMom_InvVol" else {}
        p3_rows.append(
            {
                "strategy": rname,
                "ann_return": res["ann_return"],
                "max_drawdown": res["max_drawdown"],
                "sharpe": res["sharpe"],
                "calmar": res["calmar"],
                "avg_exposure": res["avg_exposure"],
                "phase_min_ann": res["phase_min_ann"],
                "static_cash_ann": round(s_ann, 5),
                "static_cash_mdd": round(s_mdd, 5),
                "diff_ann_vs_static": round(res["ann_return"] - s_ann, 5),
                "diff_mdd_vs_static": round(res["max_drawdown"] - s_mdd, 5),
                "p_sh_gt_base": boot.get("prob_beat_sharpe"),
            }
        )
        b_str = f"P(Sh>R0)={boot['prob_beat_sharpe']:.1%}" if boot else "BASELINE"
        print(
            f"  [{rname:<25}] ann={res['ann_return']:+6.2%} mdd={res['max_drawdown']:+6.2%} sh={res['sharpe']:+.3f} "
            f"cal={res['calmar']:.3f} exp={res['avg_exposure']:4.0%} minPh={res['phase_min_ann']:+5.2%} | "
            f"vsStaticCash(ΔAnn={res['ann_return']-s_ann:+5.2%}, ΔMDD={res['max_drawdown']-s_mdd:+5.2%}) | {b_str}",
            flush=True,
        )
    pd.DataFrame(p3_rows).to_csv(OUT_DIR / "part3_sector_higher_chan_9y.csv", index=False)

    print(f"\n方向 1+2 缠论极限 9 年实证全部完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
