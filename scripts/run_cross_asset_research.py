"""9-Year (2018-2026) Multi-Cycle Cross-Asset All-Weather Defensive Enhancement Study.

Combines our validated 9-year A-share 5-Tranche Sector ETF Rotation engine (`MultiMom + InvVol`)
with real pre-2018 tradable A-share cross-asset ETFs (`518880.SH 黄金`, `511260.SH 10年国债`,
`511010.SH 5年国债`, `511880.SH 银华日利`, `513500.SH 标普500`, `513100.SH 纳指`,
`159920.SZ 恒生`, `510880.SH 红利`, `510300.SH 沪深300`).

Strictly separates:
  - Group A: Domestic-Only All-Weather (`A股行业轮动 + 黄金 + 10年国债`, ZERO US-stock hindsight)
  - Group B: Global All-Weather (`A股行业轮动 + 标普500/纳指/恒生 + 黄金 + 10年国债`)
  - Control: Replacing `A股行业轮动` with passive `510300.SH 沪深300` inside the EXACT same Risk Parity shell!

Audits every strategy on:
  1. Full 9-year return, volatility, MDD, Sharpe, Sortino, Calmar, Worst Calendar Year, Positive Years/9
  2. First-half (`2018-2022`) vs Second-half (`2022-2026`) out-of-regime consistency
  3. 1,000-resample paired 5-day moving-block bootstrap (`P(Sharpe > Pure A-Share)`, `P(Active > Passive)`)
  4. 3x slippage (`10bp/side`) stress test & latest `2026-12-11` live target weights!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from Debug.chan_risk_control import paired_block_bootstrap_risk_test, run_5tranche_chan_risk_backtest
from Debug.cross_asset_allocation import (
    align_sleeve_nav_series,
    compute_portfolio_metrics,
    compute_sleeve_correlation_matrix,
    load_etf_daily_bars_by_codes,
    make_causal_risk_parity_fn,
    make_dual_mom_cross_asset_fn,
    make_static_weight_fn,
    make_trend_protected_risk_parity_fn,
    precompute_sleeve_signals,
    simulate_causal_multi_asset_portfolio,
)
from Debug.etf_rotation import (
    CURATED_SECTOR_POOL,
    build_score_matrix,
    load_tracked_index_daily_bars,
)

OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "cross_asset_allweather_9y"
EVAL_START = "2018-03-15"
EVAL_END = "2026-12-11"

CROSS_ETF_CODES = {
    "Gold": "518880.SH",
    "Bond_10Y": "511260.SH",
    "Bond_5Y": "511010.SH",
    "Cash_MMF": "511880.SH",
    "US_SP500": "513500.SH",
    "US_Nasdaq": "513100.SH",
    "HK_HSI": "159920.SZ",
    "CN_Dividend": "510880.SH",
    "CN_CSI300": "510300.SH",
}


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 94, flush=True)
    print("9 年全周期（2018-03 ~ 2026-12）跨资产全天候防御增强实证研究（严格因果 T 收盘 → T+1 执行）", flush=True)
    print("=" * 94, flush=True)

    # 1. Build A-share 5-Tranche `MultiMom + InvVol` equity rotation sleeve NAV (already net of 4.5bp/side friction!)
    all_idx_bars, _ = load_tracked_index_daily_bars(codes=None, db_path=DEFAULT_DB_PATH)
    cur_sec_bars = {c: all_idx_bars[c] for c in CURATED_SECTOR_POOL if c in all_idx_bars}
    bench_bars = all_idx_bars["000300.SH"]
    eval_dates_raw = sorted(b.date for b in bench_bars if EVAL_START <= b.date <= EVAL_END)
    _, sc_mm, ab_mm, vol_mm = build_score_matrix(cur_sec_bars, strategy_type="multi_mom", abs_ma_days=20)
    a_5t = run_5tranche_chan_risk_backtest(
        bars_by_code=cur_sec_bars,
        scores_by_date=sc_mm,
        abs_ok_by_date=ab_mm,
        vols_by_date=vol_mm,
        benchmark_bars=bench_bars,
        eval_dates=eval_dates_raw,
    )
    a_dates = a_5t["common_dates"]
    a_nav_arr = np.concatenate([[1.0], np.cumprod(1.0 + a_5t["daily_returns"])])
    a_nav_map = {d: float(a_nav_arr[i]) for i, d in enumerate(a_dates)}

    # 2. Load real pre-2018 cross-asset ETF daily bars (from 2018-01-02 for full causal warm-up!)
    cross_bars = load_etf_daily_bars_by_codes(list(CROSS_ETF_CODES.values()), db_path=DEFAULT_DB_PATH)
    full_nav_maps: Dict[str, Dict[str, float]] = {"A_Sector_5T": a_nav_map}
    for label, code in CROSS_ETF_CODES.items():
        blist = cross_bars.get(code, [])
        if not blist:
            raise RuntimeError(f"Missing daily bars for {code} ({label})")
        full_nav_maps[label] = {b.date: float(b.close) for b in blist}

    common_dates, aligned_navs = align_sleeve_nav_series(
        full_nav_maps, start_date=a_dates[0], end_date=EVAL_END
    )
    print(f"对齐全部跨资产日线完成: {common_dates[0]} ~ {common_dates[-1]} (共 {len(common_dates)} 交易日)", flush=True)

    # Precompute causal trailing 60D vol, MA60/MA20 trend, and MultiMom over FULL history (includes Jan-Mar 2018 warm-up!)
    vol60_maps, trend60_maps, mom_maps = precompute_sleeve_signals(full_nav_maps, vol_window=60, trend_ma_days=60)
    _, trend20_maps, _ = precompute_sleeve_signals(full_nav_maps, vol_window=60, trend_ma_days=20)

    # 3. Standalone sleeve summary & correlation matrix
    print("\n--- 1. 单资产 / 策略子仓 9 年独立表现 (2018-03 ~ 2026-12) ---", flush=True)
    sleeve_rows: List[Dict[str, Any]] = []
    for k in ("A_Sector_5T", "CN_CSI300", "CN_Dividend", "Gold", "Bond_10Y", "Bond_5Y", "Cash_MMF", "US_SP500", "US_Nasdaq", "HK_HSI"):
        m = compute_portfolio_metrics(common_dates, aligned_navs[k])
        sleeve_rows.append({"sleeve": k, **{kk: vv for kk, vv in m.items() if kk not in ("by_year", "avg_weights", "daily_returns", "nav")}})
        print(
            f"  {k:<13}: tot={m['total_return']:+7.1%} ann={m['ann_return']:+6.2%} vol={m['ann_vol']:5.1%} "
            f"mdd={m['max_drawdown']:+6.2%} sh={m['sharpe']:+.3f} cal={m['calmar']:.3f} "
            f"worstYr={m['worst_year']:+6.1%} posYr={m['pos_years']}/{m['total_years']} | "
            f"H1(18-22)={m['h1_ann']:+5.1%}(sh{m['h1_sharpe']:+.2f}) H2(22-26)={m['h2_ann']:+5.1%}(sh{m['h2_sharpe']:+.2f})",
            flush=True,
        )

    corr_mat = compute_sleeve_correlation_matrix(
        {k: aligned_navs[k] for k in ("A_Sector_5T", "CN_CSI300", "Gold", "Bond_10Y", "US_SP500", "US_Nasdaq", "HK_HSI")}
    )
    print("\n--- 2. 日收益相关性矩阵（验证跨资产真分散效应） ---", flush=True)
    corr_df = pd.DataFrame(corr_mat)
    print(corr_df.to_string(), flush=True)
    corr_df.to_csv(OUT_DIR / "sleeve_correlation_matrix.csv")

    # 4. Evaluate Cross-Asset Portfolio Architectures
    base_metrics = compute_portfolio_metrics(common_dates, aligned_navs["A_Sector_5T"])
    base_rets = base_metrics["daily_returns"]

    specs = [
        # --- Group A: Domestic-Only All-Weather (ZERO US-stock hindsight!) ---
        (
            "A0_Pure_ASector_5T",
            "Domestic",
            make_static_weight_fn({"A_Sector_5T": 1.0}),
            20,
        ),
        (
            "A1_Dom_Static_50A_25G_25B",
            "Domestic",
            make_static_weight_fn({"A_Sector_5T": 0.50, "Gold": 0.25, "Bond_10Y": 0.25}),
            20,
        ),
        (
            "A2_Dom_Static_40A_20G_40B",
            "Domestic",
            make_static_weight_fn({"A_Sector_5T": 0.40, "Gold": 0.20, "Bond_10Y": 0.40}),
            20,
        ),
        (
            "A3_Dom_RP_Uncapped",
            "Domestic",
            make_causal_risk_parity_fn(
                sleeves=["A_Sector_5T", "Gold", "Bond_10Y"],
                full_vol_series=vol60_maps,
                max_weight_by_sleeve=None,
            ),
            20,
        ),
        (
            "A4_Dom_RP_BondCap45",
            "Domestic",
            make_causal_risk_parity_fn(
                sleeves=["A_Sector_5T", "Gold", "Bond_10Y"],
                full_vol_series=vol60_maps,
                max_weight_by_sleeve={"Bond_10Y": 0.45},
            ),
            20,
        ),
        (
            "A5_Dom_RP_PassiveCSI300",
            "Control",
            make_causal_risk_parity_fn(
                sleeves=["CN_CSI300", "Gold", "Bond_10Y"],
                full_vol_series=vol60_maps,
                max_weight_by_sleeve={"Bond_10Y": 0.45},
            ),
            20,
        ),
        (
            "A6_Dom_TrendRP_MA60",
            "Domestic",
            make_trend_protected_risk_parity_fn(
                offensive_sleeves=["A_Sector_5T", "Gold"],
                safe_haven_sleeve="Bond_10Y",
                full_vol_series=vol60_maps,
                full_trend_ok=trend60_maps,
                max_safe_base_weight=0.45,
            ),
            10,
        ),
        (
            "A7_Dom_DualMom_Top2",
            "Domestic",
            make_dual_mom_cross_asset_fn(
                offensive_sleeves=["A_Sector_5T", "CN_Dividend", "Gold"],
                safe_haven_sleeve="Bond_10Y",
                top_k=2,
                full_mom_series=mom_maps,
                full_vol_series=vol60_maps,
                full_trend_ok=trend60_maps,
            ),
            10,
        ),
        # --- Group B: Global All-Weather (A-share QDII ETFs) ---
        (
            "B1_Glb_Static_40A_20SP_20G_20B",
            "Global",
            make_static_weight_fn({"A_Sector_5T": 0.40, "US_SP500": 0.20, "Gold": 0.20, "Bond_10Y": 0.20}),
            20,
        ),
        (
            "B2_Glb_Static_35A_15SP_15NDX_15G_20B",
            "Global",
            make_static_weight_fn({"A_Sector_5T": 0.35, "US_SP500": 0.15, "US_Nasdaq": 0.15, "Gold": 0.15, "Bond_10Y": 0.20}),
            20,
        ),
        (
            "B3_Glb_RP_NoNDX_Uncapped",
            "Global",
            make_causal_risk_parity_fn(
                sleeves=["A_Sector_5T", "US_SP500", "Gold", "Bond_10Y"],
                full_vol_series=vol60_maps,
                max_weight_by_sleeve=None,
            ),
            20,
        ),
        (
            "B4_Glb_RP_NoNDX_BondCap40",
            "Global",
            make_causal_risk_parity_fn(
                sleeves=["A_Sector_5T", "US_SP500", "Gold", "Bond_10Y"],
                full_vol_series=vol60_maps,
                max_weight_by_sleeve={"Bond_10Y": 0.40},
            ),
            20,
        ),
        (
            "B5_Glb_RP_Full5_BondCap40",
            "Global",
            make_causal_risk_parity_fn(
                sleeves=["A_Sector_5T", "US_SP500", "US_Nasdaq", "HK_HSI", "Gold", "Bond_10Y"],
                full_vol_series=vol60_maps,
                max_weight_by_sleeve={"Bond_10Y": 0.40},
            ),
            20,
        ),
        (
            "B6_Glb_RP_PassiveCSI300",
            "Control",
            make_causal_risk_parity_fn(
                sleeves=["CN_CSI300", "US_SP500", "Gold", "Bond_10Y"],
                full_vol_series=vol60_maps,
                max_weight_by_sleeve={"Bond_10Y": 0.40},
            ),
            20,
        ),
        (
            "B7_Glb_TrendRP_NoNDX_MA60",
            "Global",
            make_trend_protected_risk_parity_fn(
                offensive_sleeves=["A_Sector_5T", "US_SP500", "Gold"],
                safe_haven_sleeve="Bond_10Y",
                full_vol_series=vol60_maps,
                full_trend_ok=trend60_maps,
                max_safe_base_weight=0.40,
            ),
            10,
        ),
        (
            "B8_Glb_DualMom_Top3",
            "Global",
            make_dual_mom_cross_asset_fn(
                offensive_sleeves=["A_Sector_5T", "US_SP500", "US_Nasdaq", "HK_HSI", "Gold"],
                safe_haven_sleeve="Bond_10Y",
                top_k=3,
                full_mom_series=mom_maps,
                full_vol_series=vol60_maps,
                full_trend_ok=trend60_maps,
            ),
            10,
        ),
    ]

    print("\n--- 3. 跨资产全天候策略 9 年全量对比 (含 H1/H2 半样本稳定性 + 配对分块 Bootstrap + 3x滑点) ---", flush=True)
    comp_rows: List[Dict[str, Any]] = []
    yearly_rows: List[Dict[str, Any]] = []
    results_cache: Dict[str, Dict[str, Any]] = {}
    latest_weights: Dict[str, Dict[str, float]] = {}

    for name, grp, w_fn, freq in specs:
        res = simulate_causal_multi_asset_portfolio(
            dates=common_dates,
            sleeve_navs=aligned_navs,
            weight_schedule_fn=w_fn,
            rebalance_freq_days=freq,
            one_way_cost=0.00045,
        )
        res3x = simulate_causal_multi_asset_portfolio(
            dates=common_dates,
            sleeve_navs=aligned_navs,
            weight_schedule_fn=w_fn,
            rebalance_freq_days=freq,
            one_way_cost=0.00115,  # 1.5bp comm + 10bp slip
        )
        results_cache[name] = res
        latest_w = w_fn(len(common_dates) - 1, common_dates, aligned_navs)
        latest_weights[name] = {k: round(v, 4) for k, v in latest_w.items() if v > 1e-4}

        boot = (
            paired_block_bootstrap_risk_test(res["daily_returns"], base_rets, block_size=5, n_boot=1000)
            if name != "A0_Pure_ASector_5T"
            else {}
        )
        row = {
            "strategy": name,
            "group": grp,
            "total_return": res["total_return"],
            "ann_return": res["ann_return"],
            "ann_vol": res["ann_vol"],
            "max_drawdown": res["max_drawdown"],
            "sharpe": res["sharpe"],
            "sortino": res["sortino"],
            "calmar": res["calmar"],
            "worst_year": res["worst_year"],
            "pos_years": f"{res['pos_years']}/{res['total_years']}",
            "ann_turnover": res["ann_turnover"],
            "cost3x_ann": res3x["ann_return"],
            "h1_ann": res["h1_ann"],
            "h1_mdd": res["h1_mdd"],
            "h1_sharpe": res["h1_sharpe"],
            "h2_ann": res["h2_ann"],
            "h2_mdd": res["h2_mdd"],
            "h2_sharpe": res["h2_sharpe"],
            "prob_beat_a0_sharpe": boot.get("prob_beat_sharpe"),
            "prob_beat_a0_calmar": boot.get("prob_beat_calmar"),
            "prob_shallower_mdd": boot.get("prob_shallower_mdd"),
            "avg_weights": json.dumps(res["avg_weights"], ensure_ascii=False),
        }
        comp_rows.append(row)
        yearly_rows.append({"strategy": name, **res["by_year"]})

        p_str = (
            f"P(Sh>A0)={boot['prob_beat_sharpe']:.1%} P(Cal>A0)={boot['prob_beat_calmar']:.1%}"
            if boot
            else "BASELINE"
        )
        print(
            f"  [{name:<36}] ann={res['ann_return']:+6.2%} (tot={res['total_return']:+6.1%}) "
            f"mdd={res['max_drawdown']:+6.2%} sh={res['sharpe']:+.3f} cal={res['calmar']:.2f} "
            f"worstYr={res['worst_year']:+5.1%} pos={res['pos_years']}/{res['total_years']} "
            f"3x={res3x['ann_return']:+5.2%} | H1sh={res['h1_sharpe']:+.2f} H2sh={res['h2_sharpe']:+.2f} | {p_str}",
            flush=True,
        )

    # 5. Active A-Share Rotation Alpha Attribution inside All-Weather Shells!
    print("\n--- 4. 归因检验：在同等全天候风险平价框架内，A股 5-Tranche 行业轮动 vs 被动沪深300 ---", flush=True)
    attr_dom = paired_block_bootstrap_risk_test(
        results_cache["A4_Dom_RP_BondCap45"]["daily_returns"],
        results_cache["A5_Dom_RP_PassiveCSI300"]["daily_returns"],
        block_size=5,
        n_boot=1000,
    )
    attr_glb = paired_block_bootstrap_risk_test(
        results_cache["B4_Glb_RP_NoNDX_BondCap40"]["daily_returns"],
        results_cache["B6_Glb_RP_PassiveCSI300"]["daily_returns"],
        block_size=5,
        n_boot=1000,
    )
    print(
        f"  国内全天候 (A4 Active vs A5 Passive CSI300): "
        f"Ann {results_cache['A4_Dom_RP_BondCap45']['ann_return']:+.2%} vs {results_cache['A5_Dom_RP_PassiveCSI300']['ann_return']:+.2%} | "
        f"Sharpe {results_cache['A4_Dom_RP_BondCap45']['sharpe']:+.3f} vs {results_cache['A5_Dom_RP_PassiveCSI300']['sharpe']:+.3f} | "
        f"P(Active>Passive Sharpe)={attr_dom['prob_beat_sharpe']:.1%}, P(Return)={attr_dom['prob_beat_return']:.1%}",
        flush=True,
    )
    print(
        f"  全球全天候 (B4 Active vs B6 Passive CSI300): "
        f"Ann {results_cache['B4_Glb_RP_NoNDX_BondCap40']['ann_return']:+.2%} vs {results_cache['B6_Glb_RP_PassiveCSI300']['ann_return']:+.2%} | "
        f"Sharpe {results_cache['B4_Glb_RP_NoNDX_BondCap40']['sharpe']:+.3f} vs {results_cache['B6_Glb_RP_PassiveCSI300']['sharpe']:+.3f} | "
        f"P(Active>Passive Sharpe)={attr_glb['prob_beat_sharpe']:.1%}, P(Return)={attr_glb['prob_beat_return']:.1%}",
        flush=True,
    )

    print(f"\n--- 5. 最新截面 ({common_dates[-1]}) 目标配置权重快照 ---", flush=True)
    for k in ("A4_Dom_RP_BondCap45", "A6_Dom_TrendRP_MA60", "B4_Glb_RP_NoNDX_BondCap40", "B7_Glb_TrendRP_NoNDX_MA60"):
        print(f"  {k:<28}: {latest_weights[k]}", flush=True)

    pd.DataFrame(sleeve_rows).to_csv(OUT_DIR / "standalone_sleeves_9y.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "cross_asset_comparison_9y.csv", index=False)
    pd.DataFrame(yearly_rows).to_csv(OUT_DIR / "cross_asset_yearly_9y.csv", index=False)
    (OUT_DIR / "summary.json").write_text(
        json.dumps(
            {
                "eval_window": [common_dates[0], common_dates[-1]],
                "trading_days": len(common_dates),
                "correlation_matrix": corr_mat,
                "active_vs_passive_domestic": attr_dom,
                "active_vs_passive_global": attr_glb,
                "latest_weights": latest_weights,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n跨资产全天候 9 年实证全部完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
