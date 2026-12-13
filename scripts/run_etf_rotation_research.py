"""Index / Sector ETF Rotation Strategy Research Suite (T close -> T+1 open, strictly causal).

Evaluates classic Dual Momentum (`R^2-weighted slope`, `Sharpe momentum`, `Multi-horizon momentum`),
point-in-time daily Chan structure, and Momentum × Chan hybrid overlays across:
  - `Curated_26_Sectors` (26 orthogonal major A-share sector/industry/dividend ETFs)
  - `Broad_10_Styles` (10 broad-market & style ETFs)
  - `All_119_Tracked` (full 119 ETF-tracked indices in `chan.db`)

Every strategy is audited with:
  1. Realistic A-share ETF friction (no stamp duty, 1.5bp commission + 3bp slippage per side)
  2. 200-seed fixed-slot random permutation test (`perm_p_value` isolating pure ETF selection Alpha)
  3. 5-trading-day moving-block bootstrap 95% CIs (1,000 resamples vs Equal-Weight pool)
  4. 4 non-overlapping quarterly sub-period stability checks (`25Q4-26Q1`, `26Q2`, `26Q3`, `26Q4`)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Debug.etf_rotation import (
    BROAD_STYLE_POOL,
    CURATED_SECTOR_POOL,
    DailyBar,
    RotationConfig,
    RotationNavPoint,
    RotationResult,
    block_bootstrap_rotation_nav,
    build_score_matrix,
    compute_causal_daily_chan_signals,
    compute_sma,
    load_tracked_index_daily_bars,
    run_etf_rotation_backtest,
    run_rotation_permutation_test,
)

OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "etf_rotation_research"
EVAL_START = "2018-03-15"  # after ~45-trading-day warm-up from 2018-01-02
EVAL_END = "2026-12-11"

SUB_PERIODS_9Y: Tuple[Tuple[str, str, str], ...] = (
    ("2018", "2018-03-15", "2018-12-31"),
    ("2019", "2019-01-01", "2019-12-31"),
    ("2020", "2020-01-01", "2020-12-31"),
    ("2021", "2021-01-01", "2021-12-31"),
    ("2022", "2022-01-01", "2022-12-31"),
    ("2023", "2023-01-01", "2023-12-31"),
    ("2024", "2024-01-01", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("2026", "2026-01-01", "2026-12-11"),
)
SUB_PERIODS_1Y: Tuple[Tuple[str, str, str], ...] = (
    ("25Q4_26Q1", "2025-11-10", "2026-03-31"),
    ("26Q2_Bull", "2026-04-01", "2026-06-30"),
    ("26Q3_Mid", "2026-07-01", "2026-09-30"),
    ("26Q4_Bear", "2026-10-01", "2026-12-11"),
)
SUB_PERIODS: Tuple[Tuple[str, str, str], ...] = SUB_PERIODS_9Y


def _compute_equal_weight_buyhold_nav(
    bars_by_code: Dict[str, List[DailyBar]],
    start_date: str,
    end_date: str,
) -> Tuple[List[RotationNavPoint], Dict[str, Any]]:
    """Compute equal-weight buy-and-hold benchmark NAV over the exact same pool & dates."""
    bar_map = {c: {b.date: b for b in blist} for c, blist in bars_by_code.items()}
    dates = sorted(
        d
        for d in {b.date for blist in bars_by_code.values() for b in blist}
        if start_date <= d <= end_date
    )
    codes = sorted(bars_by_code.keys())
    init_px = {c: bar_map[c][dates[0]].close for c in codes if dates[0] in bar_map[c] and bar_map[c][dates[0]].close > 0}
    w = 1.0 / max(1, len(init_px))

    nav_pts: List[RotationNavPoint] = []
    peak = 1.0
    prev_nav = 1.0
    last_px = dict(init_px)
    for idx, d in enumerate(dates):
        for c in init_px:
            b = bar_map[c].get(d)
            if b is not None and b.close > 0:
                last_px[c] = b.close
        nav = sum(w * (last_px[c] / init_px[c]) for c in init_px)
        peak = max(peak, nav)
        dd = (nav - peak) / peak
        d_ret = (nav / prev_nav - 1.0) if idx > 0 else 0.0
        prev_nav = nav
        nav_pts.append(
            RotationNavPoint(
                date=d,
                equity=1_000_000.0 * nav,
                nav=float(nav),
                daily_return=float(d_ret),
                drawdown=float(dd),
                exposure=1.0,
                n_holdings=len(init_px),
                holdings=tuple(sorted(init_px.keys())),
            )
        )
    rets = np.array([pt.daily_return for pt in nav_pts[1:]], dtype=np.float64)
    sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = float((np.mean(rets) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    tot = nav_pts[-1].nav - 1.0
    mdd = min(pt.drawdown for pt in nav_pts)
    return nav_pts, {
        "total_return": round(tot, 5),
        "max_drawdown": round(mdd, 5),
        "sharpe_ratio": round(sharpe, 3),
        "trading_days": len(nav_pts),
    }


def _subperiod_returns(nav: Sequence[RotationNavPoint]) -> Dict[str, float]:
    by_date = {pt.date: pt.nav for pt in nav}
    dates = [pt.date for pt in nav]
    out: Dict[str, float] = {}
    for pname, d0, d1 in SUB_PERIODS:
        sub = [d for d in dates if d0 <= d <= d1]
        if len(sub) < 2:
            out[pname] = 0.0
            continue
        # Use bar immediately prior to d0 as base if available
        idx0 = dates.index(sub[0])
        base_nav = by_date[dates[idx0 - 1]] if idx0 > 0 else by_date[sub[0]]
        out[pname] = round(float(by_date[sub[-1]] / base_nav - 1.0), 5)
    return out


def _evaluate_universe(
    *,
    uni_name: str,
    bars_by_code: Dict[str, List[DailyBar]],
    names_by_code: Dict[str, str],
    bench_bars: List[DailyBar],
    compute_chan: bool = True,
    n_perm_seeds: int = 200,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    print("\n" + "=" * 78, flush=True)
    print(f"评估池: {uni_name} (标的数={len(bars_by_code)}, 评估期={EVAL_START} ~ {EVAL_END})", flush=True)
    print("=" * 78, flush=True)

    ew_nav, ew_m = _compute_equal_weight_buyhold_nav(bars_by_code, EVAL_START, EVAL_END)
    ew_sub = _subperiod_returns(ew_nav)
    bench_sub_bars = [b for b in bench_bars if EVAL_START <= b.date <= EVAL_END]
    csi_ret = float(bench_sub_bars[-1].close / bench_sub_bars[0].close - 1.0)
    print(
        f"  [基准 EqualWeight_Pool] ret={ew_m['total_return']:+.2%} mdd={ew_m['max_drawdown']:+.2%} "
        f"sharpe={ew_m['sharpe_ratio']:+.2f} | sub={ew_sub}",
        flush=True,
    )
    print(f"  [基准 CSI300_BuyHold  ] ret={csi_ret:+.2%}", flush=True)

    # Pre-compute strictly causal daily Chan signals once per pool (if requested)
    chan_signals: Dict[str, Dict[str, Dict[str, float]]] = {}
    if compute_chan:
        tc = time.time()
        for code, blist in bars_by_code.items():
            chan_signals[code] = compute_causal_daily_chan_signals(blist)
        print(f"  完成全池日线缠论逐日因果回放 ({len(bars_by_code)} 标的, {time.time() - tc:.1f}s)", flush=True)

    # CSI300 MA20 macro market gate (strictly causal)
    b_closes = np.array([b.close for b in bench_bars], dtype=np.float64)
    b_ma20 = compute_sma(b_closes, 20)
    csi_ma20_gate = {
        b.date: bool(not math.isfinite(b_ma20[i]) or b.close > b_ma20[i])
        for i, b in enumerate(bench_bars)
    }

    # Pre-specified canonical strategies (NO cherry-picking)
    specs: List[Tuple[str, str, RotationConfig, Optional[Dict[str, bool]]]] = [
        (
            "1_R2Slope20_RelOnly_Top3_W5",
            "r2_slope_20",
            RotationConfig(top_k=3, hold_rank_buffer=5, rebalance_freq_days=5, absolute_trend_filter=False, start_date=EVAL_START, end_date=EVAL_END),
            None,
        ),
        (
            "2_R2Slope20_Dual_Top3_W5",
            "r2_slope_20",
            RotationConfig(top_k=3, hold_rank_buffer=5, rebalance_freq_days=5, absolute_trend_filter=True, abs_ma_days=20, start_date=EVAL_START, end_date=EVAL_END),
            None,
        ),
        (
            "3_R2Slope20_Dual_Top2_W5",
            "r2_slope_20",
            RotationConfig(top_k=2, hold_rank_buffer=4, rebalance_freq_days=5, absolute_trend_filter=True, abs_ma_days=20, start_date=EVAL_START, end_date=EVAL_END),
            None,
        ),
        (
            "4_R2Slope20_Dual_Top3_W10",
            "r2_slope_20",
            RotationConfig(top_k=3, hold_rank_buffer=5, rebalance_freq_days=10, absolute_trend_filter=True, abs_ma_days=20, start_date=EVAL_START, end_date=EVAL_END),
            None,
        ),
        (
            "5_R2Slope20_Dual_Top3_InvVol",
            "r2_slope_20",
            RotationConfig(top_k=3, hold_rank_buffer=5, rebalance_freq_days=5, absolute_trend_filter=True, abs_ma_days=20, sizing_mode="inv_vol", start_date=EVAL_START, end_date=EVAL_END),
            None,
        ),
        (
            "6_R2Slope15_Dual_Top3_W5",
            "r2_slope_15",
            RotationConfig(top_k=3, hold_rank_buffer=5, rebalance_freq_days=5, absolute_trend_filter=True, abs_ma_days=20, start_date=EVAL_START, end_date=EVAL_END),
            None,
        ),
        (
            "7_R2Slope30_Dual_Top3_W5",
            "r2_slope_30",
            RotationConfig(top_k=3, hold_rank_buffer=5, rebalance_freq_days=5, absolute_trend_filter=True, abs_ma_days=20, start_date=EVAL_START, end_date=EVAL_END),
            None,
        ),
        (
            "8_SharpeMom20_Dual_Top3_W5",
            "sharpe_mom_20",
            RotationConfig(top_k=3, hold_rank_buffer=5, rebalance_freq_days=5, absolute_trend_filter=True, abs_ma_days=20, start_date=EVAL_START, end_date=EVAL_END),
            None,
        ),
        (
            "9_MultiMom_Dual_Top3_W5",
            "multi_mom",
            RotationConfig(top_k=3, hold_rank_buffer=5, rebalance_freq_days=5, absolute_trend_filter=True, abs_ma_days=20, start_date=EVAL_START, end_date=EVAL_END),
            None,
        ),
        (
            "10_R2Slope20_Dual_CSI_MA20",
            "r2_slope_20",
            RotationConfig(top_k=3, hold_rank_buffer=5, rebalance_freq_days=5, absolute_trend_filter=True, abs_ma_days=20, start_date=EVAL_START, end_date=EVAL_END),
            csi_ma20_gate,
        ),
    ]
    if compute_chan:
        specs.extend(
            [
                (
                    "11_ChanPure_Top3_W5",
                    "chan_pure",
                    RotationConfig(top_k=3, hold_rank_buffer=5, rebalance_freq_days=5, absolute_trend_filter=True, abs_ma_days=20, start_date=EVAL_START, end_date=EVAL_END),
                    None,
                ),
                (
                    "12_R2Slope20_ChanVeto_Top3_W5",
                    "r2_slope_chan_veto",
                    RotationConfig(top_k=3, hold_rank_buffer=5, rebalance_freq_days=5, absolute_trend_filter=True, abs_ma_days=20, start_date=EVAL_START, end_date=EVAL_END),
                    None,
                ),
                (
                    "13_R2Slope20_ChanBoost_Top3_W5",
                    "r2_slope_chan_boost",
                    RotationConfig(top_k=3, hold_rank_buffer=5, rebalance_freq_days=5, absolute_trend_filter=True, abs_ma_days=20, start_date=EVAL_START, end_date=EVAL_END),
                    None,
                ),
                (
                    "14_MultiMom_ChanVeto_Top3_W5",
                    "multi_mom_chan_veto",
                    RotationConfig(top_k=3, hold_rank_buffer=5, rebalance_freq_days=5, absolute_trend_filter=True, abs_ma_days=20, start_date=EVAL_START, end_date=EVAL_END),
                    None,
                ),
            ]
        )

    score_cache: Dict[str, Any] = {}
    rows: List[Dict[str, Any]] = []
    latest_snapshots: Dict[str, Any] = {}

    for strat_name, stype, cfg, m_gate in specs:
        if stype not in score_cache:
            score_cache[stype] = build_score_matrix(
                bars_by_code,
                strategy_type=stype,
                chan_signals_by_code=chan_signals if compute_chan else None,
                abs_ma_days=cfg.abs_ma_days,
            )
        _dates, sc_mat, abs_mat, vol_mat = score_cache[stype]

        res = run_etf_rotation_backtest(
            bars_by_code,
            sc_mat,
            abs_mat,
            vol_mat,
            cfg,
            benchmark_bars=bench_bars,
            market_gate_by_date=m_gate,
        )
        m = res.metrics
        perm = run_rotation_permutation_test(
            bars_by_code=bars_by_code,
            ml_result=res,
            cfg=cfg,
            benchmark_bars=bench_bars,
            n_seeds=n_perm_seeds,
        )
        boot = block_bootstrap_rotation_nav(res.daily_nav, ref_nav=ew_nav, block_size=5, n_boot=1000)
        subs = _subperiod_returns(res.daily_nav)

        row = {
            "universe": uni_name,
            "strategy": strat_name,
            "total_return": m["total_return"],
            "ann_return": m["annualized_return"],
            "excess_vs_ew": round(m["total_return"] - ew_m["total_return"], 5),
            "excess_vs_csi300": m["excess_return"],
            "max_drawdown": m["max_drawdown"],
            "sharpe": m["sharpe_ratio"],
            "calmar": m["calmar_ratio"],
            "avg_exposure": m["avg_exposure"],
            "ann_turnover": m["ann_turnover"],
            "fee_drag_pct": m["fee_drag_pct"],
            "perm_mean_ret": perm.get("perm_mean_return"),
            "perm_std_ret": perm.get("perm_std_return"),
            "selection_alpha": perm.get("selection_alpha"),
            "perm_p_value": perm.get("perm_p_value"),
            "ret_ci95_low": boot.get("ret_ci95_low"),
            "ret_ci95_high": boot.get("ret_ci95_high"),
            "prob_beat_ew": boot.get("prob_beat_ref"),
            **{f"sub_{k}": v for k, v in subs.items()},
        }
        rows.append(row)

        # Latest holdings snapshot
        last_pt = res.daily_nav[-1] if res.daily_nav else None
        if last_pt is not None:
            latest_snapshots[strat_name] = [
                f"{c}({names_by_code.get(c, c)})" for c in last_pt.holdings
            ]

        sub_fmt = "/".join(f"{k}:{v:+.0%}" for k, v in subs.items())
        print(
            f"  [{strat_name:<30}] ret={m['total_return']:+.2%} ann={m['annualized_return']:+.2%} "
            f"(vsEW={row['excess_vs_ew']:+.2%}) mdd={m['max_drawdown']:+.2%} sh={m['sharpe_ratio']:+.2f} "
            f"exp={m['avg_exposure']:.0%} turn={m['ann_turnover']:.1f}x | "
            f"Perm={perm['perm_mean_return']:+.2%}±{perm['perm_std_return']:.2%} "
            f"Alpha={perm['selection_alpha']:+.2%} p={perm['perm_p_value']:.3f} | {sub_fmt}",
            flush=True,
        )

    return rows, {
        "equal_weight_benchmark": ew_m,
        "equal_weight_subperiods": ew_sub,
        "csi300_return": round(csi_ret, 5),
        "latest_holdings_on_end_date": latest_snapshots,
    }


def run_robustness_audit(
    curated_bars: Dict[str, List[DailyBar]],
    names: Dict[str, str],
    bench_bars: List[DailyBar],
) -> Dict[str, Any]:
    """Run skepticism & robustness checks on `Curated_26_Sectors` + Macro Gate."""
    print("\n" + "=" * 78, flush=True)
    print("稳健性压力测试 (Curated_26_Sectors): MA 窗口高原 / 因子家族 / 5 调仓相位 / 3x 滑点", flush=True)
    print("=" * 78, flush=True)

    bc = np.array([b.close for b in bench_bars], dtype=np.float64)
    chan = {c: compute_causal_daily_chan_signals(b) for c, b in curated_bars.items()}
    _, sc20, ab20, vol20 = build_score_matrix(curated_bars, strategy_type="r2_slope_20")

    ma_rows: List[Dict[str, Any]] = []
    print("\n--- 1. 宏观门控 MA 窗口高原检验 (CSI300 > MA_N + R2Slope20_Dual_Top3_W5) ---", flush=True)
    for ma_n in (10, 15, 20, 25, 30, 40, 60):
        ma = compute_sma(bc, ma_n)
        gate = {b.date: bool(not math.isfinite(ma[i]) or b.close > ma[i]) for i, b in enumerate(bench_bars)}
        cfg = RotationConfig(
            top_k=3, hold_rank_buffer=5, rebalance_freq_days=5,
            absolute_trend_filter=True, abs_ma_days=20,
            start_date=EVAL_START, end_date=EVAL_END,
        )
        res = run_etf_rotation_backtest(curated_bars, sc20, ab20, vol20, cfg, benchmark_bars=bench_bars, market_gate_by_date=gate)
        perm = run_rotation_permutation_test(bars_by_code=curated_bars, ml_result=res, cfg=cfg, n_seeds=200)
        boot = block_bootstrap_rotation_nav(res.daily_nav)
        m = res.metrics
        row = {
            "ma_days": ma_n,
            "total_return": m["total_return"],
            "ret_ci95_low": boot["ret_ci95_low"],
            "ret_ci95_high": boot["ret_ci95_high"],
            "max_drawdown": m["max_drawdown"],
            "sharpe": m["sharpe_ratio"],
            "avg_exposure": m["avg_exposure"],
            "selection_alpha": perm["selection_alpha"],
            "perm_p_value": perm["perm_p_value"],
        }
        ma_rows.append(row)
        print(
            f"  MA{ma_n:2d}: ret={m['total_return']:+.2%} (95%CI [{boot['ret_ci95_low']:+.1%},{boot['ret_ci95_high']:+.1%}]) "
            f"mdd={m['max_drawdown']:+.2%} sh={m['sharpe_ratio']:+.2f} exp={m['avg_exposure']:.0%} | "
            f"Alpha={perm['selection_alpha']:+.2%} p={perm['perm_p_value']:.3f}",
            flush=True,
        )

    ma20 = compute_sma(bc, 20)
    g20 = {b.date: bool(not math.isfinite(ma20[i]) or b.close > ma20[i]) for i, b in enumerate(bench_bars)}

    factor_rows: List[Dict[str, Any]] = []
    print("\n--- 2. 同等宏观门控 (CSI300 > MA20) 下各因子家族对比 ---", flush=True)
    for stype in (
        "r2_slope_15", "r2_slope_20", "r2_slope_30",
        "sharpe_mom_20", "multi_mom",
        "r2_slope_chan_veto", "r2_slope_chan_boost", "multi_mom_chan_veto",
    ):
        _, sc, ab, vol = build_score_matrix(curated_bars, strategy_type=stype, chan_signals_by_code=chan)
        cfg = RotationConfig(
            top_k=3, hold_rank_buffer=5, rebalance_freq_days=5,
            absolute_trend_filter=True, abs_ma_days=20,
            start_date=EVAL_START, end_date=EVAL_END,
        )
        res = run_etf_rotation_backtest(curated_bars, sc, ab, vol, cfg, benchmark_bars=bench_bars, market_gate_by_date=g20)
        perm = run_rotation_permutation_test(bars_by_code=curated_bars, ml_result=res, cfg=cfg, n_seeds=200)
        m = res.metrics
        subs = _subperiod_returns(res.daily_nav)
        row = {
            "factor": stype,
            "total_return": m["total_return"],
            "max_drawdown": m["max_drawdown"],
            "sharpe": m["sharpe_ratio"],
            "avg_exposure": m["avg_exposure"],
            "selection_alpha": perm["selection_alpha"],
            "perm_p_value": perm["perm_p_value"],
            **{f"sub_{k}": v for k, v in subs.items()},
        }
        factor_rows.append(row)
        sub_fmt = "/".join(f"{k}:{v:+.0%}" for k, v in subs.items())
        print(
            f"  {stype:<22}: ret={m['total_return']:+.2%} ann={m['annualized_return']:+.2%} "
            f"mdd={m['max_drawdown']:+.2%} sh={m['sharpe_ratio']:+.2f} "
            f"exp={m['avg_exposure']:.0%} | Alpha={perm['selection_alpha']:+.2%} p={perm['perm_p_value']:.3f} | {sub_fmt}",
            flush=True,
        )

    phase_rows: List[Dict[str, Any]] = []
    print("\n--- 3. 5 个调仓相位 (offset=0..4) + 3倍滑点压力测试 (10bp/单边) ---", flush=True)
    eval_dates = sorted(b.date for b in bench_bars if EVAL_START <= b.date <= EVAL_END)
    for stype in ("r2_slope_20", "sharpe_mom_20", "multi_mom", "r2_slope_chan_veto"):
        _, sc, ab, vol = build_score_matrix(curated_bars, strategy_type=stype, chan_signals_by_code=chan)
        rets, mdds, shs = [], [], []
        for off in range(5):
            cfg = RotationConfig(
                top_k=3, hold_rank_buffer=5, rebalance_freq_days=5,
                absolute_trend_filter=True, abs_ma_days=20,
                start_date=eval_dates[off], end_date=EVAL_END,
            )
            r = run_etf_rotation_backtest(curated_bars, sc, ab, vol, cfg, benchmark_bars=bench_bars, market_gate_by_date=g20)
            rets.append(r.metrics["total_return"])
            mdds.append(r.metrics["max_drawdown"])
            shs.append(r.metrics["sharpe_ratio"])
        cfg3x = RotationConfig(
            top_k=3, hold_rank_buffer=5, rebalance_freq_days=5,
            absolute_trend_filter=True, abs_ma_days=20,
            slippage_bps=10.0,
            start_date=EVAL_START, end_date=EVAL_END,
        )
        r3x = run_etf_rotation_backtest(curated_bars, sc, ab, vol, cfg3x, benchmark_bars=bench_bars, market_gate_by_date=g20).metrics
        row = {
            "factor": stype,
            "phase5_mean_ret": round(float(np.mean(rets)), 5),
            "phase5_min_ret": round(float(min(rets)), 5),
            "phase5_max_ret": round(float(max(rets)), 5),
            "phase5_mean_sharpe": round(float(np.mean(shs)), 3),
            "phase5_mean_mdd": round(float(np.mean(mdds)), 5),
            "cost3x_ret": r3x["total_return"],
            "cost3x_sharpe": r3x["sharpe_ratio"],
        }
        phase_rows.append(row)
        print(
            f"  {stype:<20}: 5-phase mean={row['phase5_mean_ret']:+.2%} "
            f"[min={row['phase5_min_ret']:+.2%}, max={row['phase5_max_ret']:+.2%}] "
            f"mean_sh={row['phase5_mean_sharpe']:+.2f} mean_mdd={row['phase5_mean_mdd']:+.2%} | "
            f"3x_cost ret={row['cost3x_ret']:+.2%} sh={row['cost3x_sharpe']:+.2f}",
            flush=True,
        )

    # Latest live signal ranking as of EVAL_END
    last_d = eval_dates[-1]
    csi_ok_now = g20.get(last_d, True)
    print(f"\n--- 4. 无宏观门控多牛熊稳健性审计: SharpeMom 窗口高原 + 5-Tranche 错峰周频 + InvVol + 3x 滑点 ---", flush=True)
    ew_nav, _ = _compute_equal_weight_buyhold_nav(curated_bars, EVAL_START, EVAL_END)

    plateau_rows: List[Dict[str, Any]] = []
    for w in (10, 15, 20, 25, 30, 40):
        _, sc_w, ab_w, vol_w = build_score_matrix(curated_bars, strategy_type=f"sharpe_mom_{w}")
        cfg_w = RotationConfig(
            top_k=3, hold_rank_buffer=5, rebalance_freq_days=5,
            absolute_trend_filter=True, abs_ma_days=20,
            start_date=EVAL_START, end_date=EVAL_END,
        )
        res_w = run_etf_rotation_backtest(curated_bars, sc_w, ab_w, vol_w, cfg_w, benchmark_bars=bench_bars)
        perm_w = run_rotation_permutation_test(bars_by_code=curated_bars, ml_result=res_w, cfg=cfg_w, n_seeds=200)
        boot_w = block_bootstrap_rotation_nav(res_w.daily_nav, ref_nav=ew_nav, block_size=5, n_boot=1000)
        mw = res_w.metrics
        plateau_rows.append({
            "window_days": w,
            "total_return": mw["total_return"],
            "ann_return": mw["annualized_return"],
            "max_drawdown": mw["max_drawdown"],
            "sharpe": mw["sharpe_ratio"],
            "selection_alpha": perm_w["selection_alpha"],
            "perm_p_value": perm_w["perm_p_value"],
            "prob_beat_ew": boot_w["prob_beat_ref"],
        })
        print(
            f"  SharpeMom W={w:2d}: tot={mw['total_return']:+.1%} ann={mw['annualized_return']:+.1%} "
            f"mdd={mw['max_drawdown']:+.1%} sh={mw['sharpe_ratio']:+.2f} | "
            f"Alpha={perm_w['selection_alpha']:+.1%} p={perm_w['perm_p_value']:.3f} P(>EW)={boot_w['prob_beat_ref']:.1%}",
            flush=True,
        )

    tranche_rows: List[Dict[str, Any]] = []
    tranche_subperiods: Dict[str, Dict[str, float]] = {}
    for stype in ("multi_mom", "sharpe_mom_20", "multi_mom_chan_veto", "r2_slope_20"):
        _, sc_s, ab_s, vol_s = build_score_matrix(curated_bars, strategy_type=stype, chan_signals_by_code=chan)
        for sizing in ("equal", "inv_vol"):
            phase_res = []
            for off in range(5):
                cfg_p = RotationConfig(
                    top_k=3, hold_rank_buffer=5, rebalance_freq_days=5,
                    absolute_trend_filter=True, abs_ma_days=20, sizing_mode=sizing,
                    start_date=eval_dates[off], end_date=EVAL_END,
                )
                phase_res.append(run_etf_rotation_backtest(curated_bars, sc_s, ab_s, vol_s, cfg_p, benchmark_bars=bench_bars))
            # 5-tranche overlapping portfolio (1/5 capital on each weekday phase -> eliminates timing luck)
            common_dates = sorted(set.intersection(*[{p.date for p in r.daily_nav} for r in phase_res]))
            nav_maps = [{p.date: p.nav for p in r.daily_nav} for r in phase_res]
            bases = [nm[common_dates[0]] for nm in nav_maps]
            blend_vals = [float(np.mean([nm[d] / b for nm, b in zip(nav_maps, bases)])) for d in common_dates]
            blend_pts: List[RotationNavPoint] = []
            pk = 1.0
            for idx_d, d in enumerate(common_dates):
                v = blend_vals[idx_d]
                pk = max(pk, v)
                dr = (v / blend_vals[idx_d - 1] - 1.0) if idx_d > 0 else 0.0
                blend_pts.append(
                    RotationNavPoint(
                        date=d, equity=1_000_000.0 * v, nav=v, daily_return=dr,
                        drawdown=(v - pk) / pk, exposure=1.0, n_holdings=3, holdings=(),
                    )
                )
            rets = np.array([p.daily_return for p in blend_pts[1:]], dtype=np.float64)
            tot = blend_vals[-1] - 1.0
            yrs = len(common_dates) / 252.0
            ann = (1.0 + tot) ** (1.0 / yrs) - 1.0
            mdd = min(p.drawdown for p in blend_pts)
            sh = float((np.mean(rets) / np.std(rets, ddof=1)) * math.sqrt(252.0))
            common_set = set(common_dates)
            ew_nav_aligned = [p for p in ew_nav if p.date in common_set]
            boot_t = block_bootstrap_rotation_nav(blend_pts, ref_nav=ew_nav_aligned, block_size=5, n_boot=1000)
            subs_t = _subperiod_returns(blend_pts)

            # 3x slippage stress test on 5-tranche blended
            phase_3x = []
            for off in range(5):
                cfg_3 = RotationConfig(
                    top_k=3, hold_rank_buffer=5, rebalance_freq_days=5,
                    absolute_trend_filter=True, abs_ma_days=20, sizing_mode=sizing,
                    slippage_bps=10.0, start_date=eval_dates[off], end_date=EVAL_END,
                )
                phase_3x.append(run_etf_rotation_backtest(curated_bars, sc_s, ab_s, vol_s, cfg_3, benchmark_bars=bench_bars))
            nav_maps_3 = [{p.date: p.nav for p in r.daily_nav} for r in phase_3x]
            bases_3 = [nm[common_dates[0]] for nm in nav_maps_3]
            blend_3 = [float(np.mean([nm[d] / b for nm, b in zip(nav_maps_3, bases_3)])) for d in common_dates]
            tot_3 = blend_3[-1] - 1.0
            ann_3 = (1.0 + tot_3) ** (1.0 / yrs) - 1.0

            ph_anns = [r.metrics["annualized_return"] for r in phase_res]
            key = f"{stype}_{sizing}"
            tranche_subperiods[key] = subs_t
            tranche_rows.append({
                "factor": stype,
                "sizing": sizing,
                "phase_min_ann": round(min(ph_anns), 5),
                "phase_max_ann": round(max(ph_anns), 5),
                "tranche5_total_return": round(tot, 5),
                "tranche5_ann_return": round(ann, 5),
                "tranche5_mdd": round(mdd, 5),
                "tranche5_sharpe": round(sh, 3),
                "tranche5_calmar": round(ann / abs(mdd), 3) if abs(mdd) > 1e-9 else 0.0,
                "prob_beat_ew": boot_t["prob_beat_ref"],
                "tranche5_3x_cost_tot": round(tot_3, 5),
                "tranche5_3x_cost_ann": round(ann_3, 5),
                **{f"sub_{k}": v for k, v in subs_t.items()},
            })
            print(
                f"  5-Tranche {stype:<20} {sizing:<7}: tot={tot:+.1%} ann={ann:+.1%} "
                f"(phases [{min(ph_anns):+.1%}..{max(ph_anns):+.1%}]) mdd={mdd:+.1%} sh={sh:+.2f} "
                f"P(>EW)={boot_t['prob_beat_ref']:.1%} | 3xCost={tot_3:+.1%} ({ann_3:+.1%}/yr)",
                flush=True,
            )

    print(f"\n--- 5. 最新截面 ({last_d} 收盘) 26行业 MultiMom / SharpeMom20 Top6 ---", flush=True)
    _, sc_mm, ab_mm, vol_mm = build_score_matrix(curated_bars, strategy_type="multi_mom")
    _, sc_sm, ab_sm, _ = build_score_matrix(curated_bars, strategy_type="sharpe_mom_20")
    ranked_mm = sorted(sc_mm.get(last_d, {}).items(), key=lambda kv: kv[1], reverse=True)[:6]
    latest_top = []
    for c, sc_v in ranked_mm:
        ok_v = ab_mm.get(last_d, {}).get(c, False)
        sm_v = sc_sm.get(last_d, {}).get(c, float("nan"))
        v_v = vol_mm.get(last_d, {}).get(c, float("nan"))
        latest_top.append({
            "code": c,
            "name": names.get(c, c),
            "multi_mom": round(sc_v, 4),
            "sharpe_mom20": round(sm_v, 4) if math.isfinite(sm_v) else None,
            "vol20_ann": round(v_v, 4) if math.isfinite(v_v) else None,
            "abs_trend_ok": ok_v,
        })
        print(
            f"  {c:<10} {names.get(c, c):<8} multi_mom={sc_v:+.3f} sharpe20={sm_v:+.3f} "
            f"vol20={v_v:.1%} abs_ok={ok_v}",
            flush=True,
        )

    pd.DataFrame(ma_rows).to_csv(OUT_DIR / "robustness_ma_plateau.csv", index=False)
    pd.DataFrame(factor_rows).to_csv(OUT_DIR / "robustness_factors_under_ma20.csv", index=False)
    pd.DataFrame(phase_rows).to_csv(OUT_DIR / "robustness_phase_and_cost.csv", index=False)
    pd.DataFrame(plateau_rows).to_csv(OUT_DIR / "robustness_sharpe_plateau_nogate.csv", index=False)
    pd.DataFrame(tranche_rows).to_csv(OUT_DIR / "robustness_5tranche_nogate.csv", index=False)
    return {
        "ma_plateau": ma_rows,
        "factors_under_ma20": factor_rows,
        "phase_and_cost": phase_rows,
        "sharpe_plateau_nogate": plateau_rows,
        "tranche5_nogate": tranche_rows,
        "tranche5_subperiods": tranche_subperiods,
        "latest_date": last_d,
        "csi300_above_ma20_now": csi_ok_now,
        "latest_top6_multimom": latest_top,
    }


def main():
    global EVAL_START, EVAL_END, SUB_PERIODS, OUT_DIR
    parser = argparse.ArgumentParser(description="Index / Sector ETF rotation research suite.")
    parser.add_argument("--window", choices=["full_9y", "recent_1y"], default="full_9y")
    parser.add_argument("--robustness-only", action="store_true")
    args = parser.parse_args()

    if args.window == "recent_1y":
        EVAL_START = "2025-11-10"
        SUB_PERIODS = SUB_PERIODS_1Y
        OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "etf_rotation_research_1y"
    else:
        EVAL_START = "2018-03-15"
        SUB_PERIODS = SUB_PERIODS_9Y
        OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "etf_rotation_research_9y"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    all_bars, all_names = load_tracked_index_daily_bars(codes=None)
    bench_bars = all_bars["000300.SH"]
    print(f"加载追踪指数日线完成: total={len(all_bars)}, 基准000300.SH={len(bench_bars)} 根", flush=True)

    curated_bars = {c: all_bars[c] for c in CURATED_SECTOR_POOL if c in all_bars}
    broad_bars = {c: all_bars[c] for c in BROAD_STYLE_POOL if c in all_bars}

    if not args.robustness_only:
        all_rows: List[Dict[str, Any]] = []
        meta_summary: Dict[str, Any] = {}

        for uni_name, u_bars, do_chan in (
            ("Curated_26_Sectors", curated_bars, True),
            ("Broad_10_Styles", broad_bars, True),
            ("All_119_Tracked", all_bars, False),
        ):
            u_rows, u_meta = _evaluate_universe(
                uni_name=uni_name,
                bars_by_code=u_bars,
                names_by_code=all_names,
                bench_bars=bench_bars,
                compute_chan=do_chan,
                n_perm_seeds=200,
            )
            all_rows.extend(u_rows)
            meta_summary[uni_name] = u_meta

        pd.DataFrame(all_rows).to_csv(OUT_DIR / "etf_rotation_comparison.csv", index=False)
        (OUT_DIR / "etf_rotation_summary.json").write_text(
            json.dumps(
                {
                    "eval_window": [EVAL_START, EVAL_END],
                    "elapsed_sec": round(time.time() - t0, 1),
                    "universes": meta_summary,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    rob = run_robustness_audit(curated_bars, all_names, bench_bars)
    (OUT_DIR / "etf_rotation_robustness.json").write_text(
        json.dumps(rob, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n指数/行业ETF轮动研究全部完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
