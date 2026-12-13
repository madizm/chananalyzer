"""9-Year (2018-2026) Multi-Cycle Ablation & Plateau Study: Graded Chan Theory Risk Management.

Tests repositioning Chan theory from a selection/veto factor to a **multi-tier risk controller**
on the validated 5-Tranche `MultiMom + InvVol` Sector ETF Rotation portfolio (`Curated_26_Sectors`):
  - Normal uptrend:                    1.00x
  - Daily Top Divergence (`顶背驰`):    0.75x
  - Daily 1st-Sell (`一卖`):            0.50x
  - Daily 2nd/3rd-Sell (`二/三卖`):     0.25x
  - Break Below ZS Lower (`跌破中枢`):  0.00x (exit)
  - Buy 2nd/3rd in Uptrend (`二/三买`): 1.00x (recovery)

Evaluates component-level ablations (`A1..A4`), full graded modes (`Cash`, `Realloc`, `DailyTrim`,
`Stateful`), multiplier plateau (`Soft` / `Default` / `Strict`), and Buy-2/3 recovery ablation,
audited via 1,000-resample paired 5-day moving-block bootstrap vs `Base_NoChan` and 3x slippage.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from Debug.chan_risk_control import (
    ChanRiskConfig,
    compute_graded_chan_risk_multipliers,
    paired_block_bootstrap_risk_test,
    run_5tranche_chan_risk_backtest,
)
from Debug.etf_rotation import (
    CURATED_SECTOR_POOL,
    build_score_matrix,
    compute_causal_daily_chan_signals,
    load_tracked_index_daily_bars,
)

OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "chan_risk_ablation_9y"
EVAL_START = "2018-03-15"
EVAL_END = "2026-12-11"


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 88, flush=True)
    print("9 年全周期（2018-03 ~ 2026-12）缠论分级风控状态机消融与高原检验 (5-Tranche MultiMom + InvVol)", flush=True)
    print("=" * 88, flush=True)

    all_bars, all_names = load_tracked_index_daily_bars(codes=None, db_path=DEFAULT_DB_PATH)
    cur_bars = {c: all_bars[c] for c in CURATED_SECTOR_POOL if c in all_bars}
    bench_bars = all_bars["000300.SH"]
    eval_dates = sorted(b.date for b in bench_bars if EVAL_START <= b.date <= EVAL_END)

    tc = time.time()
    chan_signals = {c: compute_causal_daily_chan_signals(blist) for c, blist in cur_bars.items()}
    print(f"完成 26 正交行业 9 年逐日因果缠论结构回放 ({len(cur_bars)} 只, {time.time() - tc:.1f}s)", flush=True)

    # Raw signal frequencies inside eval window
    sig_freq = {
        "total_bar_days": 0,
        "top_divergence": 0,
        "sell1_active": 0,
        "sell2_active": 0,
        "below_zs_low": 0,
        "above_zs_high": 0,
        "buy23_recovery": 0,
    }
    for c, cmap in chan_signals.items():
        for d, s in cmap.items():
            if EVAL_START <= d <= EVAL_END:
                sig_freq["total_bar_days"] += 1
                for k in ("top_divergence", "sell1_active", "sell2_active", "below_zs_low", "above_zs_high", "buy23_recovery"):
                    if s.get(k, 0.0) >= 0.5:
                        sig_freq[k] += 1
    tot_bd = max(1, sig_freq["total_bar_days"])
    print(
        "  [日线缠论事件触发占比] "
        + " | ".join(f"{k}={sig_freq[k]} ({sig_freq[k]/tot_bd:.1%})" for k in ("top_divergence", "sell1_active", "sell2_active", "below_zs_low", "buy23_recovery")),
        flush=True,
    )

    # Pre-build score matrices
    _, sc_base, ab_base, vol_base = build_score_matrix(cur_bars, strategy_type="multi_mom", abs_ma_days=20)
    _, sc_veto, ab_veto, vol_veto = build_score_matrix(
        cur_bars, strategy_type="multi_mom_chan_veto", chan_signals_by_code=chan_signals, abs_ma_days=20
    )

    # 1. Baseline: B0_Base_NoChan
    base_res = run_5tranche_chan_risk_backtest(
        bars_by_code=cur_bars,
        scores_by_date=sc_base,
        abs_ok_by_date=ab_base,
        vols_by_date=vol_base,
        benchmark_bars=bench_bars,
        eval_dates=eval_dates,
    )
    base_3x = run_5tranche_chan_risk_backtest(
        bars_by_code=cur_bars,
        scores_by_date=sc_base,
        abs_ok_by_date=ab_base,
        vols_by_date=vol_base,
        benchmark_bars=bench_bars,
        eval_dates=eval_dates,
        slippage_bps=10.0,
    )
    base_rets = base_res["daily_returns"]

    # 2. Old Binary Veto: B1_Binary_ChanVeto_Old
    old_veto_res = run_5tranche_chan_risk_backtest(
        bars_by_code=cur_bars,
        scores_by_date=sc_veto,
        abs_ok_by_date=ab_veto,
        vols_by_date=vol_veto,
        benchmark_bars=bench_bars,
        eval_dates=eval_dates,
    )
    old_veto_3x = run_5tranche_chan_risk_backtest(
        bars_by_code=cur_bars,
        scores_by_date=sc_veto,
        abs_ok_by_date=ab_veto,
        vols_by_date=vol_veto,
        benchmark_bars=bench_bars,
        eval_dates=eval_dates,
        slippage_bps=10.0,
    )

    graded_specs: List[ChanRiskConfig] = [
        # Single-trigger ablations (isolate each Chan structural component!)
        ChanRiskConfig(name="A1_Only_TopDiv_75", top_div_mult=0.75, sell1_mult=1.00, sell2_mult=1.00, below_zs_mult=1.00, enable_buy23_recovery=True, realloc_mode="cash"),
        ChanRiskConfig(name="A2_Only_Sell1_50", top_div_mult=1.00, sell1_mult=0.50, sell2_mult=1.00, below_zs_mult=1.00, enable_buy23_recovery=True, realloc_mode="cash"),
        ChanRiskConfig(name="A3_Only_Sell2_25", top_div_mult=1.00, sell1_mult=1.00, sell2_mult=0.25, below_zs_mult=1.00, enable_buy23_recovery=True, realloc_mode="cash"),
        ChanRiskConfig(name="A4_Only_BelowZS_00", top_div_mult=1.00, sell1_mult=1.00, sell2_mult=1.00, below_zs_mult=0.00, enable_buy23_recovery=True, realloc_mode="cash"),
        # User's full graded risk table in 4 execution architectures
        ChanRiskConfig(name="G1_Graded_Cash_Weekly", top_div_mult=0.75, sell1_mult=0.50, sell2_mult=0.25, below_zs_mult=0.00, enable_buy23_recovery=True, stateful_recovery=False, realloc_mode="cash", daily_risk_trim=False),
        ChanRiskConfig(name="G2_Graded_Realloc_Weekly", top_div_mult=0.75, sell1_mult=0.50, sell2_mult=0.25, below_zs_mult=0.00, enable_buy23_recovery=True, stateful_recovery=False, realloc_mode="realloc", daily_risk_trim=False),
        ChanRiskConfig(name="G3_Graded_Cash_DailyTrim", top_div_mult=0.75, sell1_mult=0.50, sell2_mult=0.25, below_zs_mult=0.00, enable_buy23_recovery=True, stateful_recovery=False, realloc_mode="cash", daily_risk_trim=True),
        ChanRiskConfig(name="G4_Graded_Stateful_Cash", top_div_mult=0.75, sell1_mult=0.50, sell2_mult=0.25, below_zs_mult=0.00, enable_buy23_recovery=True, stateful_recovery=True, realloc_mode="cash", daily_risk_trim=False),
        # Multiplier plateau check (Soft / Strict) + Buy2/3 recovery ablation
        ChanRiskConfig(name="G5_Graded_Soft_Cash", top_div_mult=0.85, sell1_mult=0.65, sell2_mult=0.35, below_zs_mult=0.00, enable_buy23_recovery=True, stateful_recovery=False, realloc_mode="cash", daily_risk_trim=False),
        ChanRiskConfig(name="G6_Graded_Strict_Cash", top_div_mult=0.65, sell1_mult=0.40, sell2_mult=0.15, below_zs_mult=0.00, enable_buy23_recovery=True, stateful_recovery=False, realloc_mode="cash", daily_risk_trim=False),
        ChanRiskConfig(name="G7_Graded_NoBuy23Recovery", top_div_mult=0.75, sell1_mult=0.50, sell2_mult=0.25, below_zs_mult=0.00, enable_buy23_recovery=False, stateful_recovery=False, realloc_mode="cash", daily_risk_trim=False),
        # Also test Best-Combo hypothesis: Daily BelowZS + Sell1/2 protective trim ONLY (skip noisy top_div if needed)
        ChanRiskConfig(name="G8_DailyTrim_Strict_Realloc", top_div_mult=0.75, sell1_mult=0.50, sell2_mult=0.25, below_zs_mult=0.00, enable_buy23_recovery=True, stateful_recovery=False, realloc_mode="realloc", daily_risk_trim=True),
    ]

    rows: List[Dict[str, Any]] = []
    yearly_rows: List[Dict[str, Any]] = []

    def _record(label: str, res: Dict[str, Any], res3x: Dict[str, Any], state_counts: Dict[str, int] | None = None) -> None:
        boot = paired_block_bootstrap_risk_test(res["daily_returns"], base_rets, block_size=5, n_boot=1000) if label != "B0_Base_NoChan" else {}
        row = {
            "strategy": label,
            "total_return": res["total_return"],
            "ann_return": res["ann_return"],
            "max_drawdown": res["max_drawdown"],
            "sharpe": res["sharpe"],
            "sortino": res["sortino"],
            "calmar": res["calmar"],
            "avg_exposure": res["avg_exposure"],
            "ann_turnover": res["ann_turnover"],
            "phase_min_ann": res["phase_min_ann"],
            "phase_max_ann": res["phase_max_ann"],
            "cost3x_ann": res3x["ann_return"],
            "delta_ann": round(res["ann_return"] - base_res["ann_return"], 5),
            "delta_mdd": round(res["max_drawdown"] - base_res["max_drawdown"], 5),  # > 0 means shallower MDD!
            "delta_sharpe": round(res["sharpe"] - base_res["sharpe"], 3),
            "delta_calmar": round(res["calmar"] - base_res["calmar"], 3),
            "prob_beat_sharpe": boot.get("prob_beat_sharpe"),
            "prob_beat_calmar": boot.get("prob_beat_calmar"),
            "prob_shallower_mdd": boot.get("prob_shallower_mdd"),
            "delta_sharpe_ci95_low": boot.get("delta_sharpe_ci95_low"),
            "delta_sharpe_ci95_high": boot.get("delta_sharpe_ci95_high"),
        }
        rows.append(row)
        yearly_rows.append({"strategy": label, **res["by_year"]})

        p_str = (
            f"P(Sh>B)={boot['prob_beat_sharpe']:.1%} P(Cal>B)={boot['prob_beat_calmar']:.1%} P(MDD)={boot['prob_shallower_mdd']:.1%}"
            if boot
            else "BASELINE"
        )
        print(
            f"  [{label:<27}] ann={res['ann_return']:+6.2%} (tot={res['total_return']:+6.1%}) "
            f"mdd={res['max_drawdown']:+6.2%} sh={res['sharpe']:+.3f} cal={res['calmar']:.3f} "
            f"exp={res['avg_exposure']:4.0%} turn={res['ann_turnover']:4.1f}x "
            f"minPh={res['phase_min_ann']:+5.2%} 3x={res3x['ann_return']:+5.2%} | {p_str}",
            flush=True,
        )

    print("\n--- 对比结果 (5-Tranche 错峰周频, 消除调仓日运气, 2018-03 ~ 2026-12) ---", flush=True)
    _record("B0_Base_NoChan", base_res, base_3x)
    _record("B1_Binary_ChanVeto_Old", old_veto_res, old_veto_3x)

    state_summary: Dict[str, Any] = {}
    for gcfg in graded_specs:
        mult_mat, scounts = compute_graded_chan_risk_multipliers(cur_bars, chan_signals, gcfg)
        state_summary[gcfg.name] = scounts
        res = run_5tranche_chan_risk_backtest(
            bars_by_code=cur_bars,
            scores_by_date=sc_base,
            abs_ok_by_date=ab_base,
            vols_by_date=vol_base,
            benchmark_bars=bench_bars,
            eval_dates=eval_dates,
            risk_multiplier_by_date=mult_mat,
            risk_realloc_mode=gcfg.realloc_mode,
            daily_risk_trim=gcfg.daily_risk_trim,
        )
        res3x = run_5tranche_chan_risk_backtest(
            bars_by_code=cur_bars,
            scores_by_date=sc_base,
            abs_ok_by_date=ab_base,
            vols_by_date=vol_base,
            benchmark_bars=bench_bars,
            eval_dates=eval_dates,
            risk_multiplier_by_date=mult_mat,
            risk_realloc_mode=gcfg.realloc_mode,
            daily_risk_trim=gcfg.daily_risk_trim,
            slippage_bps=10.0,
        )
        _record(gcfg.name, res, res3x, scounts)

    pd.DataFrame(rows).to_csv(OUT_DIR / "graded_chan_risk_ablation.csv", index=False)
    pd.DataFrame(yearly_rows).to_csv(OUT_DIR / "graded_chan_risk_yearly.csv", index=False)
    (OUT_DIR / "summary.json").write_text(
        json.dumps(
            {
                "eval_window": [EVAL_START, EVAL_END],
                "signal_frequencies": sig_freq,
                "state_counts": state_summary,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n缠论分级风控 9 年消融实验完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
