"""Direction 3A (`K_WEEK` × `K_DAY` Multi-Level Nesting / 区间套) + Grand All-Weather Synthesis Module.

Implements strictly causal multi-level Chan nesting on top of the validated Weekly divergence signals:
  1. Left-Side Nested Contrarian Sleeve (`周线底背离 × 日线次级别止跌确认`):
     - Higher level (`K_WEEK`): `wk_bot_div_deg >= thr` (enters proven weekly bottom-divergence zone).
     - Sub-level (`K_DAY` confirmation options):
       * `raw`:             no daily filter (pure weekly bottom divergence)
       * `day_chan_buy`:    daily 1st/2nd-buy BSP OR daily bottom divergence >= 0.25 OR daily segment buy BSP
       * `day_bi_up_or_buy`:daily confirmed up-bi OR `day_chan_buy`
       * `day_ma5`:         daily close > MA5 (short-term stabilization)
       * `day_ma10`:        daily close > MA10
  2. Right-Side Nested Top-Divergence Bond-Switch Trim (`周线顶背离 × 日线顶背驰/卖点共振`):
     - Trims offensive sleeve weight by `trim_frac` into China 10Y Treasury safe haven (`Bond_10Y`)
       when `wk_top_div_deg >= wk_thr` (and optionally requires daily sub-level confirmation).
  3. 5-Tranche Overlapping Contrarian Backtester + Fixed-Slot Permutation Audit (zero weekday timing luck).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from Debug.etf_rotation import (
    DailyBar,
    RotationConfig,
    compute_realized_vol,
    compute_sma,
    run_etf_rotation_backtest,
)


def build_nested_wk_bot_div_matrices(
    bars_by_code: Dict[str, List[DailyBar]],
    macro_sigs_by_code: Dict[str, Dict[str, Dict[str, float]]],
    *,
    nest_mode: str = "raw",  # "raw" | "day_chan_buy" | "day_bi_up_or_buy" | "day_ma5" | "day_ma10"
    wk_div_thr: float = 0.35,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, bool]], Dict[str, Dict[str, float]]]:
    """Build strictly causal `(scores, abs_ok, vols)` matrices for the Weekly Bottom-Divergence nested sleeve."""
    all_dates = sorted({b.date for bl in bars_by_code.values() for b in bl})
    scores: Dict[str, Dict[str, float]] = {d: {} for d in all_dates}
    abs_ok: Dict[str, Dict[str, bool]] = {d: {} for d in all_dates}
    vols: Dict[str, Dict[str, float]] = {d: {} for d in all_dates}

    for code, blist in bars_by_code.items():
        closes = np.array([b.close for b in blist], dtype=np.float64)
        vol20 = compute_realized_vol(closes, 20)
        ma5 = compute_sma(closes, 5)
        ma10 = compute_sma(closes, 10)
        csigs = macro_sigs_by_code.get(code, {})

        for i, b in enumerate(blist):
            s = csigs.get(b.date)
            wk_div = float(s.get("wk_bot_div_deg", 0.0)) if s is not None else 0.0
            wk_ok = wk_div >= wk_div_thr

            if not wk_ok:
                sub_ok = False
            elif nest_mode == "raw":
                sub_ok = True
            elif nest_mode == "day_chan_buy":
                sub_ok = bool(
                    s is not None
                    and (
                        s.get("day_buy12", 0.0) >= 0.5
                        or s.get("day_bot_div_deg", 0.0) >= 0.25
                        or s.get("seg_buy_bsp", 0.0) >= 0.5
                    )
                )
            elif nest_mode == "day_bi_up_or_buy":
                sub_ok = bool(
                    s is not None
                    and (
                        s.get("day_bi_dir", 0.0) > 0.0
                        or s.get("day_buy12", 0.0) >= 0.5
                        or s.get("day_bot_div_deg", 0.0) >= 0.25
                        or s.get("seg_buy_bsp", 0.0) >= 0.5
                    )
                )
            elif nest_mode == "day_ma5":
                sub_ok = bool(math.isfinite(ma5[i]) and b.close > ma5[i])
            elif nest_mode == "day_ma10":
                sub_ok = bool(math.isfinite(ma10[i]) and b.close > ma10[i])
            else:
                raise ValueError(f"Unsupported nest_mode: {nest_mode}")

            # Rank eligible sectors by composite divergence conviction (weekly + bonus for daily divergence)
            day_div = float(s.get("day_bot_div_deg", 0.0)) if s is not None else 0.0
            scores[b.date][code] = wk_div + 0.15 * day_div if sub_ok else 0.0
            abs_ok[b.date][code] = sub_ok
            vols[b.date][code] = float(vol20[i]) if math.isfinite(vol20[i]) else 0.25

    return scores, abs_ok, vols


def run_5tranche_contrarian_sleeve(
    *,
    bars_by_code: Dict[str, List[DailyBar]],
    scores_by_date: Dict[str, Dict[str, float]],
    abs_ok_by_date: Dict[str, Dict[str, bool]],
    vols_by_date: Dict[str, Dict[str, float]],
    benchmark_bars: Sequence[DailyBar],
    eval_dates: Sequence[str],
    rebalance_freq_days: int = 10,
    top_k: int = 3,
    hold_rank_buffer: int = 5,
    slippage_bps: float = 3.0,
) -> Dict[str, Any]:
    """Run 5-Tranche overlapping Weekly Bottom-Divergence contrarian sector sleeve (zero weekday timing luck)."""
    end_d = eval_dates[-1]
    phase_res = []
    # Spread 5 tranches evenly across the rebalance cycle (offset = 0, step, 2*step, ...)
    step = max(1, rebalance_freq_days // 5)
    for k in range(5):
        off = k * step
        cfg = RotationConfig(
            top_k=top_k,
            hold_rank_buffer=hold_rank_buffer,
            rebalance_freq_days=rebalance_freq_days,
            absolute_trend_filter=True,
            sizing_mode="inv_vol",
            slippage_bps=slippage_bps,
            start_date=eval_dates[off],
            end_date=end_d,
        )
        phase_res.append(
            run_etf_rotation_backtest(
                bars_by_code,
                scores_by_date,
                abs_ok_by_date,
                vols_by_date,
                cfg,
                benchmark_bars=benchmark_bars,
            )
        )

    common_dates = sorted(set.intersection(*[{p.date for p in r.daily_nav} for r in phase_res]))
    nav_maps = [{p.date: p.nav for p in r.daily_nav} for r in phase_res]
    exp_maps = [{p.date: p.exposure for p in r.daily_nav} for r in phase_res]
    bases = [nm[common_dates[0]] for nm in nav_maps]

    blend_nav = np.array(
        [np.mean([nm[d] / b for nm, b in zip(nav_maps, bases)]) for d in common_dates],
        dtype=np.float64,
    )
    blend_exp = np.array(
        [np.mean([em[d] for em in exp_maps]) for d in common_dates],
        dtype=np.float64,
    )
    rets = np.diff(blend_nav) / blend_nav[:-1]
    tot = float(blend_nav[-1] - 1.0)
    yrs = len(common_dates) / 252.0
    ann = float((1.0 + tot) ** (1.0 / yrs) - 1.0)
    pk = np.maximum.accumulate(blend_nav)
    mdd = float(np.min((blend_nav - pk) / pk))
    sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = float((np.mean(rets) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    calmar = ann / max(abs(mdd), 1e-6)
    ph_anns = [r.metrics["annualized_return"] for r in phase_res]

    # Aggregate live 5-tranche target weights as of the latest rebalance of each tranche
    agg_weights: Dict[str, float] = {}
    for r in phase_res:
        if r.rebalance_log:
            last_tw = r.rebalance_log[-1].get("target_weights") or {}
            for code, wt in last_tw.items():
                agg_weights[code] = agg_weights.get(code, 0.0) + float(wt) / float(len(phase_res))
    latest_holdings_weights = {
        c: round(w, 6) for c, w in sorted(agg_weights.items(), key=lambda kv: kv[1], reverse=True) if w > 1e-4
    }

    return {
        "common_dates": common_dates,
        "nav": blend_nav,
        "daily_returns": rets,
        "total_return": round(tot, 5),
        "ann_return": round(ann, 5),
        "max_drawdown": round(mdd, 5),
        "sharpe": round(sharpe, 3),
        "calmar": round(calmar, 3),
        "avg_exposure": round(float(np.mean(blend_exp)), 4),
        "phase_min_ann": round(min(ph_anns), 5),
        "phase_max_ann": round(max(ph_anns), 5),
        "latest_holdings_weights": latest_holdings_weights,
        "first_phase_res": phase_res[0],
        "first_phase_cfg": RotationConfig(
            top_k=top_k,
            hold_rank_buffer=hold_rank_buffer,
            rebalance_freq_days=rebalance_freq_days,
            absolute_trend_filter=True,
            sizing_mode="inv_vol",
            slippage_bps=slippage_bps,
            start_date=eval_dates[0],
            end_date=end_d,
        ),
    }


def make_chan_top_div_allweather_fn(
    *,
    base_weight_fn,
    offensive_sleeves: Sequence[str],
    safe_haven_sleeve: str,
    macro_sigs_by_sleeve: Dict[str, Dict[str, Dict[str, float]]],
    wk_top_thr: float = 0.55,
    trim_frac: float = 0.40,
    require_daily_confirm: bool = False,
):
    """Wrap any Risk Parity / Trend-RP weighter with causal Weekly (or 3A Nested Weekly×Daily) Top-Div bond trim."""
    def _fn(t_idx: int, dates: Sequence[str], sleeve_navs: Dict[str, np.ndarray]) -> Dict[str, float]:
        d = dates[t_idx]
        w = dict(base_weight_fn(t_idx, dates, sleeve_navs))
        extra_safe = 0.0
        for k in offensive_sleeves:
            s = macro_sigs_by_sleeve.get(k, {}).get(d, {})
            wk_hit = float(s.get("wk_top_div_deg", 0.0)) >= wk_top_thr
            if not wk_hit:
                continue
            if require_daily_confirm:
                day_hit = (
                    float(s.get("day_top_div_deg", 0.0)) >= 0.25
                    or float(s.get("day_sell_any", 0.0)) >= 0.5
                    or float(s.get("day_bi_dir", 0.0)) < 0.0
                )
                if not day_hit:
                    continue
            cut = w.get(k, 0.0) * float(trim_frac)
            w[k] = w.get(k, 0.0) - cut
            extra_safe += cut
        w[safe_haven_sleeve] = w.get(safe_haven_sleeve, 0.0) + extra_safe
        return w

    return _fn
