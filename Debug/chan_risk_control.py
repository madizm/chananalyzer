"""Graded Chan Theory Risk-Management State Machine for Sector ETF Rotation.

Repositioning Chan theory from a stock/ETF ranking factor to a **multi-tier risk controller**:
  - Normal uptrend:                    1.00x (maintain full target weight)
  - Daily Top Divergence (`顶背驰`):    0.75x (trim 25%)
  - Daily 1st-Sell (`一卖`, 1/1p):      0.50x (trim 50%)
  - Daily 2nd/3rd-Sell (`二/三卖`):     0.25x (further trim)
  - Break Below ZS Lower (`跌破中枢`):  0.00x (full exit)
  - Buy 2nd/3rd in Uptrend (`二/三买`): 1.00x (restore full weight)

All state transitions are strictly causal (`<= T` close only) and execute at `T+1` open.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from Debug.etf_rotation import (
    DailyBar,
    RotationConfig,
    RotationNavPoint,
    compute_sma,
    run_etf_rotation_backtest,
)


@dataclass(frozen=True)
class ChanRiskConfig:
    """Configurable multipliers for graded Chan structural risk control."""

    name: str = "graded_default"
    top_div_mult: float = 0.75      # 日线顶背驰 -> 降权 25%
    sell1_mult: float = 0.50        # 日线一卖 -> 降权 50%
    sell2_mult: float = 0.25        # 日线二/三卖 -> 进一步降权至 25%
    below_zs_mult: float = 0.00     # 跌破中枢下沿 -> 退出 (0%)
    enable_buy23_recovery: bool = True   # 上升趋势中二买/三买 -> 恢复 100% 权重
    stateful_recovery: bool = False      # True: 降权后持续保持直至二/三买或突破中枢上沿恢复; False: 仅在信号活跃窗口内降权
    realloc_mode: str = "cash"           # "cash" (降权留现金降波) | "realloc" (转配其他健康持仓)
    daily_risk_trim: bool = False        # True: 非调仓日触发更严重卖点/破中枢时次日开盘立即减仓
    recovery_ma_days: int = 20


def compute_graded_chan_risk_multipliers(
    bars_by_code: Dict[str, List[DailyBar]],
    chan_signals_by_code: Dict[str, Dict[str, Dict[str, float]]],
    cfg: ChanRiskConfig,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, int]]:
    """Compute strictly causal daily risk multipliers `date -> {code: m in [0.0, 1.0]}`.

    Also returns state-trigger counts across the full series for audit transparency.
    """
    mult_by_date: Dict[str, Dict[str, float]] = {}
    state_counts: Dict[str, int] = {
        "normal": 0,
        "top_divergence": 0,
        "sell1": 0,
        "sell2": 0,
        "below_zs": 0,
        "buy23_recovered": 0,
        "stateful_held_trim": 0,
    }

    for code, blist in bars_by_code.items():
        closes = np.array([b.close for b in blist], dtype=np.float64)
        ma = compute_sma(closes, cfg.recovery_ma_days)
        c_chan = chan_signals_by_code.get(code, {})
        cur_mult = 1.0

        for i, b in enumerate(blist):
            ch = c_chan.get(b.date)
            if ch is None:
                m = 1.0
                state = "normal"
            else:
                below_zs = ch.get("below_zs_low", 0.0) >= 0.5
                above_zs = ch.get("above_zs_high", 0.0) >= 0.5
                sell2 = ch.get("sell2_active", 0.0) >= 0.5
                sell1 = ch.get("sell1_active", 0.0) >= 0.5
                top_div = ch.get("top_divergence", 0.0) >= 0.5
                buy23 = ch.get("buy23_recovery", 0.0) >= 0.5
                in_uptrend = bool(math.isfinite(ma[i]) and b.close > ma[i])

                if below_zs:
                    m = float(cfg.below_zs_mult)
                    state = "below_zs"
                elif cfg.enable_buy23_recovery and buy23 and in_uptrend:
                    m = 1.0
                    state = "buy23_recovered"
                else:
                    # Instantaneous severity cap (strictest active risk signal wins)
                    cap = 1.0
                    state = "normal"
                    if top_div and cfg.top_div_mult < cap:
                        cap = float(cfg.top_div_mult)
                        state = "top_divergence"
                    if sell1 and cfg.sell1_mult < cap:
                        cap = float(cfg.sell1_mult)
                        state = "sell1"
                    if sell2 and cfg.sell2_mult < cap:
                        cap = float(cfg.sell2_mult)
                        state = "sell2"

                    if cfg.stateful_recovery:
                        # In stateful mode, once downgraded, hold the cap until buy2/3 recovery or clean ZS breakout
                        if cur_mult < 1.0 - 1e-9:
                            if above_zs and in_uptrend and cap >= 1.0 - 1e-9:
                                m = 1.0
                                state = "normal"
                            else:
                                m = min(cur_mult, cap)
                                if cap >= cur_mult - 1e-9:
                                    state = "stateful_held_trim"
                        else:
                            m = cap
                    else:
                        m = cap

            cur_mult = max(0.0, min(1.0, float(m)))
            mult_by_date.setdefault(b.date, {})[code] = cur_mult
            state_counts[state] = state_counts.get(state, 0) + 1

    return mult_by_date, state_counts


def paired_block_bootstrap_risk_test(
    strat_rets: np.ndarray,
    base_rets: np.ndarray,
    *,
    block_size: int = 5,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired 5-day moving-block bootstrap comparing risk-adjusted performance (Sharpe, Calmar, MDD, Return)."""
    n = min(len(strat_rets), len(base_rets))
    if n < 20:
        return {}
    s = strat_rets[:n]
    b = base_rets[:n]
    rng = np.random.default_rng(seed)
    blk = max(1, min(block_size, n))
    n_blocks = int(math.ceil(n / blk))
    max_start = max(1, n - blk + 1)

    beat_sharpe = 0
    beat_calmar = 0
    beat_mdd = 0
    beat_ret = 0
    d_sharpe = np.empty(n_boot, dtype=np.float64)
    d_calmar = np.empty(n_boot, dtype=np.float64)

    for k in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(st, st + blk) for st in starts])[:n]
        rs = s[idx]
        rb = b[idx]

        nav_s = np.cumprod(1.0 + rs)
        nav_b = np.cumprod(1.0 + rb)
        yrs = n / 252.0
        ann_s = float(nav_s[-1] ** (1.0 / yrs) - 1.0)
        ann_b = float(nav_b[-1] ** (1.0 / yrs) - 1.0)
        mdd_s = float(np.min(nav_s / np.maximum.accumulate(nav_s) - 1.0))
        mdd_b = float(np.min(nav_b / np.maximum.accumulate(nav_b) - 1.0))
        sh_s = float((np.mean(rs) / max(np.std(rs, ddof=1), 1e-12)) * math.sqrt(252.0))
        sh_b = float((np.mean(rb) / max(np.std(rb, ddof=1), 1e-12)) * math.sqrt(252.0))
        cal_s = ann_s / max(abs(mdd_s), 1e-6)
        cal_b = ann_b / max(abs(mdd_b), 1e-6)

        d_sharpe[k] = sh_s - sh_b
        d_calmar[k] = cal_s - cal_b
        if sh_s > sh_b:
            beat_sharpe += 1
        if cal_s > cal_b:
            beat_calmar += 1
        if mdd_s > mdd_b:  # less negative = shallower drawdown
            beat_mdd += 1
        if ann_s > ann_b:
            beat_ret += 1

    return {
        "prob_beat_sharpe": round(beat_sharpe / n_boot, 4),
        "prob_beat_calmar": round(beat_calmar / n_boot, 4),
        "prob_shallower_mdd": round(beat_mdd / n_boot, 4),
        "prob_beat_return": round(beat_ret / n_boot, 4),
        "delta_sharpe_ci95_low": round(float(np.percentile(d_sharpe, 2.5)), 3),
        "delta_sharpe_ci95_high": round(float(np.percentile(d_sharpe, 97.5)), 3),
        "delta_calmar_ci95_low": round(float(np.percentile(d_calmar, 2.5)), 3),
        "delta_calmar_ci95_high": round(float(np.percentile(d_calmar, 97.5)), 3),
    }


def run_5tranche_chan_risk_backtest(
    *,
    bars_by_code: Dict[str, List[DailyBar]],
    scores_by_date: Dict[str, Dict[str, float]],
    abs_ok_by_date: Dict[str, Dict[str, bool]],
    vols_by_date: Dict[str, Dict[str, float]],
    benchmark_bars: Sequence[DailyBar],
    eval_dates: Sequence[str],
    risk_multiplier_by_date: Optional[Dict[str, Dict[str, float]]] = None,
    risk_realloc_mode: str = "cash",
    daily_risk_trim: bool = False,
    slippage_bps: float = 3.0,
) -> Dict[str, Any]:
    """Run exact 5-Tranche overlapping weekly `MultiMom + InvVol` with optional graded Chan risk overlay."""
    end_d = eval_dates[-1]
    phase_res = []
    for off in range(5):
        cfg = RotationConfig(
            top_k=3,
            hold_rank_buffer=5,
            rebalance_freq_days=5,
            absolute_trend_filter=True,
            abs_ma_days=20,
            sizing_mode="inv_vol",
            slippage_bps=slippage_bps,
            start_date=eval_dates[off],
            end_date=end_d,
        )
        r = run_etf_rotation_backtest(
            bars_by_code,
            scores_by_date,
            abs_ok_by_date,
            vols_by_date,
            cfg,
            benchmark_bars=benchmark_bars,
            risk_multiplier_by_date=risk_multiplier_by_date,
            risk_realloc_mode=risk_realloc_mode,
            daily_risk_trim=daily_risk_trim,
        )
        phase_res.append(r)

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
    down_rets = rets[rets < 0]
    down_sd = float(np.std(down_rets, ddof=1)) if len(down_rets) > 1 else 0.0
    sortino = float((np.mean(rets) / down_sd) * math.sqrt(252.0)) if down_sd > 1e-12 else 0.0
    calmar = ann / max(abs(mdd), 1e-6)

    ph_anns = [r.metrics["annualized_return"] for r in phase_res]
    ph_mdds = [r.metrics["max_drawdown"] for r in phase_res]
    avg_turn = float(np.mean([r.metrics["ann_turnover"] for r in phase_res]))

    # Yearly calendar breakdown
    by_year: Dict[str, float] = {}
    years = sorted({d[:4] for d in common_dates})
    for yr in years:
        idxs = [i for i, d in enumerate(common_dates) if d.startswith(yr)]
        if len(idxs) < 2:
            continue
        i0 = max(0, idxs[0] - 1)
        by_year[yr] = round(float(blend_nav[idxs[-1]] / blend_nav[i0] - 1.0), 5)

    return {
        "common_dates": common_dates,
        "daily_returns": rets,
        "total_return": round(tot, 5),
        "ann_return": round(ann, 5),
        "max_drawdown": round(mdd, 5),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "calmar": round(calmar, 3),
        "avg_exposure": round(float(np.mean(blend_exp)), 4),
        "ann_turnover": round(avg_turn, 2),
        "phase_min_ann": round(min(ph_anns), 5),
        "phase_max_ann": round(max(ph_anns), 5),
        "phase_worst_mdd": round(min(ph_mdds), 5),
        "by_year": by_year,
    }
