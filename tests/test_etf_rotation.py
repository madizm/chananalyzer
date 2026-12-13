"""Unit tests for strictly causal Index / Sector ETF rotation engine."""
from __future__ import annotations

import numpy as np
import pytest

from Debug.etf_rotation import (
    DailyBar,
    RotationConfig,
    build_score_matrix,
    compute_causal_daily_chan_signals,
    compute_r2_slope_score,
    run_etf_rotation_backtest,
    run_rotation_permutation_test,
)


def _make_trend_bars(start_px: float, daily_ret: float, n: int = 40) -> list[DailyBar]:
    bars = []
    px = start_px
    for i in range(n):
        d = f"2026-01-{i+1:02d}" if i < 31 else f"2026-02-{i-30:02d}"
        o = px
        c = px * (1.0 + daily_ret)
        bars.append(DailyBar(date=d, open=o, high=max(o, c) * 1.005, low=min(o, c) * 0.995, close=c, volume=1e6))
        px = c
    return bars


def test_r2_slope_rewards_smooth_uptrend_and_is_strictly_causal():
    up = np.array([10.0 * (1.01 ** i) for i in range(30)])
    noisy = up.copy()
    noisy[::2] *= 1.08
    noisy[1::2] *= 0.92
    s_up = compute_r2_slope_score(up, window=20)
    s_noisy = compute_r2_slope_score(noisy, window=20)
    assert s_up[-1] > s_noisy[-1] > 0.0

    # Mutating day 29 MUST NOT change day 28 score
    up_mut = up.copy()
    up_mut[-1] = 1.0
    assert compute_r2_slope_score(up_mut, window=20)[28] == pytest.approx(s_up[28], abs=1e-12)


def test_etf_rotation_executes_at_next_open_with_cash_defense_and_zero_lookahead():
    # ETF A trends up steadily; ETF B trends down steadily -> Dual Momentum must pick ONLY A
    bars_a = _make_trend_bars(10.0, +0.01, n=35)
    bars_b = _make_trend_bars(10.0, -0.01, n=35)
    bars = {"A": bars_a, "B": bars_b}

    dates, scores, abs_ok, vols = build_score_matrix(bars, strategy_type="r2_slope_20")
    cfg = RotationConfig(
        top_k=2,
        hold_rank_buffer=2,
        rebalance_freq_days=5,
        absolute_trend_filter=True,
        abs_ma_days=10,
        commission_rate=0.0,
        slippage_bps=0.0,
        start_date=dates[22],
    )
    res = run_etf_rotation_backtest(bars, scores, abs_ok, vols, cfg)
    assert res.metrics["total_return"] > 0.0
    # Because B fails absolute trend filter, 1 of 2 slots MUST remain in cash (exposure <= 0.55)
    assert 0.35 <= res.metrics["avg_exposure"] <= 0.56
    assert all("B" not in pt.holdings for pt in res.daily_nav)

    # Zero look-ahead check: changing the final day's close of A MUST NOT change any earlier NAV or rebalance target!
    bars_mut = {
        "A": bars_a[:-1] + [DailyBar(bars_a[-1].date, bars_a[-1].open, 50.0, 1.0, 1.0, 1e6)],
        "B": bars_b,
    }
    _, sc_m, abs_m, vol_m = build_score_matrix(bars_mut, strategy_type="r2_slope_20")
    res_mut = run_etf_rotation_backtest(bars_mut, sc_m, abs_m, vol_m, cfg)
    assert res_mut.daily_nav[-2].equity == pytest.approx(res.daily_nav[-2].equity, abs=1e-6)
    assert res_mut.rebalance_log == res.rebalance_log

    # Permutation test smoke check
    perm = run_rotation_permutation_test(bars_by_code=bars, ml_result=res, cfg=cfg, n_seeds=20)
    assert perm["selection_alpha"] > 0.0


def test_causal_daily_chan_signals_have_zero_lookahead():
    # Build alternating swing wave so daily Chan forms real fractals & bis
    prices = [10, 10.5, 11.0, 11.5, 12.0, 11.4, 10.8, 10.2, 9.6, 9.2, 9.8, 10.4, 11.1, 11.8, 12.6, 12.1, 11.5, 10.9, 11.4, 12.2, 13.0]
    bars = [
        DailyBar(date=f"2026-03-{i+1:02d}", open=p * 0.995, high=p * 1.01, low=p * 0.99, close=float(p), volume=1e6)
        for i, p in enumerate(prices)
    ]
    sig_full = compute_causal_daily_chan_signals(bars)
    sig_trunc = compute_causal_daily_chan_signals(bars[:16])
    # Day 16 (`bars[15]`) signal MUST be 100% identical whether future days 17..21 exist or not!
    assert sig_full[bars[15].date] == sig_trunc[bars[15].date]
