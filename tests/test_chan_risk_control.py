"""Unit tests for Graded Chan Theory Risk-Management State Machine & Backtest Hook."""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from Debug.chan_risk_control import (
    ChanRiskConfig,
    compute_graded_chan_risk_multipliers,
)
from Debug.etf_rotation import (
    DailyBar,
    RotationConfig,
    compute_causal_daily_chan_signals,
    run_etf_rotation_backtest,
)


def _make_bars(closes: list[float], start: str = "2026-01-05") -> list[DailyBar]:
    d0 = datetime.strptime(start, "%Y-%m-%d")
    out = []
    cur = d0
    for c in closes:
        while cur.weekday() >= 5:
            cur += timedelta(days=1)
        out.append(DailyBar(date=cur.strftime("%Y-%m-%d"), open=c * 0.999, high=c * 1.015, low=c * 0.985, close=c, volume=1e6))
        cur += timedelta(days=1)
    return out


def test_graded_chan_risk_state_machine_hierarchy_and_recovery():
    # 30 bars in steady uptrend so close > MA20 holds cleanly from bar 20 onward
    bars = _make_bars([10.0 * (1.005 ** i) for i in range(30)])
    dates = [b.date for b in bars]
    chan = {d: {"below_zs_low": 0.0, "above_zs_high": 0.0, "sell1_active": 0.0, "sell2_active": 0.0, "top_divergence": 0.0, "buy23_recovery": 0.0} for d in dates}

    chan[dates[22]]["top_divergence"] = 1.0
    chan[dates[23]]["sell1_active"] = 1.0
    chan[dates[24]]["sell2_active"] = 1.0
    chan[dates[25]]["below_zs_low"] = 1.0
    # Day 26: buy2/3 recovery in uptrend -> restores 1.0!
    chan[dates[26]]["buy23_recovery"] = 1.0
    # Day 27: both sell1 and top_divergence active -> strictest cap (0.50) wins
    chan[dates[27]]["top_divergence"] = 1.0
    chan[dates[27]]["sell1_active"] = 1.0

    cfg = ChanRiskConfig(top_div_mult=0.75, sell1_mult=0.50, sell2_mult=0.25, below_zs_mult=0.0, enable_buy23_recovery=True, stateful_recovery=False)
    mult, counts = compute_graded_chan_risk_multipliers({"A": bars}, {"A": chan}, cfg)

    assert mult[dates[21]]["A"] == pytest.approx(1.00)
    assert mult[dates[22]]["A"] == pytest.approx(0.75)
    assert mult[dates[23]]["A"] == pytest.approx(0.50)
    assert mult[dates[24]]["A"] == pytest.approx(0.25)
    assert mult[dates[25]]["A"] == pytest.approx(0.00)
    assert mult[dates[26]]["A"] == pytest.approx(1.00)
    assert mult[dates[27]]["A"] == pytest.approx(0.50)
    assert counts["buy23_recovered"] == 1

    # Stateful mode: after sell1 on day 27 (0.50), day 28 with normal signals stays capped at 0.50 until recovery!
    cfg_st = ChanRiskConfig(top_div_mult=0.75, sell1_mult=0.50, sell2_mult=0.25, below_zs_mult=0.0, enable_buy23_recovery=True, stateful_recovery=True)
    chan[dates[29]]["buy23_recovery"] = 1.0
    mult_st, _ = compute_graded_chan_risk_multipliers({"A": bars}, {"A": chan}, cfg_st)
    assert mult_st[dates[27]]["A"] == pytest.approx(0.50)
    assert mult_st[dates[28]]["A"] == pytest.approx(0.50)  # Held until recovery
    assert mult_st[dates[29]]["A"] == pytest.approx(1.00)  # Restored by buy2/3 in uptrend!


def test_enriched_daily_chan_signals_strict_zero_lookahead():
    # Zig-zag trend with clear peaks and troughs so bi/zs/bsp & divergence exercise full replay
    wave = [10.0 + 0.05 * i + 0.8 * ((i % 10) - 4.5) * (1 if (i // 10) % 2 == 0 else -0.6) for i in range(90)]
    bars = _make_bars([max(5.0, x) for x in wave])
    sig_full = compute_causal_daily_chan_signals(bars)
    check_d = bars[65].date

    # Shock bars strictly after index 65 -> index 65 MUST remain bit-for-bit identical!
    bars_mut = list(bars[:66]) + [
        DailyBar(b.date, b.open * 2.5, b.high * 2.5, b.low * 2.5, b.close * 2.5, b.volume)
        for b in bars[66:]
    ]
    sig_mut = compute_causal_daily_chan_signals(bars_mut)
    for k in ("bi_dir", "above_zs_high", "below_zs_low", "sell1_active", "sell2_active", "buy23_recovery", "top_divergence", "chan_score"):
        assert sig_full[check_d][k] == pytest.approx(sig_mut[check_d][k], abs=1e-12), f"Leak in {k}"


def test_backtest_graded_risk_multiplier_and_daily_trim():
    bars_a = _make_bars([10.0] * 15)
    dates = [b.date for b in bars_a]
    scores = {d: {"A": 2.0} for d in dates}
    abs_ok = {d: {"A": True} for d in dates}
    vols = {d: {"A": 0.20} for d in dates}
    # Day 0 rebalance -> 100% weight on Day 1 open (mult=1.0).
    # Day 2 (non-rebalance day!) -> mult drops to 0.50 -> with daily_risk_trim=True, Day 3 open cuts exposure to ~50%!
    rm = {d: {"A": 1.0 if i < 2 else 0.5} for i, d in enumerate(dates)}

    cfg = RotationConfig(top_k=1, hold_rank_buffer=2, rebalance_freq_days=5, absolute_trend_filter=True, sizing_mode="equal", start_date=dates[0], end_date=dates[-1])
    res_weekly = run_etf_rotation_backtest({"A": bars_a}, scores, abs_ok, vols, cfg, risk_multiplier_by_date=rm, risk_realloc_mode="cash", daily_risk_trim=False)
    res_daily = run_etf_rotation_backtest({"A": bars_a}, scores, abs_ok, vols, cfg, risk_multiplier_by_date=rm, risk_realloc_mode="cash", daily_risk_trim=True)

    # On Day 3 (idx=3): weekly has NOT trimmed yet (~100% exposure), daily HAS trimmed at Day 3 open (~50% exposure)!
    assert res_weekly.daily_nav[3].exposure > 0.95
    assert 0.45 < res_daily.daily_nav[3].exposure < 0.55
    # On Day 6 (idx=6, right after Day 5 weekly rebalance): BOTH are trimmed to ~50%!
    assert 0.45 < res_weekly.daily_nav[6].exposure < 0.55
    assert 0.45 < res_daily.daily_nav[6].exposure < 0.55
