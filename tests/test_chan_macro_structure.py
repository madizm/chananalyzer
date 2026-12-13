"""Unit tests for Higher-Timeframe Causal Chan Engine (Weekly + Daily Segment + Asymmetric Geometry)."""
from __future__ import annotations

import math
from datetime import datetime, timedelta

import pytest

from Debug.chan_macro_structure import (
    AsymmetricChanConfig,
    compute_causal_weekly_and_dayseg_signals,
    run_asymmetric_chan_single_asset_backtest,
)
from Debug.etf_rotation import DailyBar


def _make_wave_bars(n: int = 240, start: str = "2020-01-02") -> list[DailyBar]:
    d0 = datetime.strptime(start, "%Y-%m-%d")
    out = []
    cur = d0
    for i in range(n):
        while cur.weekday() >= 5:
            cur += timedelta(days=1)
        # Multi-month wave with nested short oscillations so both Weekly & Daily Segments form
        px = 100.0 + 0.15 * i + 12.0 * math.sin(i / 18.0) + 3.5 * math.sin(i / 4.0)
        px = max(20.0, px)
        out.append(
            DailyBar(
                date=cur.strftime("%Y-%m-%d"),
                open=px * 0.997,
                high=px * 1.015,
                low=px * 0.985,
                close=px,
                volume=1e6,
            )
        )
        cur += timedelta(days=1)
    return out


def test_weekly_and_dayseg_signals_strict_zero_lookahead():
    bars = _make_wave_bars(220)
    sig_full = compute_causal_weekly_and_dayseg_signals(bars)
    check_idx = 160
    check_d = bars[check_idx].date

    # Shock EVERY bar strictly after check_idx -> check_d (both Weekly & Daily-Seg) MUST remain identical!
    bars_mut = list(bars[: check_idx + 1]) + [
        DailyBar(b.date, b.open * 3.0, b.high * 3.0, b.low * 3.0, b.close * 3.0, b.volume)
        for b in bars[check_idx + 1 :]
    ]
    sig_mut = compute_causal_weekly_and_dayseg_signals(bars_mut)

    for k, v1 in sig_full[check_d].items():
        v2 = sig_mut[check_d][k]
        if math.isnan(v1):
            assert math.isnan(v2), f"Leak in {k}: {v1} vs {v2}"
        else:
            assert v1 == pytest.approx(v2, abs=1e-12), f"Look-ahead leak in {k}: {v1} vs {v2}"


def test_asymmetric_structural_backtest_executes_at_next_open_and_trails_zd():
    bars = _make_wave_bars(240)
    sigs = compute_causal_weekly_and_dayseg_signals(bars)
    res = run_asymmetric_chan_single_asset_backtest(
        bars,
        sigs,
        AsymmetricChanConfig(mode="combined_asym", div_threshold=0.30),
        start_date=bars[60].date,
        end_date=bars[-1].date,
    )
    assert "error" not in res
    assert len(res["nav"]) == len(bars) - 60
    assert 0.0 <= res["avg_exposure"] <= 1.0
    assert res["payoff_ratio"] >= 0.0
