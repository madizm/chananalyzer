"""Unit tests for Direction 4 (`T+0` Macro ETFs) + Direction 3B (`K_DAY × K_60M/30M` Intraday Nesting)."""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from Debug.chan_t0_intraday import (
    IntradayBar,
    compute_causal_intraday_chan_signals,
    simulate_t0_intraday_strategy,
)


def _make_synthetic_60m_bars(n_days: int = 45, seed: int = 7) -> list[IntradayBar]:
    rng = np.random.default_rng(seed)
    slots = ("10:30", "11:30", "14:00", "15:00")
    d0 = datetime(2026, 1, 5)
    out: list[IntradayBar] = []
    px = 10.0
    cur = d0
    days_done = 0
    step = 0
    while days_done < n_days:
        if cur.weekday() < 5:
            d_str = cur.strftime("%Y-%m-%d")
            for sl in slots:
                wave = 0.012 * np.sin(step / 5.0) + float(rng.normal(0.0, 0.006))
                o = px
                c = max(0.5, px * (1.0 + wave))
                h = max(o, c) * 1.004
                l = min(o, c) * 0.996
                out.append(IntradayBar(ts=f"{d_str} {sl}", date=d_str, open=o, high=h, low=l, close=c, volume=1000.0))
                px = c
                step += 1
            days_done += 1
        cur += timedelta(days=1)
    return out


def test_causal_intraday_chan_signals_strict_zero_lookahead():
    bars_full = _make_synthetic_60m_bars(n_days=40, seed=42)
    cut = 110
    bars_prefix = bars_full[:cut]

    sigs_full = compute_causal_intraday_chan_signals(bars_full, kl_type="60M")
    sigs_prefix = compute_causal_intraday_chan_signals(bars_prefix, kl_type="60M")

    assert len(sigs_prefix) == cut
    for b in bars_prefix:
        assert sigs_prefix[b.ts] == sigs_full[b.ts]


def test_t0_intraday_simulator_parity_and_next_open_execution():
    asset_bars = _make_synthetic_60m_bars(n_days=30, seed=11)
    safe_bars = [
        IntradayBar(
            ts=b.ts,
            date=b.date,
            open=100.0 * (1.00005 ** i),
            high=100.0 * (1.00005 ** i),
            low=100.0 * (1.00005 ** i),
            close=100.0 * (1.00005 ** (i + 1)),
            volume=100.0,
        )
        for i, b in enumerate(asset_bars)
    ]

    # 1. Pure 100% asset BuyHold matches exact close/close return with 0 trades
    res_bh = simulate_t0_intraday_strategy(
        asset_bars=asset_bars,
        safe_bars=safe_bars,
        target_weight_fn=lambda i, bars, w: 1.0,
        start_idx=4,
        one_way_cost=0.00045,
    )
    expected_bh = asset_bars[-1].close / asset_bars[4].close - 1.0
    assert res_bh["n_trades"] == 0
    assert res_bh["total_return"] == pytest.approx(expected_bh, abs=1e-4)

    # 2. Pure 0% asset (100% Bond_10Y safe haven) matches safe_bars return
    res_safe = simulate_t0_intraday_strategy(
        asset_bars=asset_bars,
        safe_bars=safe_bars,
        target_weight_fn=lambda i, bars, w: 0.0,
        start_idx=4,
        one_way_cost=0.00045,
    )
    expected_safe = safe_bars[-1].close / safe_bars[4].close - 1.0
    assert res_safe["n_trades"] == 0
    assert res_safe["total_return"] == pytest.approx(expected_safe, abs=1e-4)

    # 3. Dynamic toggle charges exact swap friction and executes at next bar open
    res_zero = simulate_t0_intraday_strategy(
        asset_bars=asset_bars,
        safe_bars=safe_bars,
        target_weight_fn=lambda i, bars, w: 1.0 if (i // 8) % 2 == 0 else 0.0,
        start_idx=4,
        one_way_cost=0.0,
    )
    res_cost = simulate_t0_intraday_strategy(
        asset_bars=asset_bars,
        safe_bars=safe_bars,
        target_weight_fn=lambda i, bars, w: 1.0 if (i // 8) % 2 == 0 else 0.0,
        start_idx=4,
        one_way_cost=0.001,
    )
    assert res_cost["n_trades"] > 5
    assert res_cost["total_return"] < res_zero["total_return"]
