"""Unit tests for strictly causal Cross-Asset All-Weather Allocation Engine."""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from Debug.cross_asset_allocation import (
    align_sleeve_nav_series,
    make_causal_risk_parity_fn,
    make_static_weight_fn,
    make_trend_protected_risk_parity_fn,
    precompute_sleeve_signals,
    simulate_causal_multi_asset_portfolio,
)


def _make_dates(n: int, start: str = "2020-01-02") -> list[str]:
    d0 = datetime.strptime(start, "%Y-%m-%d")
    out = []
    cur = d0
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return out


def test_risk_parity_caps_and_trend_safe_haven_transfer():
    dates = _make_dates(5)
    vol_map = {
        "eq": {d: 0.20 for d in dates},
        "gold": {d: 0.15 for d in dates},
        "bond": {d: 0.03 for d in dates},  # ultra low vol -> uncapped would be ~75%
    }
    rp_fn = make_causal_risk_parity_fn(
        sleeves=["eq", "gold", "bond"],
        full_vol_series=vol_map,
        max_weight_by_sleeve={"bond": 0.45},
    )
    w = rp_fn(0, dates, {})
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)
    assert w["bond"] == pytest.approx(0.45, abs=1e-9)
    assert w["gold"] > w["eq"]  # lower vol gold gets larger share of remaining 55%

    # When `eq` trend turns False, its entire weight must transfer to `bond` safe haven!
    trend_map = {
        "eq": {d: False for d in dates},
        "gold": {d: True for d in dates},
    }
    tp_fn = make_trend_protected_risk_parity_fn(
        offensive_sleeves=["eq", "gold"],
        safe_haven_sleeve="bond",
        full_vol_series=vol_map,
        full_trend_ok=trend_map,
        max_safe_base_weight=0.45,
    )
    w_tp = tp_fn(0, dates, {})
    assert w_tp["eq"] == pytest.approx(0.0, abs=1e-9)
    assert w_tp["gold"] == pytest.approx(w["gold"], abs=1e-9)
    assert w_tp["bond"] == pytest.approx(w["bond"] + w["eq"], abs=1e-9)
    assert sum(w_tp.values()) == pytest.approx(1.0, abs=1e-9)


def test_cross_asset_simulator_strict_zero_lookahead_and_lag():
    n = 100
    dates = _make_dates(n)
    rng = np.random.default_rng(7)
    r_a = 0.0005 + rng.normal(0.0, 0.012, size=n)
    r_b = 0.0002 + rng.normal(0.0, 0.003, size=n)
    nav_a = np.cumprod(1.0 + r_a)
    nav_b = np.cumprod(1.0 + r_b)
    raw = {
        "A": {d: float(nav_a[i]) for i, d in enumerate(dates)},
        "B": {d: float(nav_b[i]) for i, d in enumerate(dates)},
    }
    common, aligned = align_sleeve_nav_series(raw, start_date=dates[0], end_date=dates[-1])
    vol1, tr1, _ = precompute_sleeve_signals(raw, vol_window=20, trend_ma_days=20)
    fn1 = make_trend_protected_risk_parity_fn(
        offensive_sleeves=["A"],
        safe_haven_sleeve="B",
        full_vol_series=vol1,
        full_trend_ok=tr1,
        max_safe_base_weight=0.50,
    )
    res1 = simulate_causal_multi_asset_portfolio(dates=common, sleeve_navs=aligned, weight_schedule_fn=fn1, rebalance_freq_days=10)

    # Shock ALL sleeve prices strictly after index 70 -> portfolio NAV through index 70 MUST remain bit-for-bit identical!
    raw_mut = {
        "A": {d: float(nav_a[i] * (3.0 if i > 70 else 1.0)) for i, d in enumerate(dates)},
        "B": {d: float(nav_b[i] * (0.4 if i > 70 else 1.0)) for i, d in enumerate(dates)},
    }
    common2, aligned2 = align_sleeve_nav_series(raw_mut, start_date=dates[0], end_date=dates[-1])
    vol2, tr2, _ = precompute_sleeve_signals(raw_mut, vol_window=20, trend_ma_days=20)
    fn2 = make_trend_protected_risk_parity_fn(
        offensive_sleeves=["A"],
        safe_haven_sleeve="B",
        full_vol_series=vol2,
        full_trend_ok=tr2,
        max_safe_base_weight=0.50,
    )
    res2 = simulate_causal_multi_asset_portfolio(dates=common2, sleeve_navs=aligned2, weight_schedule_fn=fn2, rebalance_freq_days=10)

    np.testing.assert_allclose(res1["nav"][:71], res2["nav"][:71], rtol=0.0, atol=1e-12)
