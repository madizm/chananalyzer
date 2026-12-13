"""Unit tests for Direction 5: Cross-Sectional 26-Sector Chan Structure Breadth Thermometer."""
from __future__ import annotations

import numpy as np
import pytest

from Debug.chan_breadth import (
    build_breadth_adaptive_dual_nav,
    compute_cross_sectional_chan_breadth,
    make_breadth_enhanced_allweather_fn,
)


def test_cross_sectional_breadth_exact_fractions_and_zero_lookahead():
    dates = ["2026-01-05", "2026-01-06", "2026-01-07"]
    sector_sigs = {}
    for k in range(10):
        sector_sigs[f"SEC{k:02d}"] = {
            "2026-01-05": {
                "wk_top_div_deg": 0.50 if k < 3 else 0.0,
                "wk_bot_div_deg": 0.40 if k >= 8 else 0.0,
                "wk_above_zg": 1.0 if k < 6 else 0.0,
                "wk_below_zd": 1.0 if k >= 8 else 0.0,
                "wk_bi_dir": 1.0 if k < 7 else -1.0,
                "day_seg_dir": 1.0 if k < 5 else -1.0,
                "day_top_div_deg": 0.0,
                "day_bot_div_deg": 0.0,
            },
            "2026-01-06": {
                "wk_top_div_deg": 0.0,
                "wk_bot_div_deg": 0.60 if k < 4 else 0.0,
                "wk_above_zg": 0.0,
                "wk_below_zd": 1.0 if k < 5 else 0.0,
                "wk_bi_dir": -1.0,
                "day_seg_dir": -1.0,
                "day_top_div_deg": 0.0,
                "day_bot_div_deg": 0.50 if k < 2 else 0.0,
            },
            "2026-01-07": {
                "wk_top_div_deg": 0.90,
                "wk_bot_div_deg": 0.0,
                "wk_above_zg": 1.0,
                "wk_below_zd": 0.0,
                "wk_bi_dir": 1.0,
                "day_seg_dir": 1.0,
                "day_top_div_deg": 0.80,
                "day_bot_div_deg": 0.0,
            },
        }

    b_full = compute_cross_sectional_chan_breadth(sector_sigs, div_thr=0.35, min_active_sectors=10)
    # Truncating future date `2026-01-07` must leave `2026-01-05` & `2026-01-06` bit-for-bit identical
    sector_prefix = {c: {d: v for d, v in m.items() if d <= "2026-01-06"} for c, m in sector_sigs.items()}
    b_pref = compute_cross_sectional_chan_breadth(sector_prefix, div_thr=0.35, min_active_sectors=10)

    assert b_pref["2026-01-05"] == b_full["2026-01-05"]
    assert b_pref["2026-01-06"] == b_full["2026-01-06"]

    d0 = b_full["2026-01-05"]
    assert d0["pct_wk_top_div"] == pytest.approx(0.30)
    assert d0["pct_wk_bot_div"] == pytest.approx(0.20)
    assert d0["pct_wk_above_zg"] == pytest.approx(0.60)
    assert d0["pct_wk_below_zd"] == pytest.approx(0.20)
    assert d0["net_wk_zs_breadth"] == pytest.approx(0.40)
    assert d0["pct_wk_up_bi"] == pytest.approx(0.70)
    assert d0["pct_day_seg_up"] == pytest.approx(0.50)


def test_breadth_adaptive_dual_and_allweather_trim():
    dates = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
    mm_nav = [1.0, 1.02, 1.01, 1.03]
    bot_nav = [1.0, 1.00, 1.05, 1.06]
    breadth = {
        "2026-01-05": {"pct_wk_bot_div": 0.0, "pct_wk_top_div": 0.05, "pct_wk_below_zd": 0.10},
        "2026-01-06": {"pct_wk_bot_div": 0.30, "pct_wk_top_div": 0.25, "pct_wk_below_zd": 0.20},
        "2026-01-07": {"pct_wk_bot_div": 0.0, "pct_wk_top_div": 0.05, "pct_wk_below_zd": 0.60},
        "2026-01-08": {"pct_wk_bot_div": 0.0, "pct_wk_top_div": 0.0, "pct_wk_below_zd": 0.10},
    }

    nav, rets, wl = build_breadth_adaptive_dual_nav(
        common_dates=dates,
        mm_nav=mm_nav,
        bot_nav=bot_nav,
        breadth_by_date=breadth,
        scale_mult=1.5,
        max_left_weight=0.40,
        one_way_cost=0.0,
    )
    # Day 0->1: breadth[day0]=0 -> w_left=0 -> pure mm return (+2%)
    assert wl[0] == pytest.approx(0.0)
    assert rets[0] == pytest.approx(0.02)
    # Day 1->2: breadth[day1]=0.30 -> clipped to 0.40 -> 0.6*mm + 0.4*bot
    assert wl[1] == pytest.approx(0.40)
    expected_r1 = 0.60 * (1.01 / 1.02 - 1.0) + 0.40 * (1.05 / 1.00 - 1.0)
    assert rets[1] == pytest.approx(expected_r1, abs=1e-8)

    # All-Weather breadth trim shifts exactly `trim_frac` of A_share to Bond_10Y when triggered
    base_fn = lambda i, ds, navs: {"A_Dual": 0.30, "Gold": 0.30, "Bond_10Y": 0.40}
    wrapped = make_breadth_enhanced_allweather_fn(
        base_weight_fn=base_fn,
        a_share_sleeve="A_Dual",
        safe_haven_sleeve="Bond_10Y",
        breadth_by_date=breadth,
        top_breadth_thr=0.20,
        trim_frac=0.40,
        zs_below_thr=0.50,
        zs_trim_frac=0.30,
    )
    # Day 0: neither triggered
    w0 = wrapped(0, dates, {})
    assert w0["A_Dual"] == pytest.approx(0.30)
    assert w0["Bond_10Y"] == pytest.approx(0.40)
    # Day 1: pct_wk_top_div=0.25 >= 0.20 -> trim 40% of 0.30 = 0.12 to Bond_10Y
    w1 = wrapped(1, dates, {})
    assert w1["A_Dual"] == pytest.approx(0.18)
    assert w1["Bond_10Y"] == pytest.approx(0.52)
    assert sum(w1.values()) == pytest.approx(1.0)
    # Day 2: pct_wk_below_zd=0.60 >= 0.50 -> trim 30% of 0.30 = 0.09 to Bond_10Y
    w2 = wrapped(2, dates, {})
    assert w2["A_Dual"] == pytest.approx(0.21)
    assert w2["Bond_10Y"] == pytest.approx(0.49)
