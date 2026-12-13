"""Unit tests for Direction 3A (`K_WEEK` × `K_DAY` Multi-Level Nesting) & All-Weather Synthesis."""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from Debug.chan_nested_allweather import (
    build_nested_wk_bot_div_matrices,
    make_chan_top_div_allweather_fn,
)
from Debug.etf_rotation import DailyBar


def _make_bars(closes: list[float], start: str = "2026-01-05") -> list[DailyBar]:
    d0 = datetime.strptime(start, "%Y-%m-%d")
    out = []
    cur = d0
    for c in closes:
        while cur.weekday() >= 5:
            cur += timedelta(days=1)
        out.append(DailyBar(date=cur.strftime("%Y-%m-%d"), open=c * 0.999, high=c * 1.01, low=c * 0.99, close=c, volume=1e6))
        cur += timedelta(days=1)
    return out


def test_nested_wk_bot_div_modes_and_strict_zero_lookahead():
    # Downtrend through day 14, then bounces cleanly above MA5 on day 16
    closes = [100.0 - 1.0 * i for i in range(15)] + [87.0, 90.0, 92.0, 93.0, 94.0]
    bars = _make_bars(closes)
    dates = [b.date for b in bars]
    sigs = {
        d: {"wk_bot_div_deg": 0.50 if i >= 13 else 0.0, "day_buy12": 0.0, "day_bot_div_deg": 0.0, "seg_buy_bsp": 0.0, "day_bi_dir": -1.0}
        for i, d in enumerate(dates)
    }
    sigs[dates[15]]["day_buy12"] = 1.0
    sigs[dates[16]]["day_bi_dir"] = 1.0

    # Raw allows day 14 (no daily confirmation), whereas `day_chan_buy` blocks day 14 and unlocks day 15!
    _, ab_raw, _ = build_nested_wk_bot_div_matrices({"A": bars}, {"A": sigs}, nest_mode="raw", wk_div_thr=0.35)
    _, ab_chan, _ = build_nested_wk_bot_div_matrices({"A": bars}, {"A": sigs}, nest_mode="day_chan_buy", wk_div_thr=0.35)
    _, ab_ma5, _ = build_nested_wk_bot_div_matrices({"A": bars}, {"A": sigs}, nest_mode="day_ma5", wk_div_thr=0.35)

    assert ab_raw[dates[14]]["A"] is True
    assert ab_chan[dates[14]]["A"] is False
    assert ab_chan[dates[15]]["A"] is True
    assert ab_ma5[dates[14]]["A"] is False
    assert ab_ma5[dates[16]]["A"] is True

    # Zero look-ahead check: shock bars strictly after day 16 -> day 16 scores & flags identical!
    bars_mut = list(bars[:17]) + [DailyBar(b.date, b.open * 0.2, b.high * 0.2, b.low * 0.2, b.close * 0.2, b.volume) for b in bars[17:]]
    sc1, ab1, _ = build_nested_wk_bot_div_matrices({"A": bars}, {"A": sigs}, nest_mode="day_ma5", wk_div_thr=0.35)
    sc2, ab2, _ = build_nested_wk_bot_div_matrices({"A": bars_mut}, {"A": sigs}, nest_mode="day_ma5", wk_div_thr=0.35)
    assert sc1[dates[16]]["A"] == pytest.approx(sc2[dates[16]]["A"], abs=1e-12)
    assert ab1[dates[16]]["A"] == ab2[dates[16]]["A"]


def test_nested_top_div_allweather_bond_switch():
    dates = ["2026-01-05", "2026-01-06"]
    base_fn = lambda t, d, s: {"A_Sector_5T": 0.30, "Gold": 0.30, "Bond_10Y": 0.40}
    sigs = {
        "A_Sector_5T": {
            "2026-01-05": {"wk_top_div_deg": 0.60, "day_top_div_deg": 0.0, "day_sell_any": 0.0, "day_bi_dir": 1.0},
            "2026-01-06": {"wk_top_div_deg": 0.60, "day_top_div_deg": 0.30, "day_sell_any": 0.0, "day_bi_dir": 1.0},
        },
        "Gold": {
            "2026-01-05": {"wk_top_div_deg": 0.10, "day_top_div_deg": 0.0, "day_sell_any": 0.0, "day_bi_dir": 1.0},
            "2026-01-06": {"wk_top_div_deg": 0.10, "day_top_div_deg": 0.0, "day_sell_any": 0.0, "day_bi_dir": 1.0},
        },
    }
    fn_wk_only = make_chan_top_div_allweather_fn(
        base_weight_fn=base_fn,
        offensive_sleeves=["A_Sector_5T", "Gold"],
        safe_haven_sleeve="Bond_10Y",
        macro_sigs_by_sleeve=sigs,
        wk_top_thr=0.50,
        trim_frac=0.50,
        require_daily_confirm=False,
    )
    fn_nested = make_chan_top_div_allweather_fn(
        base_weight_fn=base_fn,
        offensive_sleeves=["A_Sector_5T", "Gold"],
        safe_haven_sleeve="Bond_10Y",
        macro_sigs_by_sleeve=sigs,
        wk_top_thr=0.50,
        trim_frac=0.50,
        require_daily_confirm=True,
    )
    # Day 0: weekly top div fires WITHOUT daily confirmation -> wk_only trims, nested holds!
    w0_wk = fn_wk_only(0, dates, {})
    w0_ns = fn_nested(0, dates, {})
    assert w0_wk["A_Sector_5T"] == pytest.approx(0.15)
    assert w0_wk["Bond_10Y"] == pytest.approx(0.55)
    assert w0_ns["A_Sector_5T"] == pytest.approx(0.30)
    assert w0_ns["Bond_10Y"] == pytest.approx(0.40)

    # Day 1: BOTH weekly & daily top div fire -> nested trims identically!
    w1_ns = fn_nested(1, dates, {})
    assert w1_ns["A_Sector_5T"] == pytest.approx(0.15)
    assert w1_ns["Bond_10Y"] == pytest.approx(0.55)
    assert sum(w1_ns.values()) == pytest.approx(1.0)
