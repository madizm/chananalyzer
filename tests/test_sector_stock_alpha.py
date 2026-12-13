"""Unit tests for Sector ETF Rotation + High-Liquidity Stock 2nd-BSP Alpha engine."""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from Debug.etf_rotation import CURATED_SECTOR_POOL
from Debug.sector_stock_alpha import (
    SECTOR_TO_TDX_INDUSTRIES,
    build_causal_stock_sector_features_and_labels,
    build_industry_to_sectors_map,
    compute_net_forward_return,
    match_stock_to_active_strong_sector,
    precompute_causal_daily_series,
)


def _make_daily_dict(closes: list[float], start: str = "2026-01-05") -> dict[str, tuple[float, float, float, float, float]]:
    d0 = datetime.strptime(start, "%Y-%m-%d")
    out = {}
    cur = d0
    for idx, c in enumerate(closes):
        while cur.weekday() >= 5:
            cur += timedelta(days=1)
        out[cur.strftime("%Y-%m-%d")] = (c * 0.998, c * 1.01, c * 0.99, c, 1e8 * (1.0 + 0.01 * (idx % 5)))
        cur += timedelta(days=1)
    return out


def test_sector_to_tdx_industries_covers_all_26_sectors():
    assert set(CURATED_SECTOR_POOL) == set(SECTOR_TO_TDX_INDUSTRIES.keys())
    for sec, inds in SECTOR_TO_TDX_INDUSTRIES.items():
        assert len(inds) >= 1


def test_match_stock_to_active_strong_sector_respects_rank_and_abs_filter():
    inv = build_industry_to_sectors_map()
    # Ranking: 000932.SH (#1, abs_ok=False -> skipped!), 000685.SH (#1 eligible), 000993.SH (#2 eligible)
    prev_rank = [
        ("000932.SH", 2.0, False),
        ("000685.SH", 1.5, True),
        ("000993.SH", 1.2, True),
        ("399986.SZ", 0.9, True),
    ]
    # 半导体 maps to both 000685.SH and 000993.SH -> must pick higher-ranked 000685.SH (#1)
    m = match_stock_to_active_strong_sector("半导体", prev_rank, top_k=3, require_abs_ok=True, ind_to_sectors=inv)
    assert m is not None
    assert m[0] == "000685.SH" and m[1] == 1

    # 食品加工 maps to 000932.SH which failed abs_ok -> must return None!
    assert match_stock_to_active_strong_sector("食品加工", prev_rank, top_k=3, require_abs_ok=True, ind_to_sectors=inv) is None

    # 消费电子 maps to 000993.SH (#2 eligible) -> matched for top_k=2, excluded for top_k=1
    m2 = match_stock_to_active_strong_sector("消费电子", prev_rank, top_k=2, require_abs_ok=True, ind_to_sectors=inv)
    assert m2 is not None and m2[0] == "000993.SH" and m2[1] == 2
    assert match_stock_to_active_strong_sector("消费电子", prev_rank, top_k=1, require_abs_ok=True, ind_to_sectors=inv) is None


def test_causal_features_zero_lookahead_and_exact_net_alpha_friction():
    n = 90
    s_closes = [10.0 * (1.003 ** i) for i in range(n)]
    e_closes = [100.0 * (1.001 ** i) for i in range(n)]
    s_bars = _make_daily_dict(s_closes)
    e_bars = _make_daily_dict(e_closes)
    dates = sorted(s_bars.keys())
    sig_d = dates[65]

    s_ser = precompute_causal_daily_series(s_bars)
    e_ser = precompute_causal_daily_series(e_bars)
    f1 = build_causal_stock_sector_features_and_labels(stock_series=s_ser, sector_series=e_ser, signal_date=sig_d, horizons=(5, 10))
    assert f1 is not None
    assert f1["prev_date"] == dates[64]
    assert f1["entry_date"] == dates[66]
    assert f1["daily_above_ma20"] is True
    assert f1["daily_bull_align"] is True
    assert f1["sf_rel_ret_20d"] > 0.0

    # Verify exact friction-adjusted Alpha_vs_ETF_5d
    exp_s = compute_net_forward_return(s_bars[dates[66]][0], s_bars[dates[70]][3], is_etf=False)
    exp_e = compute_net_forward_return(e_bars[dates[66]][0], e_bars[dates[70]][3], is_etf=True)
    assert f1["stock_net_ret_5d"] == pytest.approx(exp_s, rel=1e-9)
    assert f1["etf_net_ret_5d"] == pytest.approx(exp_e, rel=1e-9)
    assert f1["alpha_vs_etf_5d"] == pytest.approx(exp_s - exp_e, rel=1e-9)

    # Strict zero look-ahead: shock ALL bars on or after sig_d -> causal features MUST stay identical!
    s_bars_mut = dict(s_bars)
    e_bars_mut = dict(e_bars)
    for d in dates[65:]:
        o, h, l, c, amt = s_bars_mut[d]
        s_bars_mut[d] = (o * 0.5, h * 0.5, l * 0.5, c * 0.5, amt * 10.0)
        eo, eh, el, ec, eamt = e_bars_mut[d]
        e_bars_mut[d] = (eo * 2.0, eh * 2.0, el * 2.0, ec * 2.0, eamt * 0.1)

    f2 = build_causal_stock_sector_features_and_labels(
        stock_series=precompute_causal_daily_series(s_bars_mut),
        sector_series=precompute_causal_daily_series(e_bars_mut),
        signal_date=sig_d,
        horizons=(5, 10),
    )
    assert f2 is not None
    for k in (
        "daily_above_ma20", "daily_ma20_rising", "daily_bull_align",
        "sf_dist_ma20", "sf_dist_ma60", "sf_ma20_slope5",
        "sf_rel_ret_5d", "sf_rel_ret_10d", "sf_rel_ret_20d",
        "sf_rel_vol_20d", "sf_amt_ratio_5_20", "sf_log_amt20",
    ):
        assert f1[k] == pytest.approx(f2[k], rel=1e-12), f"Look-ahead leak detected in {k}!"
