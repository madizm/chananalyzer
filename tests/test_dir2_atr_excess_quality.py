"""Unit tests for Direction 2: ATR-adaptive & benchmark-excess Triple-Barrier, sector ranks, and daily CS-AUC."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from Debug.bsp_market_context import (
    BenchmarkBarStore,
    MarketContextStore,
    compute_atr_pct,
    extract_atr_normalized_features,
)
from Debug.bsp_model_core import compute_daily_cs_auc
from Debug.bsp_point_in_time_label import (
    PendingQualitySample,
    evaluate_quality_step,
    resolve_quality_barriers,
)


def _bars(specs):
    return [SimpleNamespace(open=o, high=h, low=l, close=c) for o, h, l, c in specs]


def test_compute_atr_pct_and_normalized_features():
    # Low volatility blue chip (~1% bar range)
    low_vol = _bars([(10.0, 10.05, 9.95, 10.0)] * 15)
    atr_low = compute_atr_pct(low_vol, 14, period=14)
    assert atr_low == pytest.approx(0.01, rel=1e-4)

    # High volatility growth stock (~5% bar range)
    high_vol = _bars([(10.0, 10.25, 9.75, 10.0)] * 15)
    atr_high = compute_atr_pct(high_vol, 14, period=14)
    assert atr_high == pytest.approx(0.05, rel=1e-4)

    bi = SimpleNamespace(amp=lambda: 0.4, get_begin_val=lambda: 10.0)
    f_low = extract_atr_normalized_features(low_vol, 14, bi)
    f_high = extract_atr_normalized_features(high_vol, 14, bi)
    # Same 4% move is 4.0 ATR for low-vol stock vs 0.8 ATR for high-vol stock
    assert f_low["bi_amp_in_atr"] == pytest.approx(4.0, rel=1e-3)
    assert f_high["bi_amp_in_atr"] == pytest.approx(0.8, rel=1e-3)


def test_resolve_quality_barriers_scales_with_atr_and_clamps():
    low_vol = _bars([(10.0, 10.02, 9.98, 10.0)] * 15)  # 0.4% ATR -> clamped to min_tp/min_sl
    tp_low, sl_low = resolve_quality_barriers(quality_mode="atr", final_klus=low_vol, decision_pos=14)
    assert tp_low == pytest.approx(0.025)
    assert sl_low == pytest.approx(0.015)

    mid_vol = _bars([(10.0, 10.10, 9.90, 10.0)] * 15)  # 2.0% ATR -> 7.0% / 4.2%
    tp_mid, sl_mid = resolve_quality_barriers(quality_mode="atr", final_klus=mid_vol, decision_pos=14)
    assert tp_mid == pytest.approx(0.070, rel=1e-3)
    assert sl_mid == pytest.approx(0.042, rel=1e-3)
    assert tp_mid / sl_mid == pytest.approx(3.5 / 2.1, rel=1e-3)


def test_evaluate_quality_step_excess_atr_strips_market_beta_and_enforces_t1():
    sample = SimpleNamespace()
    pending = PendingQualitySample(
        sample=sample,
        sample_key=("000001", "buy", "t0", "t1", "down"),
        decision_klu_idx=10,
        decision_date="2026-05-11",
        entry_price=10.0,
        target_is_buy=True,
        eff_take_profit=0.04,
        eff_stop_loss=0.024,
        benchmark_entry_price=4000.0,
    )

    # Same-day rally (+6%) CANNOT exit on buy due to A-share T+1
    res_same_day = evaluate_quality_step(
        pending=pending,
        bar_high=10.6,
        bar_low=10.0,
        bar_close=10.5,
        current_date="2026-05-11",
        decision_klu_idx=11,
        horizon_bars=24,
        enforce_t1=True,
        quality_mode="excess_atr",
        benchmark_close=4000.0,
    )
    assert res_same_day is None

    # Next day stock rises +4.5% (low +3.5%), BUT benchmark surges +5.0% -> excess gain -0.5%, excess dd -1.5% (neither TP nor SL)
    res_beta_only = evaluate_quality_step(
        pending=pending,
        bar_high=10.45,
        bar_low=10.35,
        bar_close=10.40,
        current_date="2026-05-12",
        decision_klu_idx=12,
        horizon_bars=24,
        enforce_t1=True,
        quality_mode="excess_atr",
        benchmark_close=4200.0,  # +5.0%
    )
    assert res_beta_only is None

    # Bar 13: stock hits +5.5% while benchmark is +1.0% -> excess = +4.5% >= 4.0% TP!
    res_alpha = evaluate_quality_step(
        pending=pending,
        bar_high=10.55,
        bar_low=10.30,
        bar_close=10.50,
        current_date="2026-05-12",
        decision_klu_idx=13,
        horizon_bars=24,
        enforce_t1=True,
        quality_mode="excess_atr",
        benchmark_close=4040.0,  # +1.0%
    )
    assert res_alpha is not None
    assert res_alpha["label"] == 1
    assert res_alpha["exit_reason"] == "quality_take_profit"
    assert res_alpha["excess_return"] == pytest.approx(0.04)
    assert res_alpha["r_multiple"] == pytest.approx(0.04 / 0.024, rel=1e-3)


def test_benchmark_bar_store_causal_lookup(tmp_path: Path):
    db = tmp_path / "bench.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE kline_data (code TEXT, kl_type TEXT, date TEXT, close REAL)")
        conn.executemany(
            "INSERT INTO kline_data VALUES (?, ?, ?, ?)",
            [
                ("000300.SH", "30M", "2026/05/11 10:00", 3800.0),
                ("000300.SH", "30M", "2026/05/11 10:30", 3820.0),
            ],
        )
    store = BenchmarkBarStore(benchmark_code="000300.SH", kl_type="30M", db_path=db)
    assert store.get_close("2026/05/11 10:30") == pytest.approx(3820.0)
    # Missing exact bar falls back to latest prior bar, never future bar
    assert store.get_close("2026/05/11 10:15") == pytest.approx(3800.0)
    assert store.get_close("2026/05/11 09:45") is None


def test_market_context_sector_cross_sectional_ranks(tmp_path: Path):
    db = tmp_path / "ranks.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE stock_info (code TEXT PRIMARY KEY, name TEXT, industry TEXT, area TEXT)")
        conn.execute(
            """
            CREATE TABLE industry_breadth_daily (
                date TEXT, source TEXT, sector TEXT, metric TEXT,
                short REAL, mid REAL, long REAL, position REAL,
                short_up INTEGER, mid_up INTEGER, long_up INTEGER
            )
            """
        )
        conn.executemany(
            "INSERT INTO stock_info VALUES (?, ?, ?, ?)",
            [
                ("000001", "A", "弱势行业", ""),
                ("000002", "B", "中等行业", ""),
                ("000003", "C", "领涨行业", ""),
            ],
        )
        conn.executemany(
            "INSERT INTO industry_breadth_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("2026-05-08", "industry", "弱势行业", "price", 15.0, 20.0, 25.0, 20.0, 0, 0, 0),
                ("2026-05-08", "industry", "中等行业", "price", 50.0, 50.0, 50.0, 50.0, 1, 0, 0),
                ("2026-05-08", "industry", "领涨行业", "price", 85.0, 75.0, 70.0, 80.0, 1, 1, 1),
            ],
        )
    store = MarketContextStore(db_path=db)
    f_low = store.get_features("000001", "2026/05/11 10:00")
    f_mid = store.get_features("000002", "2026/05/11 10:00")
    f_high = store.get_features("000003", "2026/05/11 10:00")
    assert f_low["ind_price_short_rank"] == pytest.approx(0.0)
    assert f_mid["ind_price_short_rank"] == pytest.approx(0.5)
    assert f_high["ind_price_short_rank"] == pytest.approx(1.0)


def test_compute_daily_cs_auc_separates_cross_day_shift():
    # Day 1 has low base scores (0.1..0.2) but perfect within-day ranking
    # Day 2 has high base scores (0.8..0.9) and also perfect within-day ranking
    samples = []
    probs = []
    for i in range(12):
        lbl = 1 if i >= 6 else 0
        samples.append(SimpleNamespace(open_time="2026/05/11 10:30", label=lbl))
        probs.append(0.10 + i * 0.01)
    for i in range(12):
        lbl = 1 if i >= 6 else 0
        samples.append(SimpleNamespace(open_time="2026/05/12 10:30", label=lbl))
        probs.append(0.80 + i * 0.01)

    cs_auc = compute_daily_cs_auc(samples, probs, min_daily_samples=10)
    assert cs_auc == pytest.approx(1.0)
