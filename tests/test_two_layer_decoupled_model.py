"""Unit tests for the explicit two-layer decoupled model (Layer 1 Timing × Layer 2 Cross-Sectional Ranker)."""
from __future__ import annotations

import numpy as np
import pytest

from Debug.bsp_portfolio_backtest import BacktestConfig, Bar, SignalCandidate, run_portfolio_backtest
from Debug.bsp_two_layer_model import (
    MARKET_TIMING_FEATURE_NAMES,
    PureCrossSectionalRanker,
    build_causal_market_features,
    build_rule_timing_gate,
    filter_candidates_within_session_topk,
    fit_ml_timing_gate_for_fold,
    strip_market_timing_columns,
)


def test_strip_market_timing_columns_removes_exact_timing_features():
    meta = {
        "bi_amp": 0,
        "mkt_price_hot_ratio": 1,
        "mkt_price_ice_ratio": 2,
        "rps20": 3,
    }
    X = np.array([[1.0, 0.9, 0.1, 80.0], [2.0, 0.9, 0.1, 60.0]])
    X_cs, kept = strip_market_timing_columns(X, meta)
    assert kept == ["bi_amp", "rps20"]
    assert X_cs.shape == (2, 2)
    assert np.allclose(X_cs, [[1.0, 80.0], [2.0, 60.0]])
    for name in MARKET_TIMING_FEATURE_NAMES:
        assert name not in kept


def test_within_session_topk_is_strictly_decoupled_across_days():
    # Day 1 has 10 signals, Day 2 has 4 signals; top_pct=0.25 with min_score=0.0
    cands = []
    for i in range(10):
        cands.append(
            SignalCandidate(
                code=f"0000{i:02d}",
                group="second",
                signal_side="buy",
                signal_time="2026/05/04 10:30",
                signal_date="2026-05-04",
                entry_price=10.0,
                stability_prob=0.9,
                quality_prob=-0.02 + 0.005 * i,  # positive for i>=5
                composite_score=0.0,
            )
        )
    for i in range(4):
        cands.append(
            SignalCandidate(
                code=f"6000{i:02d}",
                group="second",
                signal_side="buy",
                signal_time="2026/05/05 14:00",
                signal_date="2026-05-05",
                entry_price=10.0,
                stability_prob=0.9,
                quality_prob=-0.01 + 0.01 * i,  # positive for i>=1
                composite_score=0.0,
            )
        )

    kept = filter_candidates_within_session_topk(
        cands, top_pct=0.25, min_score=0.0, max_per_session=5, group_by="timestamp"
    )
    day1 = [c.code for c in kept if c.signal_date == "2026-05-04"]
    day2 = [c.code for c in kept if c.signal_date == "2026-05-05"]
    # ceil(10 * 0.25) = 3 top stocks on Day 1; ceil(4 * 0.25) = 1 top stock on Day 2
    assert day1 == ["000007", "000008", "000009"]
    assert day2 == ["600003"]


def test_layer1_timing_gate_and_ml_timing_purge_no_lookahead():
    bench = [
        Bar("2026/05/01 15:00", "2026-05-01", 4000, 4010, 3990, 4000, 1e6),
        Bar("2026/05/04 15:00", "2026-05-04", 4000, 4050, 3990, 4040, 1e6),
        Bar("2026/05/05 15:00", "2026-05-05", 3950, 3960, 3880, 3900, 1e6),
    ]
    ma_gate = build_rule_timing_gate("csi300_ma40", bench, ma_bars=2)
    assert ma_gate["2026/05/04 15:00"] is True
    assert ma_gate["2026/05/05 15:00"] is False

    # Verify custom_regime_gate blocks entry cleanly in run_portfolio_backtest
    bars = {
        "000001": [
            Bar("2026/05/04 15:00", "2026-05-04", 10.0, 10.1, 9.9, 10.0, 1e6, prev_close=10.0),
            Bar("2026/05/05 15:00", "2026-05-05", 10.0, 10.1, 9.9, 10.0, 1e6, prev_close=10.0),
            Bar("2026/05/06 10:00", "2026-05-06", 10.0, 10.1, 9.9, 10.0, 1e6, prev_close=10.0),
        ]
    }
    cands = [
        SignalCandidate("000001", "second", "buy", "2026/05/05 15:00", "2026-05-05", 10.0, 0.9, 0.05, 0.05)
    ]
    res = run_portfolio_backtest(
        cands,
        bars,
        BacktestConfig(max_positions=1, exec_mode="next_open", slippage_bps=0.0, max_bar_participation_pct=0.0),
        benchmark_bars=bench,
        custom_regime_gate={"2026/05/05 15:00": False},
    )
    assert res.metrics["blocked_by_regime"] == 1
    assert res.metrics["open_positions_at_end"] == 0

    # Verify ML timing gate purges cross-boundary days cleanly
    mfeat = build_causal_market_features(bench, ma_bars=2)
    # All training records have max_exit_time >= fold_start -> purged -> graceful default True
    gate, probs = fit_ml_timing_gate_for_fold(
        train_day_records=[("2026/05/01 15:00", "2026/05/05 10:00", 0.02)],
        fold_start="2026/05/04 00:00",
        test_bar_times=["2026/05/04 15:00"],
        market_features=mfeat,
        min_train_days=1,
    )
    assert gate["2026/05/04 15:00"] is True
    assert probs["2026/05/04 15:00"] == pytest.approx(0.5)


def test_pure_cross_sectional_ranker_learns_monotonic_signal():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(400, 4))
    y = 0.03 * X[:, 0] - 0.02 * X[:, 1] + rng.normal(scale=0.005, size=400)
    ranker = PureCrossSectionalRanker(random_state=42).fit(X[:300], y[:300])
    preds = ranker.predict(X[300:])
    corr = float(np.corrcoef(preds, y[300:])[0, 1])
    assert corr > 0.70
