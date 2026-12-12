from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from Debug.bsp_model_core import (
    build_bsp_estimator,
    build_clean_feature_meta,
    compute_quality_sample_weights,
    fit_estimator_with_weights,
)
from Debug.bsp_point_in_time_label import PendingQualitySample, evaluate_quality_step
from Debug.strategy_demo7 import SignalSample
from Debug.strategy_demo8 import train_correctness_model
from scripts.train_all_bsp_models import resolve_effective_quality_exec_mode


def test_next_open_quality_step_gap_sl_limit_down_and_cost_drag():
    sample = SimpleNamespace(entry_price=10.0)
    pending = PendingQualitySample(
        sample=sample,
        sample_key=("000001", "buy", "t0", "t1", "down"),
        decision_klu_idx=10,
        decision_date="2026-10-10",
        entry_price=10.0,
        target_is_buy=True,
        eff_take_profit=0.05,
        eff_stop_loss=0.03,
        exec_mode="next_open",
        entry_pending=True,
        cost_drag=0.002,
        gap_aware=True,
    )

    # Bar 11 (same day 10/10): opens at 10.20, surges +8% intraday -> fills at 10.20, T+1 blocks exit
    r1 = evaluate_quality_step(
        pending=pending,
        bar_open=10.20,
        bar_high=11.00,
        bar_low=10.10,
        bar_close=10.90,
        prev_bar_close=10.00,
        current_date="2026-10-10",
        decision_klu_idx=11,
        horizon_bars=24,
        enforce_t1=True,
        quality_mode="fixed",
    )
    assert r1 is None
    assert pending.entry_pending is False
    assert pending.entry_price == pytest.approx(10.20)
    assert sample.entry_price == pytest.approx(10.20)
    assert pending.entry_klu_idx == 11

    # Bar 12 (T+1 10/11): flat limit-down (-10% locked from prev close 10.90 -> 9.81) -> cannot exit
    r2 = evaluate_quality_step(
        pending=pending,
        bar_open=9.81,
        bar_high=9.81,
        bar_low=9.81,
        bar_close=9.81,
        prev_bar_close=10.90,
        current_date="2026-10-11",
        decision_klu_idx=12,
        horizon_bars=24,
        enforce_t1=True,
        quality_mode="fixed",
    )
    assert r2 is None

    # Bar 13 (T+2 10/12): opens gap-down at 9.486 (below -3% SL from 10.20 = -7.0%)
    r3 = evaluate_quality_step(
        pending=pending,
        bar_open=9.486,
        bar_high=9.60,
        bar_low=9.40,
        bar_close=9.55,
        prev_bar_close=9.81,
        current_date="2026-10-12",
        decision_klu_idx=13,
        horizon_bars=24,
        enforce_t1=True,
        quality_mode="fixed",
    )
    assert r3 is not None
    assert r3["label"] == 0
    assert r3["exit_reason"] == "quality_stop_loss_gap"
    expected_gap = (9.486 - 10.20) / 10.20 - 0.002
    assert r3["realized_return"] == pytest.approx(expected_gap, rel=1e-4)
    assert r3["r_multiple"] == pytest.approx(expected_gap / 0.03, rel=1e-4)


def test_next_open_drops_flat_limit_up_entry_bar():
    sample = SimpleNamespace(entry_price=10.0)
    pending = PendingQualitySample(
        sample=sample,
        sample_key=("000001", "buy", "t0", "t1", "down"),
        decision_klu_idx=10,
        decision_date="2026-10-10",
        entry_price=10.0,
        target_is_buy=True,
        exec_mode="next_open",
        entry_pending=True,
    )
    res = evaluate_quality_step(
        pending=pending,
        bar_open=11.0,
        bar_high=11.0,
        bar_low=11.0,
        bar_close=11.0,
        prev_bar_close=10.0,
        current_date="2026-10-11",
        decision_klu_idx=11,
        horizon_bars=24,
        enforce_t1=True,
        quality_mode="fixed",
    )
    assert res == {"drop": True}


def test_compute_quality_sample_weights_prioritizes_gap_losses_and_preserves_class_balance():
    samples = [
        SimpleNamespace(label=1, r_multiple=1.0, realized_return=0.05, eff_stop_loss=0.03, exit_reason="quality_take_profit"),
        SimpleNamespace(label=1, r_multiple=2.5, realized_return=0.075, eff_stop_loss=0.03, exit_reason="quality_take_profit_gap"),
        SimpleNamespace(label=0, r_multiple=-2.8, realized_return=-0.084, eff_stop_loss=0.03, exit_reason="quality_stop_loss_gap"),
        SimpleNamespace(label=0, r_multiple=-0.05, realized_return=-0.0015, eff_stop_loss=0.03, exit_reason="quality_horizon_timeout"),
    ]
    assert compute_quality_sample_weights(samples, mode="none") is None

    w = compute_quality_sample_weights(samples, mode="pnl_mag")
    assert w is not None and len(w) == 4
    # Within positives, larger TP gap gain gets higher weight
    assert w[1] > w[0]
    # Within negatives, severe gap stop-loss gets much higher weight than noisy flat timeout
    assert w[2] > w[3] * 3.0
    # Class means preserved at 1.0
    assert float(np.mean(w[:2])) == pytest.approx(1.0)
    assert float(np.mean(w[2:])) == pytest.approx(1.0)


def test_fit_with_weights_and_resolve_exec_mode():
    assert resolve_effective_quality_exec_mode("first", "auto") == "next_open"
    assert resolve_effective_quality_exec_mode("second", "auto") == "same_close"
    assert resolve_effective_quality_exec_mode("third", "auto") == "same_close"
    assert resolve_effective_quality_exec_mode("second", "next_open") == "next_open"

    rng = np.random.default_rng(42)
    samples = []
    for i in range(180):
        x1 = float(rng.normal())
        lbl = int(x1 > 0.2)
        s = SignalSample(
            code="000001",
            bsp_klu_idx=i,
            open_klu_idx=i,
            open_time=f"2026/{1 + (i // 30):02d}/{1 + (i % 28):02d} 10:30",
            entry_price=10.0,
            feature={"sig": x1, "noise": float(rng.normal())},
            label=lbl,
        )
        setattr(s, "r_multiple", 1.8 if lbl else -1.5)
        setattr(s, "exit_reason", "quality_take_profit" if lbl else "quality_stop_loss_gap")
        samples.append(s)

    fmeta = build_clean_feature_meta(samples[:120])
    model, metrics, _ = train_correctness_model(
        samples[:120],
        samples[120:],
        fmeta,
        42,
        [0.55],
        True,
        "point_in_time",
        "quality",
        model_type="hgb",
        calibration="none",
        sample_weight_mode="pnl_mag",
    )
    assert metrics["test_auc"] is not None and metrics["test_auc"] > 0.75

    # Also verify RF Pipeline & TimeCalibratedClassifier accept sample_weight cleanly
    rf = build_bsp_estimator(model_type="rf", calibration="none", random_state=42, sample_count=120)
    cal = build_bsp_estimator(model_type="hgb", calibration="platt", random_state=42, sample_count=120)
    X = np.array([[s.feature["sig"], s.feature["noise"]] for s in samples[:120]])
    y = [s.label for s in samples[:120]]
    sw = compute_quality_sample_weights(samples[:120], mode="pnl_mag")
    fit_estimator_with_weights(rf, X, y, sw)
    fit_estimator_with_weights(cal, X, y, sw)
