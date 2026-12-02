"""Tests for Step 1-3 ML upgrades: HGB + calibration + market context + quality labeling + attribution."""
from __future__ import annotations

import json
import math
import pickle
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from Debug.bsp_market_context import (
    MarketContextStore,
    extract_zs_context_features,
)
from Debug.bsp_model_core import (
    DEPRECATED_PSEUDO_FEATURES,
    TimeCalibratedClassifier,
    build_bsp_estimator,
    build_clean_feature_meta,
    compute_feature_baseline,
    compute_feature_importance,
    expected_calibration_error,
    explain_single_prediction,
    purge_overlapping_train_samples,
    safe_brier_score,
)
from web.stability_model_registry import StabilityModelRegistry


def _make_synthetic_samples(n: int = 300, seed: int = 42):
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(n):
        x1 = float(rng.normal())
        x2 = float(rng.normal()) if i % 5 != 0 else math.nan
        logit = 1.4 * x1 - 0.8 * (0.0 if math.isnan(x2) else x2)
        prob = 1.0 / (1.0 + math.exp(-logit))
        label = int(rng.random() < prob)
        day = 1 + (i // 10)
        sample = SimpleNamespace(
            code="000001",
            open_time=f"2026/04/{day:02d} 10:30",
            label=label,
            feature={
                "signal_a": x1,
                "signal_b": x2,
                "bi_idx": float(i),
                "parent_bi_count": float(i // 3),
                "child_bi_count": float(i * 2),
                "bi_is_sure": 1.0,
                "entry_vs_prev_bsp_price": x1 * 0.5,
            },
        )
        # Observation window closes 2 days later
        close_day = min(30, day + 2)
        setattr(sample, "window_close_time", f"2026/04/{close_day:02d} 10:30")
        samples.append(sample)
    return samples


def test_clean_feature_meta_strips_pseudo_features():
    samples = _make_synthetic_samples(40)
    clean_meta = build_clean_feature_meta(samples)
    assert set(clean_meta.keys()) == {"signal_a", "signal_b"}
    assert not (set(clean_meta.keys()) & DEPRECATED_PSEUDO_FEATURES)

    kept_meta = build_clean_feature_meta(samples, keep_pseudo_features=True)
    assert "bi_idx" in kept_meta


def test_purge_overlapping_train_samples_removes_boundary_leakage():
    samples = _make_synthetic_samples(120)
    train_samples = samples[:80]
    test_samples = samples[80:]
    test_start = min(s.open_time for s in test_samples)

    kept, purged = purge_overlapping_train_samples(train_samples, test_samples)
    assert purged > 0
    assert len(kept) + purged == len(train_samples)
    assert all(s.window_close_time < test_start for s in kept)


@pytest.mark.parametrize("calibration", ["none", "platt", "isotonic"])
def test_hgb_handles_nan_calibrates_pickles_and_explains(calibration):
    samples = _make_synthetic_samples(320)
    feature_meta = build_clean_feature_meta(samples)
    X = np.array(
        [[s.feature.get(k, math.nan) for k, _ in sorted(feature_meta.items(), key=lambda kv: kv[1])] for s in samples],
        dtype=np.float64,
    )
    y = np.array([s.label for s in samples], dtype=np.int64)

    clf = build_bsp_estimator(
        model_type="hgb",
        calibration=calibration,
        random_state=42,
        sample_count=len(samples[:240]),
    )
    clf.fit(X[:240], y[:240])
    if calibration != "none":
        assert isinstance(clf, TimeCalibratedClassifier)

    # Round-trip pickle check (critical for StabilityModelRegistry loading)
    restored = pickle.loads(pickle.dumps(clf))
    probs = restored.predict_proba(X[240:])[:, 1]
    assert probs.shape == (80,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    ece = expected_calibration_error(y[240:], probs)
    brier = safe_brier_score(y[240:], probs)
    assert ece is not None and 0.0 <= ece <= 1.0
    assert brier is not None and 0.0 <= brier <= 0.5

    imp = compute_feature_importance(restored, feature_meta, x_eval=X[240:], y_eval=y[240:])
    assert len(imp) == len(feature_meta)
    assert imp[0]["feature"] == "signal_a"

    baseline = compute_feature_baseline(samples[:240], feature_meta)
    explanation = explain_single_prediction(
        restored,
        feature_meta,
        {"signal_a": 2.5, "signal_b": -1.5},
        baseline,
        top_k=2,
    )
    assert "positive" in explanation and "negative" in explanation
    assert len(explanation["positive"]) >= 1
    assert explanation["positive"][0]["feature"] in {"signal_a", "signal_b"}
    assert explanation["positive"][0]["deltaProb"] > 0


def test_market_context_store_strict_t_minus_1_no_leakage(tmp_path):
    db_path = tmp_path / "test_chan.db"
    with sqlite3.connect(db_path) as conn:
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
        conn.execute(
            """
            CREATE TABLE stock_rps_daily (
                date TEXT, code TEXT, rps5 REAL, rps20 REAL, rps50 REAL,
                rps120 REAL, rps250 REAL, near_high REAL, selected INTEGER
            )
            """
        )
        conn.execute("INSERT INTO stock_info VALUES ('000001', '平安银行', '全国性银行', '深圳')")
        conn.executemany(
            "INSERT INTO industry_breadth_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("2026-05-08", "industry", "全国性银行", "price", 30.0, 40.0, 45.0, 35.0, 1, 1, 0),
                ("2026-05-08", "industry", "半导体", "price", 70.0, 60.0, 55.0, 65.0, 1, 0, 0),
                # Same-day data (2026-05-11) MUST NOT leak into 2026-05-11 10:30 decision
                ("2026-05-11", "industry", "全国性银行", "price", 99.0, 99.0, 99.0, 99.0, 1, 1, 1),
            ],
        )
        conn.executemany(
            "INSERT INTO stock_rps_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("2026-05-08", "000001", 88.0, 82.0, 70.0, 65.0, 60.0, 0.91, 0),
                ("2026-05-11", "000001", 10.0, 10.0, 10.0, 10.0, 10.0, 0.50, 0),
            ],
        )

    store = MarketContextStore(db_path=db_path)
    feat = store.get_features("000001", "2026/05/11 10:30")
    # Strictly uses 2026-05-08 (T-1), never 2026-05-11!
    assert feat["ind_price_short"] == pytest.approx(30.0)
    assert feat["ind_vs_mkt_short"] == pytest.approx(30.0 - 50.0)
    assert feat["rps5"] == pytest.approx(88.0)
    assert feat["rps_short_accel"] == pytest.approx(88.0 - 70.0)


def test_zs_context_features_ignore_future_zs():
    past_zs = SimpleNamespace(
        begin_bi=SimpleNamespace(idx=1),
        end_bi=SimpleNamespace(idx=3),
        high=11.0,
        low=9.0,
        mid=10.0,
        peak_high=11.5,
        peak_low=8.5,
        is_sure=True,
        bi_lst=[1, 2, 3],
    )
    future_zs = SimpleNamespace(
        begin_bi=SimpleNamespace(idx=10),
        end_bi=SimpleNamespace(idx=12),
        high=20.0,
        low=18.0,
        mid=19.0,
        peak_high=21.0,
        peak_low=17.0,
        is_sure=True,
        bi_lst=[1, 2, 3],
    )
    level_chan = SimpleNamespace(zs_list=[past_zs, future_zs])
    bi = SimpleNamespace(idx=5, parent_seg=SimpleNamespace(zs_lst=[past_zs]))
    klu = SimpleNamespace(close=10.0)

    feat = extract_zs_context_features(level_chan, bi, klu)
    assert feat["zs_exists"] == 1.0
    assert feat["zs_is_inside"] == 1.0
    assert feat["zs_dist_to_mid"] == pytest.approx(0.0)
    assert feat["zs_count_in_parent_seg"] == 1.0


def test_registry_dual_target_quality_and_attribution(tmp_path):
    db_path = tmp_path / "chan.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE stock_info (code TEXT PRIMARY KEY, name TEXT, industry TEXT, area TEXT)")
        conn.execute("INSERT INTO stock_info VALUES ('000001', '平安银行', '全国性银行', '深圳')")

    samples = _make_synthetic_samples(240)
    feature_meta = build_clean_feature_meta(samples)
    X = np.array([[s.feature["signal_a"], s.feature["signal_b"]] for s in samples], dtype=np.float64)
    y = np.array([s.label for s in samples], dtype=np.int64)
    clf = build_bsp_estimator(model_type="hgb", random_state=42, sample_count=len(samples))
    clf.fit(X, y)
    baseline = compute_feature_baseline(samples, feature_meta)

    stab_dir = tmp_path / "Debug" / "model_output" / "strategy_demo8_stability_buy"
    stab_dir.mkdir(parents=True)
    with (stab_dir / "model.pkl").open("wb") as fid:
        pickle.dump(clf, fid)
    (stab_dir / "feature.meta.json").write_text(json.dumps(feature_meta), encoding="utf-8")
    (stab_dir / "feature_baseline.json").write_text(json.dumps(baseline), encoding="utf-8")
    (stab_dir / "metrics.json").write_text(
        json.dumps(
            {
                "feature_count": len(feature_meta),
                "test_auc": 0.72,
                "test_brier_score": 0.14,
                "test_ece": 0.03,
                "model_type": "hgb",
                "calibration": "none",
                "run_config": {
                    "label_task": "stability",
                    "stability_bars": 16,
                    "code_count": 5000,
                    "end_time": "2026-12-02",
                },
            }
        ),
        encoding="utf-8",
    )

    registry = StabilityModelRegistry(root_dir=tmp_path, db_path=db_path)
    desc = registry.describe_model("000001", "first", "buy")
    assert desc.brier_score == pytest.approx(0.14)
    assert desc.ece == pytest.approx(0.03)
    assert desc.model_type == "hgb"

    # Without quality model on disk, predict_quality gracefully degrades to None
    assert registry.predict_quality("000001", "first", "buy", [{"signal_a": 1.0, "signal_b": 0.0}]) is None

    # Attribution returns positive/negative drivers
    attr = registry.explain("000001", "first", "buy", {"signal_a": 2.5, "signal_b": -1.0}, top_k=2)
    assert attr is not None and len(attr["positive"]) >= 1

    # Add quality model on disk -> dual-target scoring activates automatically
    qual_dir = tmp_path / "Debug" / "model_output" / "strategy_demo8_quality_buy"
    qual_dir.mkdir(parents=True)
    with (qual_dir / "model.pkl").open("wb") as fid:
        pickle.dump(clf, fid)
    (qual_dir / "feature.meta.json").write_text(json.dumps(feature_meta), encoding="utf-8")
    (qual_dir / "metrics.json").write_text(
        json.dumps({"feature_count": len(feature_meta), "test_auc": 0.68, "run_config": {"quality_horizon_bars": 24}}),
        encoding="utf-8",
    )
    registry2 = StabilityModelRegistry(root_dir=tmp_path, db_path=db_path)
    qpred = registry2.predict_quality("000001", "first", "buy", [{"signal_a": 2.0, "signal_b": 0.0}])
    assert qpred is not None and len(qpred.probabilities) == 1
    assert 0.0 <= qpred.probabilities[0] <= 1.0
