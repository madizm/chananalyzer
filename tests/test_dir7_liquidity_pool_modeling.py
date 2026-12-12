"""Unit tests for causal T-1 liquidity-pool dedicated quality modeling & all+top800 ensemble."""
from __future__ import annotations

import json
import pickle
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

from Debug.bsp_liquidity_pool import (
    CausalLiquidityUniverse,
    filter_samples_by_causal_liquidity,
)
from Debug.bsp_model_core import BlendedBinaryClassifier, explain_single_prediction
from Debug.bsp_portfolio_backtest import load_oos_candidates_from_models
from Debug.bsp_probability_scan_common import (
    _BLEND_EXTRAS_CACHE,
    _OPTIONAL_QUALITY_CACHE,
    _explain_with_model,
    load_optional_quality_bundles,
    predict_probability,
)
from Debug.strategy_demo7 import SignalSample
from scripts.train_all_bsp_models import parse_args as train_parse_args
from web.stability_model_registry import StabilityModelRegistry


class _LinearFeatureProbModel:
    """Pickle-safe toy binary classifier whose P(y=1) is a deterministic function of X[:, idx]."""

    def __init__(self, col_idx: int, slope: float, bias: float):
        self.col_idx = int(col_idx)
        self.slope = float(slope)
        self.bias = float(bias)
        self.classes_ = np.array([0, 1], dtype=np.int64)

    def predict_proba(self, X):
        arr = np.asarray(X, dtype=np.float64)
        vals = np.nan_to_num(arr[:, self.col_idx], nan=0.0)
        pos = np.clip(self.bias + self.slope * vals, 0.01, 0.99)
        return np.column_stack([1.0 - pos, pos])


def test_causal_liquidity_universe_is_strictly_t_minus_1():
    """Day D ranking must ONLY observe dates strictly < D (zero same-day/future leakage)."""
    daily_turnover = {
        "2026-05-04": {"000001": 50000.0, "000002": 10000.0, "000003": 5000.0},
        "2026-05-05": {"000001": 1000.0, "000002": 90000.0, "000003": 5000.0},
        "2026-05-06": {"000001": 1000.0, "000002": 90000.0, "000003": 5000.0},
    }
    uni = CausalLiquidityUniverse.from_daily_turnover(
        daily_turnover,
        target_dates=["2026-05-04", "2026-05-05", "2026-05-06"],
        lookback_days=1,
    )
    # Day 1 has no prior history -> fail-open
    assert uni.rank_of("000001", "2026/05/04 10:00") is None
    assert uni.is_in_top_n("000003", "2026/05/04 10:00", 1) is True

    # Day 2 only sees Day 1 -> 000001 is rank 1, 000002's same-day surge does NOT leak!
    assert uni.rank_of("000001", "2026/05/05 14:30") == 1
    assert uni.rank_of("000002", "2026/05/05 14:30") == 2
    assert uni.top_n_codes("2026-05-05", 1) == {"000001"}
    assert uni.is_in_top_n("000001", "2026/05/05 14:30", 1) is True
    assert uni.is_in_top_n("000002", "2026/05/05 14:30", 1) is False

    # Day 3 sees Day 2 (1-day lookback evicted Day 1) -> 000002 is rank 1, 000003 is rank 2
    assert uni.rank_of("000002", "2026/05/06 10:00") == 1
    assert uni.rank_of("000003", "2026/05/06 10:00") == 2
    assert uni.rank_of("000001", "2026/05/06 10:00") == 3
    assert uni.top_n_codes("2026-05-06", 2) == {"000002", "000003"}


def test_causal_liquidity_universe_from_db_excludes_indices(tmp_path: Path):
    """from_db should query DAY turnover and exclude benchmark/index codes when a_share_only=True."""
    db_path = tmp_path / "mini_chan.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE stock_info (code TEXT PRIMARY KEY, name TEXT, industry TEXT)
            """
        )
        conn.execute(
            """
            CREATE TABLE kline_data (
                code TEXT, kl_type TEXT, date TEXT, timestamp TEXT,
                open REAL, high REAL, low REAL, close REAL, volume REAL, amount REAL
            )
            """
        )
        conn.executemany(
            "INSERT INTO stock_info VALUES (?, ?, ?)",
            [
                ("000001", "平安银行", "银行"),
                ("000002", "万科A", "地产"),
                ("000300.SH", "沪深300", "ETF追踪的指数"),
            ],
        )
        conn.executemany(
            "INSERT INTO kline_data VALUES (?, 'DAY', ?, ?, 10, 11, 9, 10, 1000, ?)",
            [
                ("000001", "2026/05/04", "2026-05-04 00:00:00", 80000.0),
                ("000002", "2026/05/04", "2026-05-04 00:00:00", 20000.0),
                ("000300.SH", "2026/05/04", "2026-05-04 00:00:00", 9999999.0),
            ],
        )
        conn.commit()

    uni = CausalLiquidityUniverse.from_db(
        target_dates=["2026-05-05"],
        db_path=db_path,
        lookback_days=20,
        a_share_only=True,
    )
    assert uni.rank_of("000300.SH", "2026-05-05") is None
    assert uni.rank_of("000001", "2026-05-05") == 1
    assert uni.rank_of("000002", "2026-05-05") == 2


def test_filter_samples_by_causal_liquidity():
    daily_turnover = {
        "2026-05-04": {"000001": 50000.0, "000002": 10000.0},
    }
    uni = CausalLiquidityUniverse.from_daily_turnover(
        daily_turnover,
        target_dates=["2026-05-05"],
        lookback_days=20,
    )
    s1 = SignalSample(
        code="000001", bsp_klu_idx=1, open_klu_idx=1, open_time="2026/05/05 10:00",
        entry_price=10.0, feature={}, decision_time="2026/05/05 10:00",
    )
    s2 = SignalSample(
        code="000002", bsp_klu_idx=1, open_klu_idx=1, open_time="2026/05/05 10:00",
        entry_price=10.0, feature={}, decision_time="2026/05/05 10:00",
    )
    kept = filter_samples_by_causal_liquidity([s1, s2], uni, top_n=1)
    assert [s.code for s in kept] == ["000001"]
    kept_all = filter_samples_by_causal_liquidity([s1, s2], uni, top_n=None)
    assert len(kept_all) == 2


def test_train_all_bsp_models_cli_supports_liquidity_pool(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_all_bsp_models.py",
            "--all",
            "--group",
            "first",
            "--tasks",
            "quality",
            "--liquidity-top-n",
            "800",
            "--liquidity-lookback-days",
            "20",
        ],
    )
    args = train_parse_args()
    assert args.tasks == "quality"
    assert args.liquidity_top_n == 800
    assert args.liquidity_lookback_days == 20


def _write_quality_dir(
    root: Path,
    dir_name: str,
    model,
    feature_meta: dict,
    baseline: dict,
    top_features: list[str],
    samples_rows: list[str] | None = None,
) -> Path:
    d = root / "Debug" / "model_output" / dir_name
    d.mkdir(parents=True, exist_ok=True)
    with (d / "model.pkl").open("wb") as fid:
        pickle.dump(model, fid)
    (d / "feature.meta.json").write_text(json.dumps(feature_meta), encoding="utf-8")
    (d / "feature_baseline.json").write_text(json.dumps(baseline), encoding="utf-8")
    (d / "feature_importance.json").write_text(
        json.dumps([{"feature": f, "importance": 1.0 / max(1, len(top_features))} for f in top_features]),
        encoding="utf-8",
    )
    (d / "metrics.json").write_text(
        json.dumps({"feature_count": len(feature_meta), "test_auc": 0.65, "run_config": {"quality_horizon_bars": 24}}),
        encoding="utf-8",
    )
    if samples_rows is not None:
        header = "open_time,decision_time,signal_time,code,open_klu_idx,bsp_klu_idx,bi_begin_time,bi_end_time,bi_direction,entry_price,label,label_mode,label_source,score,exit_reason\n"
        (d / "samples.csv").write_text(header + "\n".join(samples_rows) + "\n", encoding="utf-8")
    return d


def test_blended_binary_classifier_projects_features_and_explains():
    m1 = _LinearFeatureProbModel(col_idx=0, slope=0.2, bias=0.2)  # uses feat_a
    m2 = _LinearFeatureProbModel(col_idx=0, slope=0.4, bias=0.4)  # uses feat_b
    unified_meta = {"feat_a": 0, "feat_b": 1}
    blend = BlendedBinaryClassifier(
        [(m1, 0.5, {"feat_a": 0}), (m2, 0.5, {"feat_b": 0})],
        unified_feature_meta=unified_meta,
        member_labels=["all", "top800"],
    )
    # feat_a=1.0 -> m1=0.4; feat_b=1.0 -> m2=0.8; blend = 0.6
    probs = blend.predict_proba([[1.0, 1.0]])
    assert probs.shape == (1, 2)
    assert probs[0, 1] == pytest.approx(0.6, abs=1e-6)

    # Local occlusion attribution against baseline {0, 0} -> delta_a=+0.10, delta_b=+0.20
    attr = explain_single_prediction(
        blend,
        unified_meta,
        {"feat_a": 1.0, "feat_b": 1.0},
        {"feat_a": 0.0, "feat_b": 0.0},
        candidate_features=["feat_a", "feat_b"],
        top_k=3,
    )
    pos = {item["feature"]: item["deltaProb"] for item in attr["positive"]}
    assert pos["feat_b"] == pytest.approx(0.2, abs=1e-4)
    assert pos["feat_a"] == pytest.approx(0.1, abs=1e-4)


def test_registry_and_scanner_auto_blend_first_buy_and_fallback(tmp_path: Path, monkeypatch):
    from Common.ModelUniverse import EQUITY_UNIVERSE, QUALITY_BLEND_MODELS

    monkeypatch.setitem(
        QUALITY_BLEND_MODELS,
        EQUITY_UNIVERSE,
        {
            ("first", "buy"): (
                ("strategy_demo8_quality_buy", 0.5),
                ("strategy_demo8_quality_buy_top800", 0.5),
            )
        },
    )
    m_all = _LinearFeatureProbModel(col_idx=0, slope=0.2, bias=0.3)
    m_top = _LinearFeatureProbModel(col_idx=0, slope=0.2, bias=0.7)
    _write_quality_dir(
        tmp_path,
        "strategy_demo8_quality_buy",
        m_all,
        {"f1": 0},
        {"f1": 0.0},
        ["f1"],
    )

    # 1) When companion top800 is absent -> graceful fallback to primary single model
    reg_single = StabilityModelRegistry(root_dir=tmp_path, db_path=tmp_path / "missing.db")
    pred_single = reg_single.predict_quality("000001", "first", "buy", [{"f1": 0.0}])
    assert pred_single is not None
    assert pred_single.probabilities[0] == pytest.approx(0.3, abs=1e-6)

    # 2) Once strategy_demo8_quality_buy_top800 exists -> automatic 50/50 blend (0.3 + 0.7)/2 = 0.5
    _write_quality_dir(
        tmp_path,
        "strategy_demo8_quality_buy_top800",
        m_top,
        {"f1": 0},
        {"f1": 0.0},
        ["f1"],
    )
    reg_blend = StabilityModelRegistry(root_dir=tmp_path, db_path=tmp_path / "missing.db")
    pred_blend = reg_blend.predict_quality("000001", "first", "buy", [{"f1": 0.0}])
    assert pred_blend is not None
    assert pred_blend.probabilities[0] == pytest.approx(0.5, abs=1e-6)
    assert "top800" in (pred_blend.model.model_type or "")

    # 3) Scanner helper also loads blended model + blended local attribution
    _OPTIONAL_QUALITY_CACHE.clear()
    _BLEND_EXTRAS_CACHE.clear()
    bundles = load_optional_quality_bundles(
        target_group="first",
        signal_sides=["buy"],
        model_root=tmp_path / "Debug" / "model_output",
    )
    assert "buy" in bundles
    q_model, q_meta, q_dir = bundles["buy"]
    assert isinstance(q_model, BlendedBinaryClassifier)
    assert predict_probability(q_model, q_meta, {"f1": 0.5}) == pytest.approx(0.6, abs=1e-6)
    attr = _explain_with_model(q_model, q_meta, q_dir, {"f1": 0.5}, top_k=3)
    assert attr is not None and attr["positive"][0]["feature"] == "f1"
    assert attr["positive"][0]["deltaProb"] == pytest.approx(0.1, abs=1e-4)


def test_portfolio_backtest_oos_loader_blends_companion_scores(tmp_path: Path, monkeypatch):
    from Common.ModelUniverse import EQUITY_UNIVERSE, QUALITY_BLEND_MODELS

    monkeypatch.setitem(
        QUALITY_BLEND_MODELS,
        EQUITY_UNIVERSE,
        {
            ("first", "buy"): (
                ("strategy_demo8_quality_buy", 0.5),
                ("strategy_demo8_quality_buy_top800", 0.5),
            )
        },
    )
    m = _LinearFeatureProbModel(col_idx=0, slope=0.0, bias=0.5)
    row_s = "2026/10/10 10:00,2026/10/10 10:00,2026/10/10 10:00,000001,10,10,2026/10/09 10:00,2026/10/10 10:00,down,10.0,1,point_in_time_stability,as_of,0.80,stable_bsp"
    row_q1 = "2026/10/10 10:00,2026/10/10 10:00,2026/10/10 10:00,000001,10,10,2026/10/09 10:00,2026/10/10 10:00,down,10.0,1,point_in_time_quality,as_of,0.40,quality_take_profit"
    row_q2 = "2026/10/10 10:00,2026/10/10 10:00,2026/10/10 10:00,000001,10,10,2026/10/09 10:00,2026/10/10 10:00,down,10.0,1,point_in_time_quality,as_of,0.80,quality_take_profit"
    _write_quality_dir(tmp_path, "strategy_demo8_stability_buy", m, {"f1": 0}, {"f1": 0.0}, ["f1"], [row_s])
    _write_quality_dir(tmp_path, "strategy_demo8_quality_buy", m, {"f1": 0}, {"f1": 0.0}, ["f1"], [row_q1])
    _write_quality_dir(tmp_path, "strategy_demo8_quality_buy_top800", m, {"f1": 0}, {"f1": 0.0}, ["f1"], [row_q2])

    cands_blend, _, _ = load_oos_candidates_from_models(
        model_root=tmp_path / "Debug" / "model_output",
        groups=("first",),
        sides=("buy",),
        use_quality_blend=True,
    )
    assert len(cands_blend) == 1
    assert cands_blend[0].quality_prob == pytest.approx(0.60, abs=1e-6)
    assert cands_blend[0].composite_score == pytest.approx(0.80 * 0.60, abs=1e-6)

    cands_single, _, _ = load_oos_candidates_from_models(
        model_root=tmp_path / "Debug" / "model_output",
        groups=("first",),
        sides=("buy",),
        use_quality_blend=False,
    )
    assert cands_single[0].quality_prob == pytest.approx(0.40, abs=1e-6)
