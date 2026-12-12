"""Explicit Two-Layer Decoupled Architecture: Market Timing (Layer 1) × Cross-Sectional Selection (Layer 2).

Motivation (from P1.2 & P1.3 empirical audit):
  - Mixing market-wide timing features (`mkt_price_ice_ratio`, `mkt_price_hot_ratio`) with
    stock-level features inside a single fixed-barrier classifier causes the tree to spend
    ~35-38% of split importance on market ice-point timing while inducing negative stock-level
    Rank IC (`-0.0612`) due to volatility-chasing bias.
  - Separating the problem explicitly into two orthogonal, strictly causal layers solves both:
      * Layer 1 (Market Timing Gate): decides WHEN the market regime is favorable using ONLY
        completed benchmark 30M bars (`<= ts`) and strictly T-1 market breadth (`< date`).
      * Layer 2 (Pure Cross-Sectional Ranker): strips all market-wide timing features and trains
        strictly on day-demeaned cross-sectional excess net return (`net_ret - day_mean(net_ret)`)
        under the exact execution rule, ranking stocks strictly within each active session/bar.
"""
from __future__ import annotations

import math
from bisect import bisect_left
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from Debug.bsp_model_core import HGB_MODEL_PARAMS
from Debug.bsp_portfolio_backtest import (
    DEFAULT_DB_PATH,
    Bar,
    SignalCandidate,
    _compute_csi300_ma_gate,
    _norm_bar_time,
    _norm_date,
)

# Constant-within-day market-wide features strictly excluded from Layer-2 cross-sectional rankers.
MARKET_TIMING_FEATURE_NAMES: Tuple[str, ...] = (
    "mkt_price_hot_ratio",
    "mkt_price_ice_ratio",
)


def strip_market_timing_columns(
    X: np.ndarray,
    feature_meta: Dict[str, int],
    *,
    excluded: Iterable[str] = MARKET_TIMING_FEATURE_NAMES,
) -> Tuple[np.ndarray, List[str]]:
    """Return `(X_cs, kept_feature_names)` with all market-wide timing columns removed."""
    excluded_set = set(excluded)
    ordered = sorted(feature_meta.items(), key=lambda kv: int(kv[1]))
    kept_indices = [int(idx) for name, idx in ordered if name not in excluded_set]
    kept_names = [str(name) for name, _idx in ordered if name not in excluded_set]
    return X[:, kept_indices], kept_names


def _load_t1_market_breadth_by_date(
    dates: Iterable[str],
    *,
    db_path: Path = DEFAULT_DB_PATH,
) -> Dict[str, Tuple[float, float]]:
    """Return strictly causal T-1 `(ice_ratio, hot_ratio)` for each trading date."""
    unique_dates = sorted({_norm_date(d) for d in dates if d})
    if not unique_dates or not Path(db_path).exists():
        return {}
    try:
        from Debug.bsp_market_context import get_market_context_store

        store = get_market_context_store(db_path)
        store._ensure_loaded()
    except Exception:
        return {}
    if not getattr(store, "_breadth_dates", None):
        return {}

    out: Dict[str, Tuple[float, float]] = {}
    for d_str in unique_dates:
        b_idx = bisect_left(store._breadth_dates, d_str) - 1
        if b_idx < 0:
            continue
        t1_date = store._breadth_dates[b_idx]
        mp = store._market_map.get((t1_date, "price"))
        if mp is not None:
            out[d_str] = (float(mp[4]), float(mp[5]))  # (ice_ratio, hot_ratio)
    return out


def build_causal_market_features(
    benchmark_bars: Sequence[Bar],
    *,
    db_path: Path = DEFAULT_DB_PATH,
    ma_bars: int = 40,
) -> Dict[str, Dict[str, float]]:
    """Compute strictly causal market-state features at every completed benchmark 30M bar `ts`.

    All features at `ts` depend ONLY on benchmark closes `<= ts` and T-1 breadth strictly `< date(ts)`.
    """
    if not benchmark_bars:
        return {}
    ordered = sorted(benchmark_bars, key=lambda b: b.time)
    breadth_by_date = _load_t1_market_breadth_by_date([b.date for b in ordered], db_path=db_path)

    closes: List[float] = []
    rets: List[float] = []
    win_ma = max(1, int(ma_bars))
    features: Dict[str, Dict[str, float]] = {}

    for i, bar in enumerate(ordered):
        c = float(bar.close)
        prev_c = closes[-1] if closes else c
        bar_ret = (c / prev_c - 1.0) if prev_c > 0 else 0.0
        closes.append(c)
        rets.append(bar_ret)

        ma_val = sum(closes[-win_ma:]) / float(min(len(closes), win_ma))
        vs_ma = (c / ma_val - 1.0) if ma_val > 0 else 0.0
        ret_8 = (c / closes[max(0, i - 8)] - 1.0) if closes[max(0, i - 8)] > 0 else 0.0
        ret_24 = (c / closes[max(0, i - 24)] - 1.0) if closes[max(0, i - 24)] > 0 else 0.0
        vol_24 = float(np.std(rets[-24:], ddof=1)) if len(rets) >= 3 else 0.0
        ice_t1, hot_t1 = breadth_by_date.get(bar.date, (math.nan, math.nan))

        features[bar.time] = {
            "csi_vs_ma40": float(vs_ma),
            "csi_ret_8bar": float(ret_8),
            "csi_ret_24bar": float(ret_24),
            "csi_vol_24bar": float(vol_24),
            "mkt_ice_t1": float(ice_t1),
            "mkt_hot_t1": float(hot_t1),
        }
    return features


def build_rule_timing_gate(
    mode: str,
    benchmark_bars: Sequence[Bar],
    *,
    db_path: Path = DEFAULT_DB_PATH,
    ma_bars: int = 40,
    ice_threshold: float = 0.25,
    hot_max: float = 0.85,
) -> Dict[str, bool]:
    """Build a strictly causal Layer-1 rule-based `{bar_time: allow}` market timing gate.

    Supported modes:
      - `always_on`:       Always allow (Layer-1 baseline).
      - `csi300_ma40`:     CSI300 30M close >= MA40.
      - `ice_contrarian`:  T-1 `mkt_price_ice_ratio >= ice_threshold`.
      - `ma40_or_ice`:     (CSI300 >= MA40) OR (T-1 `mkt_price_ice_ratio >= ice_threshold`).
      - `ma40_not_hot`:    (CSI300 >= MA40) AND (T-1 `mkt_price_hot_ratio <= hot_max`).
    """
    if mode not in {"always_on", "csi300_ma40", "ice_contrarian", "ma40_or_ice", "ma40_not_hot"}:
        raise ValueError(f"Unsupported timing mode: {mode}")
    if not benchmark_bars:
        return {}

    ordered = sorted(benchmark_bars, key=lambda b: b.time)
    if mode == "always_on":
        return {b.time: True for b in ordered}

    ma_gate = _compute_csi300_ma_gate(ordered, ma_bars)
    if mode == "csi300_ma40":
        return ma_gate

    breadth_by_date = _load_t1_market_breadth_by_date([b.date for b in ordered], db_path=db_path)
    gate: Dict[str, bool] = {}
    for b in ordered:
        above_ma = bool(ma_gate.get(b.time, True))
        ice_hot = breadth_by_date.get(b.date)
        ice_ok = bool(ice_hot is not None and ice_hot[0] >= float(ice_threshold))
        not_hot = bool(ice_hot is None or ice_hot[1] <= float(hot_max))

        if mode == "ice_contrarian":
            gate[b.time] = ice_ok
        elif mode == "ma40_or_ice":
            gate[b.time] = above_ma or ice_ok
        elif mode == "ma40_not_hot":
            gate[b.time] = above_ma and not_hot
    return gate


_TIMING_MODEL_COLS: Tuple[str, ...] = (
    "csi_vs_ma40",
    "csi_ret_8bar",
    "csi_ret_24bar",
    "csi_vol_24bar",
    "mkt_ice_t1",
    "mkt_hot_t1",
)


def fit_ml_timing_gate_for_fold(
    *,
    train_day_records: Sequence[Tuple[str, str, float]],  # (bar_time, max_exit_time, day_mean_ret)
    fold_start: str,
    test_bar_times: Sequence[str],
    market_features: Dict[str, Dict[str, float]],
    prob_threshold: float = 0.50,
    min_train_days: int = 20,
) -> Tuple[Dict[str, bool], Dict[str, float]]:
    """Train a low-dimensional L2 logistic Layer-1 timing model on strictly purged daily regimes.

    Each observation is ONE trading day (strictly avoiding stock-count overweighting), purged
    so `day_max_exit_time < fold_start`. Returns `(gate_by_time, prob_by_time)`.
    """
    X_tr: List[List[float]] = []
    y_tr: List[int] = []
    for bar_t, max_exit_t, mean_ret in train_day_records:
        if not max_exit_t or max_exit_t >= fold_start:
            continue
        if not math.isfinite(mean_ret):
            continue
        feat = market_features.get(bar_t)
        if feat is None:
            continue
        X_tr.append([feat[k] for k in _TIMING_MODEL_COLS])
        y_tr.append(1 if mean_ret > 0.0 else 0)

    if len(y_tr) < min_train_days or len(set(y_tr)) < 2:
        return (
            {ts: True for ts in test_bar_times},
            {ts: 0.5 for ts in test_bar_times},
        )

    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.25, max_iter=500, class_weight="balanced", random_state=42)),
        ]
    )
    pipe.fit(np.asarray(X_tr, dtype=np.float64), np.asarray(y_tr, dtype=np.int64))

    gate: Dict[str, bool] = {}
    probs: Dict[str, float] = {}
    for ts in test_bar_times:
        feat = market_features.get(ts)
        if feat is None:
            probs[ts] = 0.5
            gate[ts] = True
            continue
        x_row = np.asarray([[feat[k] for k in _TIMING_MODEL_COLS]], dtype=np.float64)
        p = float(pipe.predict_proba(x_row)[0, 1])
        probs[ts] = p
        gate[ts] = p >= float(prob_threshold)
    return gate, probs


class PureCrossSectionalRanker:
    """Layer-2 pure cross-sectional excess net-return regressor (zero market-timing features)."""

    def __init__(
        self,
        *,
        clip_low: float = -0.10,
        clip_high: float = 0.15,
        random_state: int = 42,
    ):
        self.clip_low = float(clip_low)
        self.clip_high = float(clip_high)
        self.random_state = int(random_state)
        self.model_: Optional[HistGradientBoostingRegressor] = None

    def fit(self, X_cs: np.ndarray, cs_excess_ret: np.ndarray) -> "PureCrossSectionalRanker":
        y_clean = np.clip(np.asarray(cs_excess_ret, dtype=np.float64), self.clip_low, self.clip_high)
        valid = np.isfinite(y_clean)
        n = int(np.sum(valid))
        min_leaf = int(HGB_MODEL_PARAMS["min_samples_leaf"])
        early_stopping = bool(HGB_MODEL_PARAMS["early_stopping"])
        if n < 300:
            min_leaf = max(5, n // 20)
            early_stopping = False
        elif n < 2000:
            min_leaf = max(15, n // 30)

        reg = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=int(HGB_MODEL_PARAMS["max_iter"]),
            learning_rate=float(HGB_MODEL_PARAMS["learning_rate"]),
            max_leaf_nodes=int(HGB_MODEL_PARAMS["max_leaf_nodes"]),
            min_samples_leaf=min_leaf,
            l2_regularization=float(HGB_MODEL_PARAMS["l2_regularization"]),
            max_features=float(HGB_MODEL_PARAMS["max_features"]),
            early_stopping=early_stopping,
            validation_fraction=float(HGB_MODEL_PARAMS["validation_fraction"]),
            n_iter_no_change=int(HGB_MODEL_PARAMS["n_iter_no_change"]),
            random_state=self.random_state,
        )
        reg.fit(X_cs[valid], y_clean[valid])
        self.model_ = reg
        return self

    def predict(self, X_cs: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("PureCrossSectionalRanker must be fitted before predict().")
        return np.asarray(self.model_.predict(X_cs), dtype=np.float64)


def filter_candidates_within_session_topk(
    candidates: Sequence[SignalCandidate],
    *,
    top_pct: float = 0.20,
    min_score: float = 0.0,
    max_per_session: int = 5,
    group_by: str = "timestamp",  # "timestamp" (intraday 30M) | "date" (EOD snapshot)
) -> List[SignalCandidate]:
    """Pure within-session Layer-2 selection decoupled from cross-day score drift.

    Within each timestamp (or trading date), ranks all buy candidates by `quality_prob`
    (Layer-2 excess-return score), keeps up to `min(max_per_session, ceil(top_pct * m))`
    candidates whose score `>= min_score`. Sell candidates pass through unchanged.
    """
    if not (0.0 < float(top_pct) <= 1.0):
        raise ValueError("top_pct must be in (0, 1]")

    kept: List[SignalCandidate] = []
    buckets: Dict[str, List[SignalCandidate]] = {}
    for cand in candidates:
        if cand.signal_side != "buy":
            kept.append(cand)
            continue
        key = _norm_date(cand.signal_time) if group_by == "date" else _norm_bar_time(cand.signal_time)
        buckets.setdefault(key, []).append(cand)

    for _key in sorted(buckets.keys()):
        group = buckets[_key]
        group_sorted = sorted(
            group,
            key=lambda c: (float(c.quality_prob), float(c.composite_score), c.code),
            reverse=True,
        )
        take_n = max(1, int(math.ceil(len(group_sorted) * float(top_pct))))
        if max_per_session > 0:
            take_n = min(take_n, int(max_per_session))
        for cand in group_sorted[:take_n]:
            if float(cand.quality_prob) >= float(min_score):
                kept.append(cand)

    kept.sort(key=lambda c: (c.signal_time, c.code, c.group, c.signal_side))
    return kept
