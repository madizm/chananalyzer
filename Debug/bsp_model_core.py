"""Core ML engine for ChanAnalyzer BSP probability & quality models.

Provides:
- Feature sanitization (removes window-dependent pseudo-features like bi_idx).
- Unified estimator factory supporting HistGradientBoosting (default, native NaN),
  RandomForest (legacy baseline), and optional LightGBM.
- Chronological probability calibration (Platt sigmoid / Isotonic) without future leakage.
- Exact boundary purging for stability / triple-barrier observation windows.
- Calibration metrics (Brier score, ECE, bucket calibration gap).
- Model-agnostic feature importance and fast single-sample local attribution.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline


# Window-length dependent / constant / exact-duplicate features that cause
# train-serve distribution drift across different begin_time windows.
DEPRECATED_PSEUDO_FEATURES = frozenset(
    {
        "bi_idx",
        "parent_bi_count",
        "child_bi_count",
        "bi_is_sure",
        "entry_vs_prev_bsp_price",
    }
)

HGB_MODEL_PARAMS: Dict[str, Any] = {
    "type": "HistGradientBoostingClassifier",
    "max_iter": 400,
    "learning_rate": 0.03,
    "max_leaf_nodes": 23,
    "min_samples_leaf": 80,
    "l2_regularization": 5.0,
    "max_features": 0.8,
    "early_stopping": True,
    "validation_fraction": 0.15,
    "n_iter_no_change": 25,
}

RF_MODEL_PARAMS: Dict[str, Any] = {
    "type": "RandomForestClassifier",
    "n_estimators": 300,
    "max_depth": 4,
    "min_samples_leaf": 5,
    "class_weight": "balanced_subsample",
}

SUPPORTED_MODEL_TYPES = ("hgb", "rf", "lgbm")
SUPPORTED_CALIBRATIONS = ("none", "platt", "isotonic")
SUPPORTED_SAMPLE_WEIGHT_MODES = ("none", "pnl_mag")


def compute_quality_sample_weights(
    samples: Sequence[Any],
    mode: str = "none",
    *,
    gap_loss_mult: float = 1.5,
    timeout_floor: float = 0.35,
) -> Optional[np.ndarray]:
    """Compute class-balanced sample weights emphasizing large gains and overnight gap losses.

    Normalizes weights within each class (`y==1` and `y==0`) to mean `1.0` so class prior
    probabilities and calibration remain unbiased while tree splits prioritize separating
    high-R winners from severe overnight gap-stop losses over near-zero noisy timeouts.
    """
    if mode not in SUPPORTED_SAMPLE_WEIGHT_MODES:
        raise ValueError(f"Unsupported sample_weight_mode: {mode}")
    if mode == "none" or not samples:
        return None

    y = np.asarray([int(getattr(s, "label", 0)) for s in samples], dtype=np.int64)
    weights = np.ones(len(samples), dtype=np.float64)

    for idx, sample in enumerate(samples):
        r_mult = getattr(sample, "r_multiple", None)
        if r_mult is None:
            ret = getattr(sample, "realized_return", None)
            sl = float(getattr(sample, "eff_stop_loss", None) or 0.03)
            r_mult = (float(ret) / max(sl, 1e-7)) if ret is not None else (1.5 if y[idx] == 1 else -1.0)
        else:
            r_mult = float(r_mult)

        if y[idx] == 1:
            weights[idx] = float(min(3.0, max(1.0, 1.0 + 0.35 * max(0.0, r_mult - 1.0))))
        else:
            reason = str(getattr(sample, "exit_reason", "") or "")
            if "stop_loss" in reason or r_mult <= -0.95:
                weights[idx] = float(min(3.5, 1.0 + gap_loss_mult * max(0.0, abs(r_mult) - 1.0)))
            else:
                # Near-zero timeouts carry lower signal-to-noise than decisive stop-losses
                weights[idx] = float(min(1.0, max(timeout_floor, timeout_floor + 0.65 * abs(r_mult))))

    for cls in (0, 1):
        mask = y == cls
        if mask.any():
            mean_w = float(weights[mask].mean())
            if mean_w > 1e-12:
                weights[mask] /= mean_w
    return weights


def fit_estimator_with_weights(
    model: Any,
    x_train: Sequence,
    y_train: Sequence,
    sample_weight: Optional[np.ndarray],
) -> Any:
    """Fit classifier with optional sample_weight across HGB, Pipeline(RF), LGBM, and calibrated wrappers."""
    if sample_weight is None:
        return model.fit(x_train, y_train)
    if isinstance(model, Pipeline):
        last_name = model.steps[-1][0]
        return model.fit(x_train, y_train, **{f"{last_name}__sample_weight": sample_weight})
    return model.fit(x_train, y_train, sample_weight=sample_weight)


def _safe_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


class TimeCalibratedClassifier(ClassifierMixin, BaseEstimator):
    """Chronologically calibrated binary classifier wrapper.

    Fits the base estimator on the earlier slice of chronologically ordered training
    samples and fits a monotonic post-hoc calibrator (Platt scaling or Isotonic
    regression) on the held-out tail slice. Fully pickle-safe and compatible with
    scikit-learn's predict_proba / classes_ protocol.
    """

    def __init__(
        self,
        base_estimator: Any,
        method: str = "platt",
        calibration_fraction: float = 0.2,
    ):
        if method not in ("platt", "isotonic"):
            raise ValueError(f"Unsupported calibration method: {method}")
        if not (0.05 <= calibration_fraction <= 0.45):
            raise ValueError("calibration_fraction must be within [0.05, 0.45]")
        self.base_estimator = base_estimator
        self.method = method
        self.calibration_fraction = calibration_fraction
        self.calibrator_: Any = None
        self.classes_: np.ndarray = np.array([0, 1], dtype=np.int64)
        self.calibration_sample_count_: int = 0
        self.fit_sample_count_: int = 0

    def fit(self, X: Sequence, y: Sequence, sample_weight: Optional[Sequence] = None):
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        n = len(y_arr)
        cal_n = max(50, int(n * self.calibration_fraction))
        fit_n = n - cal_n

        # Fallback to full fit without calibration if slice lacks both classes.
        if (
            fit_n < 30
            or len(np.unique(y_arr[:fit_n])) < 2
            or len(np.unique(y_arr[fit_n:])) < 2
        ):
            self._fit_base(X_arr, y_arr, sample_weight)
            self.calibrator_ = None
            self.fit_sample_count_ = n
            self.calibration_sample_count_ = 0
            return self

        X_fit, y_fit = X_arr[:fit_n], y_arr[:fit_n]
        X_cal, y_cal = X_arr[fit_n:], y_arr[fit_n:]
        w_fit = None if sample_weight is None else np.asarray(sample_weight)[:fit_n]

        self._fit_base(X_fit, y_fit, w_fit)
        raw_cal_prob = self._base_positive_prob(X_cal)

        if self.method == "platt":
            calibrator = LogisticRegression(C=1.0, max_iter=500)
            calibrator.fit(_safe_logit(raw_cal_prob).reshape(-1, 1), y_cal)
            self.calibrator_ = calibrator
        else:
            calibrator = IsotonicRegression(out_of_bounds="clip")
            calibrator.fit(raw_cal_prob, y_cal)
            self.calibrator_ = calibrator

        self.fit_sample_count_ = fit_n
        self.calibration_sample_count_ = cal_n
        return self

    def _fit_base(self, X_arr: np.ndarray, y_arr: np.ndarray, sample_weight: Optional[np.ndarray]):
        if sample_weight is not None:
            try:
                self.base_estimator.fit(X_arr, y_arr, sample_weight=sample_weight)
            except TypeError:
                self.base_estimator.fit(X_arr, y_arr)
        else:
            self.base_estimator.fit(X_arr, y_arr)
        base_classes = getattr(self.base_estimator, "classes_", None)
        if base_classes is not None:
            self.classes_ = np.asarray(base_classes)

    def _base_positive_prob(self, X_arr: np.ndarray) -> np.ndarray:
        raw = np.asarray(self.base_estimator.predict_proba(X_arr), dtype=np.float64)
        classes = list(getattr(self.base_estimator, "classes_", [0, 1]))
        pos_idx = classes.index(1) if 1 in classes else 1
        return raw[:, pos_idx]

    def predict_proba(self, X: Sequence) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        raw_pos = self._base_positive_prob(X_arr)
        if self.calibrator_ is None:
            pos = np.clip(raw_pos, 0.0, 1.0)
        elif self.method == "platt":
            pos = self.calibrator_.predict_proba(_safe_logit(raw_pos).reshape(-1, 1))[:, 1]
        else:
            pos = np.clip(self.calibrator_.predict(raw_pos), 0.0, 1.0)
        return np.column_stack([1.0 - pos, pos])

    def predict(self, X: Sequence) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)


class BlendedBinaryClassifier(ClassifierMixin, BaseEstimator):
    """Weighted probability ensemble over multiple binary classifiers.

    Each member can carry its own `feature_meta` mapping; incoming rows ordered by
    `unified_feature_meta` are projected into each member's column layout automatically.
    Fully compatible with `predict_proba`, `classes_`, and `explain_single_prediction`.
    """

    def __init__(
        self,
        members: Sequence[Tuple[Any, float, Optional[Dict[str, int]]]],
        unified_feature_meta: Optional[Dict[str, int]] = None,
        member_labels: Optional[Sequence[str]] = None,
    ):
        if not members:
            raise ValueError("BlendedBinaryClassifier requires at least one member")
        raw_weights = [float(w) for _, w, _ in members]
        total_w = sum(w for w in raw_weights if w > 0)
        if total_w <= 0:
            raise ValueError("BlendedBinaryClassifier weights must sum to > 0")
        self.members = [(est, float(w) / total_w, meta) for est, w, meta in members]
        self.unified_feature_meta = dict(unified_feature_meta) if unified_feature_meta is not None else None
        self.member_labels = tuple(member_labels) if member_labels is not None else ()
        self.classes_: np.ndarray = np.array([0, 1], dtype=np.int64)
        self._col_maps: List[Optional[np.ndarray]] = self._build_col_maps()

    def _build_col_maps(self) -> List[Optional[np.ndarray]]:
        if self.unified_feature_meta is None:
            return [None for _ in self.members]
        maps: List[Optional[np.ndarray]] = []
        for _, _, m_meta in self.members:
            if m_meta is None or m_meta == self.unified_feature_meta:
                maps.append(None)
                continue
            n_m = len(m_meta)
            idx_map = np.full(n_m, -1, dtype=np.int64)
            for feat_name, m_idx in m_meta.items():
                u_idx = self.unified_feature_meta.get(feat_name)
                if u_idx is not None and 0 <= int(m_idx) < n_m:
                    idx_map[int(m_idx)] = int(u_idx)
            maps.append(idx_map)
        return maps

    def _project(self, X_arr: np.ndarray, col_map: Optional[np.ndarray]) -> np.ndarray:
        if col_map is None:
            return X_arr
        n_rows = X_arr.shape[0]
        out = np.full((n_rows, len(col_map)), np.nan, dtype=np.float64)
        valid = col_map >= 0
        if np.any(valid):
            out[:, valid] = X_arr[:, col_map[valid]]
        return out

    def predict_proba(self, X: Sequence) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        blended_pos = np.zeros(X_arr.shape[0], dtype=np.float64)
        for (est, weight, _), col_map in zip(self.members, self._col_maps):
            X_sub = self._project(X_arr, col_map)
            raw = np.asarray(est.predict_proba(X_sub), dtype=np.float64)
            classes = list(getattr(est, "classes_", [0, 1]))
            pos_idx = classes.index(1) if 1 in classes else 1
            blended_pos += weight * raw[:, pos_idx]
        blended_pos = np.clip(blended_pos, 0.0, 1.0)
        return np.column_stack([1.0 - blended_pos, blended_pos])

    def predict(self, X: Sequence) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)


def get_model_params(
    model_type: str = "hgb",
    calibration: str = "none",
    random_state: int = 42,
) -> Dict[str, Any]:
    if model_type == "hgb":
        params = dict(HGB_MODEL_PARAMS)
    elif model_type == "rf":
        params = dict(RF_MODEL_PARAMS)
    elif model_type == "lgbm":
        params = {
            "type": "LGBMClassifier",
            "n_estimators": 400,
            "learning_rate": 0.03,
            "num_leaves": 23,
            "min_child_samples": 80,
            "reg_lambda": 5.0,
            "colsample_bytree": 0.8,
            "subsample": 0.8,
        }
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
    params["model_type"] = model_type
    params["calibration"] = calibration
    params["random_state"] = int(random_state)
    return params


def build_bsp_estimator(
    *,
    model_type: str = "hgb",
    calibration: str = "none",
    random_state: int = 42,
    sample_count: Optional[int] = None,
) -> Any:
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(f"Unsupported model_type: {model_type}. Expected one of {SUPPORTED_MODEL_TYPES}")
    if calibration not in SUPPORTED_CALIBRATIONS:
        raise ValueError(f"Unsupported calibration: {calibration}. Expected one of {SUPPORTED_CALIBRATIONS}")

    if model_type == "hgb":
        # Adapt min_samples_leaf & early_stopping gracefully for small smoke tests / index datasets.
        min_leaf = int(HGB_MODEL_PARAMS["min_samples_leaf"])
        early_stopping = bool(HGB_MODEL_PARAMS["early_stopping"])
        if sample_count is not None:
            if sample_count < 300:
                min_leaf = max(5, sample_count // 20)
                early_stopping = False
            elif sample_count < 2000:
                min_leaf = max(15, sample_count // 30)
        base = HistGradientBoostingClassifier(
            max_iter=int(HGB_MODEL_PARAMS["max_iter"]),
            learning_rate=float(HGB_MODEL_PARAMS["learning_rate"]),
            max_leaf_nodes=int(HGB_MODEL_PARAMS["max_leaf_nodes"]),
            min_samples_leaf=min_leaf,
            l2_regularization=float(HGB_MODEL_PARAMS["l2_regularization"]),
            max_features=float(HGB_MODEL_PARAMS["max_features"]),
            early_stopping=early_stopping,
            validation_fraction=float(HGB_MODEL_PARAMS["validation_fraction"]),
            n_iter_no_change=int(HGB_MODEL_PARAMS["n_iter_no_change"]),
            random_state=random_state,
        )
    elif model_type == "rf":
        base = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=int(RF_MODEL_PARAMS["n_estimators"]),
                        max_depth=int(RF_MODEL_PARAMS["max_depth"]),
                        min_samples_leaf=int(RF_MODEL_PARAMS["min_samples_leaf"]),
                        class_weight=RF_MODEL_PARAMS["class_weight"],
                        random_state=random_state,
                    ),
                ),
            ]
        )
    else:
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError("lightgbm 未安装，请使用 --model-type hgb 或先安装 lightgbm") from exc
        min_child = 80 if (sample_count is None or sample_count >= 2000) else max(10, sample_count // 30)
        base = LGBMClassifier(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=23,
            min_child_samples=min_child,
            reg_lambda=5.0,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            random_state=random_state,
            verbose=-1,
        )

    if calibration == "none":
        return base
    return TimeCalibratedClassifier(base_estimator=base, method=calibration, calibration_fraction=0.2)


def build_clean_feature_meta(
    samples: Sequence[Any],
    *,
    drop_features: Optional[Iterable[str]] = None,
    keep_pseudo_features: bool = False,
) -> Dict[str, int]:
    excluded = set() if keep_pseudo_features else set(DEPRECATED_PSEUDO_FEATURES)
    if drop_features:
        excluded.update(drop_features)
    names = sorted(
        {
            name
            for sample in samples
            for name in sample.feature.keys()
            if name not in excluded
        }
    )
    return {name: idx for idx, name in enumerate(names)}


def purge_overlapping_train_samples(
    train_samples: List[Any],
    test_samples: List[Any],
) -> Tuple[List[Any], int]:
    """Drop training samples whose observation window overlaps with test start time.

    For stability and triple-barrier quality samples, each sample carries a
    `window_close_time` attribute indicating when its label became observable.
    Removing training samples with `window_close_time >= first_test_open_time`
    eliminates boundary look-ahead leakage without shrinking the test set.
    """
    if not train_samples or not test_samples:
        return list(train_samples), 0
    test_start = min(str(sample.open_time) for sample in test_samples)
    kept: List[Any] = []
    purged = 0
    for sample in train_samples:
        close_time = getattr(sample, "window_close_time", None)
        if close_time is not None and str(close_time) >= test_start:
            purged += 1
            continue
        kept.append(sample)
    # Never purge to an unusable single-class or empty training set.
    if len(kept) < 20 or len({int(s.label) for s in kept}) < 2:
        return list(train_samples), 0
    return kept, purged


def expected_calibration_error(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_bins: int = 10,
) -> Optional[float]:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    n = len(y_t)
    if n == 0:
        return None
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_p >= lo) & (y_p <= hi if hi == 1.0 else y_p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(y_t[mask].mean()) - float(y_p[mask].mean()))
    return float(ece)


def safe_brier_score(y_true: Sequence[int], y_prob: Sequence[float]) -> Optional[float]:
    if len(y_true) == 0:
        return None
    return float(brier_score_loss(y_true, y_prob))


def compute_daily_cs_auc(
    samples: Sequence[Any],
    probs: Sequence[float],
    *,
    min_daily_samples: int = 10,
) -> Optional[float]:
    """Compute mean cross-sectional ROC-AUC averaged across trading days.

    Decouples pure stock-selection ranking power (within the same trading day)
    from cross-day market regime shifts that affect pooled ROC-AUC.
    """
    if not samples or len(samples) != len(probs):
        return None
    by_day: Dict[str, Tuple[List[int], List[float]]] = {}
    for sample, prob in zip(samples, probs):
        day = str(getattr(sample, "open_time", "") or "")[:10]
        if not day:
            continue
        ys, ps = by_day.setdefault(day, ([], []))
        ys.append(int(sample.label))
        ps.append(float(prob))

    daily_aucs: List[float] = []
    for ys, ps in by_day.values():
        if len(ys) < min_daily_samples or len(set(ys)) < 2:
            continue
        daily_aucs.append(float(roc_auc_score(ys, ps)))
    if not daily_aucs:
        return None
    return float(sum(daily_aucs) / len(daily_aucs))


def compute_feature_importance(
    model: Any,
    feature_meta: Dict[str, int],
    *,
    x_eval: Optional[Sequence] = None,
    y_eval: Optional[Sequence] = None,
    random_state: int = 42,
    max_eval_samples: int = 4000,
) -> List[Dict[str, Any]]:
    """Extract normalized feature importance for RF, LGBM, HGB, and calibrated wrappers."""
    inner = model.base_estimator if isinstance(model, TimeCalibratedClassifier) else model
    clf = inner.named_steps.get("clf") if isinstance(inner, Pipeline) else inner

    raw_importances = getattr(clf, "feature_importances_", None)
    if raw_importances is not None and len(raw_importances) == len(feature_meta):
        arr = np.asarray(raw_importances, dtype=np.float64)
        total = float(arr.sum())
        if total > 0:
            arr = arr / total
        rows = [
            {"feature": name, "importance": float(arr[idx])}
            for name, idx in feature_meta.items()
        ]
        rows.sort(key=lambda item: (-item["importance"], item["feature"]))
        return rows

    if x_eval is not None and y_eval is not None and len(y_eval) >= 20:
        X_arr = np.asarray(x_eval, dtype=np.float64)
        y_arr = np.asarray(y_eval, dtype=np.int64)
        if len(y_arr) > max_eval_samples:
            rng = np.random.default_rng(random_state)
            pick = rng.choice(len(y_arr), size=max_eval_samples, replace=False)
            X_arr = X_arr[pick]
            y_arr = y_arr[pick]
        scoring = "roc_auc" if len(np.unique(y_arr)) == 2 else "neg_brier_score"
        perm = permutation_importance(
            model,
            X_arr,
            y_arr,
            scoring=scoring,
            n_repeats=3,
            random_state=random_state,
            n_jobs=1,
        )
        means = np.maximum(perm.importances_mean, 0.0)
        total = float(means.sum())
        if total > 0:
            means = means / total
        rows = [
            {"feature": name, "importance": float(means[idx])}
            for name, idx in feature_meta.items()
        ]
        rows.sort(key=lambda item: (-item["importance"], item["feature"]))
        return rows

    return [{"feature": name, "importance": 0.0} for name in sorted(feature_meta)]


def compute_feature_baseline(
    samples: Sequence[Any],
    feature_meta: Dict[str, int],
) -> Dict[str, float]:
    """Compute per-feature training median baseline for local occlusion attribution."""
    if not samples or not feature_meta:
        return {}
    n_rows = len(samples)
    n_cols = len(feature_meta)
    mat = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for row_idx, sample in enumerate(samples):
        for name, col_idx in feature_meta.items():
            val = sample.feature.get(name)
            if val is None:
                continue
            try:
                fval = float(val)
                if not math.isnan(fval) and not math.isinf(fval):
                    mat[row_idx, col_idx] = fval
            except (TypeError, ValueError):
                continue

    baseline: Dict[str, float] = {}
    for name, col_idx in feature_meta.items():
        col = mat[:, col_idx]
        valid = col[~np.isnan(col)]
        baseline[name] = float(np.median(valid)) if len(valid) > 0 else math.nan
    return baseline


@dataclass(frozen=True)
class FeatureContribution:
    feature: str
    value: Optional[float]
    baseline: Optional[float]
    delta_prob: float

    def as_dict(self) -> Dict[str, Any]:
        return {
            "feature": self.feature,
            "value": None if (self.value is None or math.isnan(self.value)) else round(float(self.value), 4),
            "baseline": None if (self.baseline is None or math.isnan(self.baseline)) else round(float(self.baseline), 4),
            "deltaProb": round(float(self.delta_prob), 4),
        }


def explain_single_prediction(
    model: Any,
    feature_meta: Dict[str, int],
    feature: Dict[str, float],
    baseline: Dict[str, float],
    *,
    candidate_features: Optional[Sequence[str]] = None,
    top_k: int = 3,
) -> Dict[str, List[Dict[str, Any]]]:
    """Fast zero-dependency local feature attribution via single-feature baseline occlusion.

    For each feature j in `candidate_features` (default: top features present in meta),
    computes delta_j = P(y=1 | x) - P(y=1 | x with x_j replaced by training median).
    A single batched `predict_proba` call evaluates all perturbations in milliseconds.
    """
    n_cols = len(feature_meta)
    if n_cols == 0:
        return {"positive": [], "negative": []}

    base_row = np.full(n_cols, np.nan, dtype=np.float64)
    for name, idx in feature_meta.items():
        val = feature.get(name)
        if val is None:
            continue
        try:
            fval = float(val)
            if not math.isnan(fval) and not math.isinf(fval):
                base_row[idx] = fval
        except (TypeError, ValueError):
            continue

    target_names = [
        name for name in (candidate_features or sorted(feature_meta))
        if name in feature_meta
    ]
    if not target_names:
        return {"positive": [], "negative": []}

    perturbed_rows = [base_row]
    evaluated: List[Tuple[str, int, Optional[float], Optional[float]]] = []
    for name in target_names:
        idx = feature_meta[name]
        cur_val = float(base_row[idx])
        ref_raw = baseline.get(name, math.nan)
        ref_val = float(ref_raw) if ref_raw is not None else math.nan
        # Skip if both are NaN or numerically identical
        if (math.isnan(cur_val) and math.isnan(ref_val)) or (
            not math.isnan(cur_val) and not math.isnan(ref_val) and abs(cur_val - ref_val) <= 1e-12
        ):
            continue
        row_copy = base_row.copy()
        row_copy[idx] = ref_val
        perturbed_rows.append(row_copy)
        evaluated.append((name, idx, None if math.isnan(cur_val) else cur_val, None if math.isnan(ref_val) else ref_val))

    if not evaluated:
        return {"positive": [], "negative": []}

    probs = np.asarray(model.predict_proba(np.vstack(perturbed_rows)), dtype=np.float64)
    classes = list(getattr(model, "classes_", [0, 1]))
    pos_idx = classes.index(1) if 1 in classes else 1
    orig_prob = float(probs[0, pos_idx])

    contributions: List[FeatureContribution] = []
    for offset, (name, _idx, cur_val, ref_val) in enumerate(evaluated, start=1):
        delta = orig_prob - float(probs[offset, pos_idx])
        if abs(delta) < 1e-4:
            continue
        contributions.append(
            FeatureContribution(feature=name, value=cur_val, baseline=ref_val, delta_prob=delta)
        )

    positives = sorted(
        [c for c in contributions if c.delta_prob > 0],
        key=lambda item: -item.delta_prob,
    )[:top_k]
    negatives = sorted(
        [c for c in contributions if c.delta_prob < 0],
        key=lambda item: item.delta_prob,
    )[:top_k]
    return {
        "positive": [c.as_dict() for c in positives],
        "negative": [c.as_dict() for c in negatives],
    }
