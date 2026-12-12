from __future__ import annotations

import json
import math
import pickle
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from Common.ModelUniverse import (
    EQUITY_UNIVERSE,
    MODEL_DIRECTORIES,
    QUALITY_MODEL_DIRECTORIES,
    TRACKED_INDEX_INDUSTRY,
    TRACKED_INDEX_UNIVERSE,
    resolve_quality_blend_specs,
)
from Debug.bsp_model_core import BlendedBinaryClassifier, explain_single_prediction


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT_DIR / "chan.db"
STABILITY_BARS = 16


@dataclass(frozen=True)
class InstrumentProfile:
    code: str
    name: str = ""
    industry: str = ""
    area: str = ""
    universe: str = EQUITY_UNIVERSE

    def as_payload(self) -> dict[str, str]:
        return {
            "code": self.code,
            "name": self.name,
            "industry": self.industry,
            "area": self.area,
            "universe": self.universe,
        }


@dataclass(frozen=True)
class StabilityModelDescriptor:
    universe: str
    label_group: str
    signal_side: str
    model_dir: str
    stability_bars: int
    code_count: int
    data_end: str
    test_auc: float | None
    average_precision: float | None
    positive_rate: float | None
    quality_status: str
    brier_score: float | None = None
    ece: float | None = None
    daily_cs_auc: float | None = None
    model_type: str | None = None
    calibration: str | None = None

    def as_payload(self) -> dict[str, Any]:
        return {
            "universe": self.universe,
            "labelGroup": self.label_group,
            "signalSide": self.signal_side,
            "modelDir": self.model_dir,
            "stabilityBars": self.stability_bars,
            "codeCount": self.code_count,
            "dataEnd": self.data_end,
            "testAuc": self.test_auc,
            "dailyCsAuc": self.daily_cs_auc,
            "averagePrecision": self.average_precision,
            "positiveRate": self.positive_rate,
            "qualityStatus": self.quality_status,
            "brierScore": self.brier_score,
            "ece": self.ece,
            "modelType": self.model_type,
            "calibration": self.calibration,
        }


@dataclass(frozen=True)
class StabilityPrediction:
    probabilities: list[float]
    model: StabilityModelDescriptor


@dataclass(frozen=True)
class _LoadedModel:
    estimator: Any
    feature_meta: dict[str, int]
    descriptor: StabilityModelDescriptor
    feature_baseline: dict[str, float] | None = None
    top_features: tuple[str, ...] = ()


def _normalized_code(code: str) -> str:
    value = str(code or "").strip()
    lower_value = value.lower()
    if len(value) == 9 and value[2] == "." and lower_value[:2] in {"sh", "sz"}:
        return value[3:]
    if len(value) == 8 and lower_value[:2] in {"sh", "sz"}:
        return value[2:]
    if "." in value:
        symbol, market = value.split(".", 1)
        return f"{symbol.upper()}.{market.upper()}"
    return value.upper()


class StabilityModelRegistry:
    def __init__(self, root_dir: Path = ROOT_DIR, db_path: Path = DEFAULT_DB_PATH):
        self.root_dir = Path(root_dir)
        self.db_path = Path(db_path)
        self._model_cache: dict[tuple[str, str, str], _LoadedModel] = {}
        self._quality_model_cache: dict[tuple[str, str, str], _LoadedModel | None] = {}

    def instrument_profile(self, code: str) -> InstrumentProfile:
        normalized = _normalized_code(code)
        candidates = [normalized]
        if "." in normalized:
            candidates.append(normalized.split(".", 1)[0])

        row = None
        if self.db_path.exists():
            try:
                with sqlite3.connect(self.db_path) as conn:
                    placeholders = ",".join("?" for _ in candidates)
                    row = conn.execute(
                        f"""
                        SELECT code, name, industry, area
                        FROM stock_info
                        WHERE code IN ({placeholders})
                        ORDER BY CASE code WHEN ? THEN 0 ELSE 1 END
                        LIMIT 1
                        """,
                        [*candidates, normalized],
                    ).fetchone()
            except sqlite3.Error:
                row = None

        if row is None:
            return InstrumentProfile(code=normalized)

        stored_code, name, industry, area = row
        universe = (
            TRACKED_INDEX_UNIVERSE
            if str(industry or "") == TRACKED_INDEX_INDUSTRY
            else EQUITY_UNIVERSE
        )
        return InstrumentProfile(
            code=str(stored_code),
            name=str(name or ""),
            industry=str(industry or ""),
            area=str(area or ""),
            universe=universe,
        )

    def predict(
        self,
        code: str,
        label_group: str,
        signal_side: str,
        features: list[dict[str, float]],
    ) -> StabilityPrediction:
        profile = self.instrument_profile(code)
        loaded = self._load_model(profile.universe, label_group, signal_side)
        rows = [self._feature_row(feature, loaded.feature_meta) for feature in features]
        raw_probabilities = list(loaded.estimator.predict_proba(rows))
        if len(raw_probabilities) != len(rows):
            raise ValueError("模型输出行数与输入特征不匹配")
        classes = list(getattr(loaded.estimator, "classes_", []))
        positive_index = classes.index(1) if 1 in classes else 1
        try:
            probabilities = [float(item[positive_index]) for item in raw_probabilities]
        except (IndexError, TypeError, ValueError) as exc:
            raise ValueError("模型 predict_proba 输出不是二分类概率") from exc
        return StabilityPrediction(probabilities=probabilities, model=loaded.descriptor)

    def explain(
        self,
        code: str,
        label_group: str,
        signal_side: str,
        feature: dict[str, float],
        *,
        top_k: int = 3,
    ) -> dict[str, list[dict[str, Any]]] | None:
        profile = self.instrument_profile(code)
        loaded = self._load_model(profile.universe, label_group, signal_side)
        if not loaded.feature_baseline:
            return None
        candidate_features = loaded.top_features or tuple(sorted(loaded.feature_meta)[:25])
        return explain_single_prediction(
            loaded.estimator,
            loaded.feature_meta,
            feature,
            loaded.feature_baseline,
            candidate_features=candidate_features,
            top_k=top_k,
        )

    def predict_quality(
        self,
        code: str,
        label_group: str,
        signal_side: str,
        features: list[dict[str, float]],
    ) -> StabilityPrediction | None:
        """Predict optional Triple-Barrier trade quality probability if trained model exists."""
        profile = self.instrument_profile(code)
        loaded = self._load_quality_model(profile.universe, label_group, signal_side)
        if loaded is None:
            return None
        rows = [self._feature_row(feature, loaded.feature_meta) for feature in features]
        raw_probabilities = list(loaded.estimator.predict_proba(rows))
        if len(raw_probabilities) != len(rows):
            return None
        classes = list(getattr(loaded.estimator, "classes_", []))
        positive_index = classes.index(1) if 1 in classes else 1
        probabilities = [float(item[positive_index]) for item in raw_probabilities]
        return StabilityPrediction(probabilities=probabilities, model=loaded.descriptor)

    def _load_single_quality_component(
        self,
        model_dir: Path,
    ) -> tuple[Any, dict[str, int], dict[str, Any], dict[str, float] | None, tuple[str, ...]] | None:
        if not (model_dir / "model.pkl").exists() or not (model_dir / "feature.meta.json").exists():
            return None
        with (model_dir / "model.pkl").open("rb") as fid:
            estimator = pickle.load(fid)
        with (model_dir / "feature.meta.json").open("r", encoding="utf-8") as fid:
            feature_meta = {str(k): int(v) for k, v in json.load(fid).items()}
        metrics: dict[str, Any] = {}
        if (model_dir / "metrics.json").exists():
            with (model_dir / "metrics.json").open("r", encoding="utf-8") as fid:
                metrics = json.load(fid)
        baseline = self._load_optional_baseline(model_dir)
        top_features = self._load_optional_top_features(model_dir, feature_meta)
        return estimator, feature_meta, metrics, baseline, top_features

    def _load_quality_model(
        self,
        universe: str,
        label_group: str,
        signal_side: str,
    ) -> _LoadedModel | None:
        cache_key = (universe, label_group, signal_side)
        if cache_key in self._quality_model_cache:
            return self._quality_model_cache[cache_key]

        specs = resolve_quality_blend_specs(universe, label_group, signal_side)
        if not specs:
            self._quality_model_cache[cache_key] = None
            return None

        loaded_parts: list[tuple[Path, float, Any, dict[str, int], dict[str, Any], dict[str, float] | None, tuple[str, ...]]] = []
        try:
            for dir_name, weight in specs:
                model_dir = self.root_dir / "Debug" / "model_output" / dir_name
                comp = self._load_single_quality_component(model_dir)
                if comp is not None:
                    loaded_parts.append((model_dir, float(weight), *comp))
        except Exception:
            loaded_parts = []

        if not loaded_parts:
            self._quality_model_cache[cache_key] = None
            return None

        if len(loaded_parts) == 1:
            model_dir, _w, estimator, feature_meta, metrics, baseline, top_features = loaded_parts[0]
            run_config = metrics.get("run_config") or {}
            test_auc = self._optional_float(metrics.get("test_auc"))
            descriptor = StabilityModelDescriptor(
                universe=universe,
                label_group=label_group,
                signal_side=signal_side,
                model_dir=str(model_dir.relative_to(self.root_dir)),
                stability_bars=int(run_config.get("quality_horizon_bars") or 24),
                code_count=int(run_config.get("code_count") or 0),
                data_end=str(run_config.get("end_time") or ""),
                test_auc=test_auc,
                average_precision=self._optional_float(metrics.get("test_average_precision")),
                positive_rate=self._optional_float(metrics.get("test_positive_rate")),
                quality_status=self._quality_status(test_auc),
                brier_score=self._optional_float(metrics.get("test_brier_score")),
                ece=self._optional_float(metrics.get("test_ece")),
                daily_cs_auc=self._optional_float(metrics.get("test_daily_cs_auc")),
                model_type=str(metrics.get("model_type") or (run_config.get("model") or {}).get("model_type") or "") or None,
                calibration=str(metrics.get("calibration") or (run_config.get("model") or {}).get("calibration") or "") or None,
            )
            loaded = _LoadedModel(
                estimator=estimator,
                feature_meta=feature_meta,
                descriptor=descriptor,
                feature_baseline=baseline,
                top_features=top_features,
            )
        else:
            all_feat_names = sorted({name for part in loaded_parts for name in part[3]})
            unified_meta = {name: idx for idx, name in enumerate(all_feat_names)}
            members = [(part[2], part[1], part[3]) for part in loaded_parts]
            member_names = [part[0].name for part in loaded_parts]
            estimator = BlendedBinaryClassifier(
                members,
                unified_feature_meta=unified_meta,
                member_labels=member_names,
            )
            # Merge baselines (prefer primary member, fill missing from companions)
            merged_baseline: dict[str, float] = {}
            for part in reversed(loaded_parts):
                if part[5]:
                    merged_baseline.update(part[5])
            # Interleave top features from all members so attributions cover both full-A and Top800 drivers
            merged_top: list[str] = []
            seen_top: set[str] = set()
            for rank_i in range(25):
                for part in loaded_parts:
                    tf = part[6]
                    if rank_i < len(tf) and tf[rank_i] not in seen_top and tf[rank_i] in unified_meta:
                        seen_top.add(tf[rank_i])
                        merged_top.append(tf[rank_i])
                        if len(merged_top) >= 25:
                            break
                if len(merged_top) >= 25:
                    break

            primary_dir, _w0, _e0, _fm0, primary_metrics, _b0, _tf0 = loaded_parts[0]
            run_config = primary_metrics.get("run_config") or {}
            test_auc = self._optional_float(primary_metrics.get("test_auc"))
            rel_dirs = "+".join(str(part[0].relative_to(self.root_dir)) for part in loaded_parts)
            descriptor = StabilityModelDescriptor(
                universe=universe,
                label_group=label_group,
                signal_side=signal_side,
                model_dir=rel_dirs,
                stability_bars=int(run_config.get("quality_horizon_bars") or 24),
                code_count=int(run_config.get("code_count") or 0),
                data_end=str(run_config.get("end_time") or ""),
                test_auc=test_auc,
                average_precision=self._optional_float(primary_metrics.get("test_average_precision")),
                positive_rate=self._optional_float(primary_metrics.get("test_positive_rate")),
                quality_status=self._quality_status(test_auc),
                brier_score=self._optional_float(primary_metrics.get("test_brier_score")),
                ece=self._optional_float(primary_metrics.get("test_ece")),
                daily_cs_auc=self._optional_float(primary_metrics.get("test_daily_cs_auc")),
                model_type="hgb_blend(all+top800)",
                calibration=str(primary_metrics.get("calibration") or (run_config.get("model") or {}).get("calibration") or "") or None,
            )
            loaded = _LoadedModel(
                estimator=estimator,
                feature_meta=unified_meta,
                descriptor=descriptor,
                feature_baseline=merged_baseline or None,
                top_features=tuple(merged_top),
            )

        self._quality_model_cache[cache_key] = loaded
        return loaded

    @staticmethod
    def _load_optional_baseline(model_dir: Path) -> dict[str, float] | None:
        path = model_dir / "feature_baseline.json"
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return {str(k): float(v) for k, v in raw.items()}
        except Exception:
            return None

    @staticmethod
    def _load_optional_top_features(
        model_dir: Path,
        feature_meta: dict[str, int],
        limit: int = 25,
    ) -> tuple[str, ...]:
        path = model_dir / "feature_importance.json"
        if not path.exists():
            return ()
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
            picked = [
                str(row["feature"])
                for row in rows
                if isinstance(row, dict) and str(row.get("feature", "")) in feature_meta
            ]
            return tuple(picked[:limit])
        except Exception:
            return ()

    def has_model(
        self,
        code: str,
        label_group: str,
        signal_side: str,
    ) -> bool:
        profile = self.instrument_profile(code)
        directory_name = MODEL_DIRECTORIES.get(profile.universe, {}).get((label_group, signal_side))
        if not directory_name:
            return False
        model_dir = self.root_dir / "Debug" / "model_output" / directory_name
        return (model_dir / "model.pkl").exists() and (model_dir / "feature.meta.json").exists()

    def describe_model(
        self,
        code: str,
        label_group: str,
        signal_side: str,
    ) -> StabilityModelDescriptor:
        profile = self.instrument_profile(code)
        return self._load_model(profile.universe, label_group, signal_side).descriptor

    def _load_model(
        self,
        universe: str,
        label_group: str,
        signal_side: str,
    ) -> _LoadedModel:
        cache_key = (universe, label_group, signal_side)
        cached = self._model_cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            directory_name = MODEL_DIRECTORIES[universe][(label_group, signal_side)]
        except KeyError as exc:
            raise ValueError(
                f"不支持的 stability 模型组合: {universe}/{label_group}/{signal_side}"
            ) from exc

        model_dir = self.root_dir / "Debug" / "model_output" / directory_name
        with (model_dir / "model.pkl").open("rb") as fid:
            estimator = pickle.load(fid)
        with (model_dir / "feature.meta.json").open("r", encoding="utf-8") as fid:
            feature_meta = json.load(fid)
        with (model_dir / "metrics.json").open("r", encoding="utf-8") as fid:
            metrics = json.load(fid)

        if not callable(getattr(estimator, "predict_proba", None)):
            raise ValueError(f"模型不支持 predict_proba: {directory_name}")
        if not isinstance(feature_meta, dict):
            raise ValueError(f"特征元数据格式错误: {directory_name}")
        deprecated = sorted(name for name in feature_meta if name.startswith("stability_"))
        if deprecated:
            raise ValueError(f"模型包含已废弃的 stability_* 特征: {', '.join(deprecated)}")
        try:
            normalized_feature_meta = {
                str(name): int(idx) for name, idx in feature_meta.items()
            }
        except (TypeError, ValueError) as exc:
            raise ValueError(f"特征索引格式错误: {directory_name}") from exc
        if sorted(normalized_feature_meta.values()) != list(range(len(feature_meta))):
            raise ValueError(f"特征索引不连续: {directory_name}")
        if int(metrics.get("feature_count") or 0) != len(normalized_feature_meta):
            raise ValueError(f"特征数量不匹配: {directory_name}")

        run_config = metrics.get("run_config") or {}
        if run_config.get("label_task") != "stability":
            raise ValueError(f"模型不是 stability 任务: {directory_name}")
        if int(run_config.get("stability_bars") or 0) != STABILITY_BARS:
            raise ValueError(f"稳定窗口不是16根: {directory_name}")
        if universe == TRACKED_INDEX_UNIVERSE and run_config.get("industry") != TRACKED_INDEX_INDUSTRY:
            raise ValueError(f"指数模型训练集合不匹配: {directory_name}")
        if universe == EQUITY_UNIVERSE and run_config.get("industry") == TRACKED_INDEX_INDUSTRY:
            raise ValueError(f"股票模型训练集合不匹配: {directory_name}")

        test_auc = self._optional_float(metrics.get("test_auc"))
        average_precision = self._optional_float(metrics.get("test_average_precision"))
        model_cfg = run_config.get("model") or {}
        descriptor = StabilityModelDescriptor(
            universe=universe,
            label_group=label_group,
            signal_side=signal_side,
            model_dir=str(model_dir.relative_to(self.root_dir)),
            stability_bars=STABILITY_BARS,
            code_count=int(run_config.get("code_count") or 0),
            data_end=str(run_config.get("end_time") or ""),
            test_auc=test_auc,
            average_precision=average_precision,
            positive_rate=self._optional_float(metrics.get("test_positive_rate")),
            quality_status=self._quality_status(test_auc),
            brier_score=self._optional_float(metrics.get("test_brier_score")),
            ece=self._optional_float(metrics.get("test_ece")),
            daily_cs_auc=self._optional_float(metrics.get("test_daily_cs_auc")),
            model_type=str(metrics.get("model_type") or model_cfg.get("model_type") or model_cfg.get("type") or "") or None,
            calibration=str(metrics.get("calibration") or model_cfg.get("calibration") or "") or None,
        )
        loaded = _LoadedModel(
            estimator=estimator,
            feature_meta=normalized_feature_meta,
            descriptor=descriptor,
            feature_baseline=self._load_optional_baseline(model_dir),
            top_features=self._load_optional_top_features(model_dir, normalized_feature_meta),
        )
        self._model_cache[cache_key] = loaded
        return loaded

    @staticmethod
    def _feature_row(feature: dict[str, float], feature_meta: dict[str, int]) -> list[float]:
        row = [math.nan] * len(feature_meta)
        for name, value in feature.items():
            idx = feature_meta.get(name)
            if idx is None:
                continue
            try:
                row[idx] = float(value)
            except (TypeError, ValueError):
                row[idx] = math.nan
        return row

    @staticmethod
    def _optional_float(value: Any) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    @staticmethod
    def _quality_status(test_auc: float | None) -> str:
        if test_auc is None:
            return "unknown"
        if test_auc >= 0.70:
            return "usable"
        if test_auc >= 0.60:
            return "experimental"
        return "weak"


DEFAULT_STABILITY_MODEL_REGISTRY = StabilityModelRegistry()
