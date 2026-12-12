from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import sqlite3
import sys
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Avoid OpenMP / BLAS thread oversubscription and joblib/loky wmic subprocess overhead
# across multiprocessing scan workers (must be set before importing numpy/sklearn).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from BuySellPoint.BSPointList import CBSPointList
from Chan import CChan
from Common.CEnum import AUTYPE, DATA_FIELD, DATA_SRC
from Common.ChanException import CChanException, ErrCode
from Common.ModelUniverse import (
    EQUITY_UNIVERSE,
    QUALITY_MODEL_DIRECTORIES,
    TRACKED_INDEX_INDUSTRY,
    TRACKED_INDEX_UNIVERSE,
    resolve_quality_blend_specs,
)
from Debug.bsp_model_core import BlendedBinaryClassifier, explain_single_prediction
from Debug.strategy_demo7 import (
    ALL_BSP_TYPES,
    CHILD_DB_KL_TYPE,
    CHILD_KL_TYPE,
    CHILD_LV_IDX,
    DB_KL_TYPE,
    MODEL_KL_TYPE,
    MODEL_LV_IDX,
    PARENT_DB_KL_TYPE,
    build_chan,
    build_parent_level_context,
    ctime_to_date_str,
    ctime_to_str,
    get_stock_list_from_cache,
    make_chan_config,
    normalize_cache_code,
    parse_code_list,
)
from Debug.strategy_demo8 import (
    bi_matches_signal_side,
    confirmed_bi_feature,
    latest_previous_bsp,
)
from Debug.bsp_point_in_time_label import (
    sample_key,
    target_bsp_by_key,
)
from KLine.KLine_List import CKLine_List
from KLine.KLine_Unit import CKLine_Unit


DEFAULT_DB_PATH = ROOT_DIR / "chan.db"


@dataclass(frozen=True)
class BspProbabilityScanConfig:
    model_name: str
    target_group: str
    target_bsp_types: Tuple[str, ...]
    dependency_bsp_types: Tuple[str, ...]
    main_bs_type: str
    default_buy_model_dir: Path
    default_sell_model_dir: Path
    default_output_dir: Path
    feature_names: Tuple[str, ...]
    description: str
    label_task: str = "recognition"
    base_model_name: Optional[str] = None


_MODEL_BUNDLE_CACHE: Dict[Path, Tuple[object, Dict[str, int]]] = {}
_MODEL_EXTRAS_CACHE: Dict[Path, Tuple[Optional[Dict[str, float]], Tuple[str, ...]]] = {}
_BLEND_EXTRAS_CACHE: Dict[str, Tuple[Optional[Dict[str, float]], Tuple[str, ...]]] = {}
_OPTIONAL_QUALITY_CACHE: Dict[Tuple[str, ...], Optional[Tuple[object, Dict[str, int], str]]] = {}


def _load_model_extras(model_dir: Path, feature_meta: Dict[str, int]) -> Tuple[Optional[Dict[str, float]], Tuple[str, ...]]:
    resolved = model_dir.resolve()
    cached = _MODEL_EXTRAS_CACHE.get(resolved)
    if cached is not None:
        return cached
    baseline: Optional[Dict[str, float]] = None
    baseline_path = model_dir / "feature_baseline.json"
    if baseline_path.exists():
        try:
            raw = json.loads(baseline_path.read_text(encoding="utf-8"))
            baseline = {str(k): float(v) for k, v in raw.items()}
        except Exception:
            baseline = None
    top_features: Tuple[str, ...] = ()
    imp_path = model_dir / "feature_importance.json"
    if imp_path.exists():
        try:
            rows = json.loads(imp_path.read_text(encoding="utf-8"))
            picked = [
                str(r["feature"])
                for r in rows
                if isinstance(r, dict) and str(r.get("feature", "")) in feature_meta
            ]
            top_features = tuple(picked[:25])
        except Exception:
            top_features = ()
    result = (baseline, top_features)
    _MODEL_EXTRAS_CACHE[resolved] = result
    return result


def load_model_bundle(model_dir: Path):
    resolved = model_dir.resolve()
    cached = _MODEL_BUNDLE_CACHE.get(resolved)
    if cached is not None:
        return cached
    model_path = model_dir / "model.pkl"
    feature_meta_path = model_dir / "feature.meta.json"
    if not model_path.exists() or not feature_meta_path.exists():
        raise FileNotFoundError(f"模型文件不完整：{model_dir}")
    with model_path.open("rb") as fid:
        model = pickle.load(fid)
    with feature_meta_path.open("r", encoding="utf-8") as fid:
        feature_meta = json.load(fid)
    deprecated_features = sorted(name for name in feature_meta if name.startswith("stability_"))
    if deprecated_features:
        raise ValueError(
            f"模型仍包含已废弃的 stability_* 特征，请重新训练后再使用：{model_dir}; "
            f"示例字段：{', '.join(deprecated_features[:3])}"
        )
    bundle = (model, feature_meta)
    _MODEL_BUNDLE_CACHE[resolved] = bundle
    _load_model_extras(model_dir, feature_meta)
    return bundle


def load_optional_quality_bundles(
    *,
    target_group: str,
    signal_sides: List[str],
    universe: str = EQUITY_UNIVERSE,
    quality_buy_model_dir: Optional[str] = None,
    quality_sell_model_dir: Optional[str] = None,
    model_root: Optional[Path] = None,
) -> Dict[str, Tuple[object, Dict[str, int], str]]:
    """Load optional Triple-Barrier quality models (with automatic all+top800 blend when available)."""
    bundles: Dict[str, Tuple[object, Dict[str, int], str]] = {}
    base_model_root = Path(model_root) if model_root is not None else (ROOT_DIR / "Debug" / "model_output")
    explicit = {"buy": quality_buy_model_dir, "sell": quality_sell_model_dir}

    for side in signal_sides:
        raw_dir = explicit.get(side)
        if raw_dir:
            component_specs: List[Tuple[Path, float]] = [(Path(raw_dir), 1.0)]
        else:
            specs = resolve_quality_blend_specs(universe, target_group, side)
            if not specs:
                continue
            component_specs = [(base_model_root / dir_name, weight) for dir_name, weight in specs]

        cache_key = tuple(f"{p.resolve()}:{w:.4f}" for p, w in component_specs)
        if cache_key in _OPTIONAL_QUALITY_CACHE:
            cached = _OPTIONAL_QUALITY_CACHE[cache_key]
            if cached is not None:
                bundles[side] = cached
            continue

        loaded_parts: List[Tuple[Path, float, object, Dict[str, int]]] = []
        for model_dir, weight in component_specs:
            if not (model_dir / "model.pkl").exists() or not (model_dir / "feature.meta.json").exists():
                continue
            try:
                model, feature_meta = load_model_bundle(model_dir)
                loaded_parts.append((model_dir, float(weight), model, feature_meta))
            except Exception:
                continue

        if not loaded_parts:
            _OPTIONAL_QUALITY_CACHE[cache_key] = None
            continue

        if len(loaded_parts) == 1:
            m_dir, _w, model, feature_meta = loaded_parts[0]
            entry = (model, feature_meta, str(m_dir))
        else:
            all_feat_names = sorted({name for part in loaded_parts for name in part[3]})
            unified_meta = {name: idx for idx, name in enumerate(all_feat_names)}
            members = [(part[2], part[1], part[3]) for part in loaded_parts]
            blended_model = BlendedBinaryClassifier(
                members,
                unified_feature_meta=unified_meta,
                member_labels=[part[0].name for part in loaded_parts],
            )
            blend_key = "+".join(str(part[0]) for part in loaded_parts)
            # Build blended extras (baseline + interleaved top features) for local occlusion attribution
            merged_baseline: Dict[str, float] = {}
            member_tops: List[Tuple[str, ...]] = []
            for part in reversed(loaded_parts):
                b, _tf = _load_model_extras(part[0], part[3])
                if b:
                    merged_baseline.update(b)
            for part in loaded_parts:
                _b, tf = _load_model_extras(part[0], part[3])
                member_tops.append(tf)
            merged_top: List[str] = []
            seen_top = set()
            for rank_i in range(25):
                for tf in member_tops:
                    if rank_i < len(tf) and tf[rank_i] not in seen_top and tf[rank_i] in unified_meta:
                        seen_top.add(tf[rank_i])
                        merged_top.append(tf[rank_i])
                        if len(merged_top) >= 25:
                            break
                if len(merged_top) >= 25:
                    break
            _BLEND_EXTRAS_CACHE[blend_key] = (merged_baseline or None, tuple(merged_top))
            entry = (blended_model, unified_meta, blend_key)

        _OPTIONAL_QUALITY_CACHE[cache_key] = entry
        bundles[side] = entry
    return bundles


def format_top_reasons(attributions: Optional[Dict[str, List[Dict]]]) -> str:
    if not attributions:
        return ""
    segments: List[str] = []

    def _fmt_side(prefix: str, pos_key: str, neg_key: str) -> None:
        pos = attributions.get(pos_key) or []
        neg = attributions.get(neg_key) or []
        parts: List[str] = []
        if pos:
            parts.append("+" + ", ".join(f"{x['feature']}({x['deltaProb']:+.1%})" for x in pos[:2]))
        if neg:
            parts.append(", ".join(f"{x['feature']}({x['deltaProb']:+.1%})" for x in neg[:2]))
        if parts:
            segments.append(f"{prefix}: {' / '.join(parts)}")

    _fmt_side("稳", "positive", "negative")
    _fmt_side("质", "quality_positive", "quality_negative")
    return " | ".join(segments)


def feature_row(feature: Dict[str, float], feature_meta: Dict[str, int]) -> List[float]:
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


def predict_probability(model, feature_meta: Dict[str, int], feature: Dict[str, float]) -> float:
    probs = model.predict_proba([feature_row(feature, feature_meta)])[0]
    classes = list(getattr(model, "classes_", [0, 1]))
    pos_idx = classes.index(1) if 1 in classes else 1
    return float(probs[pos_idx])


def _explain_with_model(
    model,
    feature_meta: Dict[str, int],
    model_dir: str,
    feature: Dict[str, float],
    top_k: int = 3,
) -> Optional[Dict[str, List[Dict]]]:
    if not model_dir:
        return None
    if model_dir in _BLEND_EXTRAS_CACHE:
        baseline, top_features = _BLEND_EXTRAS_CACHE[model_dir]
    else:
        baseline, top_features = _load_model_extras(Path(model_dir), feature_meta)
    if not baseline:
        return None
    candidates = top_features or tuple(sorted(feature_meta)[:25])
    try:
        return explain_single_prediction(
            model,
            feature_meta,
            feature,
            baseline,
            candidate_features=candidates,
            top_k=top_k,
        )
    except Exception:
        return None


def parse_thresholds(value: str) -> List[float]:
    thresholds = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not thresholds:
        raise ValueError("--thresholds 至少需要一个阈值")
    return sorted(thresholds)


def resolve_workers(requested_workers: int, code_count: int) -> int:
    if requested_workers < 0:
        raise ValueError("--workers 不能小于 0")
    if code_count <= 1:
        return 1
    if requested_workers > 0:
        return min(requested_workers, code_count)
    cpu_count = os.cpu_count() or 2
    return max(1, min(cpu_count - 1, code_count, 6))


def signal_sides_from_arg(value: str) -> List[str]:
    if value == "both":
        return ["buy", "sell"]
    return [value]


def threshold_field_name(threshold: float) -> str:
    return f"threshold_hit_{int(round(threshold * 100)):03d}"


def threshold_hit_fields(probability: float, thresholds: List[float]) -> Dict[str, bool]:
    return {
        threshold_field_name(threshold): probability >= threshold
        for threshold in thresholds
    }


def load_model_bundles(signal_sides: List[str], buy_model_dir: str, sell_model_dir: str) -> Dict[str, Tuple[object, Dict[str, int], str]]:
    model_bundles = {}
    if "buy" in signal_sides:
        model_bundles["buy"] = (*load_model_bundle(Path(buy_model_dir)), str(Path(buy_model_dir)))
    if "sell" in signal_sides:
        model_bundles["sell"] = (*load_model_bundle(Path(sell_model_dir)), str(Path(sell_model_dir)))
    return model_bundles


def config_base_model_name(config: BspProbabilityScanConfig) -> str:
    return config.base_model_name or config.model_name


def build_scan_chan(config: BspProbabilityScanConfig, code: str, begin_time: str, end_time: Optional[str]):
    base_model_name = config_base_model_name(config)
    if base_model_name == "demo8":
        return build_chan(code, begin_time, end_time)
    if base_model_name == "demo9":
        from Debug.strategy_demo9 import build_second_chan

        return build_second_chan(code, begin_time, end_time)
    if base_model_name == "demo10":
        from Debug.strategy_demo10 import build_third_chan

        return build_third_chan(code, begin_time, end_time)
    raise ValueError(f"不支持的模型扫描配置：{config.model_name}")


def build_scan_feature(
    config: BspProbabilityScanConfig,
    final_klus: List,
    pos: int,
    bi,
    target_is_buy: bool,
    sorted_bsp_list: List,
    parent_context,
    child_level_chan,
    *,
    level_chan=None,
    code: Optional[str] = None,
    decision_time: Optional[str] = None,
) -> Dict[str, float]:
    previous_bsp = latest_previous_bsp(sorted_bsp_list, bi.idx)
    base_model_name = config_base_model_name(config)
    if base_model_name == "demo8":
        return confirmed_bi_feature(
            final_klus,
            pos,
            bi,
            target_is_buy,
            previous_bsp,
            parent_context,
            child_level_chan,
            level_chan=level_chan,
            code=code,
            decision_time=decision_time,
        )
    if base_model_name == "demo9":
        from Debug.strategy_demo9 import latest_previous_first_bsp, second_bi_feature

        previous_first_bsp = latest_previous_first_bsp(sorted_bsp_list, bi.idx, target_is_buy)
        return second_bi_feature(
            final_klus,
            pos,
            bi,
            target_is_buy,
            previous_bsp,
            previous_first_bsp,
            parent_context,
            child_level_chan,
            level_chan=level_chan,
            code=code,
            decision_time=decision_time,
        )
    if base_model_name == "demo10":
        from Debug.strategy_demo9 import latest_previous_first_bsp
        from Debug.strategy_demo10 import third_bi_feature

        previous_first_bsp = latest_previous_first_bsp(sorted_bsp_list, bi.idx, target_is_buy)
        return third_bi_feature(
            final_klus,
            pos,
            bi,
            target_is_buy,
            previous_bsp,
            previous_first_bsp,
            parent_context,
            child_level_chan,
            level_chan=level_chan,
            code=code,
            decision_time=decision_time,
        )
    raise ValueError(f"不支持的模型扫描配置：{config.model_name}")


def score_candidate_row(
    *,
    config: BspProbabilityScanConfig,
    code: str,
    signal_side: str,
    bi,
    bsp,
    final_klus: List,
    pos_by_idx: Dict[int, int],
    sorted_bsp_list: List,
    parent_dates: List[str],
    parent_context_by_date: Dict[str, Dict[str, float]],
    child_level_chan,
    decision_time: Optional[str],
    scan_time: Optional[str] = None,
    min_prob: float,
    thresholds: List[float],
    model,
    feature_meta: Dict[str, int],
    model_dir: str,
    level_chan=None,
    quality_bundle: Optional[Tuple[object, Dict[str, int], str]] = None,
) -> Optional[Dict]:
    target_is_buy = signal_side == "buy"
    entry_klu = bi.get_end_klu()
    pos = pos_by_idx.get(int(entry_klu.idx))
    if pos is None:
        return None

    bi_end_time = ctime_to_str(entry_klu.time)
    first_confirmed_time = decision_time or bi_end_time
    resolved_scan_time = scan_time or (ctime_to_str(final_klus[-1].time) if final_klus else first_confirmed_time)

    entry_date = ctime_to_date_str(entry_klu.time)
    parent_pos = bisect_left(parent_dates, entry_date) - 1
    parent_context = parent_context_by_date[parent_dates[parent_pos]] if parent_pos >= 0 else None
    feature = build_scan_feature(
        config,
        final_klus,
        pos,
        bi,
        target_is_buy,
        sorted_bsp_list,
        parent_context,
        child_level_chan,
        level_chan=level_chan,
        code=code,
        decision_time=first_confirmed_time,
    )
    probability = predict_probability(model, feature_meta, feature)
    quality_probability: Optional[float] = None
    composite_score: Optional[float] = None
    attributions: Dict[str, List[Dict]] = {}

    stab_attr = _explain_with_model(model, feature_meta, model_dir, feature, top_k=3)
    if stab_attr:
        attributions["positive"] = stab_attr.get("positive", [])
        attributions["negative"] = stab_attr.get("negative", [])

    if quality_bundle is not None:
        q_model, q_meta, q_dir = quality_bundle
        quality_probability = predict_probability(q_model, q_meta, feature)
        composite_score = float(probability) * float(quality_probability)
        qual_attr = _explain_with_model(q_model, q_meta, q_dir, feature, top_k=3)
        if qual_attr:
            attributions["quality_positive"] = qual_attr.get("positive", [])
            attributions["quality_negative"] = qual_attr.get("negative", [])

    attributions_or_none = attributions if attributions else None
    top_reasons = format_top_reasons(attributions_or_none)
    feature_snapshot = {
        feature_name: feature.get(feature_name)
        for feature_name in config.feature_names
    }
    row = {
        "model_name": config.model_name,
        "target_group": config.target_group,
        "target_bsp_types": ",".join(config.target_bsp_types),
        "code": code,
        "signal_side": signal_side,
        "open_time": bi_end_time,
        "bi_end_time": bi_end_time,
        "signal_time": bi_end_time,
        "first_confirmed_time": first_confirmed_time,
        "decision_time": first_confirmed_time,
        "scan_time": resolved_scan_time,
        "bi_idx": int(bi.idx),
        "klu_idx": int(entry_klu.idx),
        "price": float(entry_klu.close),
        "probability": probability,
        "quality_probability": quality_probability,
        "composite_score": composite_score,
        "attributions": attributions_or_none,
        "top_reasons": top_reasons,
        "hit_min_prob": probability >= min_prob,
        "feature_snapshot": feature_snapshot,
        "model_dir": model_dir,
    }
    row.update(threshold_hit_fields(probability, thresholds))
    row.update(feature_snapshot)
    return row


def _resolve_first_confirmed_times(
    *,
    code: str,
    final_klus: List[CKLine_Unit],
    pos_by_idx: Dict[int, int],
    base_bs_type: str,
    group_specs: Sequence[Tuple[BspProbabilityScanConfig, List[Tuple[str, object, object]]]],
) -> Dict[Tuple[str, Tuple[str, str, str, str, str]], str]:
    """Resolve the exact earliest 30M bar when each candidate BSP became visible in step replay.

    Feeds fresh lightweight copies of `final_klus` into an isolated `CKLine_List` without
    re-reading SQLite, only invoking `cal_seg_and_zs()` from the earliest candidate's bi-end bar
    onward and stopping early as soon as all candidate keys are resolved.
    """
    pending_by_group: Dict[str, Tuple[BspProbabilityScanConfig, set[Tuple[str, str, str, str, str]]]] = {}
    earliest_pos: Optional[int] = None
    for config, candidates in group_specs:
        keys: set[Tuple[str, str, str, str, str]] = set()
        for signal_side, bi, _bsp in candidates:
            key = sample_key(code, signal_side, bi)
            keys.add(key)
            end_pos = pos_by_idx.get(int(bi.get_end_klu().idx))
            if end_pos is not None and (earliest_pos is None or end_pos < earliest_pos):
                earliest_pos = end_pos
        if keys:
            pending_by_group[config.target_group] = (config, keys)

    if not pending_by_group or earliest_pos is None or not final_klus:
        return {}

    replay_conf = make_chan_config(base_bs_type, trigger_step=False)
    replay_kl_list = CKLine_List(MODEL_KL_TYPE, conf=replay_conf)
    resolved: Dict[Tuple[str, Tuple[str, str, str, str, str]], str] = {}
    remaining_total = sum(len(keys) for _, keys in pending_by_group.values())

    for pos, klu in enumerate(final_klus):
        kl_dict = {
            DATA_FIELD.FIELD_TIME: klu.time,
            DATA_FIELD.FIELD_OPEN: klu.open,
            DATA_FIELD.FIELD_HIGH: klu.high,
            DATA_FIELD.FIELD_LOW: klu.low,
            DATA_FIELD.FIELD_CLOSE: klu.close,
        }
        if getattr(klu, "trade_info", None) is not None and getattr(klu.trade_info, "metric", None):
            kl_dict.update(klu.trade_info.metric)
        fresh_klu = CKLine_Unit(kl_dict)
        fresh_klu.set_idx(pos)
        replay_kl_list.add_single_klu(fresh_klu)

        if pos < earliest_pos:
            continue

        replay_kl_list.cal_seg_and_zs()
        cur_time_str = ctime_to_str(klu.time)
        bsp_cache: Dict[str, List] = {}

        for grp_name, (config, pending_keys) in pending_by_group.items():
            if not pending_keys:
                continue
            sides_needed = {k[1] for k in pending_keys}
            if config.label_task == "stability":
                sorted_bsps = bsp_cache.get(config.main_bs_type)
                if sorted_bsps is None:
                    bsp_lst = _compute_bsp_list_for_bs_type(
                        replay_kl_list, config.main_bs_type, base_bs_type
                    )
                    sorted_bsps = bsp_lst.getSortedBspList()
                    bsp_cache[config.main_bs_type] = sorted_bsps
                for side in sides_needed:
                    found_map = target_bsp_by_key(
                        code=code,
                        signal_side=side,
                        sorted_bsp_list=sorted_bsps,
                        target_is_buy=(side == "buy"),
                        target_bsp_types=set(config.target_bsp_types),
                    )
                    matched = [k for k in pending_keys if k[1] == side and k in found_map]
                    for k in matched:
                        resolved[(grp_name, k)] = cur_time_str
                        pending_keys.remove(k)
                        remaining_total -= 1
            elif config.label_task == "recognition":
                for side in sides_needed:
                    target_is_buy = side == "buy"
                    sure_keys = {
                        sample_key(code, side, bi)
                        for bi in replay_kl_list.bi_list
                        if bi.is_sure and bi_matches_signal_side(bi, target_is_buy)
                    }
                    matched = [k for k in pending_keys if k[1] == side and k in sure_keys]
                    for k in matched:
                        resolved[(grp_name, k)] = cur_time_str
                        pending_keys.remove(k)
                        remaining_total -= 1

        if remaining_total <= 0:
            break

    return resolved


def score_chan_candidates(
    *,
    config: BspProbabilityScanConfig,
    chan,
    code: str,
    parent_dates: List[str],
    parent_context_by_date: Dict[str, Dict[str, float]],
    signal_sides: List[str],
    min_prob: float,
    recent_bars: int,
    thresholds: List[float],
    model_bundles: Dict[str, Tuple[object, Dict[str, int], str]],
    quality_bundles: Optional[Dict[str, Tuple[object, Dict[str, int], str]]] = None,
) -> List[Dict]:
    level_chan = chan[MODEL_LV_IDX]
    child_level_chan = chan[CHILD_LV_IDX]
    final_klus = list(level_chan.klu_iter())
    scan_time_str = ctime_to_str(final_klus[-1].time) if final_klus else None
    pos_by_idx = {int(klu.idx): pos for pos, klu in enumerate(final_klus)}
    sorted_bsp_list = level_chan.bs_point_lst.getSortedBspList()
    recent_min_klu_idx = None
    if recent_bars > 0 and final_klus:
        recent_min_klu_idx = int(final_klus[max(0, len(final_klus) - recent_bars)].idx)

    quality_bundles = quality_bundles or {}
    group_candidates = _collect_group_candidates(
        config=config,
        code=code,
        level_chan=level_chan,
        sorted_bsp_list=sorted_bsp_list,
        signal_sides=signal_sides,
        recent_min_klu_idx=recent_min_klu_idx,
    )
    first_confirmed_map = _resolve_first_confirmed_times(
        code=code,
        final_klus=final_klus,
        pos_by_idx=pos_by_idx,
        base_bs_type=config.main_bs_type,
        group_specs=[(config, group_candidates)],
    ) if group_candidates else {}

    rows: List[Dict] = []
    for signal_side, bi, bsp in group_candidates:
        model, feature_meta, model_dir = model_bundles[signal_side]
        quality_bundle = quality_bundles.get(signal_side)
        cand_key = sample_key(code, signal_side, bi)
        first_conf_t = first_confirmed_map.get((config.target_group, cand_key))
        row = score_candidate_row(
            config=config,
            code=code,
            signal_side=signal_side,
            bi=bi,
            bsp=bsp,
            final_klus=final_klus,
            pos_by_idx=pos_by_idx,
            sorted_bsp_list=sorted_bsp_list,
            parent_dates=parent_dates,
            parent_context_by_date=parent_context_by_date,
            child_level_chan=child_level_chan,
            decision_time=first_conf_t,
            scan_time=scan_time_str,
            min_prob=min_prob,
            thresholds=thresholds,
            model=model,
            feature_meta=feature_meta,
            model_dir=model_dir,
            level_chan=level_chan,
            quality_bundle=quality_bundle,
        )
        if row is not None:
            rows.append(row)

    rows.sort(key=lambda item: (-float(item["probability"]), item["open_time"], item["code"], item["signal_side"]))
    return rows


def _union_main_bs_type(configs: Sequence[BspProbabilityScanConfig]) -> str:
    bs_set = set()
    for cfg in configs:
        for item in str(cfg.main_bs_type).split(","):
            token = item.strip()
            if token:
                bs_set.add(token)
    ordered = [item for item in ALL_BSP_TYPES if item in bs_set]
    return ",".join(ordered) if ordered else "1,1p,2,2s,3a,3b"


def _compute_bsp_list_for_bs_type(level_chan: CKLine_List, bs_type: str, default_bs_type: str) -> CBSPointList:
    if bs_type == default_bs_type:
        return level_chan.bs_point_lst
    conf = make_chan_config(bs_type, trigger_step=False)
    bsp_lst = CBSPointList(bs_point_config=conf.bs_point_conf)
    bsp_lst.cal(level_chan.bi_list, level_chan.seg_list)
    return bsp_lst


def _collect_group_candidates(
    *,
    config: BspProbabilityScanConfig,
    code: str,
    level_chan: CKLine_List,
    sorted_bsp_list: List,
    signal_sides: List[str],
    recent_min_klu_idx: Optional[int],
) -> List[Tuple[str, object, object]]:
    selected: List[Tuple[str, object, object]] = []
    for signal_side in signal_sides:
        target_is_buy = signal_side == "buy"
        if config.label_task == "stability":
            bsps = target_bsp_by_key(
                code=code,
                signal_side=signal_side,
                sorted_bsp_list=sorted_bsp_list,
                target_is_buy=target_is_buy,
                target_bsp_types=set(config.target_bsp_types),
            )
            candidates = [
                (bsp.bi, bsp)
                for bsp in sorted(bsps.values(), key=lambda item: int(item.bi.idx))
            ]
        elif config.label_task == "recognition":
            candidates = [
                (bi, None)
                for bi in level_chan.bi_list
                if bi.is_sure and bi_matches_signal_side(bi, target_is_buy)
            ]
        else:
            raise ValueError(f"不支持的 label_task: {config.label_task}")

        for bi, bsp in candidates:
            entry_klu = bi.get_end_klu()
            if recent_min_klu_idx is not None and int(entry_klu.idx) < recent_min_klu_idx:
                continue
            selected.append((signal_side, bi, bsp))
    return selected


def _link_parent_child_klus(parent_klus: List, child_klus: List) -> None:
    """Link child KLUs to parent KLUs using CChan.load_iterator's exact `child.time <= parent.time` rule."""
    c_idx = 0
    n_child = len(child_klus)
    for p_klu in parent_klus:
        p_ts = p_klu.time.ts
        while c_idx < n_child and child_klus[c_idx].time.ts <= p_ts:
            c_klu = child_klus[c_idx]
            p_klu.add_children(c_klu)
            c_klu.set_parent(p_klu)
            c_idx += 1


def _build_child_level_chan(
    code: str,
    begin_time: str,
    end_time: Optional[str],
    base_bs_type: str,
    parent_klus: List,
) -> CKLine_List:
    conf = make_chan_config(base_bs_type, trigger_step=False)
    try:
        child_chan = CChan(
            code=code,
            begin_time=begin_time,
            end_time=end_time,
            data_src=DATA_SRC.CACHE_DB,
            lv_list=[CHILD_KL_TYPE],
            config=conf,
            autype=AUTYPE.QFQ,
        )
        child_level_chan = child_chan[0]
    except CChanException as exc:
        if exc.errcode == ErrCode.NO_DATA:
            return CKLine_List(CHILD_KL_TYPE, conf=conf)
        raise
    child_klus = list(child_level_chan.klu_iter())
    if child_klus:
        _link_parent_child_klus(parent_klus, child_klus)
    return child_level_chan


def scan_code_multi_configs(
    *,
    code: str,
    config_specs: Sequence[Tuple[BspProbabilityScanConfig, str, str, Optional[str], Optional[str]]],
    begin_time: str,
    end_time: Optional[str],
    signal_sides: List[str],
    min_prob: float,
    recent_bars: int,
    thresholds: List[float],
    universe: str = EQUITY_UNIVERSE,
) -> Tuple[str, Dict[str, List[Dict]], Optional[str]]:
    """Scan a single stock across one or more target groups in a single non-step pass.

    Two-stage lazy loading:
    1. Build only the 30M level (`trigger_step=False`) and find candidates inside `recent_bars`.
    2. Only when >= 1 candidate exists across requested groups, lazily load the 15M child level
       and candidate-date-scoped DAY parent context, then score each matching group with its
       exact `main_bs_type` BSP lists.
    """
    rows_by_group: Dict[str, List[Dict]] = {spec[0].target_group: [] for spec in config_specs}
    try:
        configs = [spec[0] for spec in config_specs]
        base_bs_type = _union_main_bs_type(configs)
        main_chan = CChan(
            code=code,
            begin_time=begin_time,
            end_time=end_time,
            data_src=DATA_SRC.CACHE_DB,
            lv_list=[MODEL_KL_TYPE],
            config=make_chan_config(base_bs_type, trigger_step=False),
            autype=AUTYPE.QFQ,
        )
        level_chan = main_chan[0]
        final_klus = list(level_chan.klu_iter())
        if not final_klus:
            return code, rows_by_group, None

        recent_min_klu_idx = None
        if recent_bars > 0:
            recent_min_klu_idx = int(final_klus[max(0, len(final_klus) - recent_bars)].idx)

        group_plans = []
        needed_dates = set()
        for config, buy_model_dir, sell_model_dir, q_buy_dir, q_sell_dir in config_specs:
            bsp_lst = _compute_bsp_list_for_bs_type(level_chan, config.main_bs_type, base_bs_type)
            sorted_bsp_list = bsp_lst.getSortedBspList()
            candidates = _collect_group_candidates(
                config=config,
                code=code,
                level_chan=level_chan,
                sorted_bsp_list=sorted_bsp_list,
                signal_sides=signal_sides,
                recent_min_klu_idx=recent_min_klu_idx,
            )
            if not candidates:
                continue
            for _side, bi, _bsp in candidates:
                needed_dates.add(ctime_to_date_str(bi.get_end_klu().time))
            group_plans.append(
                (config, buy_model_dir, sell_model_dir, q_buy_dir, q_sell_dir, sorted_bsp_list, candidates)
            )

        if not group_plans:
            return code, rows_by_group, None

        pos_by_idx = {int(klu.idx): pos for pos, klu in enumerate(final_klus)}
        scan_time_str = ctime_to_str(final_klus[-1].time)
        first_confirmed_map = _resolve_first_confirmed_times(
            code=code,
            final_klus=final_klus,
            pos_by_idx=pos_by_idx,
            base_bs_type=base_bs_type,
            group_specs=[(plan[0], plan[6]) for plan in group_plans],
        )
        parent_dates, parent_context_by_date = build_parent_level_context(
            code, begin_time, end_time, needed_dates=needed_dates
        )
        child_level_chan = _build_child_level_chan(
            code, begin_time, end_time, base_bs_type, final_klus
        )
        orig_child_bsp_lst = child_level_chan.bs_point_lst
        child_bsp_cache: Dict[str, CBSPointList] = {base_bs_type: orig_child_bsp_lst}

        for config, buy_model_dir, sell_model_dir, q_buy_dir, q_sell_dir, sorted_bsp_list, candidates in group_plans:
            model_bundles = load_model_bundles(signal_sides, buy_model_dir, sell_model_dir)
            quality_bundles = load_optional_quality_bundles(
                target_group=config.target_group,
                signal_sides=signal_sides,
                universe=universe,
                quality_buy_model_dir=q_buy_dir,
                quality_sell_model_dir=q_sell_dir,
            )
            child_bsp_lst = child_bsp_cache.get(config.main_bs_type)
            if child_bsp_lst is None:
                child_bsp_lst = _compute_bsp_list_for_bs_type(
                    child_level_chan, config.main_bs_type, base_bs_type
                )
                child_bsp_cache[config.main_bs_type] = child_bsp_lst
            child_level_chan.bs_point_lst = child_bsp_lst

            rows: List[Dict] = []
            for signal_side, bi, bsp in candidates:
                model, feature_meta, model_dir = model_bundles[signal_side]
                quality_bundle = quality_bundles.get(signal_side)
                cand_key = sample_key(code, signal_side, bi)
                first_conf_t = first_confirmed_map.get((config.target_group, cand_key))
                row = score_candidate_row(
                    config=config,
                    code=code,
                    signal_side=signal_side,
                    bi=bi,
                    bsp=bsp,
                    final_klus=final_klus,
                    pos_by_idx=pos_by_idx,
                    sorted_bsp_list=sorted_bsp_list,
                    parent_dates=parent_dates,
                    parent_context_by_date=parent_context_by_date,
                    child_level_chan=child_level_chan,
                    decision_time=first_conf_t,
                    scan_time=scan_time_str,
                    min_prob=min_prob,
                    thresholds=thresholds,
                    model=model,
                    feature_meta=feature_meta,
                    model_dir=model_dir,
                    level_chan=level_chan,
                    quality_bundle=quality_bundle,
                )
                if row is not None:
                    rows.append(row)
            rows.sort(
                key=lambda item: (
                    -float(item["probability"]),
                    item["open_time"],
                    item["code"],
                    item["signal_side"],
                )
            )
            rows_by_group[config.target_group] = rows

        child_level_chan.bs_point_lst = orig_child_bsp_lst
        return code, rows_by_group, None
    except Exception as exc:
        return code, rows_by_group, str(exc)


def scan_code(
    config: BspProbabilityScanConfig,
    code: str,
    begin_time: str,
    end_time: Optional[str],
    signal_sides: List[str],
    min_prob: float,
    recent_bars: int,
    thresholds: List[float],
    buy_model_dir: str,
    sell_model_dir: str,
    universe: str = EQUITY_UNIVERSE,
    quality_buy_model_dir: Optional[str] = None,
    quality_sell_model_dir: Optional[str] = None,
) -> Tuple[str, List[Dict], Optional[str]]:
    _, rows_by_group, error = scan_code_multi_configs(
        code=code,
        config_specs=[(config, buy_model_dir, sell_model_dir, quality_buy_model_dir, quality_sell_model_dir)],
        begin_time=begin_time,
        end_time=end_time,
        signal_sides=signal_sides,
        min_prob=min_prob,
        recent_bars=recent_bars,
        thresholds=thresholds,
        universe=universe,
    )
    if error:
        return code, [], error
    return code, rows_by_group.get(config.target_group, []), None


def collect_codes(args) -> List[str]:
    universe = getattr(args, "universe", EQUITY_UNIVERSE)
    data_db_path = Path(getattr(args, "data_db_path", DEFAULT_DB_PATH))
    with sqlite3.connect(data_db_path) as conn:
        tracked_index_codes = {
            row[0]
            for row in conn.execute(
                "SELECT code FROM stock_info WHERE industry = ?",
                (TRACKED_INDEX_INDUSTRY,),
            ).fetchall()
        }
    if args.all:
        industry = TRACKED_INDEX_INDUSTRY if universe == TRACKED_INDEX_UNIVERSE else None
        codes = get_stock_list_from_cache(
            DB_KL_TYPE,
            industry=industry,
            db_path=data_db_path,
        )
        if universe == EQUITY_UNIVERSE and codes:
            codes = [code for code in codes if code not in tracked_index_codes]
        if not codes:
            raise ValueError(f"缓存数据库中没有找到 {universe} 的30M数据")
        return codes
    codes = parse_code_list(args.codes or args.code)
    invalid_codes = (
        [code for code in codes if code not in tracked_index_codes]
        if universe == TRACKED_INDEX_UNIVERSE
        else [code for code in codes if code in tracked_index_codes]
    )
    if invalid_codes:
        raise ValueError(f"代码不属于 {universe}: {', '.join(invalid_codes)}")
    return codes


def write_csv(path: Path, rows: List[Dict], thresholds: List[float], feature_names: Tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    threshold_fields = [threshold_field_name(threshold) for threshold in thresholds]
    fieldnames = [
        "model_name",
        "target_group",
        "target_bsp_types",
        "code",
        "signal_side",
        "open_time",
        "bi_end_time",
        "signal_time",
        "first_confirmed_time",
        "decision_time",
        "scan_time",
        "bi_idx",
        "klu_idx",
        "price",
        "probability",
        "quality_probability",
        "composite_score",
        "top_reasons",
        "hit_min_prob",
        *threshold_fields,
        *feature_names,
        "model_dir",
    ]
    with path.open("w", newline="", encoding="utf-8") as fid:
        writer = csv.DictWriter(fid, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def init_scan_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS bsp_probability_scan_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT NOT NULL,
            finished_at TEXT NOT NULL,
            model_name TEXT NOT NULL,
            target_group TEXT NOT NULL,
            universe TEXT NOT NULL DEFAULT 'equity',
            target_bsp_types TEXT NOT NULL,
            dependency_bsp_types TEXT NOT NULL,
            main_bs_type TEXT NOT NULL,
            begin_time TEXT,
            end_time TEXT,
            model_kl_type TEXT NOT NULL,
            parent_kl_type TEXT NOT NULL,
            child_kl_type TEXT NOT NULL,
            signal_sides TEXT NOT NULL,
            min_prob REAL NOT NULL,
            recent_bars INTEGER NOT NULL,
            thresholds TEXT NOT NULL,
            scan_code_count INTEGER NOT NULL,
            success_code_count INTEGER NOT NULL,
            failure_code_count INTEGER NOT NULL,
            candidate_count INTEGER NOT NULL,
            filtered_count INTEGER NOT NULL,
            buy_candidate_count INTEGER NOT NULL,
            sell_candidate_count INTEGER NOT NULL,
            workers INTEGER NOT NULL,
            buy_model_dir TEXT NOT NULL,
            sell_model_dir TEXT NOT NULL,
            output_dir TEXT NOT NULL,
            failures TEXT NOT NULL,
            summary_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS bsp_probability_scan_signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            model_name TEXT NOT NULL,
            target_group TEXT NOT NULL,
            target_bsp_types TEXT NOT NULL,
            code TEXT NOT NULL,
            signal_side TEXT NOT NULL,
            open_time TEXT NOT NULL,
            bi_end_time TEXT,
            signal_time TEXT,
            first_confirmed_time TEXT,
            decision_time TEXT,
            scan_time TEXT,
            bi_idx INTEGER NOT NULL,
            klu_idx INTEGER NOT NULL,
            price REAL NOT NULL,
            probability REAL NOT NULL,
            quality_probability REAL,
            composite_score REAL,
            attributions_json TEXT,
            top_reasons TEXT,
            hit_min_prob INTEGER NOT NULL,
            threshold_hits TEXT NOT NULL,
            feature_snapshot_json TEXT NOT NULL,
            model_dir TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(run_id) REFERENCES bsp_probability_scan_runs(id)
        );

        CREATE INDEX IF NOT EXISTS idx_bsp_prob_runs_created_at
            ON bsp_probability_scan_runs(created_at);
        CREATE INDEX IF NOT EXISTS idx_bsp_prob_runs_model_target
            ON bsp_probability_scan_runs(model_name, target_group);
        CREATE INDEX IF NOT EXISTS idx_bsp_prob_signals_run_id
            ON bsp_probability_scan_signals(run_id);
        CREATE INDEX IF NOT EXISTS idx_bsp_prob_signals_model_target
            ON bsp_probability_scan_signals(model_name, target_group);
        CREATE INDEX IF NOT EXISTS idx_bsp_prob_signals_code
            ON bsp_probability_scan_signals(code);
        CREATE INDEX IF NOT EXISTS idx_bsp_prob_signals_open_time
            ON bsp_probability_scan_signals(open_time);
        CREATE INDEX IF NOT EXISTS idx_bsp_prob_signals_probability
            ON bsp_probability_scan_signals(probability);
        """
    )
    existing_columns = {
        row[1]
        for row in conn.execute(f"PRAGMA table_info(bsp_probability_scan_signals)").fetchall()
    }
    if "signal_time" not in existing_columns:
        conn.execute("ALTER TABLE bsp_probability_scan_signals ADD COLUMN signal_time TEXT")
    if "bi_end_time" not in existing_columns:
        conn.execute("ALTER TABLE bsp_probability_scan_signals ADD COLUMN bi_end_time TEXT")
    if "first_confirmed_time" not in existing_columns:
        conn.execute("ALTER TABLE bsp_probability_scan_signals ADD COLUMN first_confirmed_time TEXT")
    if "decision_time" not in existing_columns:
        conn.execute("ALTER TABLE bsp_probability_scan_signals ADD COLUMN decision_time TEXT")
    if "scan_time" not in existing_columns:
        conn.execute("ALTER TABLE bsp_probability_scan_signals ADD COLUMN scan_time TEXT")
    if "quality_probability" not in existing_columns:
        conn.execute("ALTER TABLE bsp_probability_scan_signals ADD COLUMN quality_probability REAL")
    if "composite_score" not in existing_columns:
        conn.execute("ALTER TABLE bsp_probability_scan_signals ADD COLUMN composite_score REAL")
    if "attributions_json" not in existing_columns:
        conn.execute("ALTER TABLE bsp_probability_scan_signals ADD COLUMN attributions_json TEXT")
    if "top_reasons" not in existing_columns:
        conn.execute("ALTER TABLE bsp_probability_scan_signals ADD COLUMN top_reasons TEXT")
    existing_run_columns = {
        row[1]
        for row in conn.execute("PRAGMA table_info(bsp_probability_scan_runs)").fetchall()
    }
    if "universe" not in existing_run_columns:
        conn.execute(
            "ALTER TABLE bsp_probability_scan_runs "
            "ADD COLUMN universe TEXT NOT NULL DEFAULT 'equity'"
        )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_bsp_prob_signals_decision_time "
        "ON bsp_probability_scan_signals(decision_time)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_bsp_prob_signals_first_confirmed_time "
        "ON bsp_probability_scan_signals(first_confirmed_time)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_bsp_prob_signals_scan_time "
        "ON bsp_probability_scan_signals(scan_time)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_bsp_prob_signals_quality_probability "
        "ON bsp_probability_scan_signals(quality_probability)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_bsp_prob_signals_composite_score "
        "ON bsp_probability_scan_signals(composite_score)"
    )
    conn.commit()


def json_safe_feature_snapshot(row: Dict) -> Dict[str, Optional[float]]:
    result = {}
    for key, value in row.get("feature_snapshot", {}).items():
        if value is None:
            result[key] = None
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            result[key] = None
            continue
        if math.isnan(number) or math.isinf(number):
            result[key] = None
        else:
            result[key] = number
    return result


def save_scan_to_db(
    *,
    db_path: Path,
    rows: List[Dict],
    summary: Dict,
    thresholds: List[float],
    output_dir: Path,
    started_at: str,
    finished_at: str,
) -> int:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now().isoformat(timespec="seconds")
    threshold_fields = [threshold_field_name(threshold) for threshold in thresholds]
    with sqlite3.connect(db_path) as conn:
        init_scan_db(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO bsp_probability_scan_runs (
                started_at, finished_at, model_name, target_group, universe,
                target_bsp_types, dependency_bsp_types, main_bs_type,
                begin_time, end_time, model_kl_type, parent_kl_type, child_kl_type,
                signal_sides, min_prob, recent_bars, thresholds,
                scan_code_count, success_code_count, failure_code_count,
                candidate_count, filtered_count, buy_candidate_count, sell_candidate_count,
                workers, buy_model_dir, sell_model_dir, output_dir, failures, summary_json,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                started_at,
                finished_at,
                summary["model_name"],
                summary["target_group"],
                summary.get("universe", "equity"),
                json.dumps(summary["target_bsp_types"], ensure_ascii=False),
                json.dumps(summary["dependency_bsp_types"], ensure_ascii=False),
                summary["main_bs_type"],
                summary["begin_time"],
                summary["end_time"],
                summary["model_kl_type"],
                summary["parent_kl_type"],
                summary["child_kl_type"],
                json.dumps(summary["signal_sides"], ensure_ascii=False),
                float(summary["min_prob"]),
                int(summary["recent_bars"]),
                json.dumps(summary["thresholds"], ensure_ascii=False),
                int(summary["scan_code_count"]),
                int(summary["success_code_count"]),
                int(summary["failure_code_count"]),
                int(summary["candidate_count"]),
                int(summary["filtered_count"]),
                int(summary["buy_candidate_count"]),
                int(summary["sell_candidate_count"]),
                int(summary["workers"]),
                summary["buy_model_dir"],
                summary["sell_model_dir"],
                str(output_dir),
                json.dumps(summary["failures"], ensure_ascii=False),
                json.dumps(summary, ensure_ascii=False),
                created_at,
            ),
        )
        run_id = int(cursor.lastrowid)
        summary_with_db = {
            **summary,
            "db_path": str(db_path),
            "db_run_id": run_id,
        }
        cursor.execute(
            "UPDATE bsp_probability_scan_runs SET summary_json = ? WHERE id = ?",
            (json.dumps(summary_with_db, ensure_ascii=False), run_id),
        )
        signal_rows = []
        for row in rows:
            threshold_hits = {field: bool(row.get(field)) for field in threshold_fields}
            q_prob = row.get("quality_probability")
            c_score = row.get("composite_score")
            attrs = row.get("attributions")
            bi_end_t = row.get("bi_end_time") or row["open_time"]
            first_conf_t = row.get("first_confirmed_time") or row.get("decision_time") or bi_end_t
            scan_t = row.get("scan_time") or None
            signal_rows.append((
                run_id,
                row["model_name"],
                row["target_group"],
                row["target_bsp_types"],
                row["code"],
                row["signal_side"],
                row["open_time"],
                bi_end_t,
                row.get("signal_time") or bi_end_t,
                first_conf_t,
                first_conf_t,
                scan_t,
                int(row["bi_idx"]),
                int(row["klu_idx"]),
                float(row["price"]),
                float(row["probability"]),
                float(q_prob) if q_prob is not None else None,
                float(c_score) if c_score is not None else None,
                json.dumps(attrs, ensure_ascii=False) if attrs is not None else None,
                row.get("top_reasons") or None,
                int(bool(row["hit_min_prob"])),
                json.dumps(threshold_hits, ensure_ascii=False),
                json.dumps(json_safe_feature_snapshot(row), ensure_ascii=False),
                row["model_dir"],
                created_at,
            ))
        cursor.executemany(
            """
            INSERT INTO bsp_probability_scan_signals (
                run_id, model_name, target_group, target_bsp_types, code, signal_side,
                open_time, bi_end_time, signal_time, first_confirmed_time, decision_time, scan_time,
                bi_idx, klu_idx, price, probability,
                quality_probability, composite_score, attributions_json, top_reasons,
                hit_min_prob, threshold_hits, feature_snapshot_json, model_dir, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            signal_rows,
        )
        conn.commit()
        return run_id


def build_summary(
    *,
    config: BspProbabilityScanConfig,
    args,
    codes: List[str],
    rows: List[Dict],
    filtered_rows: List[Dict],
    failures: Dict[str, str],
    thresholds: List[float],
    signal_sides: List[str],
    worker_count: int,
) -> Dict:
    threshold_counts = {
        f">={threshold}": sum(1 for row in rows if float(row["probability"]) >= threshold)
        for threshold in thresholds
    }
    return {
        "model_name": config.model_name,
        "target_group": config.target_group,
        "target_bsp_types": list(config.target_bsp_types),
        "dependency_bsp_types": list(config.dependency_bsp_types),
        "main_bs_type": config.main_bs_type,
        "universe": getattr(args, "universe", "equity"),
        "begin_time": args.begin_time,
        "end_time": args.end_time,
        "model_kl_type": DB_KL_TYPE,
        "parent_kl_type": PARENT_DB_KL_TYPE,
        "child_kl_type": CHILD_DB_KL_TYPE,
        "signal_sides": signal_sides,
        "min_prob": args.min_prob,
        "recent_bars": args.recent_bars,
        "thresholds": thresholds,
        "scan_code_count": len(codes),
        "success_code_count": len(codes) - len(failures),
        "failure_code_count": len(failures),
        "candidate_count": len(rows),
        "filtered_count": len(filtered_rows),
        "buy_candidate_count": sum(1 for row in rows if row["signal_side"] == "buy"),
        "sell_candidate_count": sum(1 for row in rows if row["signal_side"] == "sell"),
        "threshold_counts": threshold_counts,
        "workers": worker_count,
        "buy_model_dir": str(Path(args.buy_model_dir)),
        "sell_model_dir": str(Path(args.sell_model_dir)),
        "failures": failures,
    }


def parse_args(config: BspProbabilityScanConfig):
    parser = argparse.ArgumentParser(description=config.description)
    parser.add_argument("--code", default="sz.000001")
    parser.add_argument("--codes", default=None, help="逗号分隔股票列表，传入后覆盖 --code。")
    parser.add_argument("--all", action="store_true", help="从缓存数据库读取所有有30M数据的股票。")
    parser.add_argument("--begin-time", default="2026-01-01")
    parser.add_argument("--end-time", default=None)
    parser.add_argument("--signal-side", choices=["buy", "sell", "both"], default="both")
    parser.add_argument("--min-prob", type=float, default=0.60)
    parser.add_argument("--recent-bars", type=int, default=48, help="只扫描最近 N 根30M K线内出现的确认笔；0 表示全历史。")
    parser.add_argument("--thresholds", default="0.55,0.60,0.65")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--buy-model-dir", default=str(config.default_buy_model_dir))
    parser.add_argument("--sell-model-dir", default=str(config.default_sell_model_dir))
    parser.add_argument("--output-dir", default=str(config.default_output_dir))
    parser.add_argument("--output", default=None, help="可选：过滤结果 CSV 路径；不传则写入 output-dir/signals_filtered.csv。")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH), help="扫描结果写入的 SQLite 数据库路径。")
    parser.add_argument("--save-db", action=argparse.BooleanOptionalAction, default=True, help="是否保存扫描结果到数据库。")
    return parser.parse_args()


def run_cli(config: BspProbabilityScanConfig) -> None:
    args = parse_args(config)
    if args.recent_bars < 0:
        raise ValueError("--recent-bars 不能小于 0")
    thresholds = parse_thresholds(args.thresholds)
    signal_sides = signal_sides_from_arg(args.signal_side)
    codes = [normalize_cache_code(code) for code in collect_codes(args)]
    worker_count = resolve_workers(args.workers, len(codes))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now().isoformat(timespec="seconds")

    recent_desc = f"最近{args.recent_bars}根30M K线" if args.recent_bars > 0 else "全历史"
    print(
        f"扫描股票数量: {len(codes)}, model={config.model_name}, "
        f"target_group={config.target_group}, signal_side={args.signal_side}, "
        f"recent={recent_desc}, workers={worker_count}"
    )

    rows_by_code: Dict[str, List[Dict]] = {}
    failures: Dict[str, str] = {}
    if worker_count == 1:
        for code in codes:
            _, code_rows, error = scan_code(
                config,
                code,
                args.begin_time,
                args.end_time,
                signal_sides,
                args.min_prob,
                args.recent_bars,
                thresholds,
                args.buy_model_dir,
                args.sell_model_dir,
            )
            if error:
                failures[code] = error
                print(f"{code}: 扫描失败，已跳过：{error}")
                continue
            rows_by_code[code] = code_rows
            print(f"{code}: 候选 {len(code_rows)}")
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            future_to_code = {
                executor.submit(
                    scan_code,
                    config,
                    code,
                    args.begin_time,
                    args.end_time,
                    signal_sides,
                    args.min_prob,
                    args.recent_bars,
                    thresholds,
                    args.buy_model_dir,
                    args.sell_model_dir,
                ): code
                for code in codes
            }
            for future in as_completed(future_to_code):
                code = future_to_code[future]
                _, code_rows, error = future.result()
                if error:
                    failures[code] = error
                    print(f"{code}: 扫描失败，已跳过：{error}")
                    continue
                rows_by_code[code] = code_rows
                print(f"{code}: 候选 {len(code_rows)}")

    rows: List[Dict] = []
    for code in codes:
        rows.extend(rows_by_code.get(code, []))
    rows.sort(key=lambda item: (-float(item["probability"]), item["open_time"], item["code"], item["signal_side"]))
    filtered_rows = [row for row in rows if float(row["probability"]) >= args.min_prob]
    finished_at = datetime.now().isoformat(timespec="seconds")

    all_csv = output_dir / "signals_all.csv"
    filtered_csv = Path(args.output) if args.output else output_dir / "signals_filtered.csv"
    summary_path = output_dir / "summary.json"
    write_csv(all_csv, rows, thresholds, config.feature_names)
    write_csv(filtered_csv, filtered_rows, thresholds, config.feature_names)

    summary = build_summary(
        config=config,
        args=args,
        codes=codes,
        rows=rows,
        filtered_rows=filtered_rows,
        failures=failures,
        thresholds=thresholds,
        signal_sides=signal_sides,
        worker_count=worker_count,
    )
    if args.save_db:
        db_run_id = save_scan_to_db(
            db_path=Path(args.db_path),
            rows=rows,
            summary=summary,
            thresholds=thresholds,
            output_dir=output_dir,
            started_at=started_at,
            finished_at=finished_at,
        )
        summary["db_path"] = str(Path(args.db_path))
        summary["db_run_id"] = db_run_id
    with summary_path.open("w", encoding="utf-8") as fid:
        json.dump(summary, fid, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"全量结果: {all_csv}")
    print(f"过滤结果: {filtered_csv}")
    print(f"汇总文件: {summary_path}")
    if args.save_db:
        print(f"数据库运行ID: {summary['db_run_id']}")
