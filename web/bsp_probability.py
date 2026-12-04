from __future__ import annotations

from bisect import bisect_left
from typing import Any, Dict, List, Optional

from Common.CEnum import KL_TYPE
from Debug.strategy_demo7 import (
    CHILD_LV_IDX,
    MODEL_LV_IDX,
    build_chan as build_first_chan,
    build_parent_level_context,
    ctime_to_date_str,
    ctime_to_str,
    normalize_cache_code,
)
from Debug.bsp_point_in_time_label import (
    bi_direction_text,
    sample_key,
    target_bsp_by_key,
)
from Debug.strategy_demo8 import (
    confirmed_bi_feature,
    latest_previous_bsp,
)
from Debug.strategy_demo9 import (
    build_second_chan,
    latest_previous_first_bsp,
    second_bi_feature,
)
from Debug.strategy_demo10 import (
    build_third_chan,
    third_bi_feature,
)
from .bsp_signal_identity import build_signal_key
from .stability_model_registry import DEFAULT_STABILITY_MODEL_REGISTRY


MODEL_GROUPS = {
    "first": {
        "name": "一类",
        "target_types": "1/1p",
        "dependency_types": set(),
    },
    "second": {
        "name": "二类",
        "target_types": "2/2s",
        "dependency_types": {"1", "1p"},
    },
    "third": {
        "name": "三类",
        "target_types": "3a/3b",
        "dependency_types": {"1", "1p"},
    },
}


def _describe_group_models(code: str, label_group: str) -> Dict[str, Dict[str, Any]]:
    return {
        side: DEFAULT_STABILITY_MODEL_REGISTRY.describe_model(
            code, label_group, side
        ).as_payload()
        for side in ("buy", "sell")
    }


def _predict_probability(
    code: str,
    label_group: str,
    signal_side: str,
    feature: Dict[str, float],
) -> tuple[float, str]:
    probabilities, model_dir, _descriptor = _predict_probabilities(
        code, label_group, signal_side, [feature]
    )
    return probabilities[0], model_dir


def _predict_probabilities(
    code: str,
    label_group: str,
    signal_side: str,
    features: List[Dict[str, float]],
) -> tuple[List[float], str, Dict[str, Any]]:
    prediction = DEFAULT_STABILITY_MODEL_REGISTRY.predict(
        code, label_group, signal_side, features
    )
    descriptor = prediction.model.as_payload()
    return prediction.probabilities, prediction.model.model_dir, descriptor


def _price_span(bars: List[Dict[str, Any]]) -> float:
    if not bars:
        return 1.0
    min_price = min(float(bar["low"]) for bar in bars)
    max_price = max(float(bar["high"]) for bar in bars)
    return max(max_price - min_price, max(abs(max_price), 1.0) * 0.03)


def _format_attribution_summary(attributions: Optional[Dict[str, List[Dict[str, Any]]]]) -> str:
    if not attributions:
        return ""
    parts: List[str] = []
    pos_items = attributions.get("positive") or []
    neg_items = attributions.get("negative") or []
    if pos_items:
        pos_text = ", ".join(f"{item['feature']}(+{item['deltaProb']:.1%})" for item in pos_items[:2])
        parts.append(f"加分: {pos_text}")
    if neg_items:
        neg_text = ", ".join(f"{item['feature']}({item['deltaProb']:.1%})" for item in neg_items[:2])
        parts.append(f"扣分: {neg_text}")
    return "; " + " | ".join(parts) if parts else ""


def _marker_payload(
    *,
    code: str,
    klu,
    bi,
    probability: float,
    signal_side: str,
    label_group: str,
    price_span: float,
    model_dir: str,
    quality_probability: Optional[float] = None,
    attributions: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    is_buy = signal_side == "buy"
    price = float(klu.low if is_buy else klu.high)
    label_offset = {"first": 0.07, "second": 0.105, "third": 0.14}.get(label_group, 0.105)
    label_price = price - price_span * label_offset if is_buy else price + price_span * label_offset
    prefix = "B" if is_buy else "S"
    suffix = {"first": "1 ", "second": "2 ", "third": "3 "}.get(label_group, " ")
    color = "#b91c1c" if is_buy else "#15803d"
    signal_time = klu.time.to_str()
    bi_begin_time = ctime_to_str(bi.get_begin_klu().time)
    bi_end_time = ctime_to_str(bi.get_end_klu().time)
    bi_direction = bi_direction_text(bi)
    signal_key = build_signal_key(
        code=code,
        level="30M",
        label_group=label_group,
        signal_side=signal_side,
        target_types=MODEL_GROUPS[label_group]["target_types"],
        signal_time=signal_time,
        bi_begin_time=bi_begin_time,
        bi_end_time=bi_end_time,
        bi_direction=bi_direction,
    )
    composite_score = (
        float(probability) * float(quality_probability)
        if quality_probability is not None
        else None
    )
    quality_tip = (
        f"; 盈利质量 {quality_probability:.1%} (综合 {composite_score:.1%})"
        if quality_probability is not None and composite_score is not None
        else ""
    )
    attr_tip = _format_attribution_summary(attributions)
    payload = {
        "signalKey": signal_key,
        "time": int(klu.time.ts),
        "price": price,
        "labelPrice": label_price,
        "shape": "arrow_up" if is_buy else "arrow_down",
        "color": color,
        "badge": f"{prefix}{suffix}{probability:.0%}",
        "isSeg": False,
        "probability": probability,
        "signalSide": signal_side,
        "labelGroup": label_group,
        "targetTypes": MODEL_GROUPS[label_group]["target_types"],
        "signalTime": signal_time,
        "biBeginTime": bi_begin_time,
        "biEndTime": bi_end_time,
        "biDirection": bi_direction,
        "status": "stable_predicted",
        "stabilityProbability": probability,
        "qualityProbability": quality_probability,
        "compositeScore": composite_score,
        "attributions": attributions,
        "labelMode": "stability",
        "labelSource": "trained_model",
        "scoringMode": "final_structure",
        "modelDir": model_dir,
        "tooltip": (
            f"{MODEL_GROUPS[label_group]['name']} {MODEL_GROUPS[label_group]['target_types']} "
            f"{'买' if is_buy else '卖'}点稳定概率 {probability:.1%}"
            f"{quality_tip}; signal={klu.time.to_str()}{attr_tip}"
        ),
        "rawTime": klu.time.to_str(),
    }
    return payload


def _parent_context(parent_dates, parent_context_by_date, entry_klu):
    entry_date = ctime_to_date_str(entry_klu.time)
    parent_pos = bisect_left(parent_dates, entry_date) - 1
    return parent_context_by_date[parent_dates[parent_pos]] if parent_pos >= 0 else None


def _scan_first_group(code: str, begin: str, end: Optional[str], price_span: float, visible_from, visible_to):
    parent_dates, parent_context_by_date = build_parent_level_context(code, begin, end)
    chan = build_first_chan(code, begin, end)
    markers: List[Dict[str, Any]] = []
    loaded_models = _describe_group_models(code, "first")
    seen = set()

    for _ in chan.step_load():
        pass
    level_chan = chan[MODEL_LV_IDX]
    child_level_chan = chan[CHILD_LV_IDX]
    final_klus = list(level_chan.klu_iter())
    if not final_klus:
        return markers, loaded_models
    pos_by_idx = {int(klu.idx): pos for pos, klu in enumerate(final_klus)}
    sorted_bsp_list = level_chan.bs_point_lst.getSortedBspList()

    for signal_side, target_is_buy in (("buy", True), ("sell", False)):
        entries = []
        bsps = target_bsp_by_key(
            code=code,
            signal_side=signal_side,
            sorted_bsp_list=sorted_bsp_list,
            target_is_buy=target_is_buy,
            target_bsp_types=set(MODEL_GROUPS["first"]["target_types"].split("/")),
        )
        for bsp in sorted(bsps.values(), key=lambda item: int(item.bi.idx)):
            bi = bsp.bi
            key = sample_key(code, signal_side, bi)
            if key in seen:
                continue
            entry_klu = bi.get_end_klu()
            pos = pos_by_idx.get(int(entry_klu.idx))
            if pos is None:
                continue
            seen.add(key)
            marker_time = int(entry_klu.time.ts)
            if visible_from is not None and marker_time < visible_from:
                continue
            if visible_to is not None and marker_time > visible_to:
                continue
            feature = confirmed_bi_feature(
                final_klus,
                pos,
                bi,
                target_is_buy,
                latest_previous_bsp(sorted_bsp_list, bi.idx),
                _parent_context(parent_dates, parent_context_by_date, entry_klu),
                child_level_chan,
                level_chan=level_chan,
                code=code,
                decision_time=entry_klu.time.to_str(),
            )
            entries.append((entry_klu, bi, feature))
        if entries:
            feature_list = [item[2] for item in entries]
            probabilities, model_dir, descriptor = _predict_probabilities(
                code, "first", signal_side, feature_list
            )
            quality_pred = DEFAULT_STABILITY_MODEL_REGISTRY.predict_quality(
                code, "first", signal_side, feature_list
            )
            quality_probs = quality_pred.probabilities if quality_pred is not None else [None] * len(entries)
            loaded_models[signal_side] = descriptor
            for (entry_klu, bi, feature), probability, quality_prob in zip(entries, probabilities, quality_probs):
                attributions = DEFAULT_STABILITY_MODEL_REGISTRY.explain(
                    code, "first", signal_side, feature, top_k=3
                )
                markers.append(_marker_payload(
                    code=code,
                    klu=entry_klu,
                    bi=bi,
                    probability=probability,
                    signal_side=signal_side,
                    label_group="first",
                    price_span=price_span,
                    model_dir=model_dir,
                    quality_probability=quality_prob,
                    attributions=attributions,
                ))
    return markers, loaded_models


def _scan_second_group(code: str, begin: str, end: Optional[str], price_span: float, visible_from, visible_to):
    parent_dates, parent_context_by_date = build_parent_level_context(code, begin, end)
    chan = build_second_chan(code, begin, end)
    markers: List[Dict[str, Any]] = []
    loaded_models = _describe_group_models(code, "second")
    seen = set()

    for _ in chan.step_load():
        pass
    level_chan = chan[MODEL_LV_IDX]
    child_level_chan = chan[CHILD_LV_IDX]
    final_klus = list(level_chan.klu_iter())
    if not final_klus:
        return markers, loaded_models
    pos_by_idx = {int(klu.idx): pos for pos, klu in enumerate(final_klus)}
    sorted_bsp_list = level_chan.bs_point_lst.getSortedBspList()

    for signal_side, target_is_buy in (("buy", True), ("sell", False)):
        entries = []
        bsps = target_bsp_by_key(
            code=code,
            signal_side=signal_side,
            sorted_bsp_list=sorted_bsp_list,
            target_is_buy=target_is_buy,
            target_bsp_types=set(MODEL_GROUPS["second"]["target_types"].split("/")),
        )
        for bsp in sorted(bsps.values(), key=lambda item: int(item.bi.idx)):
            bi = bsp.bi
            key = sample_key(code, signal_side, bi)
            if key in seen:
                continue
            entry_klu = bi.get_end_klu()
            pos = pos_by_idx.get(int(entry_klu.idx))
            if pos is None:
                continue
            seen.add(key)
            marker_time = int(entry_klu.time.ts)
            if visible_from is not None and marker_time < visible_from:
                continue
            if visible_to is not None and marker_time > visible_to:
                continue
            feature = second_bi_feature(
                final_klus,
                pos,
                bi,
                target_is_buy,
                latest_previous_bsp(sorted_bsp_list, bi.idx),
                latest_previous_first_bsp(sorted_bsp_list, bi.idx, target_is_buy),
                _parent_context(parent_dates, parent_context_by_date, entry_klu),
                child_level_chan,
                level_chan=level_chan,
                code=code,
                decision_time=entry_klu.time.to_str(),
            )
            entries.append((entry_klu, bi, feature))
        if entries:
            feature_list = [item[2] for item in entries]
            probabilities, model_dir, descriptor = _predict_probabilities(
                code, "second", signal_side, feature_list
            )
            quality_pred = DEFAULT_STABILITY_MODEL_REGISTRY.predict_quality(
                code, "second", signal_side, feature_list
            )
            quality_probs = quality_pred.probabilities if quality_pred is not None else [None] * len(entries)
            loaded_models[signal_side] = descriptor
            for (entry_klu, bi, feature), probability, quality_prob in zip(entries, probabilities, quality_probs):
                attributions = DEFAULT_STABILITY_MODEL_REGISTRY.explain(
                    code, "second", signal_side, feature, top_k=3
                )
                markers.append(_marker_payload(
                    code=code,
                    klu=entry_klu,
                    bi=bi,
                    probability=probability,
                    signal_side=signal_side,
                    label_group="second",
                    price_span=price_span,
                    model_dir=model_dir,
                    quality_probability=quality_prob,
                    attributions=attributions,
                ))
    return markers, loaded_models


def _scan_third_group(code: str, begin: str, end: Optional[str], price_span: float, visible_from, visible_to):
    parent_dates, parent_context_by_date = build_parent_level_context(code, begin, end)
    chan = build_third_chan(code, begin, end)
    markers: List[Dict[str, Any]] = []
    loaded_models = _describe_group_models(code, "third")
    seen = set()

    for _ in chan.step_load():
        pass
    level_chan = chan[MODEL_LV_IDX]
    child_level_chan = chan[CHILD_LV_IDX]
    final_klus = list(level_chan.klu_iter())
    if not final_klus:
        return markers, loaded_models
    pos_by_idx = {int(klu.idx): pos for pos, klu in enumerate(final_klus)}
    sorted_bsp_list = level_chan.bs_point_lst.getSortedBspList()

    for signal_side, target_is_buy in (("buy", True), ("sell", False)):
        entries = []
        bsps = target_bsp_by_key(
            code=code,
            signal_side=signal_side,
            sorted_bsp_list=sorted_bsp_list,
            target_is_buy=target_is_buy,
            target_bsp_types=set(MODEL_GROUPS["third"]["target_types"].split("/")),
        )
        for bsp in sorted(bsps.values(), key=lambda item: int(item.bi.idx)):
            bi = bsp.bi
            key = sample_key(code, signal_side, bi)
            if key in seen:
                continue
            entry_klu = bi.get_end_klu()
            pos = pos_by_idx.get(int(entry_klu.idx))
            if pos is None:
                continue
            seen.add(key)
            marker_time = int(entry_klu.time.ts)
            if visible_from is not None and marker_time < visible_from:
                continue
            if visible_to is not None and marker_time > visible_to:
                continue
            feature = third_bi_feature(
                final_klus,
                pos,
                bi,
                target_is_buy,
                latest_previous_bsp(sorted_bsp_list, bi.idx),
                latest_previous_first_bsp(sorted_bsp_list, bi.idx, target_is_buy),
                _parent_context(parent_dates, parent_context_by_date, entry_klu),
                child_level_chan,
                level_chan=level_chan,
                code=code,
                decision_time=entry_klu.time.to_str(),
            )
            entries.append((entry_klu, bi, feature))
        if entries:
            feature_list = [item[2] for item in entries]
            probabilities, model_dir, descriptor = _predict_probabilities(
                code, "third", signal_side, feature_list
            )
            quality_pred = DEFAULT_STABILITY_MODEL_REGISTRY.predict_quality(
                code, "third", signal_side, feature_list
            )
            quality_probs = quality_pred.probabilities if quality_pred is not None else [None] * len(entries)
            loaded_models[signal_side] = descriptor
            for (entry_klu, bi, feature), probability, quality_prob in zip(entries, probabilities, quality_probs):
                attributions = DEFAULT_STABILITY_MODEL_REGISTRY.explain(
                    code, "third", signal_side, feature, top_k=3
                )
                markers.append(_marker_payload(
                    code=code,
                    klu=entry_klu,
                    bi=bi,
                    probability=probability,
                    signal_side=signal_side,
                    label_group="third",
                    price_span=price_span,
                    model_dir=model_dir,
                    quality_probability=quality_prob,
                    attributions=attributions,
                ))
    return markers, loaded_models


def build_bsp_probability_payload(
    *,
    code: str,
    lv: KL_TYPE,
    begin: str,
    end: Optional[str],
    bars: List[Dict[str, Any]],
    visible_range: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    if lv != KL_TYPE.K_30M:
        return {
            "enabled": False,
            "status": "skipped",
            "reason": "仅30M级别输出买卖点 stability 模型概率",
            "markers": [],
        }

    model_code = normalize_cache_code(code)
    instrument_profile = DEFAULT_STABILITY_MODEL_REGISTRY.instrument_profile(model_code)
    price_span = _price_span(bars)
    visible_from = visible_range.get("from") if visible_range else None
    visible_to = visible_range.get("to") if visible_range else None

    markers: List[Dict[str, Any]] = []
    models: Dict[str, Dict[str, Any]] = {}
    scanners = {
        "first": _scan_first_group,
        "second": _scan_second_group,
    }
    if (
        DEFAULT_STABILITY_MODEL_REGISTRY.has_model(model_code, "third", "buy")
        and DEFAULT_STABILITY_MODEL_REGISTRY.has_model(model_code, "third", "sell")
    ):
        scanners["third"] = _scan_third_group
    for label_group, scanner in scanners.items():
        try:
            group_markers, loaded_models = scanner(model_code, begin, end, price_span, visible_from, visible_to)
            markers.extend(group_markers)
            models[label_group] = {
                "status": "ok",
                "name": MODEL_GROUPS[label_group]["name"],
                "targetTypes": MODEL_GROUPS[label_group]["target_types"],
                "modelDirs": {
                    side: detail["modelDir"] for side, detail in loaded_models.items()
                },
                "modelDetails": loaded_models,
                "scoredCount": len(group_markers),
            }
        except Exception as exc:
            models[label_group] = {
                "status": "error",
                "name": MODEL_GROUPS[label_group]["name"],
                "targetTypes": MODEL_GROUPS[label_group]["target_types"],
                "reason": str(exc),
                "scoredCount": 0,
            }

    markers.sort(key=lambda item: (item["time"], item["signalSide"]))
    status = "ok" if any(model.get("status") == "ok" for model in models.values()) else "error"
    return {
        "enabled": True,
        "status": status,
        "code": model_code,
        "modelUniverse": instrument_profile.universe,
        "instrumentProfile": instrument_profile.as_payload(),
        "modelLevel": "30M",
        "scoringMode": "final_structure",
        "labelMode": "stability",
        "labelSource": "trained_model",
        "models": models,
        "scoredCount": len(markers),
        "markers": markers,
    }
