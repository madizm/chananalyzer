from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Set, Tuple

from Debug.bsp_market_context import (
    DEFAULT_BENCHMARK_CODE,
    compute_atr_pct,
    get_benchmark_bar_store,
)
from Debug.strategy_demo7 import (
    CHILD_LV_IDX,
    MODEL_LV_IDX,
    SignalSample,
    build_parent_level_context,
    ctime_to_str,
    pick_parent_context,
)


def _call_feature_builder(
    feature_builder: Callable,
    *,
    final_klus: List,
    pos: int,
    bi: object,
    target_is_buy: bool,
    sorted_bsp_list: List,
    parent_context: Optional[Dict[str, float]],
    child_level_chan: object,
    level_chan: object = None,
    code: Optional[str] = None,
    decision_time: Optional[str] = None,
) -> Dict[str, float]:
    try:
        return feature_builder(
            final_klus,
            pos,
            bi,
            target_is_buy,
            sorted_bsp_list,
            parent_context,
            child_level_chan,
            level_chan=level_chan,
            code=code,
            decision_time=decision_time,
        )
    except TypeError:
        return feature_builder(
            final_klus,
            pos,
            bi,
            target_is_buy,
            sorted_bsp_list,
            parent_context,
            child_level_chan,
        )


FeatureBuilder = Callable[..., Dict[str, float]]


@dataclass
class PendingStabilitySample:
    sample: SignalSample
    sample_key: Tuple[str, str, str, str, str]
    signal_identity: Tuple[str, str, str, str]
    first_seen_klu_idx: int
    first_seen_bi_idx: int
    first_seen_bsp_types: Set[str]
    last_match_time: str
    last_match_bi_begin_time: str
    last_match_bi_end_time: str
    last_match_bsp_types: str
    match_level: str = "exact"
    unstable_reason: Optional[str] = None


def bsp_type_set(bsp) -> Set[str]:
    if bsp is None:
        return set()
    return {item.strip() for item in str(bsp.type2str()).split(",") if item.strip()}


def bi_direction_text(bi) -> str:
    if bi.is_down():
        return "down"
    if bi.is_up():
        return "up"
    return str(bi.dir)


def sample_key(code: str, signal_side: str, bi) -> Tuple[str, str, str, str, str]:
    return (
        code,
        signal_side,
        ctime_to_str(bi.get_begin_klu().time),
        ctime_to_str(bi.get_end_klu().time),
        bi_direction_text(bi),
    )


def signal_identity(code: str, signal_side: str, bi) -> Tuple[str, str, str, str]:
    return (
        code,
        signal_side,
        ctime_to_str(bi.get_end_klu().time),
        bi_direction_text(bi),
    )


def target_bsp_by_key(
    *,
    code: str,
    signal_side: str,
    sorted_bsp_list: List,
    target_is_buy: bool,
    target_bsp_types: Set[str],
) -> Dict[Tuple[str, str, str, str, str], object]:
    result = {}
    for bsp in sorted_bsp_list:
        if bool(bsp.is_buy) != target_is_buy:
            continue
        if not bool(bsp.bi.is_sure):
            continue
        if not (bsp_type_set(bsp) & target_bsp_types):
            continue
        result[sample_key(code, signal_side, bsp.bi)] = bsp
    return result


def bsp_by_key(
    *,
    code: str,
    signal_side: str,
    sorted_bsp_list: List,
    target_is_buy: bool,
) -> Dict[Tuple[str, str, str, str, str], object]:
    result = {}
    for bsp in sorted_bsp_list:
        if bool(bsp.is_buy) != target_is_buy:
            continue
        if not bool(bsp.bi.is_sure):
            continue
        result[sample_key(code, signal_side, bsp.bi)] = bsp
    return result


def bsp_by_signal_identity(
    *,
    code: str,
    signal_side: str,
    sorted_bsp_list: List,
    target_is_buy: bool,
) -> Dict[Tuple[str, str, str, str], object]:
    result = {}
    for bsp in sorted_bsp_list:
        if bool(bsp.is_buy) != target_is_buy:
            continue
        if not bool(bsp.bi.is_sure):
            continue
        result[signal_identity(code, signal_side, bsp.bi)] = bsp
    return result


def parse_time_text(value: str) -> datetime:
    normalized = value.strip().replace("/", "-")
    if len(normalized) == 10:
        normalized = f"{normalized} 00:00"
    return datetime.strptime(normalized, "%Y-%m-%d %H:%M")


def type_text(types: Set[str]) -> str:
    return ",".join(sorted(types))


def latest_confirmed_bi_idx(level_chan) -> int:
    latest_idx = -1
    for bi in level_chan.bi_list:
        if bi.is_sure:
            latest_idx = max(latest_idx, int(bi.idx))
    return latest_idx


def bi_parent_seg(bi):
    return getattr(bi, "parent_seg", None)


def distance_to_parent_seg_end(bi) -> float:
    parent_seg = bi_parent_seg(bi)
    if parent_seg is None:
        return 0.0
    bi_list = list(getattr(parent_seg, "bi_list", []) or [])
    if not bi_list:
        return 0.0
    for pos, item in enumerate(bi_list):
        if item is bi or int(getattr(item, "idx", -1)) == int(bi.idx):
            return float(len(bi_list) - pos - 1)
    return 0.0


def related_zs_is_sure(bi) -> float:
    parent_seg = bi_parent_seg(bi)
    zs_lst = list(getattr(parent_seg, "zs_lst", []) or []) if parent_seg is not None else []
    if not zs_lst:
        return 0.0
    return float(any(bool(getattr(zs, "is_sure", False)) for zs in zs_lst))


def dependency_bsp_before(
    sorted_bsp_list: List,
    bi_idx: int,
    target_is_buy: bool,
    dependency_bsp_types: Set[str],
):
    if not dependency_bsp_types:
        return None
    previous_bsp = None
    for bsp in sorted_bsp_list:
        if bsp.bi.idx >= bi_idx:
            break
        if bool(bsp.is_buy) == target_is_buy and bsp_type_set(bsp) & dependency_bsp_types:
            previous_bsp = bsp
    return previous_bsp


def stability_context_feature(
    *,
    final_klus: List,
    pos: int,
    level_chan,
    bi,
    bsp,
    target_is_buy: bool,
    sorted_bsp_list: List,
    dependency_bsp_types: Set[str],
    decision_klu_idx: int,
    latest_bi_idx: int,
) -> Dict[str, float]:
    entry_klu = bi.get_end_klu()
    parent_seg = bi_parent_seg(bi)
    dependency_bsp = dependency_bsp_before(sorted_bsp_list, int(bi.idx), target_is_buy, dependency_bsp_types)
    seg_list = list(getattr(getattr(level_chan, "seg_list", None), "lst", []) or [])
    latest_seg_idx = max([int(getattr(seg, "idx", -1)) for seg in seg_list], default=-1)
    feature = {
        "stability_tail_distance_bars": float(decision_klu_idx - int(entry_klu.idx)),
        "stability_tail_distance_bis": float(max(0, latest_bi_idx - int(bi.idx))),
        "stability_is_last_bi": float(int(bi.idx) == latest_bi_idx),
        "stability_is_in_last_seg": float(
            parent_seg is not None and int(getattr(parent_seg, "idx", -2)) == latest_seg_idx
        ),
        "stability_bsp_type_count": float(len(bsp_type_set(bsp))),
        "stability_has_dependency_bsp": float(dependency_bsp is not None),
        "stability_dependency_bsp_age_bars": 0.0,
        "stability_seg_is_sure": float(bool(getattr(parent_seg, "is_sure", False))) if parent_seg is not None else 0.0,
        "stability_zs_is_sure": related_zs_is_sure(bi),
        "stability_distance_to_seg_end": distance_to_parent_seg_end(bi),
    }
    if dependency_bsp is not None:
        feature["stability_dependency_bsp_age_bars"] = float(int(entry_klu.idx) - int(dependency_bsp.klu.idx))
    return feature


def window_closed(
    *,
    pending: PendingStabilitySample,
    current_time: str,
    decision_klu_idx: int,
    latest_bi_idx: int,
    stability_bars: int,
    stability_bis: int,
    stability_days: int,
    stability_window_mode: str,
) -> Tuple[bool, Optional[str]]:
    checks: List[Tuple[bool, str]] = []
    if stability_bars > 0:
        checks.append((decision_klu_idx - pending.first_seen_klu_idx >= stability_bars, "bars"))
    if stability_bis > 0:
        checks.append((latest_bi_idx - pending.first_seen_bi_idx >= stability_bis, "bis"))
    if stability_days > 0:
        close_time = parse_time_text(pending.sample.decision_time) + timedelta(days=stability_days)
        checks.append((parse_time_text(current_time) >= close_time, "days"))
    if not checks:
        checks.append((decision_klu_idx > pending.first_seen_klu_idx, "next_bar"))
    if stability_window_mode == "all":
        is_closed = all(item[0] for item in checks)
        reason = "+".join(item[1] for item in checks) if is_closed else None
        return is_closed, reason
    if stability_window_mode != "any":
        raise ValueError("stability_window_mode 只能是 any 或 all")
    for is_closed, reason in checks:
        if is_closed:
            return True, reason
    return False, None


def match_pending_bsp(
    pending: PendingStabilitySample,
    current_bsp_by_key: Dict[Tuple[str, str, str, str, str], object],
    current_bsp_by_identity: Dict[Tuple[str, str, str, str], object],
    target_bsp_types: Set[str],
) -> Tuple[Optional[object], str, Optional[str]]:
    exact_bsp = current_bsp_by_key.get(pending.sample_key)
    if exact_bsp is not None:
        current_types = bsp_type_set(exact_bsp)
        if current_types & target_bsp_types:
            return exact_bsp, "exact", None
        return exact_bsp, "exact", "type_changed"

    signal_bsp = current_bsp_by_identity.get(pending.signal_identity)
    if signal_bsp is not None:
        current_types = bsp_type_set(signal_bsp)
        if bool(signal_bsp.is_buy) != (pending.sample.signal_time is not None and pending.signal_identity[1] == "buy"):
            return signal_bsp, "signal_time", "direction_changed"
        if current_types & target_bsp_types:
            return signal_bsp, "signal_time", None
        return signal_bsp, "signal_time", "type_changed"

    return None, "missing", "missing_bsp"


def collect_point_in_time_samples_for_code(
    *,
    code: str,
    begin_time: str,
    end_time: Optional[str],
    target_is_buy: bool,
    target_bsp_types: Set[str],
    build_chan_fn: Callable[[str, str, Optional[str]], object],
    feature_builder: FeatureBuilder,
    exit_reason_positive: str,
    exit_reason_negative: str,
    decision_delay_bars: int = 0,
) -> Tuple[str, List[SignalSample]]:
    if decision_delay_bars < 0:
        raise ValueError("decision_delay_bars 不能小于 0")

    parent_dates, parent_context_by_date = build_parent_level_context(code, begin_time, end_time)
    chan = build_chan_fn(code, begin_time, end_time)
    signal_side = "buy" if target_is_buy else "sell"
    seen_keys = set()
    samples: List[SignalSample] = []

    for snapshot in chan.step_load():
        level_chan = snapshot[MODEL_LV_IDX]
        child_level_chan = snapshot[CHILD_LV_IDX]
        final_klus = list(level_chan.klu_iter())
        if not final_klus:
            continue
        decision_klu = final_klus[-1]
        decision_klu_idx = int(decision_klu.idx)
        decision_time = ctime_to_str(decision_klu.time)
        pos_by_idx = {int(klu.idx): pos for pos, klu in enumerate(final_klus)}
        sorted_bsp_list = level_chan.bs_point_lst.getSortedBspList()
        current_target_bsp_by_key = target_bsp_by_key(
            code=code,
            signal_side=signal_side,
            sorted_bsp_list=sorted_bsp_list,
            target_is_buy=target_is_buy,
            target_bsp_types=target_bsp_types,
        )

        for bi in level_chan.bi_list:
            if not bi.is_sure:
                continue
            if target_is_buy and not bi.is_down():
                continue
            if not target_is_buy and not bi.is_up():
                continue

            entry_klu = bi.get_end_klu()
            entry_klu_idx = int(entry_klu.idx)
            if decision_klu_idx - entry_klu_idx < decision_delay_bars:
                continue

            key = sample_key(code, signal_side, bi)
            if key in seen_keys:
                continue

            pos = pos_by_idx.get(entry_klu_idx)
            if pos is None:
                continue

            bsp = current_target_bsp_by_key.get(key)
            feature = _call_feature_builder(
                feature_builder,
                final_klus=final_klus,
                pos=pos,
                bi=bi,
                target_is_buy=target_is_buy,
                sorted_bsp_list=sorted_bsp_list,
                parent_context=pick_parent_context(parent_dates, parent_context_by_date, entry_klu),
                child_level_chan=child_level_chan,
                level_chan=level_chan,
                code=code,
                decision_time=decision_time,
            )
            sample = SignalSample(
                code=code,
                bsp_klu_idx=int(bsp.klu.idx) if bsp is not None else entry_klu_idx,
                open_klu_idx=entry_klu_idx,
                open_time=decision_time,
                entry_price=float(entry_klu.close),
                feature=feature,
                label=1 if bsp is not None else 0,
                signal_time=ctime_to_str(entry_klu.time),
                decision_time=decision_time,
                bi_begin_time=ctime_to_str(bi.get_begin_klu().time),
                bi_end_time=ctime_to_str(entry_klu.time),
                bi_direction=bi_direction_text(bi),
                label_mode="point_in_time",
                label_source="as_of_replay",
            )
            sample.exit_reason = exit_reason_positive if sample.label == 1 else exit_reason_negative
            samples.append(sample)
            seen_keys.add(key)

    return code, samples


def collect_bsp_stability_samples_for_code(
    *,
    code: str,
    begin_time: str,
    end_time: Optional[str],
    target_is_buy: bool,
    target_bsp_types: Set[str],
    dependency_bsp_types: Set[str],
    build_chan_fn: Callable[[str, str, Optional[str]], object],
    feature_builder: FeatureBuilder,
    decision_delay_bars: int = 0,
    stability_bars: int = 16,
    stability_bis: int = 0,
    stability_days: int = 0,
    stability_window_mode: str = "any",
) -> Tuple[str, List[SignalSample]]:
    if decision_delay_bars < 0:
        raise ValueError("decision_delay_bars 不能小于 0")
    if stability_bars < 0 or stability_bis < 0 or stability_days < 0:
        raise ValueError("stability_bars/stability_bis/stability_days 不能小于 0")
    if stability_window_mode not in {"any", "all"}:
        raise ValueError("stability_window_mode 只能是 any 或 all")

    parent_dates, parent_context_by_date = build_parent_level_context(code, begin_time, end_time)
    chan = build_chan_fn(code, begin_time, end_time)
    signal_side = "buy" if target_is_buy else "sell"
    seen_keys = set()
    pending_by_key: Dict[Tuple[str, str, str, str, str], PendingStabilitySample] = {}
    samples: List[SignalSample] = []

    for snapshot in chan.step_load():
        level_chan = snapshot[MODEL_LV_IDX]
        child_level_chan = snapshot[CHILD_LV_IDX]
        final_klus = list(level_chan.klu_iter())
        if not final_klus:
            continue
        decision_klu = final_klus[-1]
        decision_klu_idx = int(decision_klu.idx)
        decision_time = ctime_to_str(decision_klu.time)
        pos_by_idx = {int(klu.idx): pos for pos, klu in enumerate(final_klus)}
        sorted_bsp_list = level_chan.bs_point_lst.getSortedBspList()
        latest_bi_idx = latest_confirmed_bi_idx(level_chan)
        current_target_bsp_by_key = target_bsp_by_key(
            code=code,
            signal_side=signal_side,
            sorted_bsp_list=sorted_bsp_list,
            target_is_buy=target_is_buy,
            target_bsp_types=target_bsp_types,
        )
        current_bsp_by_key = bsp_by_key(
            code=code,
            signal_side=signal_side,
            sorted_bsp_list=sorted_bsp_list,
            target_is_buy=target_is_buy,
        )
        current_bsp_by_identity = bsp_by_signal_identity(
            code=code,
            signal_side=signal_side,
            sorted_bsp_list=sorted_bsp_list,
            target_is_buy=target_is_buy,
        )

        closed_keys = []
        for pending_key, pending in pending_by_key.items():
            matched_bsp, match_level, unstable_reason = match_pending_bsp(
                pending,
                current_bsp_by_key,
                current_bsp_by_identity,
                target_bsp_types,
            )
            if matched_bsp is not None:
                pending.last_match_time = decision_time
                pending.last_match_bi_begin_time = ctime_to_str(matched_bsp.bi.get_begin_klu().time)
                pending.last_match_bi_end_time = ctime_to_str(matched_bsp.bi.get_end_klu().time)
                pending.last_match_bsp_types = type_text(bsp_type_set(matched_bsp))
            pending.match_level = match_level
            pending.unstable_reason = unstable_reason

            is_closed, close_reason = window_closed(
                pending=pending,
                current_time=decision_time,
                decision_klu_idx=decision_klu_idx,
                latest_bi_idx=latest_bi_idx,
                stability_bars=stability_bars,
                stability_bis=stability_bis,
                stability_days=stability_days,
                stability_window_mode=stability_window_mode,
            )
            if not is_closed:
                continue

            sample = pending.sample
            sample.label = 1 if unstable_reason is None else 0
            sample.exit_reason = "stable_bsp" if sample.label == 1 else f"unstable_{unstable_reason}"
            sample.label_mode = "point_in_time_stability"
            sample.label_source = "as_of_replay_stability"
            setattr(sample, "label_task", "bsp_stability")
            setattr(sample, "stability_label", sample.label)
            setattr(sample, "stability_bars", stability_bars)
            setattr(sample, "stability_bis", stability_bis)
            setattr(sample, "stability_days", stability_days)
            setattr(sample, "stability_window_mode", stability_window_mode)
            setattr(sample, "window_close_time", decision_time)
            setattr(sample, "window_close_reason", close_reason)
            setattr(sample, "last_match_time", pending.last_match_time)
            setattr(sample, "last_match_bi_begin_time", pending.last_match_bi_begin_time)
            setattr(sample, "last_match_bi_end_time", pending.last_match_bi_end_time)
            setattr(sample, "last_match_bsp_types", pending.last_match_bsp_types)
            setattr(sample, "match_level", pending.match_level)
            setattr(sample, "unstable_reason", unstable_reason)
            samples.append(sample)
            closed_keys.append(pending_key)

        for pending_key in closed_keys:
            pending_by_key.pop(pending_key, None)

        for bi in level_chan.bi_list:
            if not bi.is_sure:
                continue
            if target_is_buy and not bi.is_down():
                continue
            if not target_is_buy and not bi.is_up():
                continue

            entry_klu = bi.get_end_klu()
            entry_klu_idx = int(entry_klu.idx)
            if decision_klu_idx - entry_klu_idx < decision_delay_bars:
                continue

            key = sample_key(code, signal_side, bi)
            if key in seen_keys:
                continue
            bsp = current_target_bsp_by_key.get(key)
            if bsp is None:
                continue

            pos = pos_by_idx.get(entry_klu_idx)
            if pos is None:
                continue

            feature = _call_feature_builder(
                feature_builder,
                final_klus=final_klus,
                pos=pos,
                bi=bi,
                target_is_buy=target_is_buy,
                sorted_bsp_list=sorted_bsp_list,
                parent_context=pick_parent_context(parent_dates, parent_context_by_date, entry_klu),
                child_level_chan=child_level_chan,
                level_chan=level_chan,
                code=code,
                decision_time=decision_time,
            )

            sample = SignalSample(
                code=code,
                bsp_klu_idx=int(bsp.klu.idx),
                open_klu_idx=entry_klu_idx,
                open_time=decision_time,
                entry_price=float(entry_klu.close),
                feature=feature,
                label=None,
                signal_time=ctime_to_str(entry_klu.time),
                decision_time=decision_time,
                bi_begin_time=ctime_to_str(bi.get_begin_klu().time),
                bi_end_time=ctime_to_str(entry_klu.time),
                bi_direction=bi_direction_text(bi),
                label_mode="point_in_time_stability",
                label_source="as_of_replay_stability",
            )
            setattr(sample, "first_seen_bsp_types", type_text(bsp_type_set(bsp)))
            setattr(sample, "first_seen_bsp_side", signal_side)
            setattr(sample, "label_task", "bsp_stability")
            pending_by_key[key] = PendingStabilitySample(
                sample=sample,
                sample_key=key,
                signal_identity=signal_identity(code, signal_side, bi),
                first_seen_klu_idx=decision_klu_idx,
                first_seen_bi_idx=int(bi.idx),
                first_seen_bsp_types=bsp_type_set(bsp),
                last_match_time=decision_time,
                last_match_bi_begin_time=ctime_to_str(bi.get_begin_klu().time),
                last_match_bi_end_time=ctime_to_str(entry_klu.time),
                last_match_bsp_types=type_text(bsp_type_set(bsp)),
            )
            seen_keys.add(key)

    return code, samples


SUPPORTED_QUALITY_MODES = ("fixed", "atr", "excess_atr")
SUPPORTED_QUALITY_EXEC_MODES = ("same_close", "next_open")


@dataclass
class PendingQualitySample:
    sample: SignalSample
    sample_key: Tuple[str, str, str, str, str]
    decision_klu_idx: int
    decision_date: str
    entry_price: float
    target_is_buy: bool
    eff_take_profit: float = 0.05
    eff_stop_loss: float = 0.03
    benchmark_entry_price: Optional[float] = None
    exec_mode: str = "same_close"
    entry_pending: bool = False
    entry_date: Optional[str] = None
    entry_klu_idx: Optional[int] = None
    cost_drag: float = 0.0
    gap_aware: bool = False
    max_gain: float = 0.0
    max_drawdown: float = 0.0
    bars_elapsed: int = 0


def _date_part(time_str: str) -> str:
    return str(time_str or "").strip()[:10].replace("/", "-")


def resolve_quality_barriers(
    *,
    quality_mode: str,
    final_klus: List,
    decision_pos: int,
    take_profit: float = 0.05,
    stop_loss: float = 0.03,
    tp_atr_mult: float = 3.5,
    sl_atr_mult: float = 2.1,
    min_tp: float = 0.025,
    max_tp: float = 0.12,
    min_sl: float = 0.015,
    max_sl: float = 0.072,
    atr_period: int = 14,
) -> Tuple[float, float]:
    """Compute effective (take_profit, stop_loss) thresholds for fixed or ATR-adaptive modes."""
    if quality_mode == "fixed":
        return float(take_profit), float(stop_loss)
    atr_pct = compute_atr_pct(final_klus, decision_pos, period=atr_period)
    if atr_pct is None or atr_pct <= 1e-7:
        return float(take_profit), float(stop_loss)
    eff_tp = min(max(float(tp_atr_mult) * atr_pct, min_tp), max_tp)
    eff_sl = min(max(float(sl_atr_mult) * atr_pct, min_sl), max_sl)
    return eff_tp, eff_sl


def _is_flat_limit_move(
    *,
    bar_open: Optional[float],
    bar_high: float,
    bar_low: float,
    bar_close: float,
    prev_bar_close: Optional[float],
    limit_move_pct: float,
    direction: int,
) -> bool:
    if prev_bar_close is None or prev_bar_close <= 0:
        return False
    if abs(bar_high - bar_low) > 1e-8:
        return False
    ref_close = float(bar_close)
    ret = (ref_close - float(prev_bar_close)) / float(prev_bar_close)
    return (ret >= limit_move_pct) if direction > 0 else (ret <= -limit_move_pct)


def evaluate_quality_step(
    *,
    pending: PendingQualitySample,
    bar_high: float,
    bar_low: float,
    bar_close: float,
    current_date: str,
    decision_klu_idx: int,
    horizon_bars: int,
    enforce_t1: bool,
    quality_mode: str,
    benchmark_close: Optional[float] = None,
    bar_open: Optional[float] = None,
    prev_bar_close: Optional[float] = None,
    limit_move_pct: float = 0.095,
) -> Optional[Dict[str, object]]:
    """Advance one bar of Triple-Barrier tracking; returns closure dict when closed else None."""
    if decision_klu_idx <= pending.decision_klu_idx:
        return None

    # For next_open execution, enter on the opening of the bar strictly after signal decision.
    if pending.entry_pending:
        if bar_open is None or bar_open <= 0:
            return {"drop": True}
        entry_dir = 1 if pending.target_is_buy else -1
        if _is_flat_limit_move(
            bar_open=bar_open,
            bar_high=bar_high,
            bar_low=bar_low,
            bar_close=bar_close,
            prev_bar_close=prev_bar_close,
            limit_move_pct=limit_move_pct,
            direction=entry_dir,
        ):
            return {"drop": True}
        pending.entry_price = float(bar_open)
        pending.sample.entry_price = float(bar_open)
        pending.entry_date = current_date
        pending.entry_klu_idx = decision_klu_idx
        pending.entry_pending = False
        pending.benchmark_entry_price = benchmark_close
        pending.bars_elapsed = 0
        # Under A-share T+1 (buy) or waiting for post-entry bars, cannot exit immediately on entry fill bar.
        return None

    ref_entry_idx = pending.entry_klu_idx if pending.entry_klu_idx is not None else pending.decision_klu_idx
    ref_entry_date = pending.entry_date if pending.entry_date is not None else pending.decision_date
    pending.bars_elapsed = decision_klu_idx - ref_entry_idx
    entry_p = pending.entry_price
    if entry_p <= 0:
        return {"drop": True}

    if pending.target_is_buy:
        bar_gain = (bar_high - entry_p) / entry_p
        bar_dd = (bar_low - entry_p) / entry_p
        close_ret = (bar_close - entry_p) / entry_p
        gap_ret = ((float(bar_open) - entry_p) / entry_p) if (bar_open is not None and bar_open > 0) else None
    else:
        bar_gain = (entry_p - bar_low) / entry_p
        bar_dd = (entry_p - bar_high) / entry_p
        close_ret = (entry_p - bar_close) / entry_p
        gap_ret = ((entry_p - float(bar_open)) / entry_p) if (bar_open is not None and bar_open > 0) else None

    bench_ret = 0.0
    if (
        pending.benchmark_entry_price is not None
        and pending.benchmark_entry_price > 0
        and benchmark_close is not None
        and benchmark_close > 0
    ):
        raw_bench = (benchmark_close - pending.benchmark_entry_price) / pending.benchmark_entry_price
        bench_ret = raw_bench if pending.target_is_buy else -raw_bench

    use_excess = quality_mode == "excess_atr"
    eval_gain = bar_gain - bench_ret if use_excess else bar_gain
    eval_dd = bar_dd - bench_ret if use_excess else bar_dd
    eval_close = close_ret - bench_ret if use_excess else close_ret
    eval_gap = (gap_ret - bench_ret) if (gap_ret is not None and use_excess) else gap_ret

    pending.max_gain = max(pending.max_gain, eval_gain)
    pending.max_drawdown = min(pending.max_drawdown, eval_dd)

    can_exit = (not enforce_t1) or (not pending.target_is_buy) or (current_date > ref_entry_date)
    exit_dir = -1 if pending.target_is_buy else 1
    if can_exit and _is_flat_limit_move(
        bar_open=bar_open,
        bar_high=bar_high,
        bar_low=bar_low,
        bar_close=bar_close,
        prev_bar_close=prev_bar_close,
        limit_move_pct=limit_move_pct,
        direction=exit_dir,
    ):
        can_exit = False

    eff_tp = pending.eff_take_profit
    eff_sl = pending.eff_stop_loss
    hit_tp = can_exit and eval_gain >= eff_tp
    hit_sl = can_exit and eval_dd <= -eff_sl

    exit_reason: Optional[str] = None
    label: Optional[int] = None
    realized_metric: Optional[float] = None
    realized_abs: Optional[float] = None

    if hit_sl and hit_tp:
        if pending.gap_aware and eval_gap is not None and eval_gap <= -eff_sl:
            exit_reason = "quality_stop_loss_gap"
            realized_metric = float(eval_gap)
            realized_abs = float(gap_ret) if gap_ret is not None else -eff_sl
        else:
            exit_reason = "quality_stop_loss_ambiguous"
            realized_metric = -eff_sl
            realized_abs = (-eff_sl + bench_ret) if use_excess else -eff_sl
        label = 0
    elif hit_sl:
        if pending.gap_aware and eval_gap is not None and eval_gap <= -eff_sl:
            exit_reason = "quality_stop_loss_gap"
            realized_metric = float(eval_gap)
            realized_abs = float(gap_ret) if gap_ret is not None else -eff_sl
        else:
            exit_reason = "quality_stop_loss"
            realized_metric = -eff_sl
            realized_abs = (-eff_sl + bench_ret) if use_excess else -eff_sl
        label = 0
    elif hit_tp:
        if pending.gap_aware and eval_gap is not None and eval_gap >= eff_tp:
            exit_reason = "quality_take_profit_gap"
            realized_metric = float(eval_gap)
            realized_abs = float(gap_ret) if gap_ret is not None else eff_tp
        else:
            exit_reason = "quality_take_profit"
            realized_metric = eff_tp
            realized_abs = (eff_tp + bench_ret) if use_excess else eff_tp
        label = 1
    elif pending.bars_elapsed >= horizon_bars and can_exit:
        exit_reason = "quality_horizon_timeout"
        label = 0
        realized_metric = eval_close
        realized_abs = close_ret

    if label is None:
        return None

    cost_drag = float(pending.cost_drag)
    net_abs = float(realized_abs) - cost_drag
    net_metric = float(realized_metric) - cost_drag
    excess_ret = net_abs - bench_ret if not use_excess else net_metric
    r_multiple = net_metric / max(eff_sl, 1e-7)
    return {
        "drop": False,
        "label": label,
        "exit_reason": exit_reason,
        "realized_return": net_abs,
        "excess_return": float(excess_ret),
        "r_multiple": float(r_multiple),
        "forward_return": float(close_ret - cost_drag),
        "max_gain": float(pending.max_gain),
        "max_drawdown": float(pending.max_drawdown),
        "eff_take_profit": float(eff_tp),
        "eff_stop_loss": float(eff_sl),
    }


def collect_bsp_quality_samples_for_code(
    *,
    code: str,
    begin_time: str,
    end_time: Optional[str],
    target_is_buy: bool,
    target_bsp_types: Set[str],
    build_chan_fn: Callable[[str, str, Optional[str]], object],
    feature_builder: FeatureBuilder,
    decision_delay_bars: int = 0,
    horizon_bars: int = 24,
    take_profit: float = 0.05,
    stop_loss: float = 0.03,
    enforce_t1: bool = True,
    quality_mode: str = "fixed",
    benchmark_code: str = DEFAULT_BENCHMARK_CODE,
    tp_atr_mult: float = 3.5,
    sl_atr_mult: float = 2.1,
    exec_mode: str = "same_close",
    cost_drag: float = 0.0,
    gap_aware: bool = False,
) -> Tuple[str, List[SignalSample]]:
    """Collect point-in-time Triple-Barrier trade quality samples for confirmed BSPs.

    Supports three barrier regimes:
    - `fixed`: fixed absolute `+take_profit / -stop_loss` (legacy behavior).
    - `atr`: causal 14-bar ATR-scaled barriers (`tp_atr_mult * ATR%`, `sl_atr_mult * ATR%`),
      equalizing reward-to-risk across low-volatility blue chips and high-volatility small caps.
    - `excess_atr`: ATR-scaled barriers evaluated on excess return relative to `benchmark_code`
      (e.g. `000300.SH`), isolating pure Chan structure alpha from market beta.
    """
    if decision_delay_bars < 0:
        raise ValueError("decision_delay_bars 不能小于 0")
    if horizon_bars <= 0:
        raise ValueError("horizon_bars 必须大于 0")
    if take_profit <= 0 or stop_loss <= 0:
        raise ValueError("take_profit 和 stop_loss 必须大于 0")
    if quality_mode not in SUPPORTED_QUALITY_MODES:
        raise ValueError(f"不支持的 quality_mode: {quality_mode}，可选 {SUPPORTED_QUALITY_MODES}")
    if exec_mode not in SUPPORTED_QUALITY_EXEC_MODES:
        raise ValueError(f"不支持的 exec_mode: {exec_mode}，可选 {SUPPORTED_QUALITY_EXEC_MODES}")

    benchmark_store = get_benchmark_bar_store(benchmark_code) if benchmark_code else None
    parent_dates, parent_context_by_date = build_parent_level_context(code, begin_time, end_time)
    chan = build_chan_fn(code, begin_time, end_time)
    signal_side = "buy" if target_is_buy else "sell"
    seen_keys = set()
    pending_by_key: Dict[Tuple[str, str, str, str, str], PendingQualitySample] = {}
    samples: List[SignalSample] = []

    for snapshot in chan.step_load():
        level_chan = snapshot[MODEL_LV_IDX]
        child_level_chan = snapshot[CHILD_LV_IDX]
        final_klus = list(level_chan.klu_iter())
        if not final_klus:
            continue
        decision_pos = len(final_klus) - 1
        decision_klu = final_klus[decision_pos]
        decision_klu_idx = int(decision_klu.idx)
        decision_time = ctime_to_str(decision_klu.time)
        current_date = _date_part(decision_time)
        bar_open = float(decision_klu.open)
        bar_high = float(decision_klu.high)
        bar_low = float(decision_klu.low)
        bar_close = float(decision_klu.close)
        prev_bar_close = float(final_klus[-2].close) if len(final_klus) >= 2 else None
        bench_close = benchmark_store.get_close(decision_time) if benchmark_store is not None else None

        # 1. Update open quality tracking windows using the newly arrived bar.
        closed_keys: List[Tuple[str, str, str, str, str]] = []
        for pending_key, pending in pending_by_key.items():
            outcome = evaluate_quality_step(
                pending=pending,
                bar_open=bar_open,
                bar_high=bar_high,
                bar_low=bar_low,
                bar_close=bar_close,
                prev_bar_close=prev_bar_close,
                current_date=current_date,
                decision_klu_idx=decision_klu_idx,
                horizon_bars=horizon_bars,
                enforce_t1=enforce_t1,
                quality_mode=quality_mode,
                benchmark_close=bench_close,
            )
            if outcome is None:
                continue
            closed_keys.append(pending_key)
            if outcome.get("drop"):
                continue

            sample = pending.sample
            sample.label = int(outcome["label"])
            sample.realized_return = float(outcome["realized_return"])
            sample.forward_return = float(outcome["forward_return"])
            sample.max_gain = float(outcome["max_gain"])
            sample.max_drawdown = float(outcome["max_drawdown"])
            sample.exit_reason = str(outcome["exit_reason"])
            sample.label_mode = "point_in_time_quality"
            sample.label_source = f"as_of_replay_triple_barrier_{quality_mode}"
            setattr(sample, "label_task", "bsp_quality")
            setattr(sample, "quality_mode", quality_mode)
            setattr(sample, "excess_return", float(outcome["excess_return"]))
            setattr(sample, "r_multiple", float(outcome["r_multiple"]))
            setattr(sample, "eff_take_profit", float(outcome["eff_take_profit"]))
            setattr(sample, "eff_stop_loss", float(outcome["eff_stop_loss"]))
            setattr(sample, "window_close_time", decision_time)
            setattr(sample, "window_close_reason", str(outcome["exit_reason"]))
            setattr(sample, "horizon_bars", horizon_bars)
            setattr(sample, "take_profit", float(outcome["eff_take_profit"]))
            setattr(sample, "stop_loss", float(outcome["eff_stop_loss"]))
            samples.append(sample)

        for pending_key in closed_keys:
            pending_by_key.pop(pending_key, None)

        # 2. Register newly visible confirmed target BSPs at decision_time.
        pos_by_idx = {int(klu.idx): pos for pos, klu in enumerate(final_klus)}
        sorted_bsp_list = level_chan.bs_point_lst.getSortedBspList()
        current_target_bsp_by_key = target_bsp_by_key(
            code=code,
            signal_side=signal_side,
            sorted_bsp_list=sorted_bsp_list,
            target_is_buy=target_is_buy,
            target_bsp_types=target_bsp_types,
        )

        # Skip illiquid / one-word limit bars where execution at decision_time is impossible.
        is_flat_limit_bar = (
            abs(bar_high - bar_low) <= 1e-8
            and len(final_klus) >= 2
            and abs(bar_close - float(final_klus[-2].close)) / max(float(final_klus[-2].close), 1e-7) >= 0.095
        )
        if is_flat_limit_bar or bar_close <= 0:
            continue

        eff_tp, eff_sl = resolve_quality_barriers(
            quality_mode=quality_mode,
            final_klus=final_klus,
            decision_pos=decision_pos,
            take_profit=take_profit,
            stop_loss=stop_loss,
            tp_atr_mult=tp_atr_mult,
            sl_atr_mult=sl_atr_mult,
        )

        for bi in level_chan.bi_list:
            if not bi.is_sure:
                continue
            if target_is_buy and not bi.is_down():
                continue
            if not target_is_buy and not bi.is_up():
                continue

            entry_klu = bi.get_end_klu()
            entry_klu_idx = int(entry_klu.idx)
            if decision_klu_idx - entry_klu_idx < decision_delay_bars:
                continue

            key = sample_key(code, signal_side, bi)
            if key in seen_keys:
                continue
            bsp = current_target_bsp_by_key.get(key)
            if bsp is None:
                continue

            pos = pos_by_idx.get(entry_klu_idx)
            if pos is None:
                continue

            feature = _call_feature_builder(
                feature_builder,
                final_klus=final_klus,
                pos=pos,
                bi=bi,
                target_is_buy=target_is_buy,
                sorted_bsp_list=sorted_bsp_list,
                parent_context=pick_parent_context(parent_dates, parent_context_by_date, entry_klu),
                child_level_chan=child_level_chan,
                level_chan=level_chan,
                code=code,
                decision_time=decision_time,
            )

            sample = SignalSample(
                code=code,
                bsp_klu_idx=int(bsp.klu.idx),
                open_klu_idx=decision_klu_idx,
                open_time=decision_time,
                entry_price=bar_close,
                feature=feature,
                label=None,
                signal_time=ctime_to_str(entry_klu.time),
                decision_time=decision_time,
                bi_begin_time=ctime_to_str(bi.get_begin_klu().time),
                bi_end_time=ctime_to_str(entry_klu.time),
                bi_direction=bi_direction_text(bi),
                label_mode="point_in_time_quality",
                label_source=f"as_of_replay_triple_barrier_{quality_mode}",
            )
            setattr(sample, "first_seen_bsp_types", type_text(bsp_type_set(bsp)))
            setattr(sample, "first_seen_bsp_side", signal_side)
            setattr(sample, "label_task", "bsp_quality")
            pending_by_key[key] = PendingQualitySample(
                sample=sample,
                sample_key=key,
                decision_klu_idx=decision_klu_idx,
                decision_date=current_date,
                entry_price=bar_close,
                target_is_buy=target_is_buy,
                eff_take_profit=eff_tp,
                eff_stop_loss=eff_sl,
                benchmark_entry_price=bench_close,
                exec_mode=exec_mode,
                entry_pending=(exec_mode == "next_open"),
                entry_date=current_date if exec_mode == "same_close" else None,
                entry_klu_idx=decision_klu_idx if exec_mode == "same_close" else None,
                cost_drag=float(cost_drag),
                gap_aware=bool(gap_aware),
            )
            seen_keys.add(key)

    return code, samples
