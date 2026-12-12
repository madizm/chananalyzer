from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Chan import CChan
from Common.CEnum import AUTYPE, DATA_SRC, MACD_ALGO
from Debug.bsp_market_context import DEFAULT_BENCHMARK_CODE, compute_atr_pct
from Debug.bsp_model_core import (
    build_clean_feature_meta,
    compute_feature_baseline,
    compute_feature_importance,
    get_model_params,
)
from Debug.bsp_point_in_time_label import (
    collect_bsp_quality_samples_for_code,
    collect_bsp_stability_samples_for_code,
    collect_point_in_time_samples_for_code,
)
from Debug.strategy_demo7 import (
    CHILD_DB_KL_TYPE,
    CHILD_KL_TYPE,
    CHILD_LV_IDX,
    DB_KL_TYPE,
    MODEL_KL_TYPE,
    MODEL_LV_IDX,
    PARENT_DB_KL_TYPE,
    SignalSample,
    build_matrix,
    build_parent_level_context,
    codes_digest,
    ctime_to_date_str,
    ctime_to_str,
    get_stock_list_from_cache,
    make_chan_config,
    parse_code_list,
    parse_period_list,
    safe_div,
    sample_period,
    split_by_time,
    write_feature_importance,
    write_libsvm,
)
from Debug.strategy_demo8 import (
    bi_matches_signal_side,
    confirmed_bi_feature,
    ensure_two_classes,
    latest_previous_bsp,
    resolve_signal_workers,
    run_walk_forward_validation,
    signal_side_bi_name,
    signal_side_is_buy,
    signal_side_point_name,
    stability_summary,
    train_correctness_model,
    write_samples_csv,
    write_stability_samples_csv,
)
from Debug.strategy_demo9 import (
    FIRST_BSP_TYPES,
    bsp_type_set,
    latest_previous_first_bsp,
    macd_distance_feature,
    previous_first_bsp_feature,
)


TARGET_BSP_TYPES = {"3a", "3b"}
DEPENDENCY_BSP_TYPES = set(FIRST_BSP_TYPES)
MAIN_BS_TYPE = "1,1p,2,2s,3a,3b"
LABEL_GROUP = "third"


def label_target_name(target_is_buy: bool) -> str:
    return "confirmed_bi_is_target_third_buy_point" if target_is_buy else "confirmed_bi_is_target_third_sell_point"


def label_definition_text(target_is_buy: bool, label_mode: str = "point_in_time", label_task: str = "recognition") -> str:
    bi_name = signal_side_bi_name(target_is_buy)
    point_name = signal_side_point_name(target_is_buy)
    if label_task == "quality":
        return f"1 表示 decision_time 当时已出现的三类{point_name}(3a/3b)在观察窗口内先触达止盈而非止损（买点遵循A股T+1），0 表示触达止损或超时未达标。"
    if label_task == "stability":
        return f"1 表示 decision_time 当时已出现的三类{point_name}(3a/3b)在稳定性观察窗口结束时仍保留，0 表示窗口内消失、迁移或类型不再匹配。"
    if label_mode == "point_in_time":
        return f"1 表示确认{bi_name}在 decision_time 当时可见结构中存在目标三类{point_name}(3a/3b)，0 表示当时可见结构中不是目标三类{point_name}。"
    return f"1 表示确认{bi_name}最终存在目标三类{point_name}(3a/3b)，0 表示确认{bi_name}不是目标三类{point_name}。"


def build_third_chan(code: str, begin_time: str, end_time: Optional[str]) -> CChan:
    config = make_chan_config(MAIN_BS_TYPE, trigger_step=True)
    return CChan(
        code=code,
        begin_time=begin_time,
        end_time=end_time,
        data_src=DATA_SRC.CACHE_DB,
        lv_list=[MODEL_KL_TYPE, CHILD_KL_TYPE],
        config=config,
        autype=AUTYPE.QFQ,
    )


def target_bsp_type_hit(bsp, target_is_buy: bool) -> bool:
    if bsp is None or bool(bsp.is_buy) != target_is_buy:
        return False
    return bool(bsp_type_set(bsp) & TARGET_BSP_TYPES)


def _safe_bi_metric(bi, algo: MACD_ALGO, *, is_reverse: bool = False) -> Optional[float]:
    if bi is None:
        return None
    fn = getattr(bi, "cal_macd_metric", None)
    if not callable(fn):
        return None
    try:
        val = float(fn(algo, is_reverse=is_reverse))
        return val if math.isfinite(val) else None
    except Exception:
        return None


def _find_reference_zs_for_third(level_chan, current_bi):
    """Find the most relevant strictly-prior multi-bi ZS for a 3a/3b candidate stroke.

    Priority:
    1. A confirmed/prior multi-bi ZS whose `bi_out` immediately precedes `current_bi`
       (`zs.bi_out.idx == current_bi.idx - 1`), matching classic 3a geometry.
    2. Otherwise the latest multi-bi ZS whose `end_bi.idx < current_bi.idx`, matching 3b geometry.
    Returns `(ref_zs, is_3a_geometry)`.
    """
    if level_chan is None or current_bi is None:
        return None, False
    zs_list = getattr(level_chan, "zs_list", None)
    if not zs_list:
        return None, False

    cur_idx = int(current_bi.idx)
    direct_3a_zs = None
    latest_prior_zs = None

    for zs in zs_list:
        end_bi = getattr(zs, "end_bi", None)
        if end_bi is None or int(end_bi.idx) >= cur_idx:
            continue
        is_one_bi_fn = getattr(zs, "is_one_bi_zs", None)
        if callable(is_one_bi_fn) and is_one_bi_fn():
            continue
        latest_prior_zs = zs
        bi_out = getattr(zs, "bi_out", None)
        if bi_out is not None and int(bi_out.idx) == cur_idx - 1:
            direct_3a_zs = zs

    if direct_3a_zs is not None:
        return direct_3a_zs, True
    return latest_prior_zs, False


def third_bsp_zs_feature(
    klus: List,
    pos: int,
    bi,
    target_is_buy: bool,
    level_chan=None,
) -> Dict[str, float]:
    """Causal Third-BSP (3a/3b) structural breakout & retest features."""
    feature: Dict[str, float] = {
        "third_ref_zs_exists": 0.0,
        "third_is_3a_geometry": 0.0,
        "third_ref_zs_bi_cnt": 0.0,
        "third_ref_zs_height_pct": math.nan,
        "third_ref_zs_peak_height_pct": math.nan,
        "third_clear_of_zs": math.nan,
        "third_clear_of_zs_in_atr": math.nan,
        "third_clear_of_zs_peak": math.nan,
        "third_breakout_amp_vs_zs": math.nan,
        "third_pullback_retrace_of_breakout": math.nan,
        "third_breakout_macd_vs_zs_in": math.nan,
        "third_pullback_vol_vs_breakout": math.nan,
        "third_bi_gap_from_zs_end": math.nan,
        "third_not_back_in_zs": 0.0,
    }
    ref_zs, is_3a = _find_reference_zs_for_third(level_chan, bi)
    if ref_zs is None:
        return feature

    zs_high = float(ref_zs.high)
    zs_low = float(ref_zs.low)
    zs_mid = float(getattr(ref_zs, "mid", (zs_high + zs_low) * 0.5))
    zs_peak_high = float(getattr(ref_zs, "peak_high", zs_high))
    zs_peak_low = float(getattr(ref_zs, "peak_low", zs_low))
    zs_height = max(zs_high - zs_low, 1e-7)
    zs_bi_lst = getattr(ref_zs, "bi_lst", None) or []

    bi_low = float(bi._low())
    bi_high = float(bi._high())
    if target_is_buy:
        raw_clear = bi_low - zs_high
        raw_peak_clear = bi_low - zs_peak_high
    else:
        raw_clear = zs_low - bi_high
        raw_peak_clear = zs_peak_low - bi_high

    entry_price = max(abs(float(klus[pos].close)), 1e-7) if klus and 0 <= pos < len(klus) else max(abs(zs_mid), 1e-7)
    atr_pct = compute_atr_pct(klus, pos, period=14) if klus and 0 <= pos < len(klus) else None
    clear_in_atr = (
        float(raw_clear / max(atr_pct * entry_price, 1e-7))
        if atr_pct is not None and atr_pct > 1e-7
        else math.nan
    )

    breakout_bi = getattr(bi, "pre", None)
    breakout_amp_vs_zs = math.nan
    pullback_retrace = math.nan
    breakout_macd_ratio = math.nan
    pullback_vol_ratio = math.nan

    if breakout_bi is not None:
        b_amp = float(breakout_bi.amp())
        breakout_amp_vs_zs = safe_div(b_amp, zs_height)
        pullback_retrace = safe_div(float(bi.amp()), max(b_amp, 1e-7))

        zs_in = getattr(ref_zs, "bi_in", None)
        b_macd = _safe_bi_metric(breakout_bi, MACD_ALGO.AREA, is_reverse=False)
        in_macd = _safe_bi_metric(zs_in, MACD_ALGO.AREA, is_reverse=False)
        if b_macd is not None and in_macd is not None and in_macd > 1e-7:
            breakout_macd_ratio = float(b_macd / in_macd)

        pb_vol = _safe_bi_metric(bi, MACD_ALGO.VOLUMN_AVG, is_reverse=False)
        b_vol = _safe_bi_metric(breakout_bi, MACD_ALGO.VOLUMN_AVG, is_reverse=False)
        if pb_vol is not None and b_vol is not None and b_vol > 1e-7:
            pullback_vol_ratio = float(pb_vol / b_vol)

    feature.update({
        "third_ref_zs_exists": 1.0,
        "third_is_3a_geometry": 1.0 if is_3a else 0.0,
        "third_ref_zs_bi_cnt": float(len(zs_bi_lst)),
        "third_ref_zs_height_pct": safe_div(zs_high - zs_low, max(abs(zs_mid), 1e-7)),
        "third_ref_zs_peak_height_pct": safe_div(zs_peak_high - zs_peak_low, max(abs(zs_mid), 1e-7)),
        "third_clear_of_zs": safe_div(raw_clear, zs_height),
        "third_clear_of_zs_in_atr": clear_in_atr,
        "third_clear_of_zs_peak": safe_div(raw_peak_clear, zs_height),
        "third_breakout_amp_vs_zs": breakout_amp_vs_zs,
        "third_pullback_retrace_of_breakout": pullback_retrace,
        "third_breakout_macd_vs_zs_in": breakout_macd_ratio,
        "third_pullback_vol_vs_breakout": pullback_vol_ratio,
        "third_bi_gap_from_zs_end": float(int(bi.idx) - int(ref_zs.end_bi.idx)),
        "third_not_back_in_zs": 1.0 if raw_clear > 0 else 0.0,
    })
    return feature


def third_bi_feature(
    klus: List,
    pos: int,
    bi,
    target_is_buy: bool,
    previous_bsp=None,
    previous_first_bsp=None,
    parent_context=None,
    child_level_chan=None,
    *,
    level_chan=None,
    code: Optional[str] = None,
    decision_time: Optional[str] = None,
    include_market_context: bool = True,
) -> Dict[str, float]:
    feature = confirmed_bi_feature(
        klus,
        pos,
        bi,
        target_is_buy,
        previous_bsp,
        parent_context,
        child_level_chan,
        level_chan=level_chan,
        code=code,
        decision_time=decision_time,
        include_market_context=include_market_context,
    )
    feature.update(macd_distance_feature(klus[pos]))
    feature.update(previous_first_bsp_feature(klus[pos], bi, previous_first_bsp))
    feature.update(third_bsp_zs_feature(klus, pos, bi, target_is_buy, level_chan=level_chan))
    return feature


def point_in_time_third_feature_builder(
    final_klus: List,
    pos: int,
    bi,
    target_is_buy: bool,
    sorted_bsp_list: List,
    parent_context=None,
    child_level_chan=None,
    *,
    level_chan=None,
    code: Optional[str] = None,
    decision_time: Optional[str] = None,
    include_market_context: bool = True,
) -> Dict[str, float]:
    return third_bi_feature(
        final_klus,
        pos,
        bi,
        target_is_buy,
        latest_previous_bsp(sorted_bsp_list, bi.idx),
        latest_previous_first_bsp(sorted_bsp_list, bi.idx, target_is_buy),
        parent_context,
        child_level_chan,
        level_chan=level_chan,
        code=code,
        decision_time=decision_time,
        include_market_context=include_market_context,
    )


def collect_confirmed_bi_samples_for_code(
    code: str,
    begin_time: str,
    end_time: Optional[str],
    target_is_buy: bool,
    label_mode: str = "point_in_time",
    decision_delay_bars: int = 0,
    label_task: str = "recognition",
    stability_bars: int = 16,
    stability_bis: int = 0,
    stability_days: int = 0,
    stability_window_mode: str = "any",
    include_market_context: bool = True,
    quality_horizon_bars: int = 24,
    take_profit: float = 0.05,
    stop_loss: float = 0.03,
    quality_mode: str = "fixed",
    benchmark_code: str = DEFAULT_BENCHMARK_CODE,
    tp_atr_mult: float = 3.5,
    sl_atr_mult: float = 2.1,
    quality_exec_mode: str = "same_close",
    quality_cost_drag: float = 0.0018,
    quality_gap_aware: bool = True,
) -> Tuple[str, List[SignalSample]]:
    def _builder(*args, **kwargs):
        kwargs["include_market_context"] = include_market_context
        return point_in_time_third_feature_builder(*args, **kwargs)

    if label_task == "quality":
        if label_mode != "point_in_time":
            raise ValueError("交易质量模型只支持 --label-mode point_in_time")
        return collect_bsp_quality_samples_for_code(
            code=code,
            begin_time=begin_time,
            end_time=end_time,
            target_is_buy=target_is_buy,
            target_bsp_types=set(TARGET_BSP_TYPES),
            build_chan_fn=build_third_chan,
            feature_builder=_builder,
            decision_delay_bars=decision_delay_bars,
            horizon_bars=quality_horizon_bars,
            take_profit=take_profit,
            stop_loss=stop_loss,
            quality_mode=quality_mode,
            benchmark_code=benchmark_code,
            tp_atr_mult=tp_atr_mult,
            sl_atr_mult=sl_atr_mult,
            exec_mode=quality_exec_mode,
            cost_drag=quality_cost_drag,
            gap_aware=quality_gap_aware,
        )
    if label_task == "stability":
        if label_mode != "point_in_time":
            raise ValueError("稳定性模型只支持 --label-mode point_in_time")
        return collect_bsp_stability_samples_for_code(
            code=code,
            begin_time=begin_time,
            end_time=end_time,
            target_is_buy=target_is_buy,
            target_bsp_types=set(TARGET_BSP_TYPES),
            dependency_bsp_types=set(DEPENDENCY_BSP_TYPES),
            build_chan_fn=build_third_chan,
            feature_builder=_builder,
            decision_delay_bars=decision_delay_bars,
            stability_bars=stability_bars,
            stability_bis=stability_bis,
            stability_days=stability_days,
            stability_window_mode=stability_window_mode,
        )
    if label_task != "recognition":
        raise ValueError(f"不支持的 label_task: {label_task}")
    if label_mode == "point_in_time":
        point_name = "buy_point" if target_is_buy else "sell_point"
        return collect_point_in_time_samples_for_code(
            code=code,
            begin_time=begin_time,
            end_time=end_time,
            target_is_buy=target_is_buy,
            target_bsp_types=set(TARGET_BSP_TYPES),
            build_chan_fn=build_third_chan,
            feature_builder=_builder,
            exit_reason_positive=f"correct_third_{point_name}",
            exit_reason_negative=f"not_third_{point_name}",
            decision_delay_bars=decision_delay_bars,
        )
    if label_mode != "final":
        raise ValueError(f"不支持的 label_mode: {label_mode}")

    parent_dates, parent_context_by_date = build_parent_level_context(code, begin_time, end_time)
    chan = build_third_chan(code, begin_time, end_time)
    for _ in chan.step_load():
        pass

    level_chan = chan[MODEL_LV_IDX]
    child_level_chan = chan[CHILD_LV_IDX]
    final_klus = list(level_chan.klu_iter())
    pos_by_idx = {int(klu.idx): pos for pos, klu in enumerate(final_klus)}
    sorted_bsp_list = level_chan.bs_point_lst.getSortedBspList()
    target_bsp_by_bi_idx = {
        int(bsp.bi.idx): bsp
        for bsp in sorted_bsp_list
        if target_bsp_type_hit(bsp, target_is_buy) and bool(bsp.bi.is_sure)
    }

    samples: List[SignalSample] = []
    for bi in level_chan.bi_list:
        if not bi.is_sure or not bi_matches_signal_side(bi, target_is_buy):
            continue

        entry_klu = bi.get_end_klu()
        pos = pos_by_idx.get(int(entry_klu.idx))
        if pos is None:
            continue
        bsp = target_bsp_by_bi_idx.get(int(bi.idx))
        previous_bsp = latest_previous_bsp(sorted_bsp_list, bi.idx)
        previous_first_bsp = latest_previous_first_bsp(sorted_bsp_list, bi.idx, target_is_buy)
        entry_date = ctime_to_date_str(entry_klu.time)
        parent_pos = bisect_left(parent_dates, entry_date) - 1
        parent_context = parent_context_by_date[parent_dates[parent_pos]] if parent_pos >= 0 else None

        sample = SignalSample(
            code=code,
            bsp_klu_idx=int(bsp.klu.idx) if bsp is not None else int(entry_klu.idx),
            open_klu_idx=int(entry_klu.idx),
            open_time=ctime_to_str(entry_klu.time),
            entry_price=float(entry_klu.close),
            feature=third_bi_feature(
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
                decision_time=ctime_to_str(entry_klu.time),
                include_market_context=include_market_context,
            ),
            label=1 if bsp is not None else 0,
            signal_time=ctime_to_str(entry_klu.time),
            decision_time=ctime_to_str(entry_klu.time),
            bi_begin_time=ctime_to_str(bi.get_begin_klu().time),
            bi_end_time=ctime_to_str(entry_klu.time),
            bi_direction="down" if bi.is_down() else "up",
            label_mode="final",
            label_source="final_structure",
        )
        point_name = "buy_point" if target_is_buy else "sell_point"
        sample.exit_reason = f"correct_third_{point_name}" if sample.label == 1 else f"not_third_{point_name}"
        samples.append(sample)

    return code, samples


def collect_confirmed_bi_samples(
    codes: List[str],
    begin_time: str,
    end_time: Optional[str],
    signal_workers: int,
    target_is_buy: bool,
    label_mode: str = "point_in_time",
    decision_delay_bars: int = 0,
    label_task: str = "recognition",
    stability_bars: int = 16,
    stability_bis: int = 0,
    stability_days: int = 0,
    stability_window_mode: str = "any",
    include_market_context: bool = True,
    quality_horizon_bars: int = 24,
    take_profit: float = 0.05,
    stop_loss: float = 0.03,
    quality_mode: str = "fixed",
    benchmark_code: str = DEFAULT_BENCHMARK_CODE,
    tp_atr_mult: float = 3.5,
    sl_atr_mult: float = 2.1,
    quality_exec_mode: str = "same_close",
    quality_cost_drag: float = 0.0018,
    quality_gap_aware: bool = True,
) -> List[SignalSample]:
    worker_count = resolve_signal_workers(signal_workers, len(codes))
    samples_by_code: Dict[str, List[SignalSample]] = {}
    bi_name = signal_side_bi_name(target_is_buy)

    if worker_count == 1:
        for code in codes:
            try:
                _, code_samples = collect_confirmed_bi_samples_for_code(
                    code,
                    begin_time,
                    end_time,
                    target_is_buy,
                    label_mode,
                    decision_delay_bars,
                    label_task,
                    stability_bars,
                    stability_bis,
                    stability_days,
                    stability_window_mode,
                    include_market_context,
                    quality_horizon_bars,
                    take_profit,
                    stop_loss,
                    quality_mode,
                    benchmark_code,
                    tp_atr_mult,
                    sl_atr_mult,
                    quality_exec_mode,
                    quality_cost_drag,
                    quality_gap_aware,
                )
                samples_by_code[code] = code_samples
                print(f"{code}: 确认{bi_name}样本 {len(code_samples)}")
            except Exception as err:
                print(f"{code}: 加载或样本生成失败，已跳过：{err}")
    else:
        print(f"并行生成确认笔样本: workers={worker_count}, codes={len(codes)}")
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            future_to_code = {
                executor.submit(
                    collect_confirmed_bi_samples_for_code,
                    code,
                    begin_time,
                    end_time,
                    target_is_buy,
                    label_mode,
                    decision_delay_bars,
                    label_task,
                    stability_bars,
                    stability_bis,
                    stability_days,
                    stability_window_mode,
                    include_market_context,
                    quality_horizon_bars,
                    take_profit,
                    stop_loss,
                    quality_mode,
                    benchmark_code,
                    tp_atr_mult,
                    sl_atr_mult,
                    quality_exec_mode,
                    quality_cost_drag,
                    quality_gap_aware,
                ): code
                for code in codes
            }
            for future in as_completed(future_to_code):
                code = future_to_code[future]
                try:
                    _, code_samples = future.result()
                    samples_by_code[code] = code_samples
                    print(f"{code}: 确认{bi_name}样本 {len(code_samples)}")
                except Exception as err:
                    print(f"{code}: 加载或样本生成失败，已跳过：{err}")

    samples: List[SignalSample] = []
    for code in codes:
        samples.extend(samples_by_code.get(code, []))
    return samples


def build_run_config(args, codes: List[str], split_info: Dict[str, str]) -> Dict:
    model_type = getattr(args, "model_type", "hgb")
    calibration = getattr(args, "calibration", "none")
    include_market_context = bool(getattr(args, "with_market_context", True))
    keep_pseudo_features = bool(getattr(args, "keep_pseudo_features", False))
    model_params = get_model_params(
        model_type=model_type,
        calibration=calibration,
        random_state=args.random_state,
    )
    target_is_buy = signal_side_is_buy(args.signal_side)
    if args.label_task == "quality":
        label_source = f"as_of_replay_triple_barrier_{getattr(args, 'quality_mode', 'fixed')}"
    elif args.label_task == "stability":
        label_source = "as_of_replay_stability"
    elif args.label_mode == "point_in_time":
        label_source = "as_of_replay"
    else:
        label_source = "final_structure"
    return {
        "begin_time": args.begin_time,
        "end_time": args.end_time,
        "signal_side": args.signal_side,
        "label_group": LABEL_GROUP,
        "label_task": args.label_task,
        "label_target": label_target_name(target_is_buy),
        "label_mode": args.label_mode,
        "label_source": label_source,
        "label_definition": label_definition_text(target_is_buy, args.label_mode, args.label_task),
        "label_decision_delay_bars": args.decision_delay_bars,
        "stability_bars": args.stability_bars,
        "stability_bis": args.stability_bis,
        "stability_days": args.stability_days,
        "stability_window_mode": args.stability_window_mode,
        "quality_horizon_bars": getattr(args, "quality_horizon_bars", 24),
        "quality_mode": getattr(args, "quality_mode", "fixed"),
        "quality_exec_mode": getattr(args, "quality_exec_mode", "same_close"),
        "quality_cost_drag": getattr(args, "quality_cost_drag", 0.0018),
        "quality_gap_aware": bool(getattr(args, "quality_gap_aware", True)),
        "quality_weight_mode": getattr(args, "quality_weight_mode", "pnl_mag"),
        "benchmark_code": getattr(args, "benchmark_code", DEFAULT_BENCHMARK_CODE),
        "tp_atr_mult": getattr(args, "tp_atr_mult", 3.5),
        "sl_atr_mult": getattr(args, "sl_atr_mult", 2.1),
        "take_profit": getattr(args, "take_profit", 0.05),
        "stop_loss": getattr(args, "stop_loss", 0.03),
        "with_market_context": include_market_context,
        "keep_pseudo_features": keep_pseudo_features,
        "target_bsp_types": sorted(TARGET_BSP_TYPES),
        "dependency_bsp_types": sorted(DEPENDENCY_BSP_TYPES),
        "main_bs_type": MAIN_BS_TYPE,
        "data_src": DATA_SRC.CACHE_DB.name,
        "model_kl_type": DB_KL_TYPE,
        "parent_kl_type": PARENT_DB_KL_TYPE,
        "child_kl_type": CHILD_DB_KL_TYPE,
        "split_mode": split_info["mode"],
        "split_time": split_info["split_time"],
        "train_ratio": args.train_ratio,
        "score_thresholds": [float(value) for value in args.score_thresholds.split(",") if value.strip()],
        "walk_forward": bool(args.walk_forward),
        "walk_forward_test_periods": parse_period_list(args.walk_forward_test_periods),
        "walk_forward_min_test_time": split_info["split_time"],
        "walk_forward_min_train_samples": args.walk_forward_min_train_samples,
        "walk_forward_min_test_samples": args.walk_forward_min_test_samples,
        "all_codes": bool(args.all),
        "industry": args.industry,
        "requested_code": args.code,
        "requested_codes": args.codes,
        "code_count": len(codes),
        "codes_sha256": codes_digest(codes),
        "signal_workers": args.signal_workers,
        "effective_signal_workers": resolve_signal_workers(args.signal_workers, len(codes)),
        "model": model_params,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="训练一个识别确认笔是否为三类买/卖点(3a/3b)的30M结构模型。")
    parser.add_argument("--code", default="sz.000001")
    parser.add_argument("--codes", default=None, help="逗号分隔的股票列表；传入后会覆盖 --code。")
    parser.add_argument("--all", action="store_true", help="从缓存数据库读取所有有30M数据的股票。")
    parser.add_argument("--industry", default=None, help="配合 --all，仅训练 stock_info 中指定行业的标的。")
    parser.add_argument("--signal-side", choices=["buy", "sell"], default="buy", help="训练三类买点还是三类卖点。")
    parser.add_argument("--split-time", default=None, help="测试集起始时间，例如 2026-03-01。")
    parser.add_argument("--begin-time", default="2015-01-01")
    parser.add_argument("--end-time", default=None)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--score-thresholds", default="0.55,0.60,0.65")
    parser.add_argument("--walk-forward", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--walk-forward-test-periods", default=None)
    parser.add_argument("--walk-forward-min-train-samples", type=int, default=100)
    parser.add_argument("--walk-forward-min-test-samples", type=int, default=50)
    parser.add_argument("--signal-workers", type=int, default=0)
    parser.add_argument("--label-task", choices=["recognition", "stability", "quality"], default="recognition")
    parser.add_argument("--label-mode", choices=["point_in_time", "final"], default="point_in_time")
    parser.add_argument("--decision-delay-bars", type=int, default=0)
    parser.add_argument("--stability-bars", type=int, default=16)
    parser.add_argument("--stability-bis", type=int, default=0)
    parser.add_argument("--stability-days", type=int, default=0)
    parser.add_argument("--stability-window-mode", choices=["any", "all"], default="any")
    parser.add_argument("--quality-horizon-bars", type=int, default=24)
    parser.add_argument("--quality-mode", choices=["fixed", "atr", "excess_atr"], default="fixed")
    parser.add_argument("--quality-exec-mode", choices=["same_close", "next_open"], default="same_close")
    parser.add_argument("--quality-cost-drag", type=float, default=0.0018)
    parser.add_argument("--quality-gap-aware", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quality-weight-mode", choices=["none", "pnl_mag"], default="pnl_mag")
    parser.add_argument("--benchmark-code", default=DEFAULT_BENCHMARK_CODE)
    parser.add_argument("--tp-atr-mult", type=float, default=3.5)
    parser.add_argument("--sl-atr-mult", type=float, default=2.1)
    parser.add_argument("--take-profit", type=float, default=0.05)
    parser.add_argument("--stop-loss", type=float, default=0.03)
    parser.add_argument("--model-type", choices=["hgb", "rf", "lgbm"], default="hgb")
    parser.add_argument("--calibration", choices=["none", "platt", "isotonic"], default="none")
    parser.add_argument("--with-market-context", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--keep-pseudo-features", action="store_true")
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    target_is_buy = signal_side_is_buy(args.signal_side)
    if args.label_task == "quality":
        default_output_dir = "Debug/model_output/strategy_demo10_quality_buy" if target_is_buy else "Debug/model_output/strategy_demo10_quality_sell"
    elif args.label_task == "stability":
        default_output_dir = "Debug/model_output/strategy_demo10_stability_buy" if target_is_buy else "Debug/model_output/strategy_demo10_stability_sell"
    else:
        default_output_dir = "Debug/model_output/strategy_demo10_buy" if target_is_buy else "Debug/model_output/strategy_demo10_sell"
    output_dir = Path(args.output_dir or default_output_dir)
    bi_name = signal_side_bi_name(target_is_buy)
    if args.decision_delay_bars < 0:
        raise ValueError("--decision-delay-bars 不能小于 0")
    if args.stability_bars < 0 or args.stability_bis < 0 or args.stability_days < 0:
        raise ValueError("--stability-bars/--stability-bis/--stability-days 不能小于 0")
    if args.label_task in {"stability", "quality"} and args.label_mode != "point_in_time":
        raise ValueError(f"--label-task {args.label_task} 只支持 --label-mode point_in_time")

    if args.all:
        codes = get_stock_list_from_cache(DB_KL_TYPE, industry=args.industry)
        if not codes:
            raise ValueError("缓存数据库中没有找到30M股票数据。")
        print(f"从缓存数据库读取股票数量: {len(codes)}")
    else:
        codes = parse_code_list(args.codes or args.code)

    samples = collect_confirmed_bi_samples(
        codes,
        args.begin_time,
        args.end_time,
        args.signal_workers,
        target_is_buy,
        args.label_mode,
        args.decision_delay_bars,
        args.label_task,
        args.stability_bars,
        args.stability_bis,
        args.stability_days,
        args.stability_window_mode,
        args.with_market_context,
        args.quality_horizon_bars,
        args.take_profit,
        args.stop_loss,
        args.quality_mode,
        args.benchmark_code,
        args.tp_atr_mult,
        args.sl_atr_mult,
        args.quality_exec_mode,
        args.quality_cost_drag,
        args.quality_gap_aware,
    )
    if not samples:
        raise ValueError(f"没有生成任何确认{bi_name}样本，请检查数据源连接、股票代码或时间范围。")
    if len(samples) < 20:
        raise ValueError(f"确认{bi_name}样本太少：{len(samples)}，请扩大时间范围。")

    train_samples, test_samples, split_info = split_by_time(samples, args.train_ratio, args.split_time)
    ensure_two_classes(train_samples, "训练集")
    ensure_two_classes(test_samples, "测试集")

    feature_meta = build_clean_feature_meta(
        train_samples,
        keep_pseudo_features=args.keep_pseudo_features,
    )
    score_thresholds = [float(value) for value in args.score_thresholds.split(",") if value.strip()]
    model, metrics, test_prob = train_correctness_model(
        train_samples,
        test_samples,
        feature_meta,
        args.random_state,
        score_thresholds,
        target_is_buy,
        args.label_mode,
        args.label_task,
        model_type=args.model_type,
        calibration=args.calibration,
        sample_weight_mode=args.quality_weight_mode,
    )
    run_config = build_run_config(args, codes, split_info)
    metrics.update({
        "kl_type": DB_KL_TYPE,
        "parent_kl_type": PARENT_DB_KL_TYPE,
        "child_kl_type": CHILD_DB_KL_TYPE,
        "label_group": LABEL_GROUP,
        "label_task": args.label_task,
        "label_mode": args.label_mode,
        "label_source": run_config["label_source"],
        "label_definition": label_definition_text(target_is_buy, args.label_mode, args.label_task),
        "label_decision_delay_bars": args.decision_delay_bars,
        "label_target_bsp_types": sorted(TARGET_BSP_TYPES),
        "stability_bars": args.stability_bars,
        "stability_bis": args.stability_bis,
        "stability_days": args.stability_days,
        "stability_window_mode": args.stability_window_mode,
        "quality_horizon_bars": args.quality_horizon_bars,
        "take_profit": args.take_profit,
        "stop_loss": args.stop_loss,
        "split_mode": split_info["mode"],
        "split_time": split_info["split_time"],
        "train_period": split_info["train_period"],
        "test_period": split_info["test_period"],
        "train_code_count": len({sample.code for sample in train_samples}),
        "test_code_count": len({sample.code for sample in test_samples}),
        "run_config": run_config,
    })
    if args.label_task == "stability":
        metrics["stability_summary"] = stability_summary(samples)
    if args.walk_forward:
        walk_forward_test_periods = parse_period_list(args.walk_forward_test_periods)
        if walk_forward_test_periods is None:
            walk_forward_test_periods = sorted({sample_period(sample) for sample in test_samples})
        metrics["walk_forward_metrics"] = run_walk_forward_validation(
            samples,
            walk_forward_test_periods,
            args.random_state,
            args.walk_forward_min_train_samples,
            args.walk_forward_min_test_samples,
            score_thresholds,
            target_is_buy,
            split_info["split_time"],
            args.label_mode,
            args.label_task,
            model_type=args.model_type,
            calibration=args.calibration,
            keep_pseudo_features=args.keep_pseudo_features,
            sample_weight_mode=args.quality_weight_mode,
        )

    x_test_eval = build_matrix(test_samples, feature_meta)
    y_test_eval = [int(sample.label) for sample in test_samples]
    feature_importance = compute_feature_importance(
        model,
        feature_meta,
        x_eval=x_test_eval,
        y_eval=y_test_eval,
        random_state=args.random_state,
    )
    feature_baseline = compute_feature_baseline(train_samples, feature_meta)
    score_by_key = {
        (sample.code, sample.open_klu_idx): float(score)
        for sample, score in zip(test_samples, test_prob)
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "model.pkl").open("wb") as fid:
        pickle.dump(model, fid)
    with (output_dir / "feature.meta.json").open("w", encoding="utf-8") as fid:
        json.dump(feature_meta, fid, ensure_ascii=False, indent=2)
    with (output_dir / "feature_baseline.json").open("w", encoding="utf-8") as fid:
        json.dump(feature_baseline, fid, ensure_ascii=False, indent=2)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as fid:
        json.dump(metrics, fid, ensure_ascii=False, indent=2)
    with (output_dir / "feature_importance.json").open("w", encoding="utf-8") as fid:
        json.dump(feature_importance, fid, ensure_ascii=False, indent=2)
    if args.label_task == "stability":
        with (output_dir / "stability_metrics.json").open("w", encoding="utf-8") as fid:
            json.dump(metrics, fid, ensure_ascii=False, indent=2)
        write_stability_samples_csv(output_dir / "stability_samples.csv", samples, score_by_key)
        write_stability_samples_csv(output_dir / "samples.csv", samples, score_by_key)
    else:
        write_samples_csv(output_dir / "samples.csv", samples, score_by_key)
    write_libsvm(output_dir / "samples.libsvm", samples, feature_meta)
    write_feature_importance(output_dir / "feature_importance.csv", feature_importance)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"模型文件: {output_dir / 'model.pkl'}")
