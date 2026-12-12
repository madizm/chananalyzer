"""Unified high-speed batch trainer for all ChanAnalyzer 30M BSP models.

Reuses a SINGLE `CChan.step_load()` pass per stock to simultaneously collect:
- stability buy & sell samples (16-bar retention)
- Triple-Barrier quality buy & sell samples (A-share T+1 aware, +5% / -3%, 24-bar horizon)

This cuts full-market (~5,300 stocks) retraining wall time by 3x-4x compared to
running separate scripts for each side/task, while producing 100% identical model
artifacts compatible with `web.stability_model_registry.StabilityModelRegistry`
and `Debug.scan_bsp_probability`.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Common.ModelUniverse import (
    EQUITY_UNIVERSE,
    MODEL_DIRECTORIES,
    QUALITY_MODEL_DIRECTORIES,
    TRACKED_INDEX_INDUSTRY,
    TRACKED_INDEX_UNIVERSE,
)
from Debug.bsp_liquidity_pool import (
    CausalLiquidityUniverse,
    filter_samples_by_causal_liquidity,
)
from Debug.bsp_market_context import DEFAULT_BENCHMARK_CODE, get_benchmark_bar_store
from Debug.bsp_model_core import (
    build_clean_feature_meta,
    compute_feature_baseline,
    compute_feature_importance,
    get_model_params,
)
from Debug.bsp_point_in_time_label import (
    PendingQualitySample,
    PendingStabilitySample,
    _call_feature_builder,
    _date_part,
    bi_direction_text,
    bsp_by_key,
    bsp_by_signal_identity,
    bsp_type_set,
    evaluate_quality_step,
    latest_confirmed_bi_idx,
    match_pending_bsp,
    resolve_quality_barriers,
    sample_key,
    signal_identity,
    target_bsp_by_key,
    type_text,
    window_closed,
)
from Debug.strategy_demo7 import (
    CHILD_DB_KL_TYPE,
    CHILD_LV_IDX,
    DB_KL_TYPE,
    MODEL_LV_IDX,
    PARENT_DB_KL_TYPE,
    SignalSample,
    build_chan as build_first_chan,
    build_matrix,
    build_parent_level_context,
    codes_digest,
    ctime_to_str,
    get_stock_list_from_cache,
    parse_code_list,
    pick_parent_context,
    sample_period,
    split_by_time,
    write_feature_importance,
    write_libsvm,
)
from Debug.strategy_demo8 import (
    TARGET_BSP_TYPES as FIRST_TARGET_TYPES,
    ensure_two_classes,
    label_definition_text as first_label_definition,
    label_target_name as first_label_target_name,
    point_in_time_feature_builder,
    run_walk_forward_validation as first_walk_forward,
    stability_summary,
    train_correctness_model as first_train_model,
    write_samples_csv,
    write_stability_samples_csv,
)
from Debug.strategy_demo9 import (
    FIRST_BSP_TYPES,
    MAIN_BS_TYPE as SECOND_MAIN_BS_TYPE,
    TARGET_BSP_TYPES as SECOND_TARGET_TYPES,
    build_second_chan,
    label_definition_text as second_label_definition,
    label_target_name as second_label_target_name,
    point_in_time_second_feature_builder,
    run_walk_forward_validation as second_walk_forward,
    train_correctness_model as second_train_model,
)
from Debug.strategy_demo10 import (
    DEPENDENCY_BSP_TYPES as THIRD_DEPENDENCY_TYPES,
    MAIN_BS_TYPE as THIRD_MAIN_BS_TYPE,
    TARGET_BSP_TYPES as THIRD_TARGET_TYPES,
    build_third_chan,
    label_definition_text as third_label_definition,
    label_target_name as third_label_target_name,
    point_in_time_third_feature_builder,
)


GROUP_SPECS = {
    "first": {
        "target_types": FIRST_TARGET_TYPES,
        "dependency_types": set(),
        "main_bs_type": "1,1p",
        "build_chan_fn": build_first_chan,
        "feature_builder": point_in_time_feature_builder,
        "train_fn": first_train_model,
        "wf_fn": first_walk_forward,
        "label_def_fn": first_label_definition,
        "label_target_fn": first_label_target_name,
    },
    "second": {
        "target_types": SECOND_TARGET_TYPES,
        "dependency_types": set(FIRST_BSP_TYPES),
        "main_bs_type": SECOND_MAIN_BS_TYPE,
        "build_chan_fn": build_second_chan,
        "feature_builder": point_in_time_second_feature_builder,
        "train_fn": second_train_model,
        "wf_fn": second_walk_forward,
        "label_def_fn": second_label_definition,
        "label_target_fn": second_label_target_name,
    },
    "third": {
        "target_types": THIRD_TARGET_TYPES,
        "dependency_types": set(THIRD_DEPENDENCY_TYPES),
        "main_bs_type": THIRD_MAIN_BS_TYPE,
        "build_chan_fn": build_third_chan,
        "feature_builder": point_in_time_third_feature_builder,
        "train_fn": first_train_model,
        "wf_fn": first_walk_forward,
        "label_def_fn": third_label_definition,
        "label_target_fn": third_label_target_name,
    },
}


def resolve_output_dir_name(universe: str, group: str, label_task: str, signal_side: str) -> str:
    table = MODEL_DIRECTORIES if label_task == "stability" else QUALITY_MODEL_DIRECTORIES
    try:
        return table[universe][(group, signal_side)]
    except KeyError as exc:
        raise ValueError(f"不支持的 universe/group/task/side: {universe}/{group}/{label_task}/{signal_side}") from exc


def resolve_groups(group_arg: str) -> List[str]:
    norm = str(group_arg or "").strip().lower()
    if norm == "all":
        return ["first", "second", "third"]
    if norm == "both":
        return ["first", "second"]
    parts = [p.strip() for p in norm.split(",") if p.strip()]
    for p in parts:
        if p not in GROUP_SPECS:
            raise ValueError(f"不支持的 --group: {p}，可选 first, second, third, both, all")
    if not parts:
        raise ValueError("--group 不能为空")
    return list(dict.fromkeys(parts))


def resolve_effective_barriers(universe: str, take_profit: Optional[float], stop_loss: Optional[float]) -> Tuple[float, float]:
    default_tp = 0.025 if universe == TRACKED_INDEX_UNIVERSE else 0.05
    default_sl = 0.015 if universe == TRACKED_INDEX_UNIVERSE else 0.03
    return (
        float(take_profit) if take_profit is not None else default_tp,
        float(stop_loss) if stop_loss is not None else default_sl,
    )


def resolve_effective_quality_exec_mode(group: str, requested_mode: str) -> str:
    """Resolve `auto` execution mode: `next_open` for 1st BSP, `same_close` for 2nd/3rd."""
    if requested_mode == "auto":
        return "next_open" if group == "first" else "same_close"
    if requested_mode not in {"same_close", "next_open"}:
        raise ValueError(f"不支持的 quality_exec_mode: {requested_mode}")
    return requested_mode


def _fast_industry_codes(kl_type: str, industry: str, db_path: Path = ROOT_DIR / "chan.db") -> List[str]:
    import sqlite3

    if not db_path.exists():
        return []
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT s.code
            FROM stock_info AS s
            WHERE s.industry = ?
              AND EXISTS (
                  SELECT 1 FROM kline_data AS k
                  WHERE k.code = s.code AND k.kl_type = ?
              )
            ORDER BY s.code
            """,
            (industry, kl_type),
        ).fetchall()
    return [str(r[0]) for r in rows]


def _collect_four_tasks_for_code(
    code: str,
    group: str,
    begin_time: str,
    end_time: Optional[str],
    stability_bars: int,
    quality_horizon_bars: int,
    take_profit: float,
    stop_loss: float,
    include_market_context: bool,
    quality_mode: str = "fixed",
    benchmark_code: str = DEFAULT_BENCHMARK_CODE,
    tp_atr_mult: float = 3.5,
    sl_atr_mult: float = 2.1,
    quality_exec_mode: str = "same_close",
    quality_cost_drag: float = 0.0018,
    quality_gap_aware: bool = True,
) -> Tuple[str, Dict[Tuple[str, str], List[SignalSample]], Optional[str]]:
    """Single step_load pass collecting (task, side) samples for one stock."""
    buckets: Dict[Tuple[str, str], List[SignalSample]] = {
        ("stability", "buy"): [],
        ("stability", "sell"): [],
        ("quality", "buy"): [],
        ("quality", "sell"): [],
    }
    try:
        spec = GROUP_SPECS[group]
        target_bsp_types: Set[str] = set(spec["target_types"])
        build_chan_fn = spec["build_chan_fn"]
        raw_builder = spec["feature_builder"]

        def _builder(*args, **kwargs):
            kwargs["include_market_context"] = include_market_context
            return raw_builder(*args, **kwargs)

        benchmark_store = get_benchmark_bar_store(benchmark_code) if benchmark_code else None
        parent_dates, parent_context_by_date = build_parent_level_context(code, begin_time, end_time)
        chan = build_chan_fn(code, begin_time, end_time)

        seen_stab: Dict[str, set] = {"buy": set(), "sell": set()}
        seen_qual: Dict[str, set] = {"buy": set(), "sell": set()}
        pending_stab: Dict[str, Dict[Tuple, PendingStabilitySample]] = {"buy": {}, "sell": {}}
        pending_qual: Dict[str, Dict[Tuple, PendingQualitySample]] = {"buy": {}, "sell": {}}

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

            pos_by_idx = {int(klu.idx): pos for pos, klu in enumerate(final_klus)}
            sorted_bsp_list = level_chan.bs_point_lst.getSortedBspList()
            latest_bi_idx = latest_confirmed_bi_idx(level_chan)

            is_flat_limit_bar = (
                abs(bar_high - bar_low) <= 1e-8
                and len(final_klus) >= 2
                and abs(bar_close - float(final_klus[-2].close)) / max(float(final_klus[-2].close), 1e-7) >= 0.095
            )

            for signal_side, target_is_buy in (("buy", True), ("sell", False)):
                # --- A. Close pending stability windows ---
                cur_bsp_by_key = bsp_by_key(
                    code=code,
                    signal_side=signal_side,
                    sorted_bsp_list=sorted_bsp_list,
                    target_is_buy=target_is_buy,
                )
                cur_bsp_by_id = bsp_by_signal_identity(
                    code=code,
                    signal_side=signal_side,
                    sorted_bsp_list=sorted_bsp_list,
                    target_is_buy=target_is_buy,
                )
                closed_stab = []
                for pkey, pending in pending_stab[signal_side].items():
                    matched_bsp, match_level, unstable_reason = match_pending_bsp(
                        pending, cur_bsp_by_key, cur_bsp_by_id, target_bsp_types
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
                        stability_bis=0,
                        stability_days=0,
                        stability_window_mode="any",
                    )
                    if not is_closed:
                        continue
                    sample = pending.sample
                    sample.label = 1 if unstable_reason is None else 0
                    sample.exit_reason = "stable_bsp" if sample.label == 1 else f"unstable_{unstable_reason}"
                    setattr(sample, "stability_label", sample.label)
                    setattr(sample, "stability_bars", stability_bars)
                    setattr(sample, "stability_bis", 0)
                    setattr(sample, "stability_days", 0)
                    setattr(sample, "stability_window_mode", "any")
                    setattr(sample, "window_close_time", decision_time)
                    setattr(sample, "window_close_reason", close_reason)
                    setattr(sample, "last_match_time", pending.last_match_time)
                    setattr(sample, "last_match_bi_begin_time", pending.last_match_bi_begin_time)
                    setattr(sample, "last_match_bi_end_time", pending.last_match_bi_end_time)
                    setattr(sample, "last_match_bsp_types", pending.last_match_bsp_types)
                    setattr(sample, "match_level", pending.match_level)
                    setattr(sample, "unstable_reason", unstable_reason)
                    buckets[("stability", signal_side)].append(sample)
                    closed_stab.append(pkey)
                for pkey in closed_stab:
                    pending_stab[signal_side].pop(pkey, None)

                # --- B. Close pending quality Triple-Barrier windows ---
                closed_qual = []
                for pkey, pending in pending_qual[signal_side].items():
                    outcome = evaluate_quality_step(
                        pending=pending,
                        bar_open=bar_open,
                        bar_high=bar_high,
                        bar_low=bar_low,
                        bar_close=bar_close,
                        prev_bar_close=prev_bar_close,
                        current_date=current_date,
                        decision_klu_idx=decision_klu_idx,
                        horizon_bars=quality_horizon_bars,
                        enforce_t1=True,
                        quality_mode=quality_mode,
                        benchmark_close=bench_close,
                    )
                    if outcome is None:
                        continue
                    closed_qual.append(pkey)
                    if outcome.get("drop"):
                        continue
                    sample = pending.sample
                    sample.label = int(outcome["label"])
                    sample.realized_return = float(outcome["realized_return"])
                    sample.forward_return = float(outcome["forward_return"])
                    sample.max_gain = float(outcome["max_gain"])
                    sample.max_drawdown = float(outcome["max_drawdown"])
                    sample.exit_reason = str(outcome["exit_reason"])
                    setattr(sample, "quality_mode", quality_mode)
                    setattr(sample, "excess_return", float(outcome["excess_return"]))
                    setattr(sample, "r_multiple", float(outcome["r_multiple"]))
                    setattr(sample, "eff_take_profit", float(outcome["eff_take_profit"]))
                    setattr(sample, "eff_stop_loss", float(outcome["eff_stop_loss"]))
                    setattr(sample, "window_close_time", decision_time)
                    setattr(sample, "window_close_reason", str(outcome["exit_reason"]))
                    setattr(sample, "horizon_bars", quality_horizon_bars)
                    setattr(sample, "take_profit", float(outcome["eff_take_profit"]))
                    setattr(sample, "stop_loss", float(outcome["eff_stop_loss"]))
                    buckets[("quality", signal_side)].append(sample)
                for pkey in closed_qual:
                    pending_qual[signal_side].pop(pkey, None)

                # --- C. Register newly visible confirmed target BSPs (feature built ONCE per bi!) ---
                cur_target = target_bsp_by_key(
                    code=code,
                    signal_side=signal_side,
                    sorted_bsp_list=sorted_bsp_list,
                    target_is_buy=target_is_buy,
                    target_bsp_types=target_bsp_types,
                )
                if not cur_target:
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

                    key = sample_key(code, signal_side, bi)
                    need_stab = key not in seen_stab[signal_side]
                    need_qual = (key not in seen_qual[signal_side]) and (not is_flat_limit_bar) and (bar_close > 0)
                    if not need_stab and not need_qual:
                        continue

                    bsp = cur_target.get(key)
                    if bsp is None:
                        continue
                    entry_klu = bi.get_end_klu()
                    entry_klu_idx = int(entry_klu.idx)
                    pos = pos_by_idx.get(entry_klu_idx)
                    if pos is None:
                        continue

                    feature = _call_feature_builder(
                        _builder,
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

                    bi_begin_str = ctime_to_str(bi.get_begin_klu().time)
                    bi_end_str = ctime_to_str(entry_klu.time)
                    bi_dir = bi_direction_text(bi)
                    bsp_types_str = type_text(bsp_type_set(bsp))

                    if need_stab:
                        s_sample = SignalSample(
                            code=code,
                            bsp_klu_idx=int(bsp.klu.idx),
                            open_klu_idx=entry_klu_idx,
                            open_time=decision_time,
                            entry_price=float(entry_klu.close),
                            feature=feature,
                            label=None,
                            signal_time=bi_end_str,
                            decision_time=decision_time,
                            bi_begin_time=bi_begin_str,
                            bi_end_time=bi_end_str,
                            bi_direction=bi_dir,
                            label_mode="point_in_time_stability",
                            label_source="as_of_replay_stability",
                        )
                        setattr(s_sample, "first_seen_bsp_types", bsp_types_str)
                        setattr(s_sample, "first_seen_bsp_side", signal_side)
                        setattr(s_sample, "label_task", "bsp_stability")
                        pending_stab[signal_side][key] = PendingStabilitySample(
                            sample=s_sample,
                            sample_key=key,
                            signal_identity=signal_identity(code, signal_side, bi),
                            first_seen_klu_idx=decision_klu_idx,
                            first_seen_bi_idx=int(bi.idx),
                            first_seen_bsp_types=bsp_type_set(bsp),
                            last_match_time=decision_time,
                            last_match_bi_begin_time=bi_begin_str,
                            last_match_bi_end_time=bi_end_str,
                            last_match_bsp_types=bsp_types_str,
                        )
                        seen_stab[signal_side].add(key)

                    if need_qual:
                        q_sample = SignalSample(
                            code=code,
                            bsp_klu_idx=int(bsp.klu.idx),
                            open_klu_idx=decision_klu_idx,
                            open_time=decision_time,
                            entry_price=bar_close,
                            feature=feature,
                            label=None,
                            signal_time=bi_end_str,
                            decision_time=decision_time,
                            bi_begin_time=bi_begin_str,
                            bi_end_time=bi_end_str,
                            bi_direction=bi_dir,
                            label_mode="point_in_time_quality",
                            label_source=f"as_of_replay_triple_barrier_{quality_mode}",
                        )
                        setattr(q_sample, "first_seen_bsp_types", bsp_types_str)
                        setattr(q_sample, "first_seen_bsp_side", signal_side)
                        setattr(q_sample, "label_task", "bsp_quality")
                        pending_qual[signal_side][key] = PendingQualitySample(
                            sample=q_sample,
                            sample_key=key,
                            decision_klu_idx=decision_klu_idx,
                            decision_date=current_date,
                            entry_price=bar_close,
                            target_is_buy=target_is_buy,
                            eff_take_profit=eff_tp,
                            eff_stop_loss=eff_sl,
                            benchmark_entry_price=bench_close,
                            exec_mode=quality_exec_mode,
                            entry_pending=(quality_exec_mode == "next_open"),
                            entry_date=current_date if quality_exec_mode == "same_close" else None,
                            entry_klu_idx=decision_klu_idx if quality_exec_mode == "same_close" else None,
                            cost_drag=float(quality_cost_drag),
                            gap_aware=bool(quality_gap_aware),
                        )
                        seen_qual[signal_side].add(key)

        return code, buckets, None
    except Exception as exc:
        return code, buckets, str(exc)


def _train_and_save(
    *,
    group: str,
    label_task: str,
    signal_side: str,
    samples: List[SignalSample],
    codes: List[str],
    args,
    output_dir: Path,
) -> Dict:
    target_is_buy = signal_side == "buy"
    train_samples, test_samples, split_info = split_by_time(samples, args.train_ratio, args.split_time)
    ensure_two_classes(train_samples, f"{group}/{label_task}/{signal_side} 训练集")
    ensure_two_classes(test_samples, f"{group}/{label_task}/{signal_side} 测试集")

    feature_meta = build_clean_feature_meta(train_samples, keep_pseudo_features=False)
    score_thresholds = [float(x) for x in args.score_thresholds.split(",") if x.strip()]

    spec = GROUP_SPECS[group]
    train_fn = spec["train_fn"]
    wf_fn = spec["wf_fn"]
    label_def_fn = spec["label_def_fn"]
    label_target_fn = spec["label_target_fn"]
    target_types = sorted(spec["target_types"])

    eff_weight_mode = args.quality_weight_mode if label_task == "quality" else "none"
    eff_exec_mode = resolve_effective_quality_exec_mode(group, args.quality_exec_mode)

    model, metrics, test_prob = train_fn(
        train_samples,
        test_samples,
        feature_meta,
        args.random_state,
        score_thresholds,
        target_is_buy,
        "point_in_time",
        label_task,
        model_type=args.model_type,
        calibration=args.calibration,
        sample_weight_mode=eff_weight_mode,
    )

    label_source = (
        "as_of_replay_stability"
        if label_task == "stability"
        else f"as_of_replay_triple_barrier_{args.quality_mode}"
    )
    run_config = {
        "begin_time": args.begin_time,
        "end_time": args.end_time,
        "signal_side": signal_side,
        "label_group": group,
        "label_task": label_task,
        "label_target": label_target_fn(target_is_buy),
        "label_mode": "point_in_time",
        "label_source": label_source,
        "label_definition": label_def_fn(target_is_buy, "point_in_time", label_task),
        "label_decision_delay_bars": 0,
        "stability_bars": args.stability_bars,
        "stability_bis": 0,
        "stability_days": 0,
        "stability_window_mode": "any",
        "quality_horizon_bars": args.quality_horizon_bars,
        "quality_mode": args.quality_mode,
        "quality_exec_mode": eff_exec_mode,
        "quality_cost_drag": args.quality_cost_drag,
        "quality_gap_aware": bool(args.quality_gap_aware),
        "quality_weight_mode": eff_weight_mode,
        "liquidity_top_n": getattr(args, "liquidity_top_n", None),
        "liquidity_lookback_days": int(getattr(args, "liquidity_lookback_days", 20)),
        "benchmark_code": args.benchmark_code,
        "tp_atr_mult": args.tp_atr_mult,
        "sl_atr_mult": args.sl_atr_mult,
        "take_profit": args.take_profit,
        "stop_loss": args.stop_loss,
        "with_market_context": args.with_market_context,
        "keep_pseudo_features": False,
        "target_bsp_types": target_types,
        "main_bs_type": spec["main_bs_type"],
        "universe": args.universe,
        "data_src": "CACHE_DB",
        "model_kl_type": DB_KL_TYPE,
        "parent_kl_type": PARENT_DB_KL_TYPE,
        "child_kl_type": CHILD_DB_KL_TYPE,
        "split_mode": split_info["mode"],
        "split_time": split_info["split_time"],
        "train_ratio": args.train_ratio,
        "score_thresholds": score_thresholds,
        "walk_forward": bool(args.walk_forward),
        "all_codes": bool(args.all),
        "industry": args.industry,
        "code_count": len(codes),
        "codes_sha256": codes_digest(codes),
        "model": get_model_params(args.model_type, args.calibration, args.random_state),
    }
    if spec["dependency_types"]:
        run_config["dependency_bsp_types"] = sorted(spec["dependency_types"])

    metrics.update(
        {
            "kl_type": DB_KL_TYPE,
            "parent_kl_type": PARENT_DB_KL_TYPE,
            "child_kl_type": CHILD_DB_KL_TYPE,
            "label_task": label_task,
            "label_mode": "point_in_time",
            "label_source": label_source,
            "label_decision_delay_bars": 0,
            "label_target_bsp_types": target_types,
            "stability_bars": args.stability_bars,
            "stability_bis": 0,
            "stability_days": 0,
            "stability_window_mode": "any",
            "quality_horizon_bars": args.quality_horizon_bars,
            "take_profit": args.take_profit,
            "stop_loss": args.stop_loss,
            "split_mode": split_info["mode"],
            "split_time": split_info["split_time"],
            "train_period": split_info["train_period"],
            "test_period": split_info["test_period"],
            "train_code_count": len({s.code for s in train_samples}),
            "test_code_count": len({s.code for s in test_samples}),
            "run_config": run_config,
        }
    )
    if label_task == "stability":
        metrics["stability_summary"] = stability_summary(samples)

    if args.walk_forward:
        wf_periods = sorted({sample_period(s) for s in test_samples})
        metrics["walk_forward_metrics"] = wf_fn(
            samples,
            wf_periods,
            args.random_state,
            100,
            50,
            score_thresholds,
            target_is_buy,
            split_info["split_time"],
            "point_in_time",
            label_task,
            model_type=args.model_type,
            calibration=args.calibration,
            keep_pseudo_features=False,
            sample_weight_mode=eff_weight_mode,
        )

    x_test_eval = build_matrix(test_samples, feature_meta)
    y_test_eval = [int(s.label) for s in test_samples]
    feature_importance = compute_feature_importance(
        model, feature_meta, x_eval=x_test_eval, y_eval=y_test_eval, random_state=args.random_state
    )
    feature_baseline = compute_feature_baseline(train_samples, feature_meta)
    score_by_key = {(s.code, s.open_klu_idx): float(p) for s, p in zip(test_samples, test_prob)}

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "model.pkl").open("wb") as fid:
        pickle.dump(model, fid)
    (output_dir / "feature.meta.json").write_text(
        json.dumps(feature_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "feature_baseline.json").write_text(
        json.dumps(feature_baseline, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "feature_importance.json").write_text(
        json.dumps(feature_importance, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if label_task == "stability":
        (output_dir / "stability_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        write_stability_samples_csv(output_dir / "stability_samples.csv", samples, score_by_key)
        write_stability_samples_csv(output_dir / "samples.csv", samples, score_by_key)
    else:
        write_samples_csv(output_dir / "samples.csv", samples, score_by_key)
    write_libsvm(output_dir / "samples.libsvm", samples, feature_meta)
    write_feature_importance(output_dir / "feature_importance.csv", feature_importance)
    return metrics


def run_group(group: str, codes: List[str], args) -> List[Dict]:
    base_out = Path(args.output_root)
    workers = args.workers if args.workers > 0 else max(1, min((os.cpu_count() or 4) - 2, 10))
    eff_exec_mode = resolve_effective_quality_exec_mode(group, args.quality_exec_mode)
    total = len(codes)
    print(
        f"\n[{group.upper()}] 开始单次 step_load 采样: codes={total}, workers={workers}, "
        f"quality_exec={eff_exec_mode}, cost={args.quality_cost_drag:.4f}, "
        f"gap_aware={args.quality_gap_aware}, weight={args.quality_weight_mode}",
        flush=True,
    )
    t0 = time.time()

    all_buckets: Dict[Tuple[str, str], List[SignalSample]] = {
        ("stability", "buy"): [],
        ("stability", "sell"): [],
        ("quality", "buy"): [],
        ("quality", "sell"): [],
    }
    per_code: Dict[str, Dict[Tuple[str, str], List[SignalSample]]] = {}
    done = 0
    errors = 0

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _collect_four_tasks_for_code,
                code,
                group,
                args.begin_time,
                args.end_time,
                args.stability_bars,
                args.quality_horizon_bars,
                args.take_profit,
                args.stop_loss,
                args.with_market_context,
                args.quality_mode,
                args.benchmark_code,
                args.tp_atr_mult,
                args.sl_atr_mult,
                eff_exec_mode,
                args.quality_cost_drag,
                args.quality_gap_aware,
            ): code
            for code in codes
        }
        for future in as_completed(futures):
            code, buckets, err = future.result()
            done += 1
            if err:
                errors += 1
            else:
                per_code[code] = buckets
            if done % 200 == 0 or done == total:
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-3)
                eta_min = (total - done) / max(rate, 1e-3) / 60.0
                print(
                    f"[{group.upper()}] 进度 {done}/{total} ({done / total:.1%}) | "
                    f"速率 {rate:.2f} 股/s | 已用 {elapsed / 60:.1f}m | 预计剩余 {eta_min:.1f}m | 异常 {errors}",
                    flush=True,
                )

    for code in codes:
        b = per_code.get(code)
        if not b:
            continue
        for key in all_buckets:
            all_buckets[key].extend(b[key])

    liquidity_top_n = getattr(args, "liquidity_top_n", None)
    liquidity_lookback_days = int(getattr(args, "liquidity_lookback_days", 20))
    liq_universe = None
    if liquidity_top_n is not None and int(liquidity_top_n) > 0:
        all_dates = {
            str(getattr(s, "decision_time", None) or getattr(s, "open_time", ""))[:10]
            for bucket in all_buckets.values()
            for s in bucket
        }
        liq_universe = CausalLiquidityUniverse.from_db(
            all_dates,
            lookback_days=liquidity_lookback_days,
        )
        print(
            f"[{group.upper()}] 启用因果 T-1 流动性池过滤: Top{liquidity_top_n} "
            f"(lookback={liquidity_lookback_days}D, dates={len(all_dates)})",
            flush=True,
        )

    tasks_arg = str(getattr(args, "tasks", "both") or "both").strip().lower()
    target_tasks = ("stability", "quality") if tasks_arg == "both" else tuple(
        t.strip() for t in tasks_arg.split(",") if t.strip() in {"stability", "quality"}
    )

    summaries = []
    for label_task in target_tasks:
        for signal_side in ("buy", "sell"):
            samples = all_buckets[(label_task, signal_side)]
            if liq_universe is not None and liquidity_top_n is not None and int(liquidity_top_n) > 0:
                raw_cnt = len(samples)
                samples = filter_samples_by_causal_liquidity(samples, liq_universe, int(liquidity_top_n))
                print(
                    f"[{group.upper()}] {label_task}/{signal_side} 因果Top{liquidity_top_n}过滤: "
                    f"{raw_cnt} -> {len(samples)} 样本",
                    flush=True,
                )
            model_dir_name = resolve_output_dir_name(args.universe, group, label_task, signal_side)
            out_dir = base_out / model_dir_name
            print(
                f"[{group.upper()}] 训练 {model_dir_name} (样本={len(samples)})...",
                flush=True,
            )
            t_train = time.time()
            try:
                metrics = _train_and_save(
                    group=group,
                    label_task=label_task,
                    signal_side=signal_side,
                    samples=samples,
                    codes=codes,
                    args=args,
                    output_dir=out_dir,
                )
                top5 = next((b for b in metrics["score_buckets"] if b["top_pct"] == 0.05), {})
                top20 = next((b for b in metrics["score_buckets"] if b["top_pct"] == 0.20), {})
                summary = {
                    "model": model_dir_name,
                    "train_samples": metrics["train_samples"],
                    "purged": metrics.get("purged_train_samples", 0),
                    "test_samples": metrics["test_samples"],
                    "features": metrics["feature_count"],
                    "auc": round(metrics["test_auc"] or 0.0, 4),
                    "cs_auc": round(metrics["test_daily_cs_auc"], 4)
                    if metrics.get("test_daily_cs_auc") is not None
                    else None,
                    "ap": round(metrics["test_average_precision"] or 0.0, 4),
                    "brier": round(metrics["test_brier_score"] or 0.0, 4),
                    "ece": round(metrics["test_ece"] or 0.0, 4),
                    "top5_hit": round(top5.get("hit_rate") or 0.0, 4),
                    "top20_hit": round(top20.get("hit_rate") or 0.0, 4),
                    "top5_ret": round(top5.get("avg_realized_return"), 4)
                    if top5.get("avg_realized_return") is not None
                    else None,
                    "top5_excess": round(top5.get("avg_excess_return"), 4)
                    if top5.get("avg_excess_return") is not None
                    else None,
                    "top5_r": round(top5.get("avg_r_multiple"), 3)
                    if top5.get("avg_r_multiple") is not None
                    else None,
                    "train_sec": round(time.time() - t_train, 1),
                }
                print(f"  -> DONE: {json.dumps(summary, ensure_ascii=False)}", flush=True)
                summaries.append(summary)
            except Exception as exc:
                print(f"  -> FAILED {model_dir_name}: {exc}", flush=True)
                summaries.append({"model": model_dir_name, "error": str(exc)})
    return summaries


def parse_args():
    parser = argparse.ArgumentParser(description="批量高速重训全部 30M 缠论稳定性 + 盈利质量模型（支持一/二/三类与个股/指数）。")
    parser.add_argument("--group", default="both", help="训练组：first、second、third、both(一+二类)、all(一+二+三类) 或逗号分隔。")
    parser.add_argument("--universe", choices=[EQUITY_UNIVERSE, TRACKED_INDEX_UNIVERSE], default=EQUITY_UNIVERSE, help="标的范围：equity(个股) / tracked_index(ETF追踪的指数)。")
    parser.add_argument("--all", action="store_true", help="使用 chan.db 中全部目标 30M 标的。")
    parser.add_argument("--codes", default=None, help="逗号分隔测试股票/指数列表。")
    parser.add_argument("--industry", default=None)
    parser.add_argument("--begin-time", default="2015-01-01")
    parser.add_argument("--end-time", default=None)
    parser.add_argument("--split-time", default=None)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--score-thresholds", default="0.55,0.60,0.65")
    parser.add_argument("--stability-bars", type=int, default=16)
    parser.add_argument("--quality-horizon-bars", type=int, default=24)
    parser.add_argument("--quality-mode", choices=["fixed", "atr", "excess_atr"], default="fixed")
    parser.add_argument("--quality-exec-mode", choices=["auto", "same_close", "next_open"], default="auto", help="auto=一买next_open、二三买same_close。")
    parser.add_argument("--quality-cost-drag", type=float, default=0.0018)
    parser.add_argument("--quality-gap-aware", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quality-weight-mode", choices=["none", "pnl_mag"], default="pnl_mag")
    parser.add_argument("--benchmark-code", default=DEFAULT_BENCHMARK_CODE)
    parser.add_argument("--tp-atr-mult", type=float, default=3.5)
    parser.add_argument("--sl-atr-mult", type=float, default=2.1)
    parser.add_argument("--take-profit", type=float, default=None, help="默认 equity=0.05, tracked_index=0.025。")
    parser.add_argument("--stop-loss", type=float, default=None, help="默认 equity=0.03, tracked_index=0.015。")
    parser.add_argument("--model-type", choices=["hgb", "rf", "lgbm"], default="hgb")
    parser.add_argument("--calibration", choices=["none", "platt", "isotonic"], default="none")
    parser.add_argument("--with-market-context", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--walk-forward", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tasks", default="both", help="训练任务：both(默认)、stability、quality。")
    parser.add_argument("--liquidity-top-n", type=int, default=None, help="可选：仅用因果T-1流动性TopN大盘池样本训练（如 800 或 300）。")
    parser.add_argument("--liquidity-lookback-days", type=int, default=20, help="因果T-1流动性均额回看交易日数，默认 20。")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-root", default="Debug/model_output")
    return parser.parse_args()


def main():
    args = parse_args()
    args.take_profit, args.stop_loss = resolve_effective_barriers(
        args.universe, args.take_profit, args.stop_loss
    )
    if args.universe == TRACKED_INDEX_UNIVERSE and not args.industry:
        args.industry = TRACKED_INDEX_INDUSTRY

    if args.all:
        if args.industry:
            codes = _fast_industry_codes(DB_KL_TYPE, args.industry)
        else:
            codes = get_stock_list_from_cache(DB_KL_TYPE, industry=args.industry)
    elif args.codes:
        codes = parse_code_list(args.codes)
    else:
        raise ValueError("请传入 --all 或 --codes")
    print(
        f"目标标的数: {len(codes)} | universe={args.universe} | model_type={args.model_type} "
        f"| calibration={args.calibration} | quality_mode={args.quality_mode} "
        f"| tp={args.take_profit:.3f} sl={args.stop_loss:.3f}",
        flush=True,
    )

    groups = resolve_groups(args.group)
    all_summaries = []
    for grp in groups:
        all_summaries.extend(run_group(grp, codes, args))

    print("\n=== 全部训练汇总 ===", flush=True)
    print(json.dumps(all_summaries, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
