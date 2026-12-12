from __future__ import annotations

import argparse
import csv
import json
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
from Common.CEnum import AUTYPE, DATA_SRC
from Debug.strategy_demo7 import (
    CHILD_DB_KL_TYPE,
    CHILD_KL_TYPE,
    CHILD_LV_IDX,
    DB_KL_TYPE,
    MODEL_KL_TYPE,
    MODEL_LV_IDX,
    MODEL_PARAMS,
    PARENT_DB_KL_TYPE,
    SignalSample,
    build_feature_meta,
    build_matrix,
    build_parent_level_context,
    codes_digest,
    ctime_to_date_str,
    ctime_to_str,
    get_feature_importance,
    get_stock_list_from_cache,
    make_chan_config,
    metric_or_none,
    normalize_period,
    parse_code_list,
    parse_period_list,
    period_end_time_exclusive,
    safe_div,
    sample_period,
    split_by_time,
    walk_forward_period_start,
    write_feature_importance,
    write_libsvm,
)
from Debug.bsp_point_in_time_label import (
    collect_bsp_quality_samples_for_code,
    collect_bsp_stability_samples_for_code,
    collect_point_in_time_samples_for_code,
)
from Debug.bsp_market_context import DEFAULT_BENCHMARK_CODE
from Debug.bsp_model_core import (
    build_bsp_estimator,
    build_clean_feature_meta,
    compute_daily_cs_auc,
    compute_feature_baseline,
    compute_feature_importance,
    compute_quality_sample_weights,
    expected_calibration_error,
    fit_estimator_with_weights,
    get_model_params,
    purge_overlapping_train_samples,
    safe_brier_score,
)
from Debug.strategy_demo8 import (
    bi_matches_signal_side,
    confirmed_bi_feature,
    ensure_two_classes,
    latest_previous_bsp,
    resolve_signal_workers,
    signal_side_bi_name,
    signal_side_is_buy,
    signal_side_point_name,
    stability_summary,
    summarize_score_buckets,
    summarize_score_thresholds,
    summarize_time_period_metrics,
    write_samples_csv,
    write_stability_samples_csv,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


TARGET_BSP_TYPES = {"2", "2s"}
FIRST_BSP_TYPES = {"1", "1p"}
MAIN_BS_TYPE = "1,1p,2,2s"
LABEL_GROUP = "second"


def label_target_name(target_is_buy: bool) -> str:
    return "confirmed_bi_is_target_second_buy_point" if target_is_buy else "confirmed_bi_is_target_second_sell_point"


def label_definition_text(target_is_buy: bool, label_mode: str = "point_in_time", label_task: str = "recognition") -> str:
    bi_name = signal_side_bi_name(target_is_buy)
    point_name = signal_side_point_name(target_is_buy)
    if label_task == "quality":
        return f"1 表示 decision_time 当时已出现的二类{point_name}(2/2s)在观察窗口内先触达止盈而非止损（买点遵循A股T+1），0 表示触达止损或超时未达标。"
    if label_task == "stability":
        return f"1 表示 decision_time 当时已出现的二类{point_name}(2/2s)在稳定性观察窗口结束时仍保留，0 表示窗口内消失、迁移或类型不再匹配。"
    if label_mode == "point_in_time":
        return f"1 表示确认{bi_name}在 decision_time 当时可见结构中存在目标二类{point_name}(2/2s)，0 表示当时可见结构中不是目标二类{point_name}。"
    return f"1 表示确认{bi_name}最终存在目标二类{point_name}(2/2s)，0 表示确认{bi_name}不是目标二类{point_name}。"


def build_second_chan(code: str, begin_time: str, end_time: Optional[str]) -> CChan:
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


def bsp_type_set(bsp) -> set[str]:
    if bsp is None:
        return set()
    return {bsp_type.strip() for bsp_type in str(bsp.type2str()).split(",") if bsp_type.strip()}


def target_bsp_type_hit(bsp, target_is_buy: bool) -> bool:
    if bsp is None or bool(bsp.is_buy) != target_is_buy:
        return False
    return bool(bsp_type_set(bsp) & TARGET_BSP_TYPES)


def latest_previous_first_bsp(sorted_bsp_list: List, bi_idx: int, target_is_buy: bool):
    previous_first_bsp = None
    for bsp in sorted_bsp_list:
        if bsp.bi.idx >= bi_idx:
            break
        if bool(bsp.is_buy) == target_is_buy and bsp_type_set(bsp) & FIRST_BSP_TYPES:
            previous_first_bsp = bsp
    return previous_first_bsp


def previous_first_bsp_feature(entry_klu, current_bi, previous_first_bsp) -> Dict[str, float]:
    feature = {
        "prev_first_bsp_exists": 0.0,
        "prev_first_bsp_type_1": 0.0,
        "prev_first_bsp_type_1p": 0.0,
        "prev_first_bsp_bi_gap": 0.0,
        "prev_first_bsp_klu_gap": 0.0,
        "entry_vs_prev_first_bsp_price": 0.0,
        "retracement_from_prev_first": 0.0,
        "prev_first_bsp_divergence_rate": 0.0,
    }
    if previous_first_bsp is None:
        return feature

    prev_price = float(previous_first_bsp.klu.close)
    entry_price = float(entry_klu.close)
    if previous_first_bsp.is_buy:
        retracement = safe_div(entry_price - prev_price, max(float(current_bi.amp()), 1e-7))
    else:
        retracement = safe_div(prev_price - entry_price, max(float(current_bi.amp()), 1e-7))

    feature.update({
        "prev_first_bsp_exists": 1.0,
        "prev_first_bsp_bi_gap": float(current_bi.idx - previous_first_bsp.bi.idx),
        "prev_first_bsp_klu_gap": float(entry_klu.idx - previous_first_bsp.klu.idx),
        "entry_vs_prev_first_bsp_price": safe_div(entry_price - prev_price, prev_price),
        "retracement_from_prev_first": retracement,
    })
    for bsp_type in bsp_type_set(previous_first_bsp):
        feature[f"prev_first_bsp_type_{bsp_type}"] = 1.0
    for feature_name, value in previous_first_bsp.features.items():
        if feature_name != "divergence_rate" or value is None:
            continue
        try:
            feature["prev_first_bsp_divergence_rate"] = float(value)
        except (TypeError, ValueError):
            pass
    return feature


def macd_distance_feature(klu) -> Dict[str, float]:
    feature = {
        "entry_macd_dif_dea_dist": 0.0,
        "entry_macd_dif_dea_abs_dist": 0.0,
        "entry_macd_dif_zero_dist": 0.0,
        "entry_macd_dif_zero_abs_dist": 0.0,
        "entry_macd_dea_zero_dist": 0.0,
        "entry_macd_dea_zero_abs_dist": 0.0,
    }
    macd = getattr(klu, "macd", None)
    if macd is None:
        return feature

    dif = float(macd.DIF)
    dea = float(macd.DEA)
    dif_dea_dist = dif - dea
    feature.update({
        "entry_macd_dif_dea_dist": dif_dea_dist,
        "entry_macd_dif_dea_abs_dist": abs(dif_dea_dist),
        "entry_macd_dif_zero_dist": dif,
        "entry_macd_dif_zero_abs_dist": abs(dif),
        "entry_macd_dea_zero_dist": dea,
        "entry_macd_dea_zero_abs_dist": abs(dea),
    })
    return feature


def second_bi_feature(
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
    return feature


def point_in_time_second_feature_builder(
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
    return second_bi_feature(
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
        return point_in_time_second_feature_builder(*args, **kwargs)

    if label_task == "quality":
        if label_mode != "point_in_time":
            raise ValueError("交易质量模型只支持 --label-mode point_in_time")
        return collect_bsp_quality_samples_for_code(
            code=code,
            begin_time=begin_time,
            end_time=end_time,
            target_is_buy=target_is_buy,
            target_bsp_types=set(TARGET_BSP_TYPES),
            build_chan_fn=build_second_chan,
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
            dependency_bsp_types=set(FIRST_BSP_TYPES),
            build_chan_fn=build_second_chan,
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
            build_chan_fn=build_second_chan,
            feature_builder=_builder,
            exit_reason_positive=f"correct_second_{point_name}",
            exit_reason_negative=f"not_second_{point_name}",
            decision_delay_bars=decision_delay_bars,
        )
    if label_mode != "final":
        raise ValueError(f"不支持的 label_mode: {label_mode}")

    parent_dates, parent_context_by_date = build_parent_level_context(code, begin_time, end_time)
    chan = build_second_chan(code, begin_time, end_time)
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
            feature=second_bi_feature(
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
        sample.exit_reason = f"correct_second_{point_name}" if sample.label == 1 else f"not_second_{point_name}"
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


def train_correctness_model(
    train_samples: List[SignalSample],
    test_samples: List[SignalSample],
    feature_meta: Dict[str, int],
    random_state: int,
    score_thresholds: List[float],
    target_is_buy: bool,
    label_mode: str = "point_in_time",
    label_task: str = "recognition",
    model_type: str = "hgb",
    calibration: str = "none",
    purge_overlap: bool = True,
    sample_weight_mode: str = "none",
):
    effective_train = list(train_samples)
    purged_count = 0
    if purge_overlap:
        effective_train, purged_count = purge_overlapping_train_samples(effective_train, test_samples)

    x_train = build_matrix(effective_train, feature_meta)
    y_train = [int(sample.label) for sample in effective_train]
    x_test = build_matrix(test_samples, feature_meta)
    y_test = [int(sample.label) for sample in test_samples]

    eff_weight_mode = sample_weight_mode if label_task == "quality" else "none"
    sample_weight = compute_quality_sample_weights(effective_train, mode=eff_weight_mode)
    model = build_bsp_estimator(
        model_type=model_type,
        calibration=calibration,
        random_state=random_state,
        sample_count=len(effective_train),
    )
    fit_estimator_with_weights(model, x_train, y_train, sample_weight)

    test_prob = model.predict_proba(x_test)[:, 1]
    test_pred = [int(prob >= 0.5) for prob in test_prob]
    score_buckets = summarize_score_buckets(test_prob, test_samples)
    top20_bucket = next(row for row in score_buckets if row["top_pct"] == 0.20)
    metrics = {
        "train_samples": len(effective_train),
        "purged_train_samples": purged_count,
        "test_samples": len(test_samples),
        "feature_count": len(feature_meta),
        "model_type": model_type,
        "calibration": calibration,
        "train_positive_rate": sum(y_train) / len(y_train),
        "test_positive_rate": sum(y_test) / len(y_test),
        "test_auc": metric_or_none(roc_auc_score, y_test, test_prob),
        "test_daily_cs_auc": compute_daily_cs_auc(test_samples, test_prob),
        "test_average_precision": metric_or_none(average_precision_score, y_test, test_prob),
        "test_brier_score": safe_brier_score(y_test, test_prob),
        "test_ece": expected_calibration_error(y_test, test_prob),
        "test_accuracy_at_0_5": float(accuracy_score(y_test, test_pred)),
        "test_precision_at_0_5": float(precision_score(y_test, test_pred, zero_division=0)),
        "test_recall_at_0_5": float(recall_score(y_test, test_pred, zero_division=0)),
        "test_top20pct_hit_rate": top20_bucket["hit_rate"],
        "score_buckets": score_buckets,
        "score_thresholds": summarize_score_thresholds(test_prob, test_samples, score_thresholds),
        "time_period_metrics": summarize_time_period_metrics(test_prob, test_samples),
        "label_definition": label_definition_text(target_is_buy, label_mode, label_task),
    }
    return model, metrics, test_prob


def run_walk_forward_validation(
    samples: List[SignalSample],
    test_periods: List[str],
    random_state: int,
    min_train_samples: int,
    min_test_samples: int,
    score_thresholds: List[float],
    target_is_buy: bool,
    min_test_time: Optional[str] = None,
    label_mode: str = "point_in_time",
    label_task: str = "recognition",
    model_type: str = "hgb",
    calibration: str = "none",
    keep_pseudo_features: bool = False,
    sample_weight_mode: str = "none",
) -> List[Dict]:
    sorted_samples = sorted(samples, key=lambda sample: (sample.open_time, sample.code, sample.open_klu_idx))
    rows = []
    for period in sorted(dict.fromkeys(test_periods)):
        period = normalize_period(period)
        test_start_time = walk_forward_period_start(period, min_test_time)
        test_end_time = period_end_time_exclusive(period)
        train_samples = [sample for sample in sorted_samples if sample.open_time < test_start_time]
        test_samples = [sample for sample in sorted_samples if test_start_time <= sample.open_time < test_end_time]
        row = {
            "mode": "expanding_window",
            "test_period": period,
            "test_start_time": test_start_time,
            "test_end_time_exclusive": test_end_time,
            "train_period": f"{train_samples[0].open_time} ~ {train_samples[-1].open_time}" if train_samples else "",
            "test_time_range": f"{test_samples[0].open_time} ~ {test_samples[-1].open_time}" if test_samples else "",
            "train_samples": len(train_samples),
            "test_samples": len(test_samples),
            "train_code_count": len({sample.code for sample in train_samples}),
            "test_code_count": len({sample.code for sample in test_samples}),
        }
        if len(train_samples) < min_train_samples:
            row["status"] = "skipped"
            row["skip_reason"] = f"训练样本不足：{len(train_samples)} < {min_train_samples}"
            rows.append(row)
            continue
        if len(test_samples) < min_test_samples:
            row["status"] = "skipped"
            row["skip_reason"] = f"测试样本不足：{len(test_samples)} < {min_test_samples}"
            rows.append(row)
            continue
        if len({sample.label for sample in train_samples}) < 2:
            row["status"] = "skipped"
            row["skip_reason"] = "训练集只有一个类别"
            rows.append(row)
            continue
        if len({sample.label for sample in test_samples}) < 2:
            row["status"] = "skipped"
            row["skip_reason"] = "测试集只有一个类别"
            rows.append(row)
            continue

        feature_meta = build_clean_feature_meta(
            train_samples, keep_pseudo_features=keep_pseudo_features
        )
        _, window_metrics, _ = train_correctness_model(
            train_samples,
            test_samples,
            feature_meta,
            random_state,
            score_thresholds,
            target_is_buy,
            label_mode,
            label_task,
            model_type=model_type,
            calibration=calibration,
            sample_weight_mode=sample_weight_mode,
        )
        window_metrics.pop("time_period_metrics", None)
        row.update(window_metrics)
        row["status"] = "ok"
        row["feature_count"] = len(feature_meta)
        rows.append(row)
    return rows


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
        label_source = "as_of_replay_triple_barrier"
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
        "dependency_bsp_types": sorted(FIRST_BSP_TYPES),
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
    parser = argparse.ArgumentParser(description="训练一个识别确认笔是否为二类买/卖点的30M结构模型。")
    parser.add_argument("--code", default="sz.000001")
    parser.add_argument("--codes", default=None, help="逗号分隔的股票列表；传入后会覆盖 --code。")
    parser.add_argument("--all", action="store_true", help="从缓存数据库读取所有有30M数据的股票。")
    parser.add_argument("--industry", default=None, help="配合 --all，仅训练 stock_info 中指定行业的标的。")
    parser.add_argument("--signal-side", choices=["buy", "sell"], default="buy", help="训练二类买点还是二类卖点识别。buy 使用确认下笔，sell 使用确认上笔。")
    parser.add_argument("--split-time", default=None, help="测试集起始时间，例如 2026-03-01 或 2026/03/01 10:00。")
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
    parser.add_argument("--label-task", choices=["recognition", "stability", "quality"], default="recognition", help="recognition 训练二类买卖点识别；stability 训练后续保留概率；quality 训练A股T+1 Triple-Barrier 盈利质量概率。")
    parser.add_argument("--label-mode", choices=["point_in_time", "final"], default="point_in_time", help="point_in_time 使用当时可见结构贴标签；final 使用完整区间最终结构贴标签。")
    parser.add_argument("--decision-delay-bars", type=int, default=0, help="point_in_time 模式下，候选笔结束后至少等待 N 根30M K线再采样。")
    parser.add_argument("--stability-bars", type=int, default=16, help="stability 任务中，观察后续 N 根30M K线后贴稳定性标签。")
    parser.add_argument("--stability-bis", type=int, default=0, help="stability 任务中，观察后续 N 根确认笔后贴稳定性标签。")
    parser.add_argument("--stability-days", type=int, default=0, help="stability 任务中，观察后续 N 个自然日后贴稳定性标签。")
    parser.add_argument("--stability-window-mode", choices=["any", "all"], default="any", help="多个稳定性窗口同时配置时，any 表示任一满足即关闭，all 表示全部满足才关闭。")
    parser.add_argument("--quality-horizon-bars", type=int, default=24, help="quality 任务观察窗口，默认24根30M K线。")
    parser.add_argument("--quality-mode", choices=["fixed", "atr", "excess_atr"], default="fixed", help="quality 屏障模式：fixed=固定止盈止损(默认) / atr=波动率自适应 / excess_atr=ATR自适应+相对基准超额收益。")
    parser.add_argument("--quality-exec-mode", choices=["same_close", "next_open"], default="same_close", help="quality 入场撮合口径：same_close(默认，二类买点表现最佳) / next_open。")
    parser.add_argument("--quality-cost-drag", type=float, default=0.0018, help="quality 标签扣减的双边交易成本与滑点，默认 0.0018 (18bps)。")
    parser.add_argument("--quality-gap-aware", action=argparse.BooleanOptionalAction, default=True, help="quality 标签是否按真实开盘跳空价计入止盈/止损R倍数。")
    parser.add_argument("--quality-weight-mode", choices=["none", "pnl_mag"], default="pnl_mag", help="quality 样本权重：pnl_mag=同类均衡跳空/收益幅度加权(默认) / none。")
    parser.add_argument("--benchmark-code", default=DEFAULT_BENCHMARK_CODE, help="excess_atr 模式的基准指数代码，默认 000300.SH。")
    parser.add_argument("--tp-atr-mult", type=float, default=3.5, help="atr/excess_atr 止盈 ATR 倍数，默认 3.5。")
    parser.add_argument("--sl-atr-mult", type=float, default=2.1, help="atr/excess_atr 止损 ATR 倍数，默认 2.1。")
    parser.add_argument("--take-profit", type=float, default=0.05, help="quality 任务止盈比例，默认 0.05 (+5%%)。")
    parser.add_argument("--stop-loss", type=float, default=0.03, help="quality 任务止损比例，默认 0.03 (-3%%)。")
    parser.add_argument("--model-type", choices=["hgb", "rf", "lgbm"], default="hgb", help="分类器类型：hgb (HistGradientBoosting 默认), rf (旧版随机森林), lgbm。")
    parser.add_argument("--calibration", choices=["none", "platt", "isotonic"], default="none", help="时间切分概率校准方式：none / platt / isotonic。")
    parser.add_argument("--with-market-context", action=argparse.BooleanOptionalAction, default=True, help="是否注入T-1行业宽度与全市场RPS特征。")
    parser.add_argument("--keep-pseudo-features", action="store_true", help="保留 bi_idx 等窗口依赖伪特征（仅用于旧版对照）。")
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    target_is_buy = signal_side_is_buy(args.signal_side)
    if args.label_task == "quality":
        default_output_dir = "Debug/model_output/strategy_demo9_quality_buy" if target_is_buy else "Debug/model_output/strategy_demo9_quality_sell"
    elif args.label_task == "stability":
        default_output_dir = "Debug/model_output/strategy_demo9_stability_buy" if target_is_buy else "Debug/model_output/strategy_demo9_stability_sell"
    else:
        default_output_dir = "Debug/model_output/strategy_demo9_buy" if target_is_buy else "Debug/model_output/strategy_demo9_sell"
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
        raise ValueError(f"没有生成任何确认{bi_name}样本，请检查数据源连接、股票代码、时间范围或稳定性观察窗口。")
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
    if args.label_task == "quality":
        label_source = "as_of_replay_triple_barrier"
    elif args.label_task == "stability":
        label_source = "as_of_replay_stability"
    elif args.label_mode == "point_in_time":
        label_source = "as_of_replay"
    else:
        label_source = "final_structure"
    metrics.update({
        "kl_type": DB_KL_TYPE,
        "parent_kl_type": PARENT_DB_KL_TYPE,
        "child_kl_type": CHILD_DB_KL_TYPE,
        "label_task": args.label_task,
        "label_mode": args.label_mode,
        "label_source": label_source,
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
        "run_config": build_run_config(args, codes, split_info),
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
