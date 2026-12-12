from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

# Prevent OpenMP / BLAS thread oversubscription and joblib/loky wmic subprocess overhead
# when running multi-process scans (must be set before importing numpy/sklearn).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Common.ModelUniverse import MODEL_DIRECTORIES
from Debug.bsp_market_context import get_market_context_store
from Debug.bsp_probability_scan_common import (
    DEFAULT_DB_PATH,
    BspProbabilityScanConfig,
    build_summary,
    collect_codes,
    load_model_bundles,
    load_optional_quality_bundles,
    parse_thresholds,
    resolve_workers,
    save_scan_to_db,
    scan_code,
    scan_code_multi_configs,
    signal_sides_from_arg,
    write_csv,
)
from Debug.scan_demo8_bsp_probability import CONFIG as FIRST_CONFIG
from Debug.scan_demo9_bsp_probability import CONFIG as SECOND_CONFIG
from Debug.scan_demo10_bsp_probability import CONFIG as THIRD_CONFIG
from Debug.strategy_demo7 import normalize_cache_code


FIRST_STABILITY_CONFIG = BspProbabilityScanConfig(
    model_name="demo8_stability",
    base_model_name=FIRST_CONFIG.model_name,
    target_group=FIRST_CONFIG.target_group,
    target_bsp_types=FIRST_CONFIG.target_bsp_types,
    dependency_bsp_types=FIRST_CONFIG.dependency_bsp_types,
    main_bs_type=FIRST_CONFIG.main_bs_type,
    default_buy_model_dir=ROOT_DIR / "Debug" / "model_output" / "strategy_demo8_stability_buy",
    default_sell_model_dir=ROOT_DIR / "Debug" / "model_output" / "strategy_demo8_stability_sell",
    default_output_dir=ROOT_DIR / "Debug" / "model_output" / "strategy_demo8_stability_scan",
    feature_names=FIRST_CONFIG.feature_names,
    description="使用 demo8 stability 模型扫描30M一类买卖点的后续保留概率。",
    label_task="stability",
)
SECOND_STABILITY_CONFIG = BspProbabilityScanConfig(
    model_name="demo9_stability",
    base_model_name=SECOND_CONFIG.model_name,
    target_group=SECOND_CONFIG.target_group,
    target_bsp_types=SECOND_CONFIG.target_bsp_types,
    dependency_bsp_types=SECOND_CONFIG.dependency_bsp_types,
    main_bs_type=SECOND_CONFIG.main_bs_type,
    default_buy_model_dir=ROOT_DIR / "Debug" / "model_output" / "strategy_demo9_stability_buy",
    default_sell_model_dir=ROOT_DIR / "Debug" / "model_output" / "strategy_demo9_stability_sell",
    default_output_dir=ROOT_DIR / "Debug" / "model_output" / "strategy_demo9_stability_scan",
    feature_names=SECOND_CONFIG.feature_names,
    description="使用 demo9 stability 模型扫描30M二类买卖点的后续保留概率。",
    label_task="stability",
)
THIRD_STABILITY_CONFIG = BspProbabilityScanConfig(
    model_name="demo10_stability",
    base_model_name=THIRD_CONFIG.model_name,
    target_group=THIRD_CONFIG.target_group,
    target_bsp_types=THIRD_CONFIG.target_bsp_types,
    dependency_bsp_types=THIRD_CONFIG.dependency_bsp_types,
    main_bs_type=THIRD_CONFIG.main_bs_type,
    default_buy_model_dir=ROOT_DIR / "Debug" / "model_output" / "strategy_demo10_stability_buy",
    default_sell_model_dir=ROOT_DIR / "Debug" / "model_output" / "strategy_demo10_stability_sell",
    default_output_dir=ROOT_DIR / "Debug" / "model_output" / "strategy_demo10_stability_scan",
    feature_names=THIRD_CONFIG.feature_names,
    description="使用 demo10 stability 模型扫描30M三类买卖点(3a/3b)的后续保留概率。",
    label_task="stability",
)
CONFIG_BY_TARGET_GROUP: Dict[str, BspProbabilityScanConfig] = {
    FIRST_STABILITY_CONFIG.target_group: FIRST_STABILITY_CONFIG,
    SECOND_STABILITY_CONFIG.target_group: SECOND_STABILITY_CONFIG,
    THIRD_STABILITY_CONFIG.target_group: THIRD_STABILITY_CONFIG,
}
DEFAULT_OUTPUT_DIR = ROOT_DIR / "Debug" / "model_output" / "bsp_probability_stability_scan"
def resolve_model_dirs(
    config: BspProbabilityScanConfig,
    universe: str,
) -> Tuple[Path, Path]:
    try:
        directories = MODEL_DIRECTORIES[universe]
        return (
            ROOT_DIR / "Debug" / "model_output" / directories[(config.target_group, "buy")],
            ROOT_DIR / "Debug" / "model_output" / directories[(config.target_group, "sell")],
        )
    except KeyError as exc:
        raise ValueError(f"不支持的 universe/model group: {universe}/{config.target_group}") from exc


def parse_target_groups(value: str) -> List[str]:
    if value.strip().lower() == "all":
        return list(CONFIG_BY_TARGET_GROUP)
    groups = []
    for item in value.split(","):
        group = item.strip().lower()
        if not group:
            continue
        if group not in CONFIG_BY_TARGET_GROUP:
            raise ValueError(f"不支持的 target group: {group}")
        if group not in groups:
            groups.append(group)
    if not groups:
        raise ValueError("--target-group 至少需要一个目标组")
    return groups


def parse_args():
    parser = argparse.ArgumentParser(description="统一扫描30M一类/二类/三类买卖点 stability + quality 模型概率。")
    parser.add_argument("--target-group", default="first,second", help="扫描目标组：first、second、third、first,second 或 all。")
    parser.add_argument("--code", default="sz.000001")
    parser.add_argument("--codes", default=None, help="逗号分隔股票列表，传入后覆盖 --code。")
    parser.add_argument("--all", action="store_true", help="从缓存数据库读取所有有30M数据的股票。")
    parser.add_argument(
        "--universe",
        choices=["equity", "tracked_index"],
        default="equity",
        help="扫描集合；tracked_index 只扫描 ETF追踪的指数并使用指数 Stability 模型。",
    )
    parser.add_argument("--begin-time", default="2026-01-01")
    parser.add_argument("--end-time", default=None)
    parser.add_argument("--signal-side", choices=["buy", "sell", "both"], default="both")
    parser.add_argument("--min-prob", type=float, default=0.60)
    parser.add_argument("--min-quality", type=float, default=0.0, help="过滤盈利质量概率下限（0 表示不限制）。")
    parser.add_argument(
        "--sort-by",
        choices=["probability", "quality", "composite"],
        default="probability",
        help="排序维度：probability=稳定概率 / quality=盈利质量 / composite=综合分(稳定×质量)。",
    )
    parser.add_argument("--recent-bars", type=int, default=48, help="只扫描最近 N 根30M K线内出现的买卖点；0 表示全历史。")
    parser.add_argument("--thresholds", default="0.55,0.60,0.65")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--data-db-path",
        default=str(DEFAULT_DB_PATH),
        help="行情和 stock_info 来源 SQLite；与扫描结果输出库分离。",
    )
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH), help="扫描结果写入的 SQLite 数据库路径。")
    parser.add_argument("--save-db", action=argparse.BooleanOptionalAction, default=True, help="是否保存扫描结果到数据库。")
    return parser.parse_args()


def _row_sort_score(row: Dict, sort_by: str) -> float:
    if sort_by == "quality":
        val = row.get("quality_probability")
        return float(val) if val is not None else -1.0
    if sort_by == "composite":
        val = row.get("composite_score")
        return float(val) if val is not None else -1.0
    return float(row.get("probability") or 0.0)


def _passes_filters(row: Dict, min_prob: float, min_quality: float) -> bool:
    if float(row.get("probability") or 0.0) < min_prob:
        return False
    if min_quality > 0.0:
        q_prob = row.get("quality_probability")
        if q_prob is None or float(q_prob) < min_quality:
            return False
    return True


def make_summary_args(args, buy_model_dir: Path, sell_model_dir: Path):
    return SimpleNamespace(
        begin_time=args.begin_time,
        end_time=args.end_time,
        min_prob=args.min_prob,
        recent_bars=args.recent_bars,
        buy_model_dir=str(buy_model_dir),
        sell_model_dir=str(sell_model_dir),
        universe=args.universe,
    )


_WORKER_STATE: Dict[str, object] = {}


def _init_unified_worker(
    config_specs: List[Tuple[BspProbabilityScanConfig, str, str, Optional[str], Optional[str]]],
    begin_time: str,
    end_time: Optional[str],
    signal_sides: List[str],
    min_prob: float,
    recent_bars: int,
    thresholds: List[float],
    universe: str,
    data_db_path: Optional[str],
) -> None:
    if data_db_path:
        os.environ["CHAN_CACHE_DB_PATH"] = data_db_path
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "config_specs": config_specs,
            "begin_time": begin_time,
            "end_time": end_time,
            "signal_sides": signal_sides,
            "min_prob": min_prob,
            "recent_bars": recent_bars,
            "thresholds": thresholds,
            "universe": universe,
        }
    )
    # Preload models and market context once per worker process.
    for config, buy_dir, sell_dir, q_buy_dir, q_sell_dir in config_specs:
        load_model_bundles(signal_sides, buy_dir, sell_dir)
        load_optional_quality_bundles(
            target_group=config.target_group,
            signal_sides=signal_sides,
            universe=universe,
            quality_buy_model_dir=q_buy_dir,
            quality_sell_model_dir=q_sell_dir,
        )
    get_market_context_store()._ensure_loaded()


def _scan_code_chunk(codes_chunk: List[str]) -> List[Tuple[str, Dict[str, List[Dict]], Optional[str]]]:
    config_specs = _WORKER_STATE["config_specs"]
    begin_time = _WORKER_STATE["begin_time"]
    end_time = _WORKER_STATE["end_time"]
    signal_sides = _WORKER_STATE["signal_sides"]
    min_prob = _WORKER_STATE["min_prob"]
    recent_bars = _WORKER_STATE["recent_bars"]
    thresholds = _WORKER_STATE["thresholds"]
    universe = _WORKER_STATE["universe"]
    results: List[Tuple[str, Dict[str, List[Dict]], Optional[str]]] = []
    for code in codes_chunk:
        results.append(
            scan_code_multi_configs(
                code=code,
                config_specs=config_specs,  # type: ignore[arg-type]
                begin_time=begin_time,  # type: ignore[arg-type]
                end_time=end_time,  # type: ignore[arg-type]
                signal_sides=signal_sides,  # type: ignore[arg-type]
                min_prob=min_prob,  # type: ignore[arg-type]
                recent_bars=recent_bars,  # type: ignore[arg-type]
                thresholds=thresholds,  # type: ignore[arg-type]
                universe=universe,  # type: ignore[arg-type]
            )
        )
    return results


def _chunk_codes(codes: Sequence[str], worker_count: int) -> List[List[str]]:
    if not codes:
        return []
    chunk_size = max(1, min(24, len(codes) // max(worker_count * 4, 1) or 1))
    return [list(codes[i : i + chunk_size]) for i in range(0, len(codes), chunk_size)]


def _finalize_group_output(
    *,
    config: BspProbabilityScanConfig,
    args,
    codes: List[str],
    rows_by_code: Dict[str, List[Dict]],
    failures: Dict[str, str],
    signal_sides: List[str],
    thresholds: List[float],
    worker_count: int,
    buy_model_dir: Path,
    sell_model_dir: Path,
    output_dir: Path,
    started_at: str,
    finished_at: str,
) -> Tuple[Dict, List[Dict]]:
    sort_by = getattr(args, "sort_by", "probability")
    min_quality = float(getattr(args, "min_quality", 0.0) or 0.0)
    rows: List[Dict] = []
    for code in codes:
        rows.extend(rows_by_code.get(code, []))
    rows.sort(
        key=lambda item: (
            -_row_sort_score(item, sort_by),
            -float(item["probability"]),
            item["open_time"],
            item["code"],
            item["signal_side"],
        )
    )
    filtered_rows = [row for row in rows if _passes_filters(row, args.min_prob, min_quality)]

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "signals_all.csv", rows, thresholds, config.feature_names)
    write_csv(output_dir / "signals_filtered.csv", filtered_rows, thresholds, config.feature_names)

    summary = build_summary(
        config=config,
        args=make_summary_args(args, buy_model_dir, sell_model_dir),
        codes=codes,
        rows=rows,
        filtered_rows=filtered_rows,
        failures=failures,
        thresholds=thresholds,
        signal_sides=signal_sides,
        worker_count=worker_count,
    )
    summary["min_quality"] = min_quality
    summary["sort_by"] = sort_by
    summary["quality_scored_count"] = sum(
        1 for row in rows if row.get("quality_probability") is not None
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
    with (output_dir / "summary.json").open("w", encoding="utf-8") as fid:
        json.dump(summary, fid, ensure_ascii=False, indent=2)
    return summary, rows


def scan_configs_unified(
    *,
    configs: List[BspProbabilityScanConfig],
    args,
    codes: List[str],
    signal_sides: List[str],
    thresholds: List[float],
    worker_count: int,
    output_dir: Path,
) -> Tuple[List[Dict], List[Dict]]:
    started_at = datetime.now().isoformat(timespec="seconds")
    t_start = time.perf_counter()
    data_db_path = str(Path(getattr(args, "data_db_path", DEFAULT_DB_PATH)).resolve())
    os.environ["CHAN_CACHE_DB_PATH"] = data_db_path

    model_dirs_by_group: Dict[str, Tuple[Path, Path]] = {}
    config_specs: List[Tuple[BspProbabilityScanConfig, str, str, Optional[str], Optional[str]]] = []
    for config in configs:
        buy_dir, sell_dir = resolve_model_dirs(config, args.universe)
        model_dirs_by_group[config.target_group] = (buy_dir, sell_dir)
        config_specs.append((config, str(buy_dir), str(sell_dir), None, None))

    rows_by_group_code: Dict[str, Dict[str, List[Dict]]] = {
        config.target_group: {} for config in configs
    }
    failures_by_group: Dict[str, Dict[str, str]] = {
        config.target_group: {} for config in configs
    }
    candidate_counts: Dict[str, int] = {config.target_group: 0 for config in configs}
    completed = 0
    total_codes = len(codes)
    verbose_per_code = total_codes <= 50

    def _record_result(code: str, group_rows: Dict[str, List[Dict]], error: Optional[str]) -> None:
        nonlocal completed
        completed += 1
        if error:
            for config in configs:
                failures_by_group[config.target_group][code] = error
            print(f"{code}: 扫描失败，已跳过：{error}", flush=True)
            return
        for config in configs:
            grp = config.target_group
            c_rows = group_rows.get(grp, [])
            rows_by_group_code[grp][code] = c_rows
            candidate_counts[grp] += len(c_rows)
        if verbose_per_code:
            counts_text = ", ".join(
                f"{cfg.target_group}={len(group_rows.get(cfg.target_group, []))}"
                for cfg in configs
            )
            print(f"[{completed}/{total_codes}] {code}: 候选 {counts_text}", flush=True)

    if worker_count == 1:
        _init_unified_worker(
            config_specs,
            args.begin_time,
            args.end_time,
            signal_sides,
            args.min_prob,
            args.recent_bars,
            thresholds,
            args.universe,
            data_db_path,
        )
        for chunk in _chunk_codes(codes, worker_count=1):
            for code, group_rows, error in _scan_code_chunk(chunk):
                _record_result(code, group_rows, error)
            if not verbose_per_code:
                elapsed = max(time.perf_counter() - t_start, 1e-6)
                rate = completed / elapsed
                eta = (total_codes - completed) / rate if rate > 0 else 0.0
                counts_text = ", ".join(f"{k}={v}" for k, v in candidate_counts.items())
                print(
                    f"[进度 {completed}/{total_codes} | {completed / total_codes * 100:.1f}% | "
                    f"{rate:.1f}只/s | 预计剩余 {eta:.0f}s] 累计候选: {counts_text}",
                    flush=True,
                )
    else:
        chunks = _chunk_codes(codes, worker_count=worker_count)
        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_init_unified_worker,
            initargs=(
                config_specs,
                args.begin_time,
                args.end_time,
                signal_sides,
                args.min_prob,
                args.recent_bars,
                thresholds,
                args.universe,
                data_db_path,
            ),
        ) as executor:
            futures = [executor.submit(_scan_code_chunk, chunk) for chunk in chunks]
            for future in as_completed(futures):
                chunk_results = future.result()
                for code, group_rows, error in chunk_results:
                    _record_result(code, group_rows, error)
                if not verbose_per_code:
                    elapsed = max(time.perf_counter() - t_start, 1e-6)
                    rate = completed / elapsed
                    eta = (total_codes - completed) / rate if rate > 0 else 0.0
                    counts_text = ", ".join(f"{k}={v}" for k, v in candidate_counts.items())
                    print(
                        f"[进度 {completed}/{total_codes} | {completed / total_codes * 100:.1f}% | "
                        f"{rate:.1f}只/s | 预计剩余 {eta:.0f}s] 累计候选: {counts_text}",
                        flush=True,
                    )

    finished_at = datetime.now().isoformat(timespec="seconds")
    summaries: List[Dict] = []
    all_rows: List[Dict] = []
    for config in configs:
        grp = config.target_group
        buy_dir, sell_dir = model_dirs_by_group[grp]
        summary, group_all_rows = _finalize_group_output(
            config=config,
            args=args,
            codes=codes,
            rows_by_code=rows_by_group_code[grp],
            failures=failures_by_group[grp],
            signal_sides=signal_sides,
            thresholds=thresholds,
            worker_count=worker_count,
            buy_model_dir=buy_dir,
            sell_model_dir=sell_dir,
            output_dir=output_dir / grp,
            started_at=started_at,
            finished_at=finished_at,
        )
        summaries.append(summary)
        all_rows.extend(group_all_rows)
    return summaries, all_rows


def scan_config(
    *,
    config: BspProbabilityScanConfig,
    args,
    codes: List[str],
    signal_sides: List[str],
    thresholds: List[float],
    worker_count: int,
    output_dir: Path,
) -> Tuple[Dict, List[Dict]]:
    buy_model_dir, sell_model_dir = resolve_model_dirs(config, args.universe)
    started_at = datetime.now().isoformat(timespec="seconds")
    data_db_path = str(Path(getattr(args, "data_db_path", DEFAULT_DB_PATH)).resolve())
    os.environ["CHAN_CACHE_DB_PATH"] = data_db_path
    config_specs = [(config, str(buy_model_dir), str(sell_model_dir), None, None)]
    rows_by_code: Dict[str, List[Dict]] = {}
    failures: Dict[str, str] = {}

    if worker_count == 1:
        _init_unified_worker(
            config_specs,
            args.begin_time,
            args.end_time,
            signal_sides,
            args.min_prob,
            args.recent_bars,
            thresholds,
            args.universe,
            data_db_path,
        )
        for code in codes:
            _, group_rows, error = scan_code_multi_configs(
                code=code,
                config_specs=config_specs,
                begin_time=args.begin_time,
                end_time=args.end_time,
                signal_sides=signal_sides,
                min_prob=args.min_prob,
                recent_bars=args.recent_bars,
                thresholds=thresholds,
                universe=args.universe,
            )
            if error:
                failures[code] = error
                print(f"{config.target_group}/{code}: 扫描失败，已跳过：{error}")
                continue
            code_rows = group_rows.get(config.target_group, [])
            rows_by_code[code] = code_rows
            print(f"{config.target_group}/{code}: 候选 {len(code_rows)}")
    else:
        chunks = _chunk_codes(codes, worker_count=worker_count)
        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_init_unified_worker,
            initargs=(
                config_specs,
                args.begin_time,
                args.end_time,
                signal_sides,
                args.min_prob,
                args.recent_bars,
                thresholds,
                args.universe,
                data_db_path,
            ),
        ) as executor:
            futures = [executor.submit(_scan_code_chunk, chunk) for chunk in chunks]
            for future in as_completed(futures):
                for code, group_rows, error in future.result():
                    if error:
                        failures[code] = error
                        print(f"{config.target_group}/{code}: 扫描失败，已跳过：{error}")
                        continue
                    code_rows = group_rows.get(config.target_group, [])
                    rows_by_code[code] = code_rows
                    print(f"{config.target_group}/{code}: 候选 {len(code_rows)}")

    finished_at = datetime.now().isoformat(timespec="seconds")
    return _finalize_group_output(
        config=config,
        args=args,
        codes=codes,
        rows_by_code=rows_by_code,
        failures=failures,
        signal_sides=signal_sides,
        thresholds=thresholds,
        worker_count=worker_count,
        buy_model_dir=buy_model_dir,
        sell_model_dir=sell_model_dir,
        output_dir=output_dir,
        started_at=started_at,
        finished_at=finished_at,
    )


def main() -> None:
    args = parse_args()
    if args.recent_bars < 0:
        raise ValueError("--recent-bars 不能小于 0")
    target_groups = parse_target_groups(args.target_group)
    thresholds = parse_thresholds(args.thresholds)
    signal_sides = signal_sides_from_arg(args.signal_side)
    codes = [normalize_cache_code(code) for code in collect_codes(args)]
    worker_count = resolve_workers(args.workers, len(codes))
    output_dir = Path(args.output_dir)
    if args.universe == "tracked_index" and output_dir == DEFAULT_OUTPUT_DIR:
        output_dir = output_dir / "tracked_index"
    output_dir.mkdir(parents=True, exist_ok=True)

    recent_desc = f"最近{args.recent_bars}根30M K线" if args.recent_bars > 0 else "全历史"
    print(
        f"统一扫描标的数量: {len(codes)}, universe={args.universe}, target_groups={target_groups}, "
        f"signal_side={args.signal_side}, recent={recent_desc}, workers={worker_count}"
    )

    configs = [CONFIG_BY_TARGET_GROUP[target_group] for target_group in target_groups]
    feature_names = []
    for config in configs:
        for feature_name in config.feature_names:
            if feature_name not in feature_names:
                feature_names.append(feature_name)

    summaries, all_rows = scan_configs_unified(
        configs=configs,
        args=args,
        codes=codes,
        signal_sides=signal_sides,
        thresholds=thresholds,
        worker_count=worker_count,
        output_dir=output_dir,
    )

    all_rows.sort(
        key=lambda item: (
            -_row_sort_score(item, args.sort_by),
            -float(item["probability"]),
            item["target_group"],
            item["open_time"],
            item["code"],
            item["signal_side"],
        )
    )
    filtered_rows = [row for row in all_rows if _passes_filters(row, args.min_prob, args.min_quality)]
    write_csv(output_dir / "signals_all.csv", all_rows, thresholds, tuple(feature_names))
    write_csv(output_dir / "signals_filtered.csv", filtered_rows, thresholds, tuple(feature_names))

    summary = {
        "target_groups": target_groups,
        "universe": args.universe,
        "begin_time": args.begin_time,
        "end_time": args.end_time,
        "signal_sides": signal_sides,
        "min_prob": args.min_prob,
        "min_quality": args.min_quality,
        "sort_by": args.sort_by,
        "recent_bars": args.recent_bars,
        "thresholds": thresholds,
        "scan_code_count": len(codes),
        "candidate_count": len(all_rows),
        "quality_scored_count": sum(1 for row in all_rows if row.get("quality_probability") is not None),
        "filtered_count": len(filtered_rows),
        "runs": summaries,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as fid:
        json.dump(summary, fid, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"合并全量结果: {output_dir / 'signals_all.csv'}")
    print(f"合并过滤结果: {output_dir / 'signals_filtered.csv'}")
    print(f"合并汇总文件: {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
