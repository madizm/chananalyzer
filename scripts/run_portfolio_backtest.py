"""Portfolio-level backtest CLI for Chan BSP dual-target models."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Common.ModelUniverse import EQUITY_UNIVERSE
from Debug.bsp_portfolio_backtest import (
    DEFAULT_BENCHMARK_CODE,
    DEFAULT_DB_PATH,
    BacktestConfig,
    BacktestResult,
    Bar,
    SignalCandidate,
    build_default_strategy_suite,
    load_bars_from_db,
    load_candidates_from_scan_db,
    load_oos_candidates_from_models,
    run_portfolio_backtest,
)


DEFAULT_OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "portfolio_backtest"


def _shift_date(date_str: str, delta_days: int) -> str:
    dt = datetime.strptime(date_str[:10].replace("/", "-"), "%Y-%m-%d")
    return (dt + timedelta(days=delta_days)).strftime("%Y-%m-%d")


def _write_trades_csv(path: Path, trades) -> None:
    fieldnames = [
        "code",
        "group",
        "signal_time",
        "entry_time",
        "exit_time",
        "entry_price",
        "exit_price",
        "shares",
        "gross_pnl",
        "fees",
        "net_pnl",
        "gross_return",
        "net_return",
        "holding_bars",
        "stability_prob",
        "quality_prob",
        "composite_score",
        "exit_reason",
        "industry",
        "entry_atr_pct",
        "position_weight",
    ]
    with path.open("w", newline="", encoding="utf-8") as fid:
        writer = csv.DictWriter(fid, fieldnames=fieldnames)
        writer.writeheader()
        for t in trades:
            writer.writerow(asdict(t))


def _write_nav_csv(path: Path, daily_nav) -> None:
    fieldnames = [
        "date",
        "equity",
        "cash",
        "market_value",
        "open_positions",
        "nav",
        "daily_return",
        "drawdown",
        "benchmark_nav",
    ]
    with path.open("w", newline="", encoding="utf-8") as fid:
        writer = csv.DictWriter(fid, fieldnames=fieldnames)
        writer.writeheader()
        for pt in daily_nav:
            writer.writerow(asdict(pt))


def _collect_needed_codes(
    candidates: List[SignalCandidate],
    suite: Dict[str, BacktestConfig],
) -> List[str]:
    """Identify union of codes that can ever be bought across strategies (avoids loading unused stocks)."""
    needed = set()
    has_unfiltered = any(
        (
            cfg.min_stability <= 0.0
            and cfg.min_quality <= 0.0
            and cfg.min_composite <= 0.0
            and not cfg.min_stability_by_group
            and not cfg.min_quality_by_group
            and not cfg.min_composite_by_group
        )
        or (cfg.liquidity_top_n is not None and cfg.liquidity_top_n > 0)
        for cfg in suite.values()
    )
    if has_unfiltered:
        return sorted({c.code for c in candidates if c.signal_side == "buy"})

    for cand in candidates:
        if cand.signal_side != "buy":
            continue
        for cfg in suite.values():
            if cand.group not in cfg.allowed_groups:
                continue
            min_s = max(cfg.min_stability, float(cfg.min_stability_by_group.get(cand.group, 0.0)))
            min_q = max(cfg.min_quality, float(cfg.min_quality_by_group.get(cand.group, 0.0)))
            min_c = max(cfg.min_composite, float(cfg.min_composite_by_group.get(cand.group, 0.0)))
            if cand.stability_prob >= min_s and cand.quality_prob >= min_q and cand.composite_score >= min_c:
                needed.add(cand.code)
                break
    return sorted(needed)


def parse_args():
    parser = argparse.ArgumentParser(description="缠论BSP组合级T+1实盘模拟回测器。")
    parser.add_argument("--source", choices=["oos", "scan_db"], default="oos", help="信号来源：oos=模型OOS测试集样本 / scan_db=数据库扫描记录。")
    parser.add_argument("--preset", choices=["compare", "custom"], default="compare", help="compare=运行10组策略对比矩阵 / custom=运行自定义单策略。")
    parser.add_argument("--universe", default=EQUITY_UNIVERSE)
    parser.add_argument("--start-time", default=None)
    parser.add_argument("--end-time", default=None)
    parser.add_argument("--initial-capital", type=float, default=1_000_000.0)
    parser.add_argument("--max-positions", type=int, default=10)
    parser.add_argument(
        "--exec-mode",
        choices=["next_open", "same_close", "eod_next_open"],
        default="next_open",
        help="执行模式：next_open=逐30M下根开盘 / same_close=同根收盘 / eod_next_open=18:30盘后快照->次日开盘。",
    )
    parser.add_argument("--groups", default="first,second", help="允许交易的买点组，逗号分隔。")
    parser.add_argument("--min-prob", type=float, default=0.0)
    parser.add_argument("--min-quality", type=float, default=0.45)
    parser.add_argument("--rank-by", choices=["composite", "quality", "stability"], default="composite")
    parser.add_argument("--take-profit", type=float, default=0.05)
    parser.add_argument("--stop-loss", type=float, default=0.03)
    parser.add_argument("--trailing-stop", type=float, default=None, help="移动止盈回撤比例，如 0.03 表示从最高点回撤3%%触发。")
    parser.add_argument("--trailing-activate", type=float, default=0.02, help="移动止盈激活盈利阈值，如 0.03 表示浮盈3%%后启动。")
    parser.add_argument("--horizon-bars", type=int, default=24)
    parser.add_argument("--quality-top-pct", type=float, default=None, help="因果滚动截面质量分位阈值，如 0.10 表示仅保留近20日Top10%%。")
    parser.add_argument("--percentile-lookback-days", type=int, default=20)
    parser.add_argument("--liquidity-top-n", type=int, default=None, help="因果T-1日均成交额流动性池上限，如 300 或 800。")
    parser.add_argument("--liquidity-lookback-days", type=int, default=20)
    parser.add_argument("--min-daily-amount-yi", type=float, default=0.0, help="因果T-1日均成交额下限（亿元）。")
    parser.add_argument("--max-per-industry", type=int, default=None, help="单行业最大同时持仓只数（如 2 表示同行业最多持2只）。")
    parser.add_argument("--max-industry-weight", type=float, default=None, help="单行业最大资金占比上限（如 0.25 表示单行业不超过25%%）。")
    parser.add_argument("--position-sizing", choices=["equal", "atr_inverse"], default="equal", help="仓位分配模式：equal(等权) / atr_inverse(因果ATR倒数加权)。")
    parser.add_argument("--atr-period", type=int, default=14, help="因果30M ATR计算周期，默认14。")
    parser.add_argument("--atr-target-risk", type=float, default=None, help="单笔1-ATR风险预算（占总资产比例，如 0.0018）；不传则按 base_pos_pct * atr_ref_pct 自动换算。")
    parser.add_argument("--atr-ref-pct", type=float, default=0.018, help="ATR参考中位数（默认 0.018 ≈ Top300 30M ATR14 中位数）。")
    parser.add_argument("--atr-min-weight", type=float, default=0.03, help="ATR动态仓位单票下限（默认 0.03）。")
    parser.add_argument("--atr-max-weight", type=float, default=0.15, help="ATR动态仓位单票上限（默认 0.15）。")
    parser.add_argument("--enable-sell-exit", action="store_true")
    parser.add_argument("--regime-mode", choices=["none", "csi300_ma", "avoid_overheated", "ice_contrarian"], default="none")
    parser.add_argument("--max-bar-participation-pct", type=float, default=0.05)
    parser.add_argument("--benchmark-code", default=DEFAULT_BENCHMARK_CODE)
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT_DIR))
    return parser.parse_args()


def main():
    args = parse_args()
    db_path = Path(args.db_path)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "oos":
        candidates, eff_start, eff_end = load_oos_candidates_from_models(
            universe=args.universe,
            common_start_time=args.start_time,
            common_end_time=args.end_time,
        )
    else:
        candidates, eff_start, eff_end = load_candidates_from_scan_db(
            db_path=db_path,
            universe=args.universe,
            start_time=args.start_time,
            end_time=args.end_time,
        )

    if not candidates or eff_start is None:
        raise ValueError("未找到可用的回测信号样本。")

    if args.preset == "compare":
        suite = build_default_strategy_suite(
            start_time=eff_start,
            end_time=eff_end,
            exec_mode=args.exec_mode,
            initial_capital=args.initial_capital,
        )
    else:
        groups = tuple(g.strip() for g in args.groups.split(",") if g.strip())
        suite = {
            "custom": BacktestConfig(
                initial_capital=args.initial_capital,
                max_positions=args.max_positions,
                exec_mode=args.exec_mode,
                take_profit=args.take_profit,
                stop_loss=args.stop_loss,
                trailing_stop=args.trailing_stop,
                trailing_activate=args.trailing_activate,
                horizon_bars=args.horizon_bars,
                max_bar_participation_pct=args.max_bar_participation_pct,
                rank_by=args.rank_by,
                allowed_groups=groups,
                min_stability=args.min_prob,
                min_quality=args.min_quality,
                quality_top_pct=args.quality_top_pct,
                percentile_lookback_days=args.percentile_lookback_days,
                liquidity_top_n=args.liquidity_top_n,
                liquidity_lookback_days=args.liquidity_lookback_days,
                min_avg_daily_amount_yuan=float(args.min_daily_amount_yi or 0.0) * 1e8,
                max_positions_per_industry=args.max_per_industry,
                max_industry_weight=args.max_industry_weight,
                position_sizing_mode=args.position_sizing,
                atr_period=args.atr_period,
                atr_target_risk_pct=args.atr_target_risk,
                atr_ref_pct=args.atr_ref_pct,
                atr_min_position_pct=args.atr_min_weight,
                atr_max_position_pct=args.atr_max_weight,
                enable_sell_bsp_exit=args.enable_sell_exit,
                regime_mode=args.regime_mode,
                benchmark_code=args.benchmark_code,
                start_time=eff_start,
                end_time=eff_end,
            )
        }

    needed_codes = _collect_needed_codes(candidates, suite)
    max_liq_lookback = max(
        (cfg.liquidity_lookback_days for cfg in suite.values() if cfg.liquidity_top_n or cfg.min_avg_daily_amount_yuan > 0),
        default=0,
    )
    lookback_cal_days = max(5, max_liq_lookback * 2) if max_liq_lookback > 0 else 5
    bar_load_start = _shift_date(eff_start, -lookback_cal_days)
    bar_load_end = _shift_date(eff_end, 10) if eff_end else None

    print(
        f"加载30M行情: window={eff_start} ~ {eff_end} | 信号数={len(candidates)} | 目标标的={len(needed_codes)}",
        flush=True,
    )
    bars_by_code = load_bars_from_db(
        needed_codes,
        start_date=bar_load_start,
        end_date=bar_load_end,
        kl_type="30M",
        db_path=db_path,
    )
    bench_dict = load_bars_from_db(
        [args.benchmark_code],
        start_date=_shift_date(eff_start, -15),
        end_date=bar_load_end,
        kl_type="30M",
        db_path=db_path,
    )
    benchmark_bars = bench_dict.get(args.benchmark_code, [])

    results: Dict[str, BacktestResult] = {}
    rows_for_csv: List[Dict] = []

    for name, cfg in suite.items():
        res = run_portfolio_backtest(
            candidates,
            bars_by_code,
            cfg,
            benchmark_bars=benchmark_bars,
            db_path=db_path,
        )
        results[name] = res
        m = res.metrics
        row = {"strategy": name, **m}
        rows_for_csv.append({k: v for k, v in row.items() if not isinstance(v, dict)})
        print(
            f"[{name}] ret={m['total_return']:+.2%} | excess={m.get('excess_return') or 0:+.2%} "
            f"| mdd={m['max_drawdown']:+.2%} | sharpe={m['sharpe_ratio']:.2f} "
            f"| trades={m['trade_count']} | win={m['win_rate']:.1%} | pf={m.get('profit_factor')} "
            f"| fees={m['total_fees_paid']:.0f}",
            flush=True,
        )

    summary_payload = {name: res.metrics for name, res in results.items()}
    (out_dir / "summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if rows_for_csv:
        fieldnames = list(rows_for_csv[0].keys())
        with (out_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as fid:
            writer = csv.DictWriter(fid, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows_for_csv)

    # Save trade blotter & daily NAV curve for each strategy
    details_dir = out_dir / "details"
    details_dir.mkdir(parents=True, exist_ok=True)
    for name, res in results.items():
        _write_trades_csv(details_dir / f"{name}_trades.csv", res.trades)
        _write_nav_csv(details_dir / f"{name}_nav.csv", res.daily_nav)

    print(f"回测报告已保存: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
