"""CLI runner for daily 5-Tranche Sector ETF Rotation Paper Trading shadow accounts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from Debug.etf_paper_trading import (
    init_default_etf_paper_accounts,
    reset_etf_paper_account,
    step_all_etf_paper_accounts,
)
from web.etf_paper_payload import build_etf_paper_dashboard


def parse_args():
    parser = argparse.ArgumentParser(description="行业 ETF 5-Tranche 轮动实盘模拟盘每日增量推进工具。")
    parser.add_argument("--init", action="store_true", help="初始化默认 ETF 模拟盘账户（幂等）。")
    parser.add_argument("--step", action="store_true", help="推进全部（或指定）ETF 模拟盘账户至最新日线。")
    parser.add_argument("--status", action="store_true", help="打印各 ETF 模拟账户净值、汇总持仓与次日开盘调仓计划。")
    parser.add_argument("--reset", action="store_true", help="清空指定账户历史并重新初始化（需配合 --account）。")
    parser.add_argument("--account", default=None, help="指定账户 ID（如 etf_multimom_invvol_5t / etf_multimom_chanveto_5t）。")
    parser.add_argument("--start-date", default=None, help="首次初始化起始日期 YYYY-MM-DD（默认回溯最近 20 个交易日建立 5 份初始仓位）。")
    parser.add_argument("--bootstrap-days", type=int, default=20, help="未指定 --start-date 时的默认初始化回溯交易日数（默认 20）。")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    return parser.parse_args()


def _print_status(db_path: Path, account_id: str | None = None) -> None:
    dash = build_etf_paper_dashboard(account_id=account_id, db_path=db_path, include_ranking=True)
    if not dash.get("available"):
        print(dash.get("message") or "ETF 模拟盘暂不可用")
        return

    print("=== 行业 ETF 5-Tranche 模拟盘状态 ===")
    for a in dash["accounts"]:
        print(
            f"[{a['id']}] {a['name']}\n"
            f"  权益={a['equity']:,.2f} ({a['total_return']:+.2%}) | 持仓板块={a['unique_holdings']} | "
            f"调仓笔数={a['rebalance_count']} | 区间={a['start_date']} ~ {a['last_processed_date']}"
        )

    sel = dash["selected_account"]
    k = sel["kpis"]
    print(f"\n--- 当前聚焦账户: {sel['id']} ({sel['name']}) ---")
    print(
        f"  权益={k['equity']:,.2f} (累计 {k['total_return']:+.2%} | 沪深300 {k['benchmark_return'] or 0:+.2%} | "
        f"26行业等权 {k['ew_return'] or 0:+.2%}) | MDD={k['max_drawdown']:+.2%} | Sharpe={k['sharpe_ratio']:+.2f} | "
        f"仓位={k['exposure']:.1%}"
    )

    if dash["aggregated_holdings"]:
        print("  汇总持仓（跨 5 份子仓）:")
        for h in dash["aggregated_holdings"]:
            trs = ",".join(f"#{t}" for t in h["tranches"])
            print(
                f"    {h['code']} {h['name']:<6} -> {h['etf_code']} {h['etf_name']:<8} | "
                f"权重={h['weight']:.1%} | 市值={h['market_value']:,.0f} | 持有子仓=[{trs}]"
            )

    plan = dash.get("pending_plan")
    if plan:
        print(
            f"\n  次日开盘调仓计划（信号日 {plan['signal_date']} 收盘 -> 活跃子仓 Tranche #{plan['tranche_id']}，"
            f"子仓权益 {plan['tranche_equity']:,.0f}）:"
        )
        for act in plan.get("actions") or []:
            print(
                f"    [{act['side'].upper():<4}] {act['code']} {act['name']:<6} ({act['etf_code']} {act['etf_name']}) | "
                f"权重 {act['current_weight']:.1%} -> {act['target_weight']:.1%} ({act['delta_weight']:+.1%}, 约 {act['est_notional']:+,.0f} 元)"
            )


def main() -> None:
    args = parse_args()
    db_path = Path(args.db_path)

    if args.init:
        created = init_default_etf_paper_accounts(db_path=db_path)
        print(f"初始化 ETF 模拟盘账户完成，新建: {created or '无（已存在）'}")

    if args.reset:
        if not args.account:
            raise ValueError("使用 --reset 时必须指定 --account")
        reset_etf_paper_account(args.account, db_path=db_path)
        print(f"已重置账户: {args.account}")

    if args.step:
        results = step_all_etf_paper_accounts(
            db_path=db_path,
            account_id=args.account,
            start_date=args.start_date,
            default_bootstrap_days=args.bootstrap_days,
        )
        print("推进结果:", json.dumps(results, ensure_ascii=False, indent=2))

    if args.status or not any([args.init, args.reset, args.step]):
        _print_status(db_path, args.account)


if __name__ == "__main__":
    main()
