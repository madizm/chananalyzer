"""CLI runner for daily Cross-Asset All-Weather (A4/B4/B7) Shadow Paper Trading accounts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Debug.allweather_paper_trading import (
    init_default_aw_paper_accounts,
    reset_aw_paper_account,
    step_all_aw_paper_accounts,
)
from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from web.allweather_paper_payload import build_aw_paper_dashboard


def parse_args():
    parser = argparse.ArgumentParser(description="跨资产全天候（A4/B4/B7/B7+缠论/A6+缠论）实盘模拟盘每日增量推进工具。")
    parser.add_argument("--init", action="store_true", help="初始化默认跨资产全天候模拟账户（幂等）。")
    parser.add_argument("--step", action="store_true", help="推进全部（或指定）全天候账户至最新日线。")
    parser.add_argument("--status", action="store_true", help="打印各全天候账户净值、宏观资产权重与底层穿透 ETF 清单。")
    parser.add_argument("--reset", action="store_true", help="清空指定账户历史并重置（需配合 --account）。")
    parser.add_argument("--account", default=None, help="指定账户 ID（aw_global_rp_b4 / aw_global_trend_rp_b7 / aw_global_chan_b7 / aw_domestic_rp_a4 / aw_domestic_chan_a6）。")
    parser.add_argument("--start-date", default=None, help="首次初始化起始日期 YYYY-MM-DD（默认回溯近 60 个交易日）。")
    parser.add_argument("--bootstrap-days", type=int, default=60, help="默认初始化回溯交易日数（默认 60）。")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    return parser.parse_args()


def _print_status(db_path: Path, account_id: str | None = None) -> None:
    dash = build_aw_paper_dashboard(account_id=account_id, db_path=db_path)
    if not dash.get("available"):
        print(dash.get("message") or "全天候模拟盘暂不可用")
        return

    print("=== 跨资产全天候模拟盘状态 ===")
    for a in dash["accounts"]:
        print(
            f"[{a['id']}] {a['name']}\n"
            f"  权益={a['equity']:,.2f} ({a['total_return']:+.2%}) | 再平衡笔数={a['rebalance_count']} | "
            f"区间={a['start_date']} ~ {a['last_processed_date']}"
        )

    sel = dash["selected_account"]
    k = sel["kpis"]
    print(f"\n--- 当前聚焦账户: {sel['id']} ({sel['name']}) ---")
    print(
        f"  权益={k['equity']:,.2f} (累计 {k['total_return']:+.2%} | 纯A股轮动 {k['a_sector_return'] or 0:+.2%} | "
        f"沪深300 {k['csi300_return'] or 0:+.2%}) | MDD={k['max_drawdown']:+.2%} | "
        f"Sharpe={k['sharpe_ratio']:+.2f} (超额={k['excess_sharpe_ratio']:+.2f}) | "
        f"距下次再平衡={k['days_until_rebalance']}日 (偏离 {k['l1_drift']:.1%})"
    )

    if dash["lookthrough_etfs"]:
        print("  穿透底层场内 ETF 执行清单:")
        for r in dash["lookthrough_etfs"]:
            print(
                f"    [{r['category']:<11}] {r['etf_code']:<10} {r['etf_name']:<12} | "
                f"权重={r['weight']:5.1%} | 金额=¥{r['notional']:>10,.0f} ({r['underlying_name']})"
            )


def main() -> None:
    args = parse_args()
    db_path = Path(args.db_path)

    if args.init:
        created = init_default_aw_paper_accounts(db_path=db_path)
        print(f"初始化全天候模拟盘完成，新建: {created or '无（已存在）'}")

    if args.reset:
        if not args.account:
            raise ValueError("使用 --reset 时必须指定 --account")
        reset_aw_paper_account(args.account, db_path=db_path)
        print(f"已重置账户: {args.account}")

    if args.step:
        results = step_all_aw_paper_accounts(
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
