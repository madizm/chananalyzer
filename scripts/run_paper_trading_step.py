"""CLI runner for daily & interactive Chan BSP Paper Trading tracking."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Debug.bsp_paper_trading import (
    DEFAULT_DB_PATH,
    close_paper_position,
    init_default_paper_accounts,
    record_manual_fill,
    skip_paper_order,
    step_all_paper_accounts,
)


def parse_args():
    parser = argparse.ArgumentParser(description="缠论 BSP 实盘模拟盘（Paper Trading）每日增量推进与人工校对工具。")
    parser.add_argument("--init", action="store_true", help="初始化默认模拟盘账户（幂等，不覆盖已有数据）。")
    parser.add_argument("--step", action="store_true", help="推进全部（或指定）账户至最新 30M 行情并拉取最新扫描挂单。")
    parser.add_argument("--status", action="store_true", help="打印各模拟账户当前净值、持仓与待执行挂单摘要。")
    parser.add_argument("--account", default=None, help="指定单个账户ID（如 top300_ind2_atr12 / top300_ind3_ma40 / manual_live）。")
    parser.add_argument("--run-id", type=int, default=None, help="可选：指定要摄入的扫描 run_id。")
    parser.add_argument("--no-ingest", action="store_true", help="仅推进已有持仓与挂单，不摄入新扫描信号。")
    parser.add_argument("--record-fill", type=int, default=None, help="手动确认成交的 pending 订单ID。")
    parser.add_argument("--fill-price", type=float, default=None, help="配合 --record-fill：真实成交价。")
    parser.add_argument("--shares", type=float, default=None, help="配合 --record-fill：真实成交股数（默认使用建议股数）。")
    parser.add_argument("--fill-time", default=None, help="配合 --record-fill：成交时间（YYYY/MM/DD HH:MM）。")
    parser.add_argument("--skip-order", type=int, default=None, help="跳过指定的 pending 订单ID。")
    parser.add_argument("--close-position", type=int, default=None, help="手动平仓指定的持仓ID。")
    parser.add_argument("--exit-price", type=float, default=None, help="配合 --close-position：真实平仓价。")
    parser.add_argument("--exit-reason", default="manual_close")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    return parser.parse_args()


def _print_status(db_path: Path, account_id: str | None = None) -> None:
    if not db_path.exists():
        print("数据库不存在。")
        return
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='paper_accounts'"
        ).fetchone()
        if not has_tbl:
            print("尚未初始化模拟盘表，请先运行 --init。")
            return
        if account_id:
            accs = conn.execute("SELECT * FROM paper_accounts WHERE id = ?", (account_id,)).fetchall()
        else:
            accs = conn.execute("SELECT * FROM paper_accounts ORDER BY id").fetchall()

        print("=== 模拟盘账户状态 ===")
        for a in accs:
            aid = a["id"]
            pos_rows = conn.execute(
                "SELECT * FROM paper_positions WHERE account_id = ? AND status = 'open'", (aid,)
            ).fetchall()
            pend_rows = conn.execute(
                "SELECT * FROM paper_orders WHERE account_id = ? AND status = 'pending' ORDER BY quality_prob DESC",
                (aid,),
            ).fetchall()
            tr_cnt = conn.execute(
                "SELECT COUNT(*) FROM paper_trades WHERE account_id = ?", (aid,)
            ).fetchone()[0]
            mv = sum(float(p["shares"]) * float(p["last_price"]) for p in pos_rows)
            eq = float(a["cash"]) + mv
            ret = (eq / float(a["initial_capital"]) - 1.0) * 100.0
            print(
                f"[{aid}] ({a['mode']}) {a['name']}\n"
                f"  总权益={eq:,.2f} ({ret:+.2f}%) | 现金={float(a['cash']):,.2f} | 市值={mv:,.2f} | "
                f"持仓={len(pos_rows)} | 待执行挂单={len(pend_rows)} | 历史成交={tr_cnt} | 最后推进={a['last_processed_bar']}"
            )
            if pend_rows:
                print("  待执行挂单:")
                for o in pend_rows[:10]:
                    qp = float(o["quality_prob"] or 0.0) * 100.0
                    wt = float(o["target_weight"] or 0.0) * 100.0
                    print(
                        f"    #{o['id']} {o['code']} {o['name']} ({o['industry']}) | "
                        f"信号价={float(o['signal_price']):.2f} Q={qp:.1f}% 建议仓位={wt:.1f}% ({int(o['target_shares'] or 0)}股)"
                    )


def main():
    args = parse_args()
    db_path = Path(args.db_path)

    if args.init:
        created = init_default_paper_accounts(db_path=db_path)
        print(f"初始化模拟盘账户完成，新建: {created or '无（已存在）'}")

    if args.record_fill is not None:
        if args.fill_price is None:
            raise ValueError("使用 --record-fill 时必须指定 --fill-price")
        res = record_manual_fill(
            args.record_fill,
            fill_price=args.fill_price,
            shares=args.shares,
            fill_time=args.fill_time,
            db_path=db_path,
        )
        print("已录入成交:", json.dumps(res, ensure_ascii=False))

    if args.skip_order is not None:
        res = skip_paper_order(args.skip_order, db_path=db_path)
        print("已跳过挂单:", json.dumps(res, ensure_ascii=False))

    if args.close_position is not None:
        if args.exit_price is None:
            raise ValueError("使用 --close-position 时必须指定 --exit-price")
        res = close_paper_position(
            args.close_position,
            exit_price=args.exit_price,
            exit_reason=args.exit_reason,
            db_path=db_path,
        )
        print("已手动平仓:", json.dumps(res, ensure_ascii=False))

    if args.step:
        results = step_all_paper_accounts(
            db_path=db_path,
            account_id=args.account,
            ingest_signals=not args.no_ingest,
            run_id=args.run_id,
        )
        print("推进结果:", json.dumps(results, ensure_ascii=False, indent=2))

    if args.status or not any(
        [args.init, args.step, args.record_fill is not None, args.skip_order is not None, args.close_position is not None]
    ):
        _print_status(db_path, args.account)


if __name__ == "__main__":
    main()
