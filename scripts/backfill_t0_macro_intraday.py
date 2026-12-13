"""Backfill intraday `60M` and `30M` QFQ bars for flagship A-share `T+0` Macro ETFs via local TDX (`CTdxAPI`).

Targets the 6 pre-2018 high-liquidity `T+0` macro ETFs (zero stamp duty, intraday buy & sell allowed):
  - 518880.SH (黄金ETF / Gold)
  - 513500.SH (标普500ETF / US S&P 500)
  - 513100.SH (纳指ETF / US Nasdaq-100)
  - 159920.SZ (恒生ETF / HK Hang Seng)
  - 511260.SH (10年国债ETF / China 10Y Treasury)
  - 511010.SH (5年国债ETF / China 5Y Treasury)
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Common.CEnum import AUTYPE, DATA_FIELD, KL_TYPE
from DataAPI.TdxAPI import CTdxAPI
from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH

T0_MACRO_ETFS: Tuple[Tuple[str, str, str], ...] = (
    ("518880.SH", "黄金ETF", "Gold"),
    ("513500.SH", "标普500ETF", "US_SP500"),
    ("513100.SH", "纳指ETF", "US_Nasdaq"),
    ("159920.SZ", "恒生ETF", "HK_HSI"),
    ("511260.SH", "10年国债ETF", "Bond_10Y"),
    ("511010.SH", "5年国债ETF", "Bond_5Y"),
)

KL_TYPE_SPECS = (
    (KL_TYPE.K_60M, "60M"),
    (KL_TYPE.K_30M, "30M"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="回补 6 只高流动性 T+0 宏观 ETF 的 60M / 30M QFQ 分钟线数据至 chan.db。")
    parser.add_argument("--begin-date", default="2018-01-01")
    parser.add_argument("--end-date", default="2026-12-12")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    args = parser.parse_args()

    db_path = Path(args.db_path)
    t0 = time.time()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

    CTdxAPI.do_init()
    total_inserted = 0
    fails: List[str] = []

    try:
        with sqlite3.connect(db_path) as conn:
            for kl_enum, kl_name in KL_TYPE_SPECS:
                print(f"\n=== 回补 {kl_name} 周期 ({args.begin_date} ~ {args.end_date}) ===", flush=True)
                for code, name, label in T0_MACRO_ETFS:
                    try:
                        api = CTdxAPI(
                            code,
                            k_type=kl_enum,
                            begin_date=args.begin_date,
                            end_date=args.end_date,
                            autype=AUTYPE.QFQ,
                        )
                        klus = list(api.get_kl_data())
                        if not klus:
                            fails.append(f"{code}:{kl_name}(empty)")
                            print(f"  {code:<10} {name:<10} [{kl_name}]: EMPTY", flush=True)
                            continue
                        rows = []
                        for klu in klus:
                            d_str = klu.time.to_str()
                            ts_str = (
                                f"{klu.time.year:04d}-{klu.time.month:02d}-{klu.time.day:02d} "
                                f"{klu.time.hour:02d}:{klu.time.minute:02d}:00"
                            )
                            metric = getattr(klu.trade_info, "metric", {}) or {}
                            vol = float(metric.get(DATA_FIELD.FIELD_VOLUME) or 0.0)
                            amt = metric.get(DATA_FIELD.FIELD_TURNOVER)
                            tr = metric.get(DATA_FIELD.FIELD_TURNRATE)
                            rows.append(
                                (
                                    code,
                                    kl_name,
                                    d_str,
                                    ts_str,
                                    float(klu.open),
                                    float(klu.high),
                                    float(klu.low),
                                    float(klu.close),
                                    vol,
                                    float(amt) if amt is not None else None,
                                    float(tr) if tr is not None else None,
                                    now_str,
                                    now_str,
                                )
                            )
                        before = conn.total_changes
                        conn.executemany(
                            """
                            INSERT OR IGNORE INTO kline_data (
                                code, kl_type, date, timestamp,
                                open, high, low, close, volume, amount, turnover_rate,
                                created_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            rows,
                        )
                        ins = conn.total_changes - before
                        total_inserted += ins
                        print(
                            f"  {code:<10} {name:<10} ({label:<9}) [{kl_name}]: bars={len(rows):5d} "
                            f"({rows[0][3][:16]} ~ {rows[-1][3][:16]}) new={ins}",
                            flush=True,
                        )
                    except Exception as exc:
                        fails.append(f"{code}:{kl_name}({exc})")
                        print(f"  {code:<10} {name:<10} [{kl_name}]: ERR {exc}", flush=True)
            conn.commit()
    finally:
        CTdxAPI.do_close()

    print(
        f"\nT+0 宏观 ETF 分钟线回补完成: 新增 {total_inserted} 行, 耗时 {time.time() - t0:.1f}s, 失败={fails}",
        flush=True,
    )


if __name__ == "__main__":
    main()
