"""Backfill 9-year QFQ daily bars (2018-01-01 ~ present) for flagship pre-2018 cross-asset A-share ETFs via TDX.

Registers them in `stock_info` under `industry = '跨资产防御ETF'` (isolated from A-share equities and
`ETF追踪的指数`) and writes `DAY` bars idempotently via `INSERT OR IGNORE`.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Common.CEnum import AUTYPE, DATA_FIELD, KL_TYPE
from DataAPI.TdxAPI import CTdxAPI
from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH

CROSS_ASSET_ETF_INDUSTRY = "跨资产防御ETF"

# Flagship A-share tradable cross-asset ETFs ALL listed before 2018-01-01 (zero survivorship/listing bias)
CROSS_ASSET_ETFS: Tuple[Tuple[str, str, str], ...] = (
    ("518880.SH", "黄金ETF", "gold"),
    ("511010.SH", "5年国债ETF", "bond_5y"),
    ("511260.SH", "10年国债ETF", "bond_10y"),
    ("511880.SH", "银华日利ETF", "cash_mmf"),
    ("513100.SH", "纳指ETF", "us_nasdaq"),
    ("513500.SH", "标普500ETF", "us_sp500"),
    ("159920.SZ", "恒生ETF", "hk_hsi"),
    ("510880.SH", "红利ETF", "cn_dividend"),
    ("510300.SH", "沪深300ETF", "cn_csi300"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="通过本地 TDX 回补跨资产防御 ETF（黄金/国债/货币/美股/港股/红利）9 年日线历史。")
    parser.add_argument("--begin-date", default="2018-01-01")
    parser.add_argument("--end-date", default="2026-12-12")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    args = parser.parse_args()

    db_path = Path(args.db_path)
    t0 = time.time()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

    CTdxAPI.do_init()
    ok = 0
    total_inserted = 0
    fails: List[str] = []

    try:
        with sqlite3.connect(db_path) as conn:
            for code, name, role in CROSS_ASSET_ETFS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO stock_info (code, name, industry, area, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (code, name, CROSS_ASSET_ETF_INDUSTRY, role, now_str),
                )
                try:
                    api = CTdxAPI(
                        code,
                        k_type=KL_TYPE.K_DAY,
                        begin_date=args.begin_date,
                        end_date=args.end_date,
                        autype=AUTYPE.QFQ,
                    )
                    klus = list(api.get_kl_data())
                    if not klus:
                        fails.append(f"{code}(empty)")
                        continue
                    rows = []
                    for klu in klus:
                        d_slash = f"{klu.time.year:04d}/{klu.time.month:02d}/{klu.time.day:02d}"
                        ts_str = f"{klu.time.year:04d}-{klu.time.month:02d}-{klu.time.day:02d} 00:00:00"
                        metric = getattr(klu.trade_info, "metric", {}) or {}
                        vol = float(metric.get(DATA_FIELD.FIELD_VOLUME) or 0.0)
                        amt = metric.get(DATA_FIELD.FIELD_TURNOVER)
                        tr = metric.get(DATA_FIELD.FIELD_TURNRATE)
                        rows.append(
                            (
                                code,
                                "DAY",
                                d_slash,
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
                    ok += 1
                    ret_tot = (rows[-1][7] / max(rows[0][7], 1e-8) - 1.0) * 100.0
                    print(
                        f"  {code:<10} {name:<10} ({role:<11}): bars={len(rows):4d} "
                        f"({rows[0][2]} ~ {rows[-1][2]}) qfq_tot={ret_tot:+6.1f}% new={ins}",
                        flush=True,
                    )
                except Exception as exc:
                    fails.append(f"{code}({exc})")
            conn.commit()
    finally:
        CTdxAPI.do_close()

    print(
        f"\n跨资产 ETF 回补完成: 成功 {ok}/{len(CROSS_ASSET_ETFS)}, 新增 {total_inserted} 行, "
        f"耗时 {time.time() - t0:.1f}s, 失败={fails}",
        flush=True,
    )


if __name__ == "__main__":
    main()
