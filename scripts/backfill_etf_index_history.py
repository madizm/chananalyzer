"""Backfill multi-year DAY history (default 2018-01-01 ~ present) for tracked ETF indices via TDX.

Uses strictly additive `INSERT OR IGNORE` on `(code, kl_type, date)` so existing bars
in `chan.db` are never modified or overwritten.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Common.CEnum import AUTYPE, DATA_FIELD, KL_TYPE
from Common.ModelUniverse import TRACKED_INDEX_INDUSTRY
from DataAPI.TdxAPI import CTdxAPI
from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from Debug.etf_rotation import BROAD_STYLE_POOL, CURATED_SECTOR_POOL


def _resolve_codes(conn: sqlite3.Connection, mode: str) -> List[str]:
    if mode == "curated":
        return sorted(set(CURATED_SECTOR_POOL) | set(BROAD_STYLE_POOL) | {"000300.SH"})
    rows = conn.execute(
        "SELECT code FROM stock_info WHERE industry = ? ORDER BY code",
        (TRACKED_INDEX_INDUSTRY,),
    ).fetchall()
    return [str(r[0]) for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description="通过 TDX 补齐追踪指数多年度日线历史至 chan.db。")
    parser.add_argument("--mode", choices=["all_tracked", "curated"], default="all_tracked")
    parser.add_argument("--begin-date", default="2018-01-01")
    parser.add_argument("--end-date", default="2026-12-12")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    args = parser.parse_args()

    db_path = Path(args.db_path)
    t0 = time.time()
    with sqlite3.connect(db_path) as conn:
        codes = _resolve_codes(conn, args.mode)

    print(
        f"准备通过 TDX 补齐 {len(codes)} 只追踪指数日线历史 ({args.begin_date} ~ {args.end_date})...",
        flush=True,
    )

    CTdxAPI.do_init()
    total_inserted = 0
    ok_codes = 0
    fail_codes: List[str] = []
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

    try:
        with sqlite3.connect(db_path) as conn:
            for idx, code in enumerate(codes, start=1):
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
                        fail_codes.append(f"{code}(empty)")
                        continue
                    rows_to_insert = []
                    for klu in klus:
                        d_slash = f"{klu.time.year:04d}/{klu.time.month:02d}/{klu.time.day:02d}"
                        ts_str = f"{klu.time.year:04d}-{klu.time.month:02d}-{klu.time.day:02d} 00:00:00"
                        metric = getattr(klu.trade_info, "metric", {}) or {}
                        vol = float(metric.get(DATA_FIELD.FIELD_VOLUME) or 0.0)
                        amt = metric.get(DATA_FIELD.FIELD_TURNOVER)
                        tr = metric.get(DATA_FIELD.FIELD_TURNRATE)
                        rows_to_insert.append(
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
                    before_changes = conn.total_changes
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO kline_data (
                            code, kl_type, date, timestamp,
                            open, high, low, close, volume, amount, turnover_rate,
                            created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        rows_to_insert,
                    )
                    inserted = conn.total_changes - before_changes
                    total_inserted += inserted
                    ok_codes += 1
                    if idx % 20 == 0 or idx == len(codes):
                        conn.commit()
                        print(
                            f"  [{idx:3d}/{len(codes)}] {code}: fetched={len(klus)} "
                            f"({rows_to_insert[0][2]} ~ {rows_to_insert[-1][2]}), new={inserted}",
                            flush=True,
                        )
                except Exception as exc:
                    fail_codes.append(f"{code}({exc})")
            conn.commit()
    finally:
        CTdxAPI.do_close()

    print(
        f"\n补齐完成: 成功={ok_codes}/{len(codes)}, 失败={len(fail_codes)}, "
        f"新增日线={total_inserted} 条 ({time.time() - t0:.1f}s)",
        flush=True,
    )
    if fail_codes:
        print(f"失败标的: {', '.join(fail_codes[:10])}", flush=True)


if __name__ == "__main__":
    main()
