"""Unit tests for 5-Tranche Sector ETF Rotation Paper Trading engine & web dashboard payload."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from Debug.etf_paper_trading import (
    SECTOR_INDEX_TO_ETF,
    init_default_etf_paper_accounts,
    reset_etf_paper_account,
    step_all_etf_paper_accounts,
    step_etf_paper_account,
)
from Debug.etf_rotation import CURATED_SECTOR_POOL
from web.etf_paper_payload import build_etf_paper_dashboard


def _build_synthetic_etf_db(db_path: Path, n_days: int = 80) -> list[str]:
    """Create a self-contained SQLite DB with 4 sector indices + CSI300 over `n_days` trading days."""
    # Use 4 real codes from CURATED_SECTOR_POOL:
    # - 000932.SH (中证消费): steady low-vol uptrend
    # - 399987.SZ (中证酒): strong higher-vol uptrend
    # - 399814.SZ (大农业): moderate uptrend
    # - 000685.SH (科创芯片): downtrend (must be filtered out by abs trend MA20!)
    codes_meta = [
        ("000932.SH", "中证消费"),
        ("399987.SZ", "中证酒"),
        ("399814.SZ", "大农业"),
        ("000685.SH", "科创芯片"),
        ("000300.SH", "沪深300"),
    ]
    d0 = datetime(2026, 1, 5)
    dates = []
    cur = d0
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)

    rows = []
    for idx, d in enumerate(dates):
        d_slash = d.replace("-", "/")
        ts = f"{d} 00:00:00"
        # Low-vol steady uptrend
        c1 = 100.0 * (1.003 ** idx)
        # Higher-vol strong uptrend (oscillates +-2% around trend)
        osc = 1.0 + (0.025 if idx % 2 == 0 else -0.025)
        c2 = 100.0 * (1.004 ** idx) * osc
        # Moderate steady uptrend
        c3 = 100.0 * (1.002 ** idx)
        # Clear downtrend (below MA20)
        c4 = 100.0 * (0.996 ** idx)
        # Flat benchmark
        cb = 4000.0 + idx * 1.5

        for code, px in (
            ("000932.SH", c1),
            ("399987.SZ", c2),
            ("399814.SZ", c3),
            ("000685.SH", c4),
            ("000300.SH", cb),
        ):
            rows.append((code, "DAY", d_slash, ts, px * 0.999, px * 1.005, px * 0.995, px, 1e6, 1e8))

    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE stock_info (code TEXT PRIMARY KEY, name TEXT, industry TEXT, area TEXT);
            CREATE TABLE kline_data (
                code TEXT, kl_type TEXT, date TEXT, timestamp TEXT,
                open REAL, high REAL, low REAL, close REAL, volume REAL, amount REAL
            );
            """
        )
        conn.executemany(
            "INSERT INTO stock_info VALUES (?, ?, 'ETF追踪的指数', '')",
            codes_meta,
        )
        conn.executemany(
            "INSERT INTO kline_data VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    return dates


def test_sector_index_to_etf_map_covers_all_26_curated_sectors():
    assert set(CURATED_SECTOR_POOL) == set(SECTOR_INDEX_TO_ETF.keys())
    for code, (etf_code, etf_name) in SECTOR_INDEX_TO_ETF.items():
        assert etf_code.endswith((".SH", ".SZ"))
        assert etf_name.endswith("ETF")


def test_etf_paper_5tranche_strict_causality_invvol_and_idempotency(tmp_path: Path):
    db_path = tmp_path / "etf_paper.db"
    dates = _build_synthetic_etf_db(db_path, n_days=80)

    created1 = init_default_etf_paper_accounts(db_path=db_path)
    assert set(created1) == {"etf_multimom_invvol_5t", "etf_multimom_chanveto_5t"}
    assert init_default_etf_paper_accounts(db_path=db_path) == []

    # Step Day 1 (dates[50]): Decision at T close ONLY -> 0 executions today, schedules Tranche #0 for T+1 open!
    r1 = step_etf_paper_account(
        "etf_multimom_invvol_5t",
        db_path=db_path,
        start_date=dates[50],
        up_to_date=dates[50],
    )
    assert r1["days_processed"] == 1
    assert r1["rebalances_executed"] == 0
    assert r1["pending_tranche"] == 0

    dash1 = build_etf_paper_dashboard(account_id="etf_multimom_invvol_5t", db_path=db_path)
    assert dash1["available"] is True
    assert len(dash1["aggregated_holdings"]) == 0  # Strictly zero same-day fill!
    plan1 = dash1["pending_plan"]
    assert plan1 is not None and plan1["tranche_id"] == 0
    # Downtrending 000685.SH must NOT be selected
    assert "000685.SH" not in plan1["target_weights"]
    # Low-vol steady uptrend (000932.SH) must receive strictly higher InvVol weight than high-vol 399987.SZ!
    assert plan1["target_weights"]["000932.SH"] > plan1["target_weights"]["399987.SZ"]

    # Step Day 2 (dates[51]): Tranche #0 executes at T+1 open; Tranche #1 scheduled for T+2!
    r2 = step_etf_paper_account(
        "etf_multimom_invvol_5t",
        db_path=db_path,
        up_to_date=dates[51],
    )
    assert r2["days_processed"] == 1
    assert r2["rebalances_executed"] == 3
    assert r2["pending_tranche"] == 1

    # Idempotent repeat on dates[51]: must process 0 days and 0 trades
    r2_dup = step_etf_paper_account(
        "etf_multimom_invvol_5t",
        db_path=db_path,
        up_to_date=dates[51],
    )
    assert r2_dup["days_processed"] == 0
    assert r2_dup["rebalances_executed"] == 0

    # Advance through dates[65]: all 5 tranches should be invested & profitable on uptrending sectors
    r3 = step_etf_paper_account(
        "etf_multimom_invvol_5t",
        db_path=db_path,
        up_to_date=dates[65],
    )
    assert r3["days_processed"] == 14

    dash = build_etf_paper_dashboard(account_id="etf_multimom_invvol_5t", db_path=db_path)
    k = dash["selected_account"]["kpis"]
    assert k["trading_days"] == 16
    assert k["exposure"] > 0.90
    assert k["total_return"] > 0.0
    assert all(t["exposure"] > 0.90 for t in dash["tranches"])
    assert len(dash["sector_ranking_26"]) == 4
    assert all(h["etf_code"] for h in dash["aggregated_holdings"])
    assert "000685.SH" not in {h["code"] for h in dash["aggregated_holdings"]}

    # Reset works cleanly
    reset_etf_paper_account("etf_multimom_invvol_5t", db_path=db_path)
    dash_reset = build_etf_paper_dashboard(account_id="etf_multimom_invvol_5t", db_path=db_path)
    assert dash_reset["selected_account"]["kpis"]["trading_days"] == 0
    assert dash_reset["selected_account"]["kpis"]["equity"] == pytest.approx(1_000_000.0)


def test_step_all_etf_paper_accounts_smoke(tmp_path: Path):
    db_path = tmp_path / "etf_all.db"
    _build_synthetic_etf_db(db_path, n_days=75)
    results = step_all_etf_paper_accounts(db_path=db_path, default_bootstrap_days=10)
    assert len(results) == 2
    assert {r["account_id"] for r in results} == {"etf_multimom_invvol_5t", "etf_multimom_chanveto_5t"}
    assert all(r["days_processed"] == 10 for r in results)
