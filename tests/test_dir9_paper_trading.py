"""Unit tests for Paper Trading tracking engine, drift audit, manual fills, and `/paper` payload."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from Debug.bsp_paper_trading import (
    close_paper_position,
    init_default_paper_accounts,
    record_manual_fill,
    skip_paper_order,
    step_all_paper_accounts,
    step_paper_account,
)
from web.paper_payload import build_paper_dashboard


def _build_mini_paper_db(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE stock_info (code TEXT PRIMARY KEY, name TEXT, industry TEXT, area TEXT);
            CREATE TABLE kline_data (
                code TEXT, kl_type TEXT, date TEXT, timestamp TEXT,
                open REAL, high REAL, low REAL, close REAL, volume REAL, amount REAL
            );
            CREATE TABLE bsp_probability_scan_runs (
                id INTEGER PRIMARY KEY, started_at TEXT, finished_at TEXT, model_name TEXT,
                target_group TEXT, target_bsp_types TEXT, dependency_bsp_types TEXT,
                signal_sides TEXT, thresholds TEXT, failures TEXT, summary_json TEXT,
                begin_time TEXT, end_time TEXT, min_prob REAL, recent_bars INTEGER,
                scan_code_count INTEGER, success_code_count INTEGER, failure_code_count INTEGER,
                candidate_count INTEGER, filtered_count INTEGER, buy_candidate_count INTEGER,
                sell_candidate_count INTEGER, created_at TEXT, universe TEXT
            );
            CREATE TABLE bsp_probability_scan_signals (
                id INTEGER PRIMARY KEY, run_id INTEGER, model_name TEXT, target_group TEXT,
                target_bsp_types TEXT, code TEXT, signal_side TEXT, open_time TEXT, signal_time TEXT,
                decision_time TEXT, bi_idx INTEGER, klu_idx INTEGER, price REAL, probability REAL,
                quality_probability REAL, composite_score REAL, attributions_json TEXT,
                top_reasons TEXT, hit_min_prob INTEGER, threshold_hits TEXT, feature_snapshot_json TEXT
            );
            """
        )
        conn.executemany(
            "INSERT INTO stock_info VALUES (?, ?, ?, '')",
            [
                ("000001", "股A", "元器件"),
                ("000002", "股B", "元器件"),
                ("000003", "股C", "元器件"),
                ("000004", "股D", "银行"),
                ("000300.SH", "沪深300", "ETF追踪的指数"),
            ],
        )
        # Daily turnover so all 4 stocks are inside Top300
        day_rows = []
        for d in ("2026-05-01", "2026-05-04", "2026-05-05"):
            d_slash = d.replace("-", "/")
            for code, amt in (("000001", 80000), ("000002", 70000), ("000003", 60000), ("000004", 50000)):
                day_rows.append((code, "DAY", d_slash, f"{d} 00:00:00", 10.0, 10.1, 9.9, 10.0, 10000, amt))
        # 30M bars across May 4 -> May 5
        m30_rows = []
        bars_spec = [
            # Day 1 (May 4): signal emitted at 10:00, filled at 10:30 open; intraday spike to 11.5 CANNOT exit (T+1!)
            ("2026/05/04 10:00", "2026-05-04 10:00:00", 10.0, 10.1, 9.9, 10.0),
            ("2026/05/04 10:30", "2026-05-04 10:30:00", 10.1, 11.6, 10.0, 10.5),
            ("2026/05/04 15:00", "2026-05-04 15:00:00", 10.5, 11.6, 10.4, 10.6),
            # Day 2 (May 5): hits +12% take-profit cleanly (>= 10.1 * 1.0005 * 1.12 = 11.318)
            ("2026/05/05 10:00", "2026-05-05 10:00:00", 10.7, 11.5, 10.6, 11.4),
            ("2026/05/05 15:00", "2026-05-05 15:00:00", 11.4, 11.5, 11.2, 11.3),
        ]
        for d_s, ts, o, h, l, c in bars_spec:
            for code in ("000001", "000002", "000003", "000004"):
                m30_rows.append((code, "30M", d_s, ts, o, h, l, c, 500000, 50000))
            m30_rows.append(("000300.SH", "30M", d_s, ts, 4000.0, 4020.0, 3990.0, 4010.0, 1000000, 100000))
        conn.executemany("INSERT INTO kline_data VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", day_rows + m30_rows)

        # Scan Run #1 on May 4 10:00
        conn.execute(
            """
            INSERT INTO bsp_probability_scan_runs VALUES (
                1, '2026-05-04', '2026-05-04', 'demo8_stability', 'first', '["1"]', '[]',
                '["buy"]', '[0.6]', '{}', '{}', '2026-01-01', NULL, 0.6, 48, 4, 4, 0, 4, 4, 4, 0,
                '2026-05-04', 'equity'
            )
            """
        )
        # 3 stocks in 元器件 + 1 in 银行, with high quality_prob
        sigs = [
            (1, 1, "demo8_stability", "first", "1", "000001", "buy", "2026/05/04 10:00", "2026/05/04 10:00", "2026/05/04 10:00", 1, 1, 10.0, 0.7, 0.80, 0.56, None, "质: +rps", 1, "{}", "{}"),
            (2, 1, "demo8_stability", "first", "1", "000002", "buy", "2026/05/04 10:00", "2026/05/04 10:00", "2026/05/04 10:00", 1, 1, 10.0, 0.7, 0.78, 0.54, None, "质: +rps", 1, "{}", "{}"),
            (3, 1, "demo8_stability", "first", "1", "000003", "buy", "2026/05/04 10:00", "2026/05/04 10:00", "2026/05/04 10:00", 1, 1, 10.0, 0.7, 0.76, 0.53, None, "质: +rps", 1, "{}", "{}"),
            (4, 1, "demo8_stability", "first", "1", "000004", "buy", "2026/05/04 10:00", "2026/05/04 10:00", "2026/05/04 10:00", 1, 1, 10.0, 0.7, 0.75, 0.52, None, "质: +rps", 1, "{}", "{}"),
        ]
        conn.executemany(
            "INSERT INTO bsp_probability_scan_signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            sigs,
        )
        conn.commit()


def test_paper_trading_init_and_idempotent_lifecycle(tmp_path: Path):
    db_path = tmp_path / "paper.db"
    _build_mini_paper_db(db_path)

    created1 = init_default_paper_accounts(db_path=db_path)
    assert set(created1) == {"top300_ind2_atr12", "top300_ind3_ma40", "second_ma40_watch", "manual_live"}
    assert init_default_paper_accounts(db_path=db_path) == []

    # Lower quality_top_pct & min_scan_codes on mini 4-stock test db
    with sqlite3.connect(db_path) as conn:
        raw = json.loads(conn.execute("SELECT config_json FROM paper_accounts WHERE id='top300_ind2_atr12'").fetchone()[0])
        raw["quality_top_pct"] = None
        raw["min_scan_codes"] = 0
        conn.execute("UPDATE paper_accounts SET config_json = ? WHERE id='top300_ind2_atr12'", (json.dumps(raw),))
        conn.commit()

    # Step 1: up to May 4 10:00 -> ingests Run #1 (000001, 000002, 000004 pending; 000003 rejected_industry!)
    r1 = step_paper_account("top300_ind2_atr12", db_path=db_path, up_to_time="2026/05/04 10:00")
    assert r1["ingested_orders"] == 3
    assert r1["fills"] == 0

    # Step 2: advance to May 4 15:00 -> fills at 10:30 open, T+1 blocks same-day TP exit!
    r2 = step_paper_account("top300_ind2_atr12", db_path=db_path, up_to_time="2026/05/04 15:00")
    assert r2["fills"] == 3
    assert r2["exits"] == 0
    assert r2["open_positions"] == 3

    # Step 3: advance to May 5 15:00 -> T+1 unlocked; Day1 high_watermark=11.6 activated trailing_stop (11.252),
    # so Day2 open=10.7 triggers conservative trailing_stop before checking take_profit!
    r3 = step_paper_account("top300_ind2_atr12", db_path=db_path, up_to_time="2026/05/05 15:00")
    assert r3["exits"] == 3
    assert r3["open_positions"] == 0

    # Step 4: idempotent repeat step -> zero duplicate fills/exits/trades
    r4 = step_paper_account("top300_ind2_atr12", db_path=db_path, up_to_time="2026/05/05 15:00")
    assert r4["bars_processed"] == 0
    assert r4["fills"] == 0
    assert r4["exits"] == 0

    dash = build_paper_dashboard(account_id="top300_ind2_atr12", db_path=db_path)
    assert dash["available"] is True
    assert len(dash["trades"]) == 3
    assert all(t["exit_reason"] == "trailing_stop" for t in dash["trades"])
    assert dash["selected_account"]["kpis"]["total_return"] > 0.0
    assert dash["selected_account"]["kpis"]["win_rate"] == pytest.approx(1.0)
    rejected = [o for o in dash["recent_orders"] if o["status"] == "rejected_industry"]
    assert len(rejected) == 1 and rejected[0]["code"] == "000003"


def test_manual_live_account_fill_skip_close_and_drift_audit(tmp_path: Path):
    db_path = tmp_path / "paper_manual.db"
    _build_mini_paper_db(db_path)
    init_default_paper_accounts(db_path=db_path)

    with sqlite3.connect(db_path) as conn:
        raw = json.loads(conn.execute("SELECT config_json FROM paper_accounts WHERE id='manual_live'").fetchone()[0])
        raw["quality_top_pct"] = None
        raw["min_scan_codes"] = 0
        conn.execute("UPDATE paper_accounts SET config_json = ? WHERE id='manual_live'", (json.dumps(raw),))
        conn.commit()

    # Manual account ingests recommended orders but MUST NOT auto-fill them
    res = step_paper_account("manual_live", db_path=db_path, up_to_time="2026/05/05 15:00")
    assert res["fills"] == 0
    assert res["ingested_orders"] == 3

    dash = build_paper_dashboard(account_id="manual_live", db_path=db_path)
    orders = dash["pending_orders"]
    assert len(orders) == 3

    # Manually fill top order at 10.20 (+200bp slippage vs 10.00 signal_price)
    fill_res = record_manual_fill(
        orders[0]["id"],
        fill_price=10.20,
        shares=5000,
        fill_time="2026/05/04 10:30",
        db_path=db_path,
    )
    assert fill_res["shares"] == 5000.0
    assert fill_res["slippage_bps"] == pytest.approx(200.0, abs=0.5)

    # Skip second order
    skip_res = skip_paper_order(orders[1]["id"], reason="集合竞价高开放弃", db_path=db_path)
    assert skip_res["status"] == "skipped"

    # Manually close opened position at 11.00
    close_res = close_paper_position(
        fill_res["position_id"],
        exit_price=11.00,
        exit_time="2026/05/05 14:00",
        db_path=db_path,
    )
    assert close_res["net_pnl"] > 3500.0

    # Add a later scan run (#2) on May 10 where 000001 signal no longer exists -> drift audit marks signal_retained = 0
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO bsp_probability_scan_runs VALUES (
                2, '2026-05-10', '2026-05-10', 'demo8_stability', 'first', '["1"]', '[]',
                '["buy"]', '[0.6]', '{}', '{}', '2026-01-01', NULL, 0.6, 48, 1, 1, 0, 1, 1, 1, 0,
                '2026-05-10', 'equity'
            )
            """
        )
        conn.execute(
            "INSERT INTO kline_data VALUES ('000300.SH', '30M', '2026/05/10 15:00', '2026-05-10 15:00:00', 4010, 4020, 4000, 4015, 100000, 100000)"
        )
        conn.commit()

    step_res = step_paper_account("manual_live", db_path=db_path, ingest_signals=False, up_to_time="2026/05/10 15:00")
    assert step_res["drift_audited"] >= 1

    dash_after = build_paper_dashboard(account_id="manual_live", db_path=db_path)
    assert dash_after["trades"][0]["signal_retained"] == 0
    assert dash_after["selected_account"]["kpis"]["avg_slippage_bps"] == pytest.approx(200.0, abs=0.5)
    assert dash_after["selected_account"]["kpis"]["drift_audited_count"] >= 1


def test_step_all_paper_accounts_smoke(tmp_path: Path):
    db_path = tmp_path / "paper_all.db"
    _build_mini_paper_db(db_path)
    results = step_all_paper_accounts(db_path=db_path)
    assert len(results) == 4
    assert {r["account_id"] for r in results} == {
        "top300_ind2_atr12",
        "top300_ind3_ma40",
        "second_ma40_watch",
        "manual_live",
    }


def test_ingestion_guards_block_smoke_runs_and_stale_signals(tmp_path: Path):
    db_path = tmp_path / "paper_guards.db"
    _build_mini_paper_db(db_path)
    init_default_paper_accounts(db_path=db_path)

    with sqlite3.connect(db_path) as conn:
        # Add 3 distinct trading days on CSI300 (May 1, May 4, May 5)
        conn.execute(
            "INSERT INTO kline_data VALUES ('000300.SH', '30M', '2026/05/01 15:00', '2026-05-01 15:00:00', 4000, 4010, 3990, 4000, 100000, 100000)"
        )
        # Run #10: full-market scan (scan_code_count=5200) containing 1 stale signal (May 1) and 1 fresh signal (May 5)
        conn.execute(
            """
            INSERT INTO bsp_probability_scan_runs VALUES (
                10, '2026-05-05', '2026-05-05', 'demo8_stability', 'first', '["1"]', '[]',
                '["buy"]', '[0.6]', '{}', '{}', '2026-01-01', NULL, 0.6, 48, 5200, 5200, 0, 2, 2, 2, 0,
                '2026-05-05', 'equity'
            )
            """
        )
        conn.executemany(
            "INSERT INTO bsp_probability_scan_signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (101, 10, "demo8_stability", "first", "1", "000001", "buy", "2026/05/01 10:00", "2026/05/01 10:00", "2026/05/01 10:00", 1, 1, 10.0, 0.7, 0.90, 0.63, None, "stale", 1, "{}", "{}"),
                (102, 10, "demo8_stability", "first", "1", "000004", "buy", "2026/05/05 10:00", "2026/05/05 10:00", "2026/05/05 10:00", 1, 1, 10.0, 0.7, 0.85, 0.60, None, "fresh", 1, "{}", "{}"),
            ],
        )
        # Run #11: later 5-stock smoke scan (scan_code_count=5) that MUST be ignored by min_scan_codes=1000!
        conn.execute(
            """
            INSERT INTO bsp_probability_scan_runs VALUES (
                11, '2026-05-05', '2026-05-05', 'demo8_stability', 'first', '["1"]', '[]',
                '["buy"]', '[0.6]', '{}', '{}', '2026-01-01', NULL, 0.6, 48, 5, 5, 0, 1, 1, 1, 0,
                '2026-05-05', 'equity'
            )
            """
        )
        conn.execute(
            "INSERT INTO bsp_probability_scan_signals VALUES (103, 11, 'demo8_stability', 'first', '1', '000002', 'buy', '2026/05/05 14:00', '2026/05/05 14:00', '2026/05/05 14:00', 1, 1, 10.0, 0.9, 0.95, 0.85, NULL, 'smoke', 1, '{}', '{}')"
        )
        # Remove top5% quantile cutoff on top300_ind2_atr12 so both Run #10 signals pass quality filter
        raw = json.loads(conn.execute("SELECT config_json FROM paper_accounts WHERE id='top300_ind2_atr12'").fetchone()[0])
        raw["quality_top_pct"] = None
        conn.execute("UPDATE paper_accounts SET config_json = ? WHERE id='top300_ind2_atr12'", (json.dumps(raw),))
        conn.commit()

    res = step_paper_account("top300_ind2_atr12", db_path=db_path, up_to_time="2026/05/05 15:00")
    # Must select Run #10 (NOT Run #11 with scan_code_count=5), skip May 1 stale signal, ingest ONLY May 5 fresh 000004!
    assert res["ingested_orders"] == 1
    assert res["skipped_stale_orders"] == 1
    dash = build_paper_dashboard(account_id="top300_ind2_atr12", db_path=db_path)
    assert dash["selected_account"]["last_ingested_run_id"] == 10
    assert [o["code"] for o in dash["pending_orders"]] == ["000004"]

