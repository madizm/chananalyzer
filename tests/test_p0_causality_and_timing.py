"""Regression tests for P0 causality, intrabar phasing, paper-trading parity, and scan timestamps."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from Debug.bsp_paper_trading import (
    init_default_paper_accounts,
    step_paper_account,
)
from Debug.bsp_portfolio_backtest import (
    BacktestConfig,
    Bar,
    SignalCandidate,
    _filter_candidates_by_rolling_percentile,
    load_candidates_from_scan_db,
    run_portfolio_backtest,
)
from Debug.bsp_probability_scan_common import (
    init_scan_db,
    save_scan_to_db,
)


def _cand(
    code: str,
    signal_time: str,
    *,
    group: str = "first",
    side: str = "buy",
    stab: float = 0.80,
    qual: float = 0.60,
    price: float = 10.0,
) -> SignalCandidate:
    return SignalCandidate(
        code=code,
        group=group,
        signal_side=side,
        signal_time=signal_time,
        signal_date=signal_time[:10].replace("/", "-"),
        entry_price=price,
        stability_prob=stab,
        quality_prob=qual,
        composite_score=stab * qual,
    )


def test_p0_1_minimal_counterexample_intraday_sl_cannot_free_open_slot_in_backtest():
    """Reviewer minimal counterexample (Report Section 7.2):

    Single slot holds A (bought Day 1 at 10.0, SL=3% -> 9.70). B queues at Day 1 close
    for Day 2 open. Both open at 10.0 and close at 10.0 on Day 2 bar 1.
    Changing A's intraday low from 10.0 to 9.60 MUST NOT allow B to fill at Day 2 open.
    """
    def _run_case(a_day2_low: float):
        bars = {
            "000001": [
                Bar("2026/10/10 14:30", "2026-10-10", 10.0, 10.0, 10.0, 10.0, 1_000_000, prev_close=10.0),
                Bar("2026/10/10 15:00", "2026-10-10", 10.0, 10.0, 10.0, 10.0, 1_000_000, prev_close=10.0),
                Bar("2026/10/11 10:00", "2026-10-11", 10.0, 10.0, a_day2_low, 10.0, 1_000_000, prev_close=10.0),
            ],
            "000002": [
                Bar("2026/10/10 15:00", "2026-10-10", 10.0, 10.0, 10.0, 10.0, 1_000_000, prev_close=10.0),
                Bar("2026/10/11 10:00", "2026-10-11", 10.0, 10.0, 10.0, 10.0, 1_000_000, prev_close=10.0),
            ],
        }
        cands = [
            _cand("000001", "2026/10/10 14:30", qual=0.80),
            _cand("000002", "2026/10/10 15:00", qual=0.90),
        ]
        cfg = BacktestConfig(
            initial_capital=100_000.0,
            max_positions=1,
            exec_mode="next_open",
            take_profit=0.10,
            stop_loss=0.03,
            horizon_bars=24,
            enforce_t1=True,
            slippage_bps=0.0,
            max_bar_participation_pct=0.0,
        )
        return run_portfolio_backtest(cands, bars, cfg)

    res_no_sl = _run_case(10.0)
    res_with_sl = _run_case(9.60)

    assert res_no_sl.metrics["blocked_by_slots"] == 1
    assert res_with_sl.metrics["blocked_by_slots"] == 1
    assert res_with_sl.metrics["trade_count"] == 1
    assert res_with_sl.trades[0].code == "000001"
    assert res_with_sl.trades[0].exit_reason == "stop_loss"
    assert res_with_sl.metrics["open_positions_at_end"] == 0


def test_p0_1_horizon_timeout_and_open_valuation_and_prior_bar_liquidity_cap():
    """Verify:
    1) Close-phase horizon_timeout cannot free slot for same bar's open buy.
    2) Open-phase position sizing marks holdings at `bar.open`, NOT `bar.close`.
    3) Open-phase liquidity cap uses strictly prior-bar turnover, NOT execution bar's full turnover.
    """
    # 1. Horizon timeout on Day 2 10:00 close cannot free slot for Day 2 10:00 open buy
    bars_timeout = {
        "000001": [
            Bar("2026/10/10 14:30", "2026-10-10", 10.0, 10.0, 10.0, 10.0, 1_000_000, prev_close=10.0),
            Bar("2026/10/10 15:00", "2026-10-10", 10.0, 10.0, 10.0, 10.0, 1_000_000, prev_close=10.0),
            Bar("2026/10/11 10:00", "2026-10-11", 10.0, 10.1, 9.9, 10.0, 1_000_000, prev_close=10.0),
        ],
        "000002": [
            Bar("2026/10/10 15:00", "2026-10-10", 10.0, 10.0, 10.0, 10.0, 1_000_000, prev_close=10.0),
            Bar("2026/10/11 10:00", "2026-10-11", 10.0, 10.1, 9.9, 10.0, 1_000_000, prev_close=10.0),
        ],
    }
    res_to = run_portfolio_backtest(
        [_cand("000001", "2026/10/10 14:30"), _cand("000002", "2026/10/10 15:00")],
        bars_timeout,
        BacktestConfig(
            initial_capital=100_000.0,
            max_positions=1,
            exec_mode="next_open",
            horizon_bars=1,
            slippage_bps=0.0,
            max_bar_participation_pct=0.0,
        ),
    )
    assert res_to.metrics["blocked_by_slots"] == 1
    assert len(res_to.trades) == 1 and res_to.trades[0].exit_reason == "horizon_timeout"
    assert res_to.metrics["open_positions_at_end"] == 0

    # 2. Open-phase sizing must mark A at bar.open (10.0), NOT bar.close (18.0)
    def _run_val_case(a_day2_close: float):
        bars = {
            "000001": [
                Bar("2026/10/10 14:30", "2026-10-10", 10.0, 10.0, 10.0, 10.0, 1_000_000, prev_close=10.0),
                Bar("2026/10/10 15:00", "2026-10-10", 10.0, 10.0, 10.0, 10.0, 1_000_000, prev_close=10.0),
                Bar("2026/10/11 10:00", "2026-10-11", 10.0, max(10.0, a_day2_close), 10.0, a_day2_close, 1_000_000, prev_close=10.0),
                Bar("2026/10/12 10:00", "2026-10-12", 12.0, 12.0, 12.0, 12.0, 1_000_000, prev_close=a_day2_close),
            ],
            "000002": [
                Bar("2026/10/10 15:00", "2026-10-10", 10.0, 10.0, 10.0, 10.0, 1_000_000, prev_close=10.0),
                Bar("2026/10/11 10:00", "2026-10-11", 10.0, 10.0, 10.0, 10.0, 1_000_000, prev_close=10.0),
                Bar("2026/10/12 10:00", "2026-10-12", 12.0, 12.0, 12.0, 12.0, 1_000_000, prev_close=10.0),
            ],
        }
        cfg = BacktestConfig(
            initial_capital=200_000.0,
            max_positions=4,
            position_pct=0.25,
            exec_mode="next_open",
            take_profit=0.15,
            stop_loss=0.10,
            slippage_bps=0.0,
            max_bar_participation_pct=0.0,
        )
        return run_portfolio_backtest(
            [_cand("000001", "2026/10/10 14:30"), _cand("000002", "2026/10/10 15:00")],
            bars,
            cfg,
        )

    r_flat = _run_val_case(10.0)
    r_surge = _run_val_case(18.0)
    b_flat = [t for t in r_flat.trades if t.code == "000002"][0]
    b_surge = [t for t in r_surge.trades if t.code == "000002"][0]
    assert b_flat.shares == pytest.approx(b_surge.shares)

    # 3. Open-phase liquidity cap uses prior bar notional (5,000 RMB -> 5%=250 < 1,000),
    # NOT execution bar's future notional (100,000,000 RMB)
    bars_liq = {
        "000003": [
            Bar("2026/10/10 10:00", "2026-10-10", 10.0, 10.0, 10.0, 10.0, volume=500, prev_close=10.0),
            Bar("2026/10/10 10:30", "2026-10-10", 10.0, 10.2, 9.9, 10.1, volume=10_000_000, prev_close=10.0),
        ]
    }
    res_liq = run_portfolio_backtest(
        [_cand("000003", "2026/10/10 10:00")],
        bars_liq,
        BacktestConfig(
            initial_capital=100_000.0,
            max_positions=1,
            exec_mode="next_open",
            max_bar_participation_pct=0.05,
            slippage_bps=0.0,
        ),
    )
    assert res_liq.metrics["blocked_by_liquidity"] == 1
    assert res_liq.metrics["open_positions_at_end"] == 0


def _create_base_paper_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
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
            target_bsp_types TEXT, code TEXT, signal_side TEXT, open_time TEXT,
            bi_end_time TEXT, signal_time TEXT, first_confirmed_time TEXT,
            decision_time TEXT, scan_time TEXT, bi_idx INTEGER, klu_idx INTEGER,
            price REAL, probability REAL, quality_probability REAL, composite_score REAL,
            attributions_json TEXT, top_reasons TEXT, hit_min_prob INTEGER,
            threshold_hits TEXT, feature_snapshot_json TEXT
        );
        """
    )
    return conn


def test_p0_1_and_p0_2_paper_trading_no_intraday_slot_leak_and_no_ma40_lookahead(tmp_path: Path):
    """Verify inside `step_paper_account`:
    1) Intraday SL of held stock A on bar ts CANNOT free slot for pending buy B at bar ts open.
    2) CSI300 MA gate at bar ts open strictly uses prior completed bar (< ts), never bar ts close.
    """
    db_path = tmp_path / "p0_paper.db"
    conn = _create_base_paper_db(db_path)
    conn.executemany(
        "INSERT INTO stock_info VALUES (?, ?, ?, '')",
        [
            ("000001", "股A", "银行"),
            ("000002", "股B", "元器件"),
            ("000300.SH", "沪深300", "ETF追踪的指数"),
        ],
    )
    # Stock bars across Day 1 (Oct 10) and Day 2 (Oct 11)
    rows = [
        ("000001", "30M", "2026/10/10 14:30", "2026-10-10 14:30:00", 10.0, 10.0, 10.0, 10.0, 1_000_000, 10000),
        ("000001", "30M", "2026/10/10 15:00", "2026-10-10 15:00:00", 10.0, 10.0, 10.0, 10.0, 1_000_000, 10000),
        # Day 2 10:00: opens at 10.0 (no gap SL), drops intraday to 9.50 (triggers SL=3% intraday)
        ("000001", "30M", "2026/10/11 10:00", "2026-10-11 10:00:00", 10.0, 10.0, 9.50, 10.0, 1_000_000, 10000),
        ("000002", "30M", "2026/10/10 14:30", "2026-10-10 14:30:00", 10.0, 10.0, 10.0, 10.0, 1_000_000, 10000),
        ("000002", "30M", "2026/10/10 15:00", "2026-10-10 15:00:00", 10.0, 10.0, 10.0, 10.0, 1_000_000, 10000),
        ("000002", "30M", "2026/10/11 10:00", "2026-10-11 10:00:00", 10.0, 10.0, 10.0, 10.0, 1_000_000, 10000),
        # Benchmark CSI300: MA2 on Oct 10 15:00 is (4000+4100)/2 = 4050 <= 4100 (ALLOW=True).
        # On Oct 11 10:00, CSI300 crashes to close 3800 (< MA2=3950 -> gate[Oct 11 10:00]=False).
        # At Oct 11 10:00 OPEN, only Oct 10 15:00 close is known -> MUST ALLOW!
        ("000300.SH", "30M", "2026/10/10 14:30", "2026-10-10 14:30:00", 4000, 4010, 3990, 4000, 1_000_000, 100000),
        ("000300.SH", "30M", "2026/10/10 15:00", "2026-10-10 15:00:00", 4050, 4110, 4040, 4100, 1_000_000, 100000),
        ("000300.SH", "30M", "2026/10/11 10:00", "2026-10-11 10:00:00", 4100, 4100, 3790, 3800, 1_000_000, 100000),
    ]
    conn.executemany("INSERT INTO kline_data VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    conn.close()

    init_default_paper_accounts(
        db_path=db_path,
        accounts=(
            {
                "id": "slot_test",
                "name": "SlotTest",
                "mode": "auto",
                "initial_capital": 100_000.0,
                "config": {
                    "max_positions": 1,
                    "allowed_groups": ["first"],
                    "quality_top_pct": None,
                    "liquidity_top_n": None,
                    "stop_loss": 0.03,
                    "take_profit": 0.10,
                    "horizon_bars": 24,
                    "slippage_bps": 0.0,
                    "max_bar_participation_pct": 0.0,
                    "regime_mode": "none",
                },
            },
            {
                "id": "ma_gate_test",
                "name": "MAGateTest",
                "mode": "auto",
                "initial_capital": 100_000.0,
                "config": {
                    "max_positions": 2,
                    "allowed_groups": ["first"],
                    "quality_top_pct": None,
                    "liquidity_top_n": None,
                    "stop_loss": 0.03,
                    "take_profit": 0.10,
                    "horizon_bars": 24,
                    "slippage_bps": 0.0,
                    "max_bar_participation_pct": 0.0,
                    "regime_mode": "csi300_ma",
                    "regime_ma_bars": 2,
                },
            },
        ),
    )

    with sqlite3.connect(db_path) as conn:
        # Insert pending orders directly so we test execution phasing cleanly
        conn.execute(
            """
            INSERT INTO paper_orders (
                account_id, code, name, industry, target_group, signal_side,
                signal_run_id, signal_time, signal_price, stability_prob, quality_prob,
                composite_score, status, created_at, updated_at
            ) VALUES
                ('slot_test', '000001', '股A', '银行', 'first', 'buy', 1, '2026/10/10 14:30', 10.0, 0.8, 0.8, 0.64, 'pending', '2026-10-10', '2026-10-10'),
                ('slot_test', '000002', '股B', '元器件', 'first', 'buy', 1, '2026/10/10 15:00', 10.0, 0.8, 0.9, 0.72, 'pending', '2026-10-10', '2026-10-10'),
                ('ma_gate_test', '000002', '股B', '元器件', 'first', 'buy', 1, '2026/10/10 15:00', 10.0, 0.8, 0.9, 0.72, 'pending', '2026-10-10', '2026-10-10')
            """
        )
        conn.commit()

    # 1. Slot test: 000001 buys at Oct 10 15:00; on Oct 11 10:00 open, 000001 is still held so 000002 MUST be rejected_slots!
    res_slot = step_paper_account("slot_test", db_path=db_path, ingest_signals=False, up_to_time="2026/10/11 10:00")
    assert res_slot["fills"] == 1
    assert res_slot["exits"] == 1
    assert res_slot["open_positions"] == 0
    with sqlite3.connect(db_path) as conn:
        st_b = conn.execute(
            "SELECT status FROM paper_orders WHERE account_id='slot_test' AND code='000002'"
        ).fetchone()[0]
        assert st_b == "rejected_slots"

    # 2. MA gate test: Oct 10 15:00 CSI300 >= MA2 (True), Oct 11 10:00 close crashes < MA2 (False).
    # Order executes at Oct 11 10:00 OPEN using strictly prior bar (< ts) -> MUST FILL (no look-ahead)!
    res_ma = step_paper_account("ma_gate_test", db_path=db_path, ingest_signals=False, up_to_time="2026/10/11 10:00")
    assert res_ma["fills"] == 1
    assert res_ma["open_positions"] == 1


def test_p0_2_paper_trading_20d_rolling_quantile_matches_backtest_exact(tmp_path: Path):
    """Verify paper trading uses the exact same 20-trading-day rolling quantile & deduplication
    as `run_portfolio_backtest` on an identical historical snapshot.
    """
    db_path = tmp_path / "p0_quantile.db"
    conn = _create_base_paper_db(db_path)
    codes = [f"0000{i:02d}" for i in range(1, 21)]
    conn.executemany(
        "INSERT INTO stock_info VALUES (?, ?, '电子', '')",
        [(c, f"股{c}", ) for c in codes] + [("000300.SH", "沪深300")],
    )

    # Create 22 trading days of signals across 2 runs:
    # Days 1..20 (Run #1): 40 signals with LOW quality scores [0.20 .. 0.395]
    # Day 22 (Run #2): 4 new signals with [0.35, 0.38, 0.45, 0.50] PLUS 2 duplicate old signals from Day 20!
    # Under single-batch Top20% (old buggy behavior): only [0.50] would pass (~0.49 cutoff).
    # Under true 20-day rolling Top10% (min_history=30): pool has ~42 unique signals across last 20 trading days
    # with 90th percentile around ~0.39 -> BOTH 0.45 and 0.50 pass, matching `_filter_candidates_by_rolling_percentile`!
    all_cands_for_backtest: list[SignalCandidate] = []
    sig_id = 1

    # Add benchmark trading calendar
    for day_idx in range(1, 23):
        d_str = f"2026-08-{day_idx:02d}"
        d_slash = d_str.replace("-", "/")
        conn.execute(
            "INSERT INTO kline_data VALUES ('000300.SH', '30M', ?, ?, 4000, 4010, 3990, 4000, 100000, 100000)",
            (f"{d_slash} 15:00", f"{d_str} 15:00:00"),
        )

    conn.execute(
        """
        INSERT INTO bsp_probability_scan_runs VALUES (
            1, '2026-08-20', '2026-08-20', 'demo8_stability', 'first', '["1"]', '[]',
            '["buy"]', '[0.6]', '{}', '{}', '2026-01-01', NULL, 0.6, 48, 2000, 2000, 0,
            40, 40, 40, 0, '2026-08-20', 'equity'
        )
        """
    )
    for day_idx in range(1, 21):
        d_slash = f"2026/08/{day_idx:02d}"
        for k in range(2):
            code = codes[(day_idx * 2 + k) % len(codes)]
            qp = 0.20 + 0.005 * ((day_idx - 1) * 2 + k)  # 0.200 .. 0.395
            bi_end = f"{d_slash} 10:30"
            first_conf = f"{d_slash} 11:00"
            conn.execute(
                "INSERT INTO bsp_probability_scan_signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (sig_id, 1, "demo8_stability", "first", "1", code, "buy", bi_end, bi_end, bi_end, first_conf, first_conf, f"{d_slash} 15:00", 1, 1, 10.0, 0.75, qp, 0.75 * qp, None, "", 1, "{}", "{}"),
            )
            sig_id += 1
            all_cands_for_backtest.append(_cand(code, first_conf, group="first", stab=0.75, qual=qp))

    # Run #2 on Day 22: repeats Day 20's 2 signals (must be deduplicated!) + adds 4 fresh signals
    conn.execute(
        """
        INSERT INTO bsp_probability_scan_runs VALUES (
            2, '2026-08-22', '2026-08-22', 'demo8_stability', 'first', '["1"]', '[]',
            '["buy"]', '[0.6]', '{}', '{}', '2026-01-01', NULL, 0.6, 48, 2000, 2000, 0,
            6, 6, 6, 0, '2026-08-22', 'equity'
        )
        """
    )
    # Duplicate sightings of Day 20's 2 signals (must NOT inflate history pool)
    for k in range(2):
        code = codes[(20 * 2 + k) % len(codes)]
        qp = 0.20 + 0.005 * (19 * 2 + k)
        conn.execute(
            "INSERT INTO bsp_probability_scan_signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sig_id, 2, "demo8_stability", "first", "1", code, "buy", "2026/08/20 10:30", "2026/08/20 10:30", "2026/08/20 10:30", "2026/08/20 11:00", "2026/08/20 11:00", "2026/08/22 15:00", 1, 1, 10.0, 0.75, qp, 0.75 * qp, None, "", 1, "{}", "{}"),
        )
        sig_id += 1

    day22_new = [
        ("000011", 0.35),
        ("000012", 0.38),
        ("000013", 0.45),
        ("000014", 0.50),
    ]
    for code, qp in day22_new:
        conn.execute(
            "INSERT INTO bsp_probability_scan_signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sig_id, 2, "demo8_stability", "first", "1", code, "buy", "2026/08/22 10:30", "2026/08/22 10:30", "2026/08/22 10:30", "2026/08/22 11:00", "2026/08/22 11:00", "2026/08/22 15:00", 1, 1, 10.0, 0.75, qp, 0.75 * qp, None, "", 1, "{}", "{}"),
        )
        sig_id += 1
        all_cands_for_backtest.append(_cand(code, "2026/08/22 11:00", group="first", stab=0.75, qual=qp))
    conn.commit()
    conn.close()

    init_default_paper_accounts(
        db_path=db_path,
        accounts=(
            {
                "id": "roll_pct_parity",
                "name": "RollPctParity",
                "mode": "auto",
                "initial_capital": 1_000_000.0,
                "config": {
                    "max_positions": 10,
                    "allowed_groups": ["first"],
                    "quality_top_pct": 0.10,
                    "percentile_lookback_days": 20,
                    "percentile_min_history": 30,
                    "liquidity_top_n": None,
                    "min_scan_codes": 1000,
                    "max_signal_age_trading_days": 1,
                },
            },
        ),
    )

    # Mark Run #1 already passed so step ingests Run #2 against Run #1+2 20-day rolling history
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE paper_accounts SET last_ingested_run_id = 1 WHERE id = 'roll_pct_parity'")
        conn.commit()

    step_paper_account("roll_pct_parity", db_path=db_path, up_to_time="2026/08/22 15:00")

    # Compare directly against backtest's `_filter_candidates_by_rolling_percentile`
    bt_cfg = BacktestConfig(
        allowed_groups=("first",),
        quality_top_pct=0.10,
        percentile_lookback_days=20,
        percentile_min_history=30,
    )
    bt_kept, _ = _filter_candidates_by_rolling_percentile(
        all_cands_for_backtest,
        bt_cfg,
        start_bound="2026/08/22 00:00",
        end_bound="2026/08/22 15:00",
    )
    expected_codes = sorted(c.code for c in bt_kept)
    assert expected_codes == ["000013", "000014"]

    with sqlite3.connect(db_path) as conn:
        paper_codes = sorted(
            r[0]
            for r in conn.execute(
                "SELECT code FROM paper_orders WHERE account_id='roll_pct_parity' AND status='pending'"
            ).fetchall()
        )
    assert paper_codes == expected_codes


def test_p0_3_scan_timestamps_and_eod_next_open_forbids_intraday_backfill(tmp_path: Path):
    """Verify:
    1) `save_scan_to_db` & `load_candidates_from_scan_db` preserve distinct
       `bi_end_time`, `first_confirmed_time`, and `scan_time`.
    2) `step_paper_account` NEVER backfills intraday on `scan_time`'s day for a 15:00 EOD scan;
       it executes strictly at next trading day open.
    3) `run_portfolio_backtest(..., exec_mode="eod_next_open")` projects intraday signals onto
       day close and executes strictly at next trading day's first bar open.
    """
    db_path = tmp_path / "p0_scan_eod.db"
    with sqlite3.connect(db_path) as conn:
        init_scan_db(conn)

    summary = {
        "model_name": "demo8_stability",
        "target_group": "first",
        "universe": "equity",
        "target_bsp_types": ["1", "1p"],
        "dependency_bsp_types": [],
        "main_bs_type": "1,1p",
        "begin_time": "2026-01-01",
        "end_time": None,
        "model_kl_type": "30M",
        "parent_kl_type": "DAY",
        "child_kl_type": "15M",
        "signal_sides": ["buy"],
        "min_prob": 0.6,
        "recent_bars": 48,
        "thresholds": [0.6],
        "scan_code_count": 5000,
        "success_code_count": 5000,
        "failure_code_count": 0,
        "candidate_count": 1,
        "filtered_count": 1,
        "buy_candidate_count": 1,
        "sell_candidate_count": 0,
        "workers": 1,
        "buy_model_dir": "dummy",
        "sell_model_dir": "dummy",
        "failures": {},
    }
    rows = [
        {
            "model_name": "demo8_stability",
            "target_group": "first",
            "target_bsp_types": "1,1p",
            "code": "000001",
            "signal_side": "buy",
            "open_time": "2026/10/10 10:00",
            "bi_end_time": "2026/10/10 10:00",
            "signal_time": "2026/10/10 10:00",
            "first_confirmed_time": "2026/10/10 10:30",
            "decision_time": "2026/10/10 10:30",
            "scan_time": "2026/10/10 15:00",
            "bi_idx": 5,
            "klu_idx": 100,
            "price": 10.0,
            "probability": 0.80,
            "quality_probability": 0.70,
            "composite_score": 0.56,
            "hit_min_prob": True,
            "hit_0_60": True,
            "feature_snapshot": {},
            "model_dir": "dummy",
        }
    ]
    run_id = save_scan_to_db(
        db_path=db_path,
        rows=rows,
        summary=summary,
        thresholds=[0.6],
        output_dir=tmp_path,
        started_at="2026-10-10T18:30:00",
        finished_at="2026-10-10T18:31:00",
    )
    assert run_id == 1

    cands_dec, _, _ = load_candidates_from_scan_db(db_path=db_path, time_field="decision")
    cands_scan, _, _ = load_candidates_from_scan_db(db_path=db_path, time_field="scan")
    assert cands_dec[0].bi_end_time == "2026/10/10 10:00"
    assert cands_dec[0].first_confirmed_time == "2026/10/10 10:30"
    assert cands_dec[0].scan_time == "2026/10/10 15:00"
    assert cands_dec[0].signal_time == "2026/10/10 10:30"
    assert cands_scan[0].signal_time == "2026/10/10 15:00"

    # Add stock bars on Day 1 (10:00, 10:30, 11:00, 15:00) and Day 2 (10:00, 15:00)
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
        conn.execute("INSERT INTO stock_info VALUES ('000001', '股A', '银行', '')")
        conn.execute("INSERT INTO stock_info VALUES ('000300.SH', '沪深300', 'ETF追踪的指数', '')")
        kbars = [
            ("2026/10/10 10:00", "2026-10-10 10:00:00", 10.0, 10.1, 9.9, 10.0),
            ("2026/10/10 10:30", "2026-10-10 10:30:00", 10.0, 10.1, 9.9, 10.0),
            ("2026/10/10 11:00", "2026-10-10 11:00:00", 10.0, 10.2, 9.9, 10.1),
            ("2026/10/10 15:00", "2026-10-10 15:00:00", 10.1, 10.2, 10.0, 10.2),
            ("2026/10/11 10:00", "2026-10-11 10:00:00", 10.5, 10.6, 10.4, 10.5),
            ("2026/10/11 15:00", "2026-10-11 15:00:00", 10.5, 10.6, 10.4, 10.5),
        ]
        for d_s, ts, o, h, l, c in kbars:
            conn.execute("INSERT INTO kline_data VALUES ('000001','30M',?,?,?,?,?,?,500000,50000)", (d_s, ts, o, h, l, c))
            conn.execute("INSERT INTO kline_data VALUES ('000300.SH','30M',?,?,4000,4010,3990,4000,1000000,100000)", (d_s, ts))
        conn.commit()

    # Paper trading: ingest at Oct 10 15:00 (simulating 18:30 post-market scan), then step to Oct 11 15:00
    init_default_paper_accounts(
        db_path=db_path,
        accounts=(
            {
                "id": "eod_paper",
                "name": "EodPaper",
                "mode": "auto",
                "initial_capital": 100_000.0,
                "config": {
                    "max_positions": 5,
                    "allowed_groups": ["first"],
                    "quality_top_pct": None,
                    "liquidity_top_n": None,
                    "slippage_bps": 0.0,
                    "max_bar_participation_pct": 0.0,
                    "min_scan_codes": 1000,
                },
            },
        ),
    )
    # Even if stepped starting from Oct 10 10:00 after ingesting the 15:00 scan, MUST NOT fill on Oct 10 intraday!
    r_day1 = step_paper_account("eod_paper", db_path=db_path, up_to_time="2026/10/10 15:00")
    assert r_day1["ingested_orders"] == 1
    assert r_day1["fills"] == 0
    r_day2 = step_paper_account("eod_paper", db_path=db_path, up_to_time="2026/10/11 15:00")
    assert r_day2["fills"] == 1
    with sqlite3.connect(db_path) as conn:
        fill_time, fill_price = conn.execute(
            "SELECT fill_time, fill_price FROM paper_orders WHERE account_id='eod_paper'"
        ).fetchone()
    assert fill_time == "2026/10/11 10:00"
    assert fill_price == pytest.approx(10.5)

    # Backtest `exec_mode="eod_next_open"`: signal confirmed at Oct 10 10:30 MUST execute at Oct 11 10:00 open (10.5),
    # NEVER backfilled at Oct 10 11:00 open (10.0)!
    bars_bt = {
        "000001": [
            Bar("2026/10/10 10:00", "2026-10-10", 10.0, 10.1, 9.9, 10.0, 500_000, prev_close=10.0),
            Bar("2026/10/10 10:30", "2026-10-10", 10.0, 10.1, 9.9, 10.0, 500_000, prev_close=10.0),
            Bar("2026/10/10 11:00", "2026-10-10", 10.0, 10.2, 9.9, 10.1, 500_000, prev_close=10.0),
            Bar("2026/10/10 15:00", "2026-10-10", 10.1, 10.2, 10.0, 10.2, 500_000, prev_close=10.1),
            Bar("2026/10/11 10:00", "2026-10-11", 10.5, 10.6, 10.4, 10.5, 500_000, prev_close=10.2),
            Bar("2026/10/12 10:00", "2026-10-12", 12.0, 12.0, 12.0, 12.0, 500_000, prev_close=10.5),
        ]
    }
    res_eod = run_portfolio_backtest(
        [_cand("000001", "2026/10/10 10:30", group="first")],
        bars_bt,
        BacktestConfig(
            initial_capital=100_000.0,
            max_positions=1,
            exec_mode="eod_next_open",
            take_profit=0.10,
            stop_loss=0.05,
            slippage_bps=0.0,
            max_bar_participation_pct=0.0,
        ),
    )
    assert res_eod.metrics["trade_count"] == 1
    assert res_eod.trades[0].entry_time == "2026/10/11 10:00"
    assert res_eod.trades[0].entry_price == pytest.approx(10.5)
