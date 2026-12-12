"""Unit tests for Direction 6:
1. Causal T-1 rolling liquidity universe filter (zero look-ahead)
2. Causal rolling cross-sectional quality percentile threshold (zero future bars)
3. Portfolio backtest integration (`11_top300_first_roll10_trail12` & `12_top300_first_roll10_trail_ma40`)
4. Signal dashboard API liquidity ranking, within-pool quality percentiles, and filters
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from Debug.bsp_portfolio_backtest import (
    BacktestConfig,
    Bar,
    SignalCandidate,
    _build_causal_liquidity_filter,
    _filter_candidates_by_rolling_percentile,
    build_default_strategy_suite,
    run_portfolio_backtest,
)
from web.signal_payload import _LIQUIDITY_RANK_CACHE, build_signal_dashboard


def _make_bar(time_str: str, close: float, amount_yuan: float, prev_close: float | None = None) -> Bar:
    return Bar(
        time=time_str,
        date=time_str[:10].replace("/", "-"),
        open=close,
        high=close * 1.01,
        low=close * 0.99,
        close=close,
        volume=100_000.0,
        amount_yuan=amount_yuan,
        prev_close=prev_close,
    )


def test_causal_liquidity_filter_is_strictly_t_minus_1():
    """Day D liquidity ranking must ONLY use dates < D (zero same-day or future look-ahead)."""
    bars_by_code = {
        "000001": [
            _make_bar("2026/05/04 10:00", 10.0, 500_000_000.0),  # Day 1: HIGH
            _make_bar("2026/05/05 10:00", 10.0, 10_000_000.0),   # Day 2: drops sharply
            _make_bar("2026/05/06 10:00", 10.0, 10_000_000.0),   # Day 3: still low
        ],
        "000002": [
            _make_bar("2026/05/04 10:00", 10.0, 50_000_000.0),   # Day 1: low
            _make_bar("2026/05/05 10:00", 10.0, 900_000_000.0),  # Day 2: surges!
            _make_bar("2026/05/06 10:00", 10.0, 900_000_000.0),  # Day 3: stays high
        ],
    }
    timeline = ["2026/05/04 10:00", "2026/05/05 10:00", "2026/05/06 10:00"]
    allowed = _build_causal_liquidity_filter(
        bars_by_code,
        timeline,
        lookback_days=1,
        top_n=1,
    )
    # Day 1 has no prior day -> fallback None (allow all)
    assert allowed["2026-05-04"] is None
    # Day 2 MUST only see Day 1 (where 000001 > 000002), NOT Day 2's own surge in 000002!
    assert allowed["2026-05-05"] == {"000001"}
    # Day 3 sees Day 2 (where 000002 > 000001)
    assert allowed["2026-05-06"] == {"000002"}


def test_causal_liquidity_min_amount_floor():
    bars_by_code = {
        "000001": [_make_bar("2026/05/04 10:00", 10.0, 200_000_000.0), _make_bar("2026/05/05 10:00", 10.0, 200_000_000.0)],
        "000002": [_make_bar("2026/05/04 10:00", 10.0, 20_000_000.0), _make_bar("2026/05/05 10:00", 10.0, 20_000_000.0)],
    }
    allowed = _build_causal_liquidity_filter(
        bars_by_code,
        ["2026/05/05 10:00"],
        lookback_days=5,
        top_n=None,
        min_avg_daily_amount_yuan=100_000_000.0,
    )
    assert allowed["2026-05-05"] == {"000001"}


def test_rolling_percentile_filter_is_strictly_causal_and_adapts_scale():
    """Rolling top 20% must ignore future bars and adapt when score scale shifts across regimes."""
    # Day 1 (low-score regime: 0.10 ~ 0.30, 5 signals)
    day1 = [
        SignalCandidate(
            code=f"00000{i}", group="first", signal_side="buy",
            signal_time="2026/05/04 10:00", signal_date="2026-05-04",
            entry_price=10.0, stability_prob=0.5, quality_prob=0.10 + 0.05 * i, composite_score=0.1,
        )
        for i in range(5)  # 0.10, 0.15, 0.20, 0.25, 0.30
    ]
    # Day 2 (future high-score spike: 0.90~0.95) - MUST NOT leak backward into Day 1!
    day2 = [
        SignalCandidate(
            code=f"00001{i}", group="first", signal_side="buy",
            signal_time="2026/05/05 10:00", signal_date="2026-05-05",
            entry_price=10.0, stability_prob=0.5, quality_prob=0.90 + 0.01 * i, composite_score=0.5,
        )
        for i in range(5)
    ]
    cfg = BacktestConfig(
        quality_top_pct=0.20,
        percentile_lookback_days=5,
        percentile_min_history=5,
    )
    kept, blocked = _filter_candidates_by_rolling_percentile(
        day1 + day2,
        cfg,
        start_bound="2026/05/04 10:00",
        end_bound="2026/05/05 15:00",
    )
    day1_kept = [c for c in kept if c.signal_date == "2026-05-04"]
    # On Day 1, only the top signal (0.30) is >= 80th quantile (0.26); future 0.95 scores did NOT block it!
    assert [c.code for c in day1_kept] == ["000004"]
    assert blocked >= 4


def test_backtest_engine_blocks_illiquid_and_low_percentile_candidates():
    bars_by_code = {
        "600001": [
            _make_bar("2026/05/04 14:30", 10.0, 500_000_000.0),
            _make_bar("2026/05/05 10:00", 10.0, 500_000_000.0, 10.0),
            _make_bar("2026/05/05 10:30", 10.2, 500_000_000.0, 10.0),
            _make_bar("2026/05/06 10:00", 11.5, 500_000_000.0, 10.2),
        ],
        "600002": [
            _make_bar("2026/05/04 14:30", 10.0, 5_000_000.0),
            _make_bar("2026/05/05 10:00", 10.0, 5_000_000.0, 10.0),
            _make_bar("2026/05/05 10:30", 10.2, 5_000_000.0, 10.0),
            _make_bar("2026/05/06 10:00", 11.5, 5_000_000.0, 10.2),
        ],
    }
    cands = [
        SignalCandidate("600002", "first", "buy", "2026/05/05 10:00", "2026-05-05", 10.0, 0.8, 0.95, 0.76),
        SignalCandidate("600001", "first", "buy", "2026/05/05 10:00", "2026-05-05", 10.0, 0.8, 0.60, 0.48),
    ]
    cfg = BacktestConfig(
        start_time="2026/05/05 10:00",
        end_time="2026/05/06 10:00",
        allowed_groups=("first",),
        liquidity_top_n=1,
        liquidity_lookback_days=5,
        take_profit=0.10,
        stop_loss=0.04,
        exec_mode="next_open",
    )
    res = run_portfolio_backtest(cands, bars_by_code, cfg)
    assert res.metrics["blocked_by_universe_liquidity"] == 1
    assert len(res.trades) == 1
    assert res.trades[0].code == "600001"


def test_default_strategy_suite_includes_adaptive_presets():
    suite = build_default_strategy_suite(start_time="2026/05/01 10:00", end_time="2026/06/01 15:00")
    assert "11_top300_first_roll05_trail12" in suite
    assert "12_top300_first_roll05_trail_ma40" in suite
    cfg11 = suite["11_top300_first_roll05_trail12"]
    assert cfg11.liquidity_top_n == 300
    assert cfg11.quality_top_pct == pytest.approx(0.05)
    assert cfg11.trailing_stop == pytest.approx(0.03)
    assert cfg11.take_profit == pytest.approx(0.12)
    assert suite["12_top300_first_roll05_trail_ma40"].regime_mode == "csi300_ma"


def test_signal_dashboard_liquidity_pool_and_quality_top_pct(tmp_path: Path):
    """Verify /api/signals/latest payload attaches liquidity_rank, excludes index codes,
    and filters cleanly by liquidity_pool + quality_top_pct."""
    _LIQUIDITY_RANK_CACHE.clear()
    db_path = tmp_path / "test_signals.db"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE stock_info (code TEXT PRIMARY KEY, name TEXT, industry TEXT, area TEXT);
            CREATE TABLE kline_data (
                code TEXT, kl_type TEXT, date TEXT, timestamp TEXT,
                open REAL, high REAL, low REAL, close REAL, volume REAL, amount REAL
            );
            CREATE TABLE bsp_probability_scan_runs (
                id INTEGER PRIMARY KEY, started_at TEXT, finished_at TEXT,
                model_name TEXT, target_group TEXT, target_bsp_types TEXT,
                dependency_bsp_types TEXT, signal_sides TEXT, thresholds TEXT,
                failures TEXT, summary_json TEXT, begin_time TEXT, end_time TEXT,
                min_prob REAL, recent_bars INTEGER, scan_code_count INTEGER,
                success_code_count INTEGER, failure_code_count INTEGER,
                candidate_count INTEGER, filtered_count INTEGER,
                buy_candidate_count INTEGER, sell_candidate_count INTEGER, created_at TEXT
            );
            CREATE TABLE bsp_probability_scan_signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, code TEXT,
                target_group TEXT, target_bsp_types TEXT, model_name TEXT,
                signal_side TEXT, open_time TEXT, signal_time TEXT, decision_time TEXT,
                price REAL, bi_idx INTEGER, probability REAL, quality_probability REAL,
                composite_score REAL, hit_min_prob INTEGER, threshold_hits TEXT,
                feature_snapshot_json TEXT, attributions_json TEXT, top_reasons TEXT
            );
            """
        )
        # Include an index code (must NOT steal liquidity rank #1!) + 4 A-share stocks
        conn.executemany(
            "INSERT INTO stock_info VALUES (?, ?, ?, ?)",
            [
                ("000300.SH", "沪深300", "指数", ""),
                ("600001", "大盘A", "银行", "上海"),
                ("600002", "大盘B", "银行", "上海"),
                ("600003", "中盘C", "电子", "深圳"),
                ("600004", "微盘D", "电子", "深圳"),
            ],
        )
        # 20-day turnover in 万元: 600001=50亿, 600002=30亿, 600003=10亿, 600004=1亿
        conn.executemany(
            "INSERT INTO kline_data VALUES (?, 'DAY', ?, ?, 10, 10, 10, 10, 1000, ?)",
            [
                ("000300.SH", "2026/12/11", "2026-12-11 00:00:00", 99999999.0),
                ("600001", "2026/12/11", "2026-12-11 00:00:00", 500000.0),
                ("600002", "2026/12/11", "2026-12-11 00:00:00", 300000.0),
                ("600003", "2026/12/11", "2026-12-11 00:00:00", 100000.0),
                ("600004", "2026/12/11", "2026-12-11 00:00:00", 10000.0),
            ],
        )
        # CSI300 30M bar for regime status
        conn.execute(
            "INSERT INTO kline_data VALUES ('000300.SH', '30M', '2026/12/11 15:00', '2026-12-11 15:00:00', 4000, 4050, 3990, 4020, 100, 100)"
        )
        conn.execute(
            """
            INSERT INTO bsp_probability_scan_runs VALUES (
                1, '2026-12-11 18:30:00', '2026-12-11 18:35:00', 'demo8_stability',
                'first', '["1","1p"]', '[]', '["buy"]', '[0.6]', '{}', '{}',
                '2026-08-01', '2026-12-11', 0.6, 5, 4, 4, 0, 4, 4, 4, 0, '2026-12-11 18:35:00'
            )
            """
        )
        for code, q_prob in [("600001", 0.70), ("600002", 0.50), ("600003", 0.30), ("600004", 0.90)]:
            conn.execute(
                """
                INSERT INTO bsp_probability_scan_signals (
                    run_id, code, target_group, target_bsp_types, model_name, signal_side,
                    open_time, signal_time, decision_time, price, bi_idx, probability,
                    quality_probability, composite_score, hit_min_prob, threshold_hits,
                    feature_snapshot_json, attributions_json, top_reasons
                ) VALUES (1, ?, 'first', '1,1p', 'demo8_stability', 'buy',
                          '2026/12/11 15:00', '2026/12/11 15:00', '2026/12/11 15:00',
                          10.0, 5, 0.5, ?, ?, 0, '{}', '{}', NULL, '')
                """,
                (code, q_prob, 0.5 * q_prob),
            )
        conn.commit()

    # Full universe: check liquidity ranks exclude 000300.SH and attach avg_daily_amount_yi
    payload_all = build_signal_dashboard(
        run_id=1,
        min_prob=0.0,
        sort_by="quality",
        liquidity_pool="all",
        quality_top_pct=0.0,
        db_path=db_path,
    )
    by_code = {s["code"]: s for s in payload_all["signals"]}
    assert by_code["600001"]["liquidity_rank"] == 1
    assert by_code["600001"]["avg_daily_amount_yi"] == pytest.approx(50.0)
    assert by_code["600004"]["liquidity_rank"] == 4
    assert by_code["600004"]["avg_daily_amount_yi"] == pytest.approx(1.0)
    assert by_code["600004"]["quality_percentile"] == pytest.approx(1.0)

    # Top 25% percentile filter keeps only the highest quality signal (600004: 0.90)
    payload_top25 = build_signal_dashboard(
        run_id=1,
        min_prob=0.0,
        sort_by="quality",
        liquidity_pool="all",
        quality_top_pct=0.25,
        db_path=db_path,
    )
    assert [s["code"] for s in payload_top25["signals"]] == ["600004"]
    assert payload_top25["filters"]["quality_top_pct"] == pytest.approx(0.25)
    assert payload_top25["filters"]["quality_top_pct_cutoff"] is not None
