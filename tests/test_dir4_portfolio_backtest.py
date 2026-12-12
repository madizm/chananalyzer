from __future__ import annotations

import sqlite3

import pytest

from Debug.bsp_portfolio_backtest import (
    BacktestConfig,
    Bar,
    SignalCandidate,
    load_candidates_from_scan_db,
    run_portfolio_backtest,
)


def _cand(
    code: str,
    signal_time: str,
    *,
    group: str = "second",
    side: str = "buy",
    stab: float = 0.80,
    qual: float = 0.55,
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


def test_t1_settlement_blocks_same_day_exit_and_exits_on_next_day():
    bars = {
        "000001": [
            Bar("2026/10/10 10:00", "2026-10-10", 10.0, 10.1, 9.9, 10.0, 1_000_000, prev_close=10.0),
            Bar("2026/10/10 10:30", "2026-10-10", 10.0, 10.2, 10.0, 10.1, 1_000_000, prev_close=10.0),
            # Surges +12% later on the SAME day -> T+1 must block exit!
            Bar("2026/10/10 14:30", "2026-10-10", 10.1, 11.2, 10.1, 10.9, 1_000_000, prev_close=10.1),
            # T+1 morning gaps up at 10.80 (+8%) -> takes profit on T+1!
            Bar("2026/10/11 10:00", "2026-10-11", 10.8, 10.9, 10.7, 10.8, 1_000_000, prev_close=10.9),
        ]
    }
    cands = [_cand("000001", "2026/10/10 10:00")]
    cfg = BacktestConfig(
        initial_capital=100_000.0,
        max_positions=1,
        exec_mode="next_open",
        take_profit=0.05,
        stop_loss=0.03,
        horizon_bars=24,
        enforce_t1=True,
        slippage_bps=0.0,
        max_bar_participation_pct=0.0,
    )

    res = run_portfolio_backtest(cands, bars, cfg)
    assert res.metrics["trade_count"] == 1
    assert res.metrics["t1_delayed_exits"] == 1
    t = res.trades[0]
    assert t.entry_time == "2026/10/10 10:30"
    assert t.exit_time == "2026/10/11 10:00"
    assert t.exit_reason == "take_profit_gap"
    assert t.gross_return == pytest.approx(0.08)
    assert t.fees > 0.0
    assert t.net_return < t.gross_return


def test_stop_loss_takes_priority_over_take_profit_and_gap_down_fills_at_open():
    bars = {
        "000001": [
            Bar("2026/10/10 14:30", "2026-10-10", 10.0, 10.1, 9.9, 10.0, 1_000_000, prev_close=10.0),
            # T+1 bar hits BOTH sl (<=9.7) and tp (>=10.5) -> conservative SL must win
            Bar("2026/10/11 10:00", "2026-10-11", 10.0, 10.8, 9.5, 10.4, 1_000_000, prev_close=10.0),
        ],
        "000002": [
            Bar("2026/10/10 14:30", "2026-10-10", 10.0, 10.1, 9.9, 10.0, 1_000_000, prev_close=10.0),
            # T+1 bar gaps open down to 9.20 -> must fill at gap open 9.20, not 9.70
            Bar("2026/10/11 10:00", "2026-10-11", 9.2, 9.4, 9.1, 9.3, 1_000_000, prev_close=10.0),
        ],
    }
    cands = [
        _cand("000001", "2026/10/10 14:30", stab=0.9, qual=0.6),
        _cand("000002", "2026/10/10 14:30", stab=0.8, qual=0.5),
    ]
    cfg = BacktestConfig(
        initial_capital=200_000.0,
        max_positions=2,
        exec_mode="same_close",
        take_profit=0.05,
        stop_loss=0.03,
        slippage_bps=0.0,
        max_bar_participation_pct=0.0,
    )

    res = run_portfolio_backtest(cands, bars, cfg)
    by_code = {t.code: t for t in res.trades}
    assert by_code["000001"].exit_reason == "stop_loss"
    assert by_code["000001"].exit_price == pytest.approx(9.7)
    assert by_code["000002"].exit_reason == "stop_loss_gap"
    assert by_code["000002"].exit_price == pytest.approx(9.2)


def test_flat_limit_up_blocks_buy_and_flat_limit_down_defers_sell():
    bars = {
        "000001": [
            Bar("2026/10/10 10:00", "2026-10-10", 10.0, 10.0, 10.0, 10.0, 1_000_000, prev_close=10.0),
            # Flat limit-up (+10% one-price) on next_open bar -> rejected
            Bar("2026/10/10 10:30", "2026-10-10", 11.0, 11.0, 11.0, 11.0, 10_000, prev_close=10.0),
        ],
        "000002": [
            Bar("2026/10/10 14:00", "2026-10-10", 10.0, 10.1, 9.9, 10.0, 1_000_000, prev_close=9.9),
            Bar("2026/10/10 14:30", "2026-10-10", 10.0, 10.1, 9.9, 10.0, 1_000_000, prev_close=10.0),
            # Next day flat limit-down (-10% locked) -> cannot sell on 10/11
            Bar("2026/10/11 10:00", "2026-10-11", 9.0, 9.0, 9.0, 9.0, 10_000, prev_close=10.0),
            # Opens tradable at 8.80 on 10/12 -> exits stop_loss_gap
            Bar("2026/10/12 10:00", "2026-10-12", 8.8, 8.9, 8.7, 8.85, 1_000_000, prev_close=9.0),
        ],
    }
    cands = [
        _cand("000001", "2026/10/10 10:00", stab=0.9, qual=0.9),
        _cand("000002", "2026/10/10 14:00", stab=0.9, qual=0.9),
    ]
    cfg = BacktestConfig(
        initial_capital=200_000.0,
        max_positions=2,
        exec_mode="next_open",
        slippage_bps=0.0,
        max_bar_participation_pct=0.0,
    )

    res = run_portfolio_backtest(cands, bars, cfg)
    assert res.metrics["blocked_by_limit_up"] == 1
    assert res.metrics["limit_down_delayed_exits"] == 1
    assert len(res.trades) == 1
    assert res.trades[0].code == "000002"
    assert res.trades[0].exit_time == "2026/10/12 10:00"
    assert res.trades[0].exit_price == pytest.approx(8.8)


def test_slot_contention_ranking_duplicate_block_and_liquidity_cap():
    bars = {
        "000001": [
            Bar("2026/10/10 10:00", "2026-10-10", 10.0, 10.1, 9.9, 10.0, 1_000_000, prev_close=10.0),
            Bar("2026/10/10 10:30", "2026-10-10", 10.0, 10.2, 9.9, 10.0, 1_000_000, prev_close=10.0),
            Bar("2026/10/11 10:00", "2026-10-11", 10.6, 10.7, 10.5, 10.6, 1_000_000, prev_close=10.0),
        ],
        "000002": [
            Bar("2026/10/10 10:00", "2026-10-10", 10.0, 10.1, 9.9, 10.0, 1_000_000, prev_close=10.0),
            # Very high composite score, should beat 000001 for the single slot; duplicate buy later blocked
            Bar("2026/10/10 10:30", "2026-10-10", 10.0, 10.2, 9.9, 10.0, 1_000_000, prev_close=10.0),
            Bar("2026/10/11 10:00", "2026-10-11", 10.6, 10.7, 10.5, 10.6, 1_000_000, prev_close=10.0),
        ],
        "000003": [
            Bar("2026/10/12 10:00", "2026-10-12", 10.0, 10.1, 9.9, 10.0, 500, prev_close=10.0),
            # Illiquid bar: notional = 10 * 1000 = 10,000 RMB -> 5% cap = 500 RMB < 100 shares (1,000 RMB)
            Bar("2026/10/12 10:30", "2026-10-12", 10.0, 10.1, 9.9, 10.0, 1_000, prev_close=10.0),
        ],
    }
    cands = [
        _cand("000001", "2026/10/10 10:00", stab=0.6, qual=0.4),  # comp=0.24
        _cand("000002", "2026/10/10 10:00", stab=0.9, qual=0.7),  # comp=0.63
        _cand("000002", "2026/10/10 10:30", stab=0.95, qual=0.8),  # duplicate while held
        _cand("000003", "2026/10/12 10:00", stab=0.9, qual=0.8),  # blocked by liquidity
    ]
    cfg = BacktestConfig(
        initial_capital=100_000.0,
        max_positions=1,
        exec_mode="next_open",
        max_bar_participation_pct=0.05,
        slippage_bps=0.0,
    )

    res = run_portfolio_backtest(cands, bars, cfg)
    assert res.metrics["trade_count"] == 1
    assert res.trades[0].code == "000002"
    assert res.metrics["blocked_by_slots"] == 1
    assert res.metrics["blocked_by_duplicate"] == 1
    assert res.metrics["blocked_by_liquidity"] == 1


def test_sell_bsp_collaborative_exit_and_regime_gate():
    bars = {
        "000001": [
            Bar("2026/10/10 10:00", "2026-10-10", 10.0, 10.1, 9.9, 10.0, 1_000_000, prev_close=10.0),
            Bar("2026/10/10 10:30", "2026-10-10", 10.0, 10.2, 9.9, 10.1, 1_000_000, prev_close=10.0),
            Bar("2026/10/11 10:00", "2026-10-11", 10.3, 10.4, 10.2, 10.3, 1_000_000, prev_close=10.1),
            Bar("2026/10/11 10:30", "2026-10-11", 10.3, 10.35, 10.2, 10.25, 1_000_000, prev_close=10.3),
        ],
        "000002": [
            Bar("2026/10/11 10:00", "2026-10-11", 10.0, 10.1, 9.9, 10.0, 1_000_000, prev_close=10.0),
            Bar("2026/10/11 10:30", "2026-10-11", 10.0, 10.1, 9.9, 10.0, 1_000_000, prev_close=10.0),
        ],
    }
    bench = [
        Bar("2026/10/10 10:00", "2026-10-10", 4000, 4020, 3990, 4010, 1_000_000),  # >= MA -> allow
        Bar("2026/10/10 10:30", "2026-10-10", 4010, 4030, 4000, 4020, 1_000_000),
        Bar("2026/10/11 10:00", "2026-10-11", 3900, 3910, 3850, 3860, 1_000_000),  # < MA -> block new buys
        Bar("2026/10/11 10:30", "2026-10-11", 3860, 3870, 3840, 3850, 1_000_000),
    ]
    cands = [
        _cand("000001", "2026/10/10 10:00", group="first", side="buy", stab=0.4, qual=0.6),
        # On 10/11 10:00, third sell BSP triggers early exit at 10/11 10:30 open
        _cand("000001", "2026/10/11 10:00", group="third", side="sell", stab=0.7, qual=0.55),
        # New buy on 10/11 10:00 blocked by CSI300 MA regime gate
        _cand("000002", "2026/10/11 10:00", group="second", side="buy", stab=0.9, qual=0.7),
    ]
    cfg = BacktestConfig(
        initial_capital=100_000.0,
        max_positions=2,
        exec_mode="next_open",
        take_profit=0.05,
        stop_loss=0.03,
        enable_sell_bsp_exit=True,
        sell_exit_groups=("third",),
        sell_exit_min_quality=0.45,
        regime_mode="csi300_ma",
        regime_ma_bars=2,
        slippage_bps=0.0,
        max_bar_participation_pct=0.0,
    )

    res = run_portfolio_backtest(cands, bars, cfg, benchmark_bars=bench)
    assert res.metrics["blocked_by_regime"] == 1
    assert res.metrics["trade_count"] == 1
    assert res.trades[0].code == "000001"
    assert res.trades[0].exit_reason == "sell_bsp_third"
    assert res.trades[0].exit_time == "2026/10/11 10:30"
    assert res.metrics["benchmark_return"] is not None


def test_load_candidates_from_scan_db(tmp_path):
    db_path = tmp_path / "scan.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE bsp_probability_scan_runs (id INTEGER PRIMARY KEY, universe TEXT)"
        )
        conn.execute(
            """
            CREATE TABLE bsp_probability_scan_signals (
                id INTEGER PRIMARY KEY, run_id INTEGER, target_group TEXT, code TEXT,
                signal_side TEXT, open_time TEXT, decision_time TEXT, price REAL,
                probability REAL, quality_probability REAL, composite_score REAL
            )
            """
        )
        conn.execute("INSERT INTO bsp_probability_scan_runs VALUES (1, 'equity')")
        conn.execute(
            "INSERT INTO bsp_probability_scan_signals VALUES (1, 1, 'second', '000001', 'buy', '2026/11/01 14:30', '2026/11/01 15:00', 11.5, 0.82, 0.50, 0.41)"
        )

    cands, start_t, end_t = load_candidates_from_scan_db(db_path=db_path, universe="equity")
    assert len(cands) == 1
    assert start_t == "2026/11/01 15:00"
    assert end_t == "2026/11/01 15:00"
    assert cands[0].stability_prob == pytest.approx(0.82)
    assert cands[0].quality_prob == pytest.approx(0.50)
    assert cands[0].composite_score == pytest.approx(0.41)
