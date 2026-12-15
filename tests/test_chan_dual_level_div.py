"""Unit tests for Dual-Level Divergence Trading Engine (`Big × Sub`)."""
from __future__ import annotations

import pytest

from Debug.chan_dual_level_div import (
    DualBar,
    DualDivConfig,
    aggregate_30m_to_60m_bars,
    check_dual_entry,
    check_dual_exit_target_weight,
    run_dual_level_portfolio_rotation,
    run_dual_level_single_asset_backtest,
)
from Debug.chan_t0_intraday import IntradayBar


def test_aggregate_30m_to_60m_bars_exact_ohlcv():
    b30 = [
        IntradayBar("2026-01-05 10:00", "2026-01-05", 10.0, 10.5, 9.8, 10.2, 100.0),
        IntradayBar("2026-01-05 10:30", "2026-01-05", 10.2, 10.8, 10.1, 10.6, 150.0),
        IntradayBar("2026-01-05 11:00", "2026-01-05", 10.6, 10.7, 10.3, 10.4, 80.0),
        IntradayBar("2026-01-05 11:30", "2026-01-05", 10.4, 10.9, 10.2, 10.7, 120.0),
    ]
    b60 = aggregate_30m_to_60m_bars(b30)
    assert len(b60) == 2
    assert b60[0].ts == "2026-01-05 10:30"
    assert b60[0].open == 10.0 and b60[0].high == 10.8 and b60[0].low == 9.8 and b60[0].close == 10.6
    assert b60[0].volume == pytest.approx(250.0)
    assert b60[1].ts == "2026-01-05 11:30"
    assert b60[1].open == 10.6 and b60[1].close == 10.7


def test_entry_exit_rules_and_t1_lock():
    cfg = DualDivConfig(
        entry_mode="B1_and_B2",
        big_trend_def="bi_up",
        exit_mode="staged_50_100",
        sub_bot_thr=0.35,
        big_bot_thr=0.30,
        sub_top_thr=0.35,
        big_top_thr=0.45,
        one_way_cost=0.0,
        enforce_t1=True,
    )
    b1_bar = DualBar("2026-01-05 10:30", "2026-01-05", 10, 10, 10, 10, 1.0, True, 0.0, 0.0, 0.40, 0.0)
    b2_bar = DualBar("2026-01-05 11:30", "2026-01-05", 10, 10, 10, 10, -1.0, False, 0.35, 0.0, 0.40, 0.0)
    no_bar = DualBar("2026-01-05 14:00", "2026-01-05", 10, 10, 10, 10, -1.0, False, 0.10, 0.0, 0.40, 0.0)
    assert check_dual_entry(b1_bar, cfg) == (True, "B1")
    assert check_dual_entry(b2_bar, cfg) == (True, "B2")
    assert check_dual_entry(no_bar, cfg) == (False, "")

    sub_top_bar = DualBar("2026-01-06 10:30", "2026-01-06", 11, 11, 11, 11, 1.0, True, 0.0, 0.10, 0.0, 0.40)
    big_top_bar = DualBar("2026-01-06 11:30", "2026-01-06", 11, 11, 11, 11, 1.0, True, 0.0, 0.50, 0.0, 0.10)
    assert check_dual_exit_target_weight(sub_top_bar, 1.0, cfg) == 0.5
    assert check_dual_exit_target_weight(big_top_bar, 0.5, cfg) == 0.0

    # End-to-end single-asset & portfolio T+1 lock check: buy at 11:30 open on Day 1, sub_top at 11:30 close cannot sell at 14:00 open same day!
    bars = [
        DualBar("2026-01-05 10:30", "2026-01-05", 10.0, 10.0, 10.0, 10.0, 1.0, True, 0.0, 0.0, 0.50, 0.0),  # signal B1
        DualBar("2026-01-05 11:30", "2026-01-05", 10.0, 10.5, 10.0, 10.5, 1.0, True, 0.0, 0.0, 0.0, 0.50),  # enter@10.0, signal sub_top!
        DualBar("2026-01-05 14:00", "2026-01-05", 10.5, 11.0, 10.5, 11.0, 1.0, True, 0.0, 0.0, 0.0, 0.50),  # T+1 locked!
        DualBar("2026-01-06 10:30", "2026-01-06", 11.0, 11.0, 11.0, 11.0, 1.0, True, 0.0, 0.0, 0.0, 0.0),   # sell@11.0!
        DualBar("2026-01-06 11:30", "2026-01-06", 11.0, 11.0, 11.0, 11.0, 1.0, True, 0.0, 0.0, 0.0, 0.0),
    ]
    cfg_sub = DualDivConfig(entry_mode="B1_only", big_trend_def="bi_up", exit_mode="sub_top", one_way_cost=0.0, enforce_t1=True)
    res = run_dual_level_single_asset_backtest(bars, cfg_sub, start_idx=0, bars_per_day=4)
    assert res["n_trades"] == 1
    assert res["trades"][0]["exit_ts"] == "2026-01-06 10:30"
    assert res["trades"][0]["net_return"] == pytest.approx(0.10, abs=1e-6)

    # Portfolio rotation works cleanly on multiple symbols
    pres = run_dual_level_portfolio_rotation({"A": bars, "B": bars}, cfg_sub, max_positions=2, bars_per_day=4)
    assert pres["n_trades"] >= 2
    assert pres["daily_nav"][-1] > 1.05


def test_buy_point_falsification_hard_stop_exits_on_new_low_and_big_flip():
    # Enter on Day 1 open (10.0) with entry struct_low = 9.50; Day 2 closes at 9.30 (< 9.50) -> falsified! Exits Day 3 open (9.20)
    bars = [
        DualBar("2026-01-05", "2026-01-05", 9.8, 10.0, 9.6, 9.9, 1.0, True, 0.0, 0.0, 0.45, 0.0, struct_low=9.50, atr20=0.3),
        DualBar("2026-01-06", "2026-01-06", 10.0, 10.1, 9.6, 9.7, 1.0, True, 0.0, 0.0, 0.0, 0.0, struct_low=9.50, atr20=0.3),
        DualBar("2026-01-07", "2026-01-07", 9.7, 9.8, 9.2, 9.3, 1.0, True, 0.0, 0.0, 0.0, 0.0, struct_low=9.20, atr20=0.3),  # breaks 9.50!
        DualBar("2026-01-08", "2026-01-08", 9.2, 9.3, 8.0, 8.1, -1.0, False, 0.0, 0.0, 0.0, 0.0, struct_low=8.00, atr20=0.3),  # exits@9.20, avoids crash to 8.10!
        DualBar("2026-01-09", "2026-01-09", 8.1, 8.2, 7.5, 7.6, -1.0, False, 0.0, 0.0, 0.0, 0.0, struct_low=7.50, atr20=0.3),
    ]
    cfg_stop = DualDivConfig(
        entry_mode="B1_only", big_trend_def="bi_up", exit_mode="big_top",
        stop_mode="struct_low", stop_buffer=0.0, one_way_cost=0.0, enforce_t1=True,
    )
    res_stop = run_dual_level_single_asset_backtest(bars, cfg_stop, start_idx=0, bars_per_day=1)
    assert res_stop["n_stops"] == 1
    assert res_stop["trades"][0]["exit_reason"] == "STOP_STRUCT_LOW"
    assert res_stop["trades"][0]["exit_ts"] == "2026-01-08"
    assert res_stop["trades"][0]["net_return"] == pytest.approx(-0.08, abs=1e-6)  # 9.2 / 10.0 - 1

    # Without stop, holds through crash to 7.60 (-24%)
    cfg_none = DualDivConfig(
        entry_mode="B1_only", big_trend_def="bi_up", exit_mode="big_top",
        stop_mode="none", one_way_cost=0.0, enforce_t1=True,
    )
    res_none = run_dual_level_single_asset_backtest(bars, cfg_none, start_idx=0, bars_per_day=1)
    assert res_none["n_stops"] == 0
    assert res_none["trades"][0]["net_return"] == pytest.approx(-0.24, abs=1e-6)

    # Portfolio rotation also enforces falsification stop cleanly
    pres = run_dual_level_portfolio_rotation({"A": bars}, cfg_stop, max_positions=1, bars_per_day=1)
    assert pres["n_stops"] == 1
    assert pres["daily_nav"][-1] == pytest.approx(0.92, abs=1e-4)


def test_portfolio_rotation_caps_new_slot_weights_without_leverage():
    # Slot A enters Day 1 at 50% weight and doubles (drifts to 66.67% weight) while idle cash sits at 33.33%;
    # Slot B then triggers on Day 1 close -> enters Day 2 open capped to remaining cash (33.33%), NEVER 50%!
    # On Day 3 B rises +50% -> portfolio gain must be 33.33% * 50% = +16.67% (NAV 1.50 -> 1.75), NOT 1.50 * 1.25 = 1.875!
    bars_a = [
        DualBar("2026-01-05", "2026-01-05", 10.0, 10.0, 10.0, 10.0, 1.0, True, 0.0, 0.0, 0.50, 0.0, struct_low=9.0),
        DualBar("2026-01-06", "2026-01-06", 10.0, 20.0, 10.0, 20.0, 1.0, True, 0.0, 0.0, 0.0, 0.0, struct_low=9.0),
        DualBar("2026-01-07", "2026-01-07", 20.0, 20.0, 20.0, 20.0, 1.0, True, 0.0, 0.0, 0.0, 0.0, struct_low=9.0),
        DualBar("2026-01-08", "2026-01-08", 20.0, 20.0, 20.0, 20.0, 1.0, True, 0.0, 0.0, 0.0, 0.0, struct_low=9.0),
        DualBar("2026-01-09", "2026-01-09", 20.0, 20.0, 20.0, 20.0, 1.0, True, 0.0, 0.0, 0.0, 0.0, struct_low=9.0),
    ]
    bars_b = [
        DualBar("2026-01-05", "2026-01-05", 10.0, 10.0, 10.0, 10.0, 1.0, True, 0.0, 0.0, 0.0, 0.0, struct_low=9.0),
        DualBar("2026-01-06", "2026-01-06", 10.0, 10.0, 10.0, 10.0, 1.0, True, 0.0, 0.0, 0.50, 0.0, struct_low=9.0),
        DualBar("2026-01-07", "2026-01-07", 10.0, 10.0, 10.0, 10.0, 1.0, True, 0.0, 0.0, 0.0, 0.0, struct_low=9.0),
        DualBar("2026-01-08", "2026-01-08", 10.0, 15.0, 10.0, 15.0, 1.0, True, 0.0, 0.0, 0.0, 0.0, struct_low=9.0),
        DualBar("2026-01-09", "2026-01-09", 15.0, 15.0, 15.0, 15.0, 1.0, True, 0.0, 0.0, 0.0, 0.0, struct_low=9.0),
    ]
    cfg = DualDivConfig(entry_mode="B1_only", big_trend_def="bi_up", exit_mode="big_top", stop_mode="none", one_way_cost=0.0)
    pres = run_dual_level_portfolio_rotation({"A": bars_a, "B": bars_b}, cfg, max_positions=2, bars_per_day=1)
    assert pres["avg_exposure"] <= 1.0 + 1e-9
    assert pres["daily_nav"][-1] == pytest.approx(1.75, abs=1e-4)


def test_trailing_take_profit_breakeven_and_struct_ratchet():
    # Enter Day 1 open @ 10.0 (entry struct_low = 9.0), rallies to 11.5 (+15%, struct_low rises to 10.8),
    # then drops to 10.5 on Day 3 -> struct_ratchet exits Day 4 open @ 10.4 (+4%) before Day 4 crash to 9.2!
    bars = [
        DualBar("2026-01-05", "2026-01-05", 9.8, 10.0, 9.5, 9.9, 1.0, True, 0.0, 0.0, 0.50, 0.0, struct_low=9.0, atr20=0.3, ma20=9.8),
        DualBar("2026-01-06", "2026-01-06", 10.0, 11.6, 10.0, 11.5, 1.0, True, 0.0, 0.0, 0.0, 0.0, struct_low=10.0, atr20=0.3, ma20=10.2),
        DualBar("2026-01-07", "2026-01-07", 11.5, 11.6, 10.8, 11.2, 1.0, True, 0.0, 0.0, 0.0, 0.40, struct_low=10.8, atr20=0.3, ma20=10.6),
        DualBar("2026-01-08", "2026-01-08", 11.2, 11.2, 10.4, 10.5, 1.0, True, 0.0, 0.0, 0.0, 0.0, struct_low=10.4, atr20=0.3, ma20=10.7),
        DualBar("2026-01-09", "2026-01-09", 10.4, 10.4, 9.1, 9.2, 1.0, True, 0.0, 0.0, 0.0, 0.0, struct_low=9.1, atr20=0.3, ma20=10.5),
    ]
    cfg_ratchet = DualDivConfig(
        entry_mode="B1_only", big_trend_def="bi_up", exit_mode="big_top",
        stop_mode="struct_low", stop_buffer=0.0,
        trail_mode="struct_ratchet", trail_activate_gain=0.08, trail_buffer=0.0,
        one_way_cost=0.0, enforce_t1=True,
    )
    res_r = run_dual_level_portfolio_rotation({"A": bars}, cfg_ratchet, max_positions=1, bars_per_day=1)
    assert res_r["n_trails"] == 1
    assert res_r["daily_nav"][-1] == pytest.approx(1.04, abs=1e-4)

    # Pure Chan sub_top_ratchet locks floor to max(10.0, 10.8) = 10.8 on Day 2 sub_top=0.40 -> exits Day 4 open @ 10.4!
    cfg_st = DualDivConfig(
        entry_mode="B1_only", big_trend_def="bi_up", exit_mode="big_top",
        stop_mode="struct_low", stop_buffer=0.0,
        trail_mode="sub_top_ratchet", trail_buffer=0.0,
        one_way_cost=0.0, enforce_t1=True,
    )
    res_st = run_dual_level_portfolio_rotation({"A": bars}, cfg_st, max_positions=1, bars_per_day=1)
    assert res_st["n_trails"] == 1
    assert res_st["daily_nav"][-1] == pytest.approx(1.04, abs=1e-4)
    assert len(res_st["trade_events"]) == 2
    assert res_st["trade_events"][0]["side"] == "buy"
    assert res_st["trade_events"][1]["side"] == "sell"
    assert "日顶背离锁底追踪止盈" in res_st["trade_events"][1]["reason"]


def test_stop_cooldown_and_right_side_entry_confirmation():
    # Persistent B2 signal during a falling knife: without cooldown, stops Day 2->3 and re-enters Day 3->4 immediately!
    bars = [
        DualBar("2026-01-05", "2026-01-05", 10.0, 10.2, 9.8, 10.1, -1.0, False, 0.80, 0.0, 0.60, 0.0, struct_low=9.8, ma5=9.9, prev_close=9.9, prev_high=10.0, prev_low=9.7),
        DualBar("2026-01-06", "2026-01-06", 10.0, 10.1, 9.6, 9.7, -1.0, False, 0.80, 0.0, 0.60, 0.0, struct_low=9.6, ma5=9.9, prev_close=10.1, prev_high=10.2, prev_low=9.8),  # breaks 9.8 -> stop!
        DualBar("2026-01-07", "2026-01-07", 9.6, 9.7, 9.4, 9.5, -1.0, False, 0.80, 0.0, 0.60, 0.0, struct_low=9.4, ma5=9.8, prev_close=9.7, prev_high=10.1, prev_low=9.6),  # exits@9.6, still B2!
        DualBar("2026-01-08", "2026-01-08", 9.4, 9.5, 9.2, 9.3, -1.0, False, 0.80, 0.0, 0.60, 0.0, struct_low=9.2, ma5=9.6, prev_close=9.5, prev_high=9.7, prev_low=9.4),
        DualBar("2026-01-09", "2026-01-09", 9.2, 9.3, 9.0, 9.1, -1.0, False, 0.80, 0.0, 0.60, 0.0, struct_low=9.0, ma5=9.4, prev_close=9.3, prev_high=9.5, prev_low=9.2),
    ]
    cfg_no_cd = DualDivConfig(
        entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0,
        stop_cooldown_days=0, one_way_cost=0.0,
    )
    res0 = run_dual_level_portfolio_rotation({"A": bars}, cfg_no_cd, max_positions=1, bars_per_day=1)
    assert res0["n_trades"] >= 3  # buy -> stop -> immediate re-buy!

    cfg_cd = DualDivConfig(
        entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0,
        stop_cooldown_days=5, one_way_cost=0.0,
    )
    res_cd = run_dual_level_portfolio_rotation({"A": bars}, cfg_cd, max_positions=1, bars_per_day=1)
    assert res_cd["n_trades"] == 2  # buy -> stop, NO falling-knife re-buy!

    cfg_confirm = DualDivConfig(
        entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0,
        entry_confirm="break_prev_high", one_way_cost=0.0,
    )
    res_cf = run_dual_level_portfolio_rotation({"A": bars}, cfg_confirm, max_positions=1, bars_per_day=1)
    assert res_cf["n_trades"] == 2  # Day 0 broke prev_high(10.0), Day 2..4 red bars all blocked!


def test_structural_reentry_new_bi_and_max_stop_dist():
    # Same extending down-bi (sub_down_bi_id=10) stops on Day 1->2, stays blocked on Day 2 (id still 10),
    # then a genuinely NEW daily down-bi (sub_down_bi_id=20) on Day 3 re-enters cleanly on Day 4!
    bars = [
        DualBar("2026-01-05", "2026-01-05", 10.0, 10.1, 9.8, 10.0, -1.0, False, 0.80, 0.0, 0.60, 0.0, struct_low=9.8, sub_bi_dir=-1.0, sub_down_bi_id=10),
        DualBar("2026-01-06", "2026-01-06", 10.0, 10.0, 9.6, 9.7, -1.0, False, 0.80, 0.0, 0.60, 0.0, struct_low=9.6, sub_bi_dir=-1.0, sub_down_bi_id=10),  # breaks 9.8 -> stop!
        DualBar("2026-01-07", "2026-01-07", 9.6, 9.7, 9.4, 9.5, -1.0, False, 0.80, 0.0, 0.60, 0.0, struct_low=9.4, sub_bi_dir=-1.0, sub_down_bi_id=10),  # same bi=10 -> blocked!
        DualBar("2026-01-08", "2026-01-08", 9.5, 9.6, 9.3, 9.4, -1.0, False, 0.80, 0.0, 0.60, 0.0, struct_low=9.3, sub_bi_dir=-1.0, sub_down_bi_id=20),  # NEW bi=20 -> allowed!
        DualBar("2026-01-09", "2026-01-09", 9.4, 9.9, 9.4, 9.8, -1.0, False, 0.80, 0.0, 0.0, 0.0, struct_low=9.3, sub_bi_dir=1.0, sub_down_bi_id=20),
    ]
    cfg_nb = DualDivConfig(
        entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0,
        reentry_mode="new_bi", one_way_cost=0.0,
    )
    res_nb = run_dual_level_portfolio_rotation({"A": bars}, cfg_nb, max_positions=1, bars_per_day=1)
    assert res_nb["n_trades"] == 3  # buy(Day1), stop(Day2), re-buy on new bi(Day4)!
    assert res_nb["trade_events"][-1]["exec_date"] == "2026-01-09"

    # max_stop_dist_pct=0.01 blocks entry when stop distance is (10.0 - 9.8)/10.0 = 2.0% > 1.0%
    cfg_tight = DualDivConfig(
        entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0,
        max_stop_dist_pct=0.01, one_way_cost=0.0,
    )
    res_t = run_dual_level_portfolio_rotation({"A": bars}, cfg_tight, max_positions=1, bars_per_day=1)
    assert res_t["n_trades"] == 0


def test_b1_structural_filters_and_profit_aware_time_stop():
    from Debug.chan_dual_level_div import check_buy_point_falsified

    # B1 blocked when big_top_div >= 0.30 or when below Weekly ZhongShu low (big_below_zd=True)
    b_top = DualBar("2026-01-05", "2026-01-05", 10, 10, 10, 10, 1.0, True, 0.0, 0.35, 0.45, 0.0, big_below_zd=False)
    b_zd = DualBar("2026-01-05", "2026-01-05", 10, 10, 10, 10, 1.0, False, 0.0, 0.0, 0.45, 0.0, big_below_zd=True)
    b_ok = DualBar("2026-01-05", "2026-01-05", 10, 10, 10, 10, 1.0, True, 0.0, 0.10, 0.45, 0.0, big_below_zd=False)
    cfg = DualDivConfig(
        entry_mode="B1_and_B2",
        b1_block_big_top_thr=0.30,
        b1_require_not_below_zd=True,
        stop_mode="struct_low_and_time",
        stop_buffer=0.03,
        max_hold_days=60,
        time_stop_max_gain=0.05,
    )
    assert check_dual_entry(b_top, cfg) == (False, "")
    assert check_dual_entry(b_zd, cfg) == (False, "")
    assert check_dual_entry(b_ok, cfg) == (True, "B1")

    # Profit-aware time stop: +8% winner at 60d is NOT stopped; +2% stagnant trade IS stopped
    b_win = DualBar("2026-04-01", "2026-04-01", 10.8, 10.8, 10.8, 10.8, 1.0, True, 0.0, 0.0, 0.0, 0.0)
    b_flat = DualBar("2026-04-01", "2026-04-01", 10.2, 10.2, 10.2, 10.2, 1.0, True, 0.0, 0.0, 0.0, 0.0)
    assert check_buy_point_falsified(b_win, entry_tag="B1", entry_price=10.0, entry_struct_low=9.5, entry_atr=0.2, hold_days=60, cfg=cfg) == (False, "")
    assert check_buy_point_falsified(b_flat, entry_tag="B1", entry_price=10.0, entry_struct_low=9.5, entry_atr=0.2, hold_days=60, cfg=cfg) == (True, "STOP_TIME")


def test_flat_eod_hhmm_eliminates_overnight_exposure():
    # Pure T+0 intraday mode: enter at 10:05 open @ 10.0, signal at 14:55 forces EOD flat exit at 15:00 open @ 10.5,
    # completely avoiding the overnight crash to 8.0 at Day 2 09:35! Also blocks late-day 14:55 entries.
    bars = [
        DualBar("2026-01-05 10:00", "2026-01-05", 10.0, 10.1, 9.9, 10.0, 1.0, True, 0.0, 0.0, 0.50, 0.0, struct_low=9.5),
        DualBar("2026-01-05 10:05", "2026-01-05", 10.0, 10.3, 10.0, 10.2, 1.0, True, 0.0, 0.0, 0.0, 0.0, struct_low=9.5),
        DualBar("2026-01-05 14:55", "2026-01-05", 10.2, 10.5, 10.2, 10.5, 1.0, True, 0.0, 0.0, 0.50, 0.0, struct_low=9.5),  # triggers EOD flat!
        DualBar("2026-01-05 15:00", "2026-01-05", 10.5, 10.5, 10.5, 10.5, 1.0, True, 0.0, 0.0, 0.50, 0.0, struct_low=9.5),  # exits@10.5; new entry blocked!
        DualBar("2026-01-06 09:35", "2026-01-06", 8.0, 8.1, 7.9, 8.0, 1.0, True, 0.0, 0.0, 0.0, 0.0, struct_low=7.9),       # overnight gap crash!
        DualBar("2026-01-06 09:40", "2026-01-06", 8.0, 8.0, 8.0, 8.0, 1.0, True, 0.0, 0.0, 0.0, 0.0, struct_low=7.9),
    ]
    cfg_eod = DualDivConfig(
        entry_mode="B1_only",
        big_trend_def="bi_up",
        exit_mode="big_top",
        stop_mode="none",
        one_way_cost=0.0,
        enforce_t1=False,
        flat_eod_hhmm="14:55",
    )
    res_eod = run_dual_level_portfolio_rotation({"A": bars}, cfg_eod, max_positions=1, bars_per_day=48)
    assert res_eod["n_trades"] == 2  # buy 10:05, EOD flat 15:00; NO overnight position!
    assert res_eod["daily_nav"][-1] == pytest.approx(1.05, abs=1e-4)
    assert any("日内14:55强平" in ev["reason"] for ev in res_eod["trade_events"] if ev["side"] == "sell")

    # Without EOD flat, holds through the overnight gap crash to 8.0 (-20%)
    cfg_hold = DualDivConfig(
        entry_mode="B1_only",
        big_trend_def="bi_up",
        exit_mode="big_top",
        stop_mode="none",
        one_way_cost=0.0,
        enforce_t1=False,
        flat_eod_hhmm="",
    )
    res_hold = run_dual_level_portfolio_rotation({"A": bars}, cfg_hold, max_positions=1, bars_per_day=48)
    assert res_hold["daily_nav"][-1] == pytest.approx(0.80, abs=1e-4)
