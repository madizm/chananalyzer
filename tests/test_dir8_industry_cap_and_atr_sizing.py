"""Unit tests for single-industry exposure caps and causal ATR inverse-volatility position sizing."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from Debug.bsp_portfolio_backtest import (
    BacktestConfig,
    Bar,
    SignalCandidate,
    build_default_strategy_suite,
    compute_atr_position_weight,
    run_portfolio_backtest,
)
from web.signal_payload import build_signal_dashboard


def _make_series(
    code_bars: list[tuple[str, float, float, float, float]],
) -> list[Bar]:
    bars: list[Bar] = []
    prev_c = None
    for ts, o, h, l, c in code_bars:
        bars.append(
            Bar(
                time=ts,
                date=ts[:10].replace("/", "-"),
                open=o,
                high=h,
                low=l,
                close=c,
                volume=1_000_000.0,
                amount_yuan=500_000_000.0,
                prev_close=prev_c,
            )
        )
        prev_c = c
    return bars


def test_compute_atr_position_weight_bounds_and_monotonicity():
    w_low = compute_atr_position_weight(0.009, base_pos_pct=0.10, atr_ref_pct=0.018, atr_min_position_pct=0.03, atr_max_position_pct=0.15)
    w_mid = compute_atr_position_weight(0.018, base_pos_pct=0.10, atr_ref_pct=0.018, atr_min_position_pct=0.03, atr_max_position_pct=0.15)
    w_high = compute_atr_position_weight(0.036, base_pos_pct=0.10, atr_ref_pct=0.018, atr_min_position_pct=0.03, atr_max_position_pct=0.15)
    w_extreme = compute_atr_position_weight(0.10, base_pos_pct=0.10, atr_ref_pct=0.018, atr_min_position_pct=0.03, atr_max_position_pct=0.15)
    w_missing = compute_atr_position_weight(None, base_pos_pct=0.10, atr_ref_pct=0.018, atr_min_position_pct=0.03, atr_max_position_pct=0.15)

    assert w_low == pytest.approx(0.15, abs=1e-6)
    assert w_mid == pytest.approx(0.10, abs=1e-6)
    assert w_high == pytest.approx(0.05, abs=1e-6)
    assert w_extreme == pytest.approx(0.03, abs=1e-6)
    assert w_missing == pytest.approx(0.10, abs=1e-6)
    assert w_low > w_mid > w_high > w_extreme


def test_industry_position_cap_blocks_excess_same_sector():
    times = [
        ("2026/05/04 10:00", 10.0, 10.1, 9.9, 10.0),
        ("2026/05/04 10:30", 10.0, 10.1, 9.9, 10.0),
        ("2026/05/05 10:00", 10.0, 10.6, 9.95, 10.55),
    ]
    bars_by_code = {c: _make_series(times) for c in ("000001", "000002", "000003", "000004")}
    industry_map = {
        "000001": "半导体",
        "000002": "半导体",
        "000003": "半导体",
        "000004": "银行",
    }
    candidates = [
        SignalCandidate("000001", "first", "buy", "2026/05/04 10:00", "2026-05-04", 10.0, 0.7, 0.80, 0.56),
        SignalCandidate("000002", "first", "buy", "2026/05/04 10:00", "2026-05-04", 10.0, 0.7, 0.75, 0.525),
        SignalCandidate("000003", "first", "buy", "2026/05/04 10:00", "2026-05-04", 10.0, 0.7, 0.70, 0.49),
        SignalCandidate("000004", "first", "buy", "2026/05/04 10:00", "2026-05-04", 10.0, 0.7, 0.65, 0.455),
    ]
    cfg = BacktestConfig(
        max_positions=10,
        max_positions_per_industry=2,
        exec_mode="next_open",
        take_profit=0.05,
        stop_loss=0.03,
        rank_by="quality",
    )
    res = run_portfolio_backtest(candidates, bars_by_code, cfg, industry_by_code=industry_map)
    traded_codes = {t.code for t in res.trades}
    assert traded_codes == {"000001", "000002", "000004"}
    assert res.metrics["blocked_by_industry"] == 1
    assert res.metrics["max_single_industry_positions"] == 2


def test_industry_weight_cap_trims_and_blocks():
    times = [
        ("2026/05/04 10:00", 10.0, 10.1, 9.9, 10.0),
        ("2026/05/04 10:30", 10.0, 10.1, 9.9, 10.0),
        ("2026/05/05 10:00", 10.0, 10.6, 9.95, 10.55),
    ]
    bars_by_code = {c: _make_series(times) for c in ("000001", "000002", "000003")}
    industry_map = {"000001": "元器件", "000002": "元器件", "000003": "元器件"}
    candidates = [
        SignalCandidate("000001", "first", "buy", "2026/05/04 10:00", "2026-05-04", 10.0, 0.7, 0.80, 0.56),
        SignalCandidate("000002", "first", "buy", "2026/05/04 10:00", "2026-05-04", 10.0, 0.7, 0.75, 0.525),
        SignalCandidate("000003", "first", "buy", "2026/05/04 10:00", "2026-05-04", 10.0, 0.7, 0.70, 0.49),
    ]
    cfg = BacktestConfig(
        max_positions=10,
        position_pct=0.15,
        max_industry_weight=0.20,
        exec_mode="next_open",
        take_profit=0.05,
        stop_loss=0.03,
        rank_by="quality",
    )
    res = run_portfolio_backtest(candidates, bars_by_code, cfg, industry_by_code=industry_map)
    by_code = {t.code: t for t in res.trades}
    assert set(by_code.keys()) == {"000001", "000002"}
    assert by_code["000001"].position_weight == pytest.approx(0.15, abs=0.01)
    assert by_code["000002"].position_weight == pytest.approx(0.05, abs=0.01)
    assert res.metrics["blocked_by_industry"] == 1
    assert res.metrics["max_single_industry_weight"] <= 0.21


def test_causal_atr_inverse_sizing_has_zero_same_bar_lookahead():
    """Under next_open, entry position size must strictly ignore the entry bar's own H/L range."""
    def _build_bars(entry_bar_spike: float):
        low_vol = [
            ("2026/05/04 10:00", 10.0, 10.05, 9.95, 10.0),  # TR=0.10 (1.0%)
            ("2026/05/04 10:30", 10.0, 10.05, 9.95, 10.0),  # TR=0.10 (1.0%) <- signal bar
            ("2026/05/04 11:00", 10.0, 10.0 + entry_bar_spike, 10.0 - entry_bar_spike, 10.0),  # fill bar!
            ("2026/05/05 10:00", 10.0, 10.60, 9.95, 10.55),  # TP exit
        ]
        high_vol = [
            ("2026/05/04 10:00", 10.0, 10.20, 9.80, 10.0),  # TR=0.40 (4.0%)
            ("2026/05/04 10:30", 10.0, 10.20, 9.80, 10.0),  # TR=0.40 (4.0%) <- signal bar
            ("2026/05/04 11:00", 10.0, 10.20, 9.80, 10.0),  # fill bar
            ("2026/05/05 10:00", 10.0, 10.60, 9.95, 10.55),  # TP exit
        ]
        return {"LOWVOL": _make_series(low_vol), "HIGHVOL": _make_series(high_vol)}

    cands = [
        SignalCandidate("LOWVOL", "first", "buy", "2026/05/04 10:30", "2026-05-04", 10.0, 0.8, 0.80, 0.64),
        SignalCandidate("HIGHVOL", "first", "buy", "2026/05/04 10:30", "2026-05-04", 10.0, 0.8, 0.75, 0.60),
    ]
    cfg = BacktestConfig(
        max_positions=10,
        exec_mode="next_open",
        position_sizing_mode="atr_inverse",
        atr_period=14,
        atr_ref_pct=0.018,
        atr_min_position_pct=0.03,
        atr_max_position_pct=0.15,
        take_profit=0.05,
        stop_loss=0.03,
    )
    res_normal = run_portfolio_backtest(cands, _build_bars(0.05), cfg)
    res_spiked = run_portfolio_backtest(cands, _build_bars(0.80), cfg)

    t_norm = {t.code: t for t in res_normal.trades}
    t_spik = {t.code: t for t in res_spiked.trades}

    # Low-vol stock (~1.0% ATR) gets max 15% weight; high-vol (~4.0% ATR) gets ~4.5% weight
    assert t_norm["LOWVOL"].shares > t_norm["HIGHVOL"].shares * 2.5
    assert t_norm["LOWVOL"].position_weight == pytest.approx(0.15, abs=0.01)
    assert t_norm["HIGHVOL"].position_weight == pytest.approx(0.045, abs=0.01)
    # Spiking the fill bar's intraday range MUST NOT change shares (zero look-ahead)
    assert t_norm["LOWVOL"].shares == t_spik["LOWVOL"].shares
    assert t_norm["LOWVOL"].entry_atr_pct == pytest.approx(0.01, abs=1e-6)


def test_signal_dashboard_industry_cap_and_atr_sizing(tmp_path: Path):
    db_path = tmp_path / "mini_sig.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE stock_info (code TEXT PRIMARY KEY, name TEXT, industry TEXT, area TEXT)")
        conn.execute(
            """
            CREATE TABLE kline_data (
                code TEXT, kl_type TEXT, date TEXT, timestamp TEXT,
                open REAL, high REAL, low REAL, close REAL, volume REAL, amount REAL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE bsp_probability_scan_runs (
                id INTEGER PRIMARY KEY, started_at TEXT, finished_at TEXT, model_name TEXT,
                target_group TEXT, target_bsp_types TEXT, dependency_bsp_types TEXT,
                signal_sides TEXT, thresholds TEXT, failures TEXT, summary_json TEXT,
                begin_time TEXT, end_time TEXT, min_prob REAL, recent_bars INTEGER,
                scan_code_count INTEGER, success_code_count INTEGER, failure_code_count INTEGER,
                candidate_count INTEGER, filtered_count INTEGER, buy_candidate_count INTEGER,
                sell_candidate_count INTEGER, created_at TEXT, universe TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE bsp_probability_scan_signals (
                id INTEGER PRIMARY KEY, run_id INTEGER, model_name TEXT, target_group TEXT,
                target_bsp_types TEXT, code TEXT, signal_side TEXT, open_time TEXT, signal_time TEXT,
                decision_time TEXT, bi_idx INTEGER, klu_idx INTEGER, price REAL, probability REAL,
                quality_probability REAL, composite_score REAL, attributions_json TEXT,
                top_reasons TEXT, hit_min_prob INTEGER, threshold_hits TEXT, feature_snapshot_json TEXT
            )
            """
        )
        conn.executemany(
            "INSERT INTO stock_info VALUES (?, ?, ?, '')",
            [
                ("000001", "股A", "元器件"),
                ("000002", "股B", "元器件"),
                ("000003", "股C", "元器件"),
                ("000004", "股D", "银行"),
            ],
        )
        # 000001 low volatility (1% TR), 000002 high volatility (4% TR)
        krows = []
        for idx in range(5):
            ts = f"2026-05-04 1{idx}:00:00"
            d = f"2026/05/04 1{idx}:00"
            krows.append(("000001", "30M", d, ts, 10.0, 10.05, 9.95, 10.0, 1000, 10000))
            krows.append(("000002", "30M", d, ts, 10.0, 10.20, 9.80, 10.0, 1000, 10000))
            krows.append(("000003", "30M", d, ts, 10.0, 10.10, 9.90, 10.0, 1000, 10000))
            krows.append(("000004", "30M", d, ts, 10.0, 10.05, 9.95, 10.0, 1000, 10000))
        conn.executemany("INSERT INTO kline_data VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", krows)
        conn.execute(
            """
            INSERT INTO bsp_probability_scan_runs VALUES (
                1, '2026-05-04', '2026-05-04', 'demo8_stability', 'first', '["1"]', '[]',
                '["buy"]', '[0.6]', '{}', '{}', '2026-01-01', NULL, 0.0, 48, 4, 4, 0, 4, 4, 4, 0,
                '2026-05-04', 'equity'
            )
            """
        )
        sigs = [
            (1, 1, "demo8_stability", "first", "1", "000001", "buy", "2026/05/04 14:00", "2026/05/04 14:00", "", 1, 1, 10.0, 0.7, 0.80, 0.56, None, "", 1, "{}", "{}"),
            (2, 1, "demo8_stability", "first", "1", "000002", "buy", "2026/05/04 14:00", "2026/05/04 14:00", "", 1, 1, 10.0, 0.7, 0.75, 0.525, None, "", 1, "{}", "{}"),
            (3, 1, "demo8_stability", "first", "1", "000003", "buy", "2026/05/04 14:00", "2026/05/04 14:00", "", 1, 1, 10.0, 0.7, 0.70, 0.49, None, "", 1, "{}", "{}"),
            (4, 1, "demo8_stability", "first", "1", "000004", "buy", "2026/05/04 14:00", "2026/05/04 14:00", "", 1, 1, 10.0, 0.7, 0.65, 0.455, None, "", 1, "{}", "{}"),
        ]
        conn.executemany(
            "INSERT INTO bsp_probability_scan_signals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            sigs,
        )
        conn.commit()

    payload = build_signal_dashboard(
        run_id=1,
        side="buy",
        min_prob=0.0,
        sort_by="quality",
        max_per_industry=2,
        db_path=db_path,
    )
    codes = [s["code"] for s in payload["signals"]]
    assert codes == ["000001", "000002", "000004"]
    assert payload["summary"]["trimmed_by_industry"] == 1
    by_code = {s["code"]: s for s in payload["signals"]}
    assert by_code["000001"]["suggested_weight_pct"] == pytest.approx(0.15, abs=0.01)
    assert by_code["000002"]["suggested_weight_pct"] == pytest.approx(0.045, abs=0.01)
    assert by_code["000001"]["suggested_weight_pct"] > by_code["000002"]["suggested_weight_pct"]


def test_default_strategy_suite_includes_industry_cap_and_atr_presets():
    suite = build_default_strategy_suite(start_time="2026/09/22 10:00", end_time="2026/12/09 15:00")
    assert "13_top300_first_ind2_atr12" in suite
    assert "14_top300_first_ind3_ma40" in suite
    c13 = suite["13_top300_first_ind2_atr12"]
    assert c13.max_positions_per_industry == 2
    assert c13.max_industry_weight == pytest.approx(0.20)
    assert c13.position_sizing_mode == "atr_inverse"
    c14 = suite["14_top300_first_ind3_ma40"]
    assert c14.max_positions_per_industry == 3
    assert c14.regime_mode == "csi300_ma"
