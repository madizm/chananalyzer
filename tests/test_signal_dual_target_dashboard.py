"""Tests for Step 1 (Direction 1): Dual-target scanning, DB persistence, and /signals dashboard."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from Debug.bsp_probability_scan_common import (
    format_top_reasons,
    init_scan_db,
    save_scan_to_db,
)
from web.signal_payload import build_signal_dashboard


def _sample_summary(target_group: str = "second") -> dict:
    return {
        "model_name": "demo9_stability" if target_group == "second" else "demo8_stability",
        "target_group": target_group,
        "target_bsp_types": ["2", "2s"] if target_group == "second" else ["1", "1p"],
        "dependency_bsp_types": ["1", "1p"] if target_group == "second" else [],
        "main_bs_type": "1,1p,2,2s" if target_group == "second" else "1,1p",
        "universe": "equity",
        "begin_time": "2026-01-01",
        "end_time": "2026-12-02",
        "model_kl_type": "30M",
        "parent_kl_type": "DAY",
        "child_kl_type": "15M",
        "signal_sides": ["buy", "sell"],
        "min_prob": 0.6,
        "recent_bars": 48,
        "thresholds": [0.55, 0.6, 0.65],
        "scan_code_count": 3,
        "success_code_count": 3,
        "failure_code_count": 0,
        "candidate_count": 3,
        "filtered_count": 2,
        "buy_candidate_count": 2,
        "sell_candidate_count": 1,
        "workers": 1,
        "buy_model_dir": "Debug/model_output/strategy_demo9_stability_buy",
        "sell_model_dir": "Debug/model_output/strategy_demo9_stability_sell",
        "failures": {},
    }


def _sample_rows() -> list[dict]:
    attr_a = {
        "positive": [{"feature": "prev_first_bsp_bi_gap", "value": 2.0, "baseline": 4.0, "deltaProb": 0.16}],
        "negative": [{"feature": "mkt_price_ice_ratio", "value": 0.2, "baseline": 0.35, "deltaProb": -0.02}],
        "quality_positive": [{"feature": "rps_near_high", "value": 0.96, "baseline": 0.78, "deltaProb": 0.11}],
        "quality_negative": [{"feature": "volatility_10", "value": 0.04, "baseline": 0.02, "deltaProb": -0.03}],
    }
    attr_b = {
        "positive": [{"feature": "child_close_pos", "value": 0.92, "baseline": 0.55, "deltaProb": 0.08}],
        "negative": [{"feature": "candidate_break_prev_extreme", "value": 0.0, "baseline": 1.0, "deltaProb": -0.12}],
        "quality_positive": [{"feature": "mkt_price_hot_ratio", "value": 0.25, "baseline": 0.06, "deltaProb": 0.18}],
        "quality_negative": [],
    }
    return [
        {
            "model_name": "demo9_stability",
            "target_group": "second",
            "target_bsp_types": "2,2s",
            "code": "000001",
            "signal_side": "buy",
            "open_time": "2026/12/02 10:30",
            "signal_time": "2026/12/02 10:30",
            "decision_time": "2026/12/02 11:00",
            "bi_idx": 12,
            "klu_idx": 200,
            "price": 12.1,
            "probability": 0.92,
            "quality_probability": 0.40,
            "composite_score": 0.92 * 0.40,
            "attributions": attr_a,
            "top_reasons": format_top_reasons(attr_a),
            "hit_min_prob": True,
            "threshold_hit_055": True,
            "threshold_hit_060": True,
            "threshold_hit_065": True,
            "feature_snapshot": {"candidate_divergence_rate": 0.45, "entry_close_pos": 0.8},
            "model_dir": "Debug/model_output/strategy_demo9_stability_buy",
        },
        {
            "model_name": "demo9_stability",
            "target_group": "second",
            "target_bsp_types": "2,2s",
            "code": "300750",
            "signal_side": "buy",
            "open_time": "2026/12/02 14:00",
            "signal_time": "2026/12/02 14:00",
            "decision_time": "2026/12/02 14:30",
            "bi_idx": 18,
            "klu_idx": 210,
            "price": 240.0,
            "probability": 0.65,
            "quality_probability": 0.72,
            "composite_score": 0.65 * 0.72,
            "attributions": attr_b,
            "top_reasons": format_top_reasons(attr_b),
            "hit_min_prob": True,
            "threshold_hit_055": True,
            "threshold_hit_060": True,
            "threshold_hit_065": True,
            "feature_snapshot": {"candidate_divergence_rate": 0.30, "entry_close_pos": 0.9},
            "model_dir": "Debug/model_output/strategy_demo9_stability_buy",
        },
        {
            "model_name": "demo9_stability",
            "target_group": "second",
            "target_bsp_types": "2,2s",
            "code": "600519",
            "signal_side": "sell",
            "open_time": "2026/12/02 15:00",
            "signal_time": "2026/12/02 15:00",
            "decision_time": "2026/12/02 15:00",
            "bi_idx": 20,
            "klu_idx": 215,
            "price": 1500.0,
            "probability": 0.85,
            "quality_probability": 0.20,
            "composite_score": 0.85 * 0.20,
            "attributions": None,
            "top_reasons": "",
            "hit_min_prob": True,
            "threshold_hit_055": True,
            "threshold_hit_060": True,
            "threshold_hit_065": True,
            "feature_snapshot": {"candidate_divergence_rate": 0.70},
            "model_dir": "Debug/model_output/strategy_demo9_stability_sell",
        },
    ]


def test_format_top_reasons_includes_stability_and_quality():
    rows = _sample_rows()
    text = rows[0]["top_reasons"]
    assert "稳:" in text and "prev_first_bsp_bi_gap" in text
    assert "质:" in text and "rps_near_high" in text


def test_db_persistence_and_signal_dashboard_dual_target_filtering(tmp_path: Path):
    db_path = tmp_path / "signals_test.db"
    run_id = save_scan_to_db(
        db_path=db_path,
        rows=_sample_rows(),
        summary=_sample_summary(),
        thresholds=[0.55, 0.6, 0.65],
        output_dir=tmp_path,
        started_at="2026-12-03T18:30:00",
        finished_at="2026-12-03T18:31:00",
    )

    # 1. Default sort by probability: 000001 (0.92) > 600519 (0.85) > 300750 (0.65)
    dash_prob = build_signal_dashboard(run_id=run_id, min_prob=0.0, sort_by="probability", db_path=db_path)
    assert dash_prob["available"] is True
    assert dash_prob["has_quality"] is True
    assert dash_prob["score_metric"] == "probability"
    assert [s["code"] for s in dash_prob["signals"]] == ["000001", "600519", "300750"]
    assert dash_prob["signals"][0]["attributions"]["quality_positive"][0]["feature"] == "rps_near_high"

    # 2. Sort by quality: 300750 (0.72) > 000001 (0.40) > 600519 (0.20)
    dash_qual = build_signal_dashboard(run_id=run_id, min_prob=0.0, sort_by="quality", db_path=db_path)
    assert dash_qual["score_metric"] == "quality"
    assert [s["code"] for s in dash_qual["signals"]] == ["300750", "000001", "600519"]

    # 3. Sort by composite + min_quality=0.35: 300750 (0.468) > 000001 (0.368); 600519 filtered out
    dash_comp = build_signal_dashboard(
        run_id=run_id, min_prob=0.0, min_quality=0.35, sort_by="composite", db_path=db_path
    )
    assert dash_comp["score_metric"] == "composite"
    assert [s["code"] for s in dash_comp["signals"]] == ["300750", "000001"]

    # 4. Bucket click under quality metric (0.7 - 0.8) only keeps 300750
    dash_bucket = build_signal_dashboard(
        run_id=run_id,
        min_prob=0.0,
        sort_by="quality",
        score_min=0.7,
        score_max=0.8,
        db_path=db_path,
    )
    assert [s["code"] for s in dash_bucket["signals"]] == ["300750"]


def test_legacy_db_schema_migration_and_backward_compatibility(tmp_path: Path):
    """Ensure pre-existing SQLite DB without new dual-target columns upgrades cleanly."""
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE bsp_probability_scan_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at TEXT NOT NULL, finished_at TEXT NOT NULL, model_name TEXT NOT NULL,
                target_group TEXT NOT NULL, target_bsp_types TEXT NOT NULL, dependency_bsp_types TEXT NOT NULL,
                main_bs_type TEXT NOT NULL, begin_time TEXT, end_time TEXT,
                model_kl_type TEXT NOT NULL, parent_kl_type TEXT NOT NULL, child_kl_type TEXT NOT NULL,
                signal_sides TEXT NOT NULL, min_prob REAL NOT NULL, recent_bars INTEGER NOT NULL,
                thresholds TEXT NOT NULL, scan_code_count INTEGER NOT NULL, success_code_count INTEGER NOT NULL,
                failure_code_count INTEGER NOT NULL, candidate_count INTEGER NOT NULL, filtered_count INTEGER NOT NULL,
                buy_candidate_count INTEGER NOT NULL, sell_candidate_count INTEGER NOT NULL,
                workers INTEGER NOT NULL, buy_model_dir TEXT NOT NULL, sell_model_dir TEXT NOT NULL,
                output_dir TEXT NOT NULL, failures TEXT NOT NULL, summary_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE bsp_probability_scan_signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL, model_name TEXT NOT NULL, target_group TEXT NOT NULL,
                target_bsp_types TEXT NOT NULL, code TEXT NOT NULL, signal_side TEXT NOT NULL,
                open_time TEXT NOT NULL, bi_idx INTEGER NOT NULL, klu_idx INTEGER NOT NULL,
                price REAL NOT NULL, probability REAL NOT NULL, hit_min_prob INTEGER NOT NULL,
                threshold_hits TEXT NOT NULL, feature_snapshot_json TEXT NOT NULL,
                model_dir TEXT NOT NULL, created_at TEXT NOT NULL
            );
            """
        )
        init_scan_db(conn)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(bsp_probability_scan_signals)").fetchall()}
        assert {"quality_probability", "composite_score", "attributions_json", "top_reasons"}.issubset(cols)


def test_market_regime_status_allow_and_defensive_with_breadth(tmp_path: Path):
    from web.signal_payload import build_market_regime_status

    db_path = tmp_path / "regime.db"
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("CREATE TABLE kline_data (code TEXT, kl_type TEXT, date TEXT, close REAL)")
        conn.execute(
            "CREATE TABLE industry_breadth_daily (date TEXT, source TEXT, sector TEXT, metric TEXT, short REAL)"
        )
        # Case 1: below MA -> defensive
        conn.executemany(
            "INSERT INTO kline_data VALUES (?, ?, ?, ?)",
            [
                ("000300.SH", "30M", f"2026/12/01 {10 + i:02d}:00", 4100.0)
                for i in range(4)
            ] + [("000300.SH", "30M", "2026/12/02 15:00", 3900.0)],
        )
        conn.executemany(
            "INSERT INTO industry_breadth_daily VALUES (?, ?, ?, ?, ?)",
            [
                ("2026-12-02", "industry", "银行", "price", 15.0),
                ("2026-12-02", "industry", "半导体", "price", 85.0),
                ("2026-12-02", "industry", "消费", "price", 10.0),
                ("2026-12-02", "industry", "医药", "price", 50.0),
            ],
        )
        r_def = build_market_regime_status(conn, ma_bars=5)
        assert r_def["available"] is True
        assert r_def["allow_open"] is False
        assert r_def["status"] == "defensive"
        assert r_def["latest_close"] == 3900.0
        assert r_def["ma_value"] == 4060.0
        assert r_def["hot_ratio"] == 0.25
        assert r_def["ice_ratio"] == 0.50

        # Case 2: breaks above MA -> allow
        conn.execute("INSERT INTO kline_data VALUES ('000300.SH', '30M', '2026/12/03 10:00', 4200.0)")
        r_allow = build_market_regime_status(conn, ma_bars=5)
        assert r_allow["allow_open"] is True
        assert r_allow["status"] == "allow"
        assert r_allow["latest_close"] == 4200.0
