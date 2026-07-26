import sqlite3
from types import SimpleNamespace

import pytest

from Debug.bsp_probability_scan_common import collect_codes, save_scan_to_db
from Debug.scan_bsp_probability import FIRST_STABILITY_CONFIG, resolve_model_dirs


def test_tracked_index_universe_selects_index_stability_models():
    buy_dir, sell_dir = resolve_model_dirs(FIRST_STABILITY_CONFIG, "tracked_index")

    assert buy_dir.name == "strategy_demo8_index_stability_buy"
    assert sell_dir.name == "strategy_demo8_index_stability_sell"


def test_equity_universe_keeps_existing_stability_models():
    buy_dir, sell_dir = resolve_model_dirs(FIRST_STABILITY_CONFIG, "equity")

    assert buy_dir.name == "strategy_demo8_stability_buy"
    assert sell_dir.name == "strategy_demo8_stability_sell"


def test_tracked_index_all_only_collects_index_codes_with_30m_data(tmp_path):
    db_path = tmp_path / "chan.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE stock_info (code TEXT PRIMARY KEY, industry TEXT)")
        conn.execute("CREATE TABLE kline_data (code TEXT, kl_type TEXT)")
        conn.executemany(
            "INSERT INTO stock_info VALUES (?, ?)",
            [
                ("000068.SH", "ETF追踪的指数"),
                ("000300.SH", "ETF追踪的指数"),
                ("000001", "全国性银行"),
            ],
        )
        conn.executemany(
            "INSERT INTO kline_data VALUES (?, ?)",
            [
                ("000068.SH", "30M"),
                ("000300.SH", "DAY"),
                ("000001", "30M"),
            ],
        )
    args = SimpleNamespace(
        all=True,
        universe="tracked_index",
        data_db_path=str(db_path),
        db_path=str(tmp_path / "results.db"),
        codes=None,
        code="",
    )

    assert collect_codes(args) == ["000068.SH"]

    args.universe = "equity"
    assert collect_codes(args) == ["000001"]

    args.all = False
    args.codes = "000068.SH"
    with pytest.raises(ValueError, match="不属于 equity"):
        collect_codes(args)

    args.universe = "tracked_index"
    args.codes = "000001"
    with pytest.raises(ValueError, match="不属于 tracked_index"):
        collect_codes(args)


def test_scan_run_persists_tracked_index_universe(tmp_path):
    db_path = tmp_path / "scan.db"
    summary = {
        "model_name": "demo8_stability",
        "target_group": "first",
        "target_bsp_types": ["1", "1p"],
        "dependency_bsp_types": [],
        "main_bs_type": "1",
        "universe": "tracked_index",
        "begin_time": "2026-01-01",
        "end_time": "2026-07-24",
        "model_kl_type": "30M",
        "parent_kl_type": "DAY",
        "child_kl_type": "5M",
        "signal_sides": ["buy", "sell"],
        "min_prob": 0.7,
        "recent_bars": 48,
        "thresholds": [0.7],
        "scan_code_count": 119,
        "success_code_count": 119,
        "failure_code_count": 0,
        "candidate_count": 0,
        "filtered_count": 0,
        "buy_candidate_count": 0,
        "sell_candidate_count": 0,
        "workers": 1,
        "buy_model_dir": "strategy_demo8_index_stability_buy",
        "sell_model_dir": "strategy_demo8_index_stability_sell",
        "failures": {},
    }

    run_id = save_scan_to_db(
        db_path=db_path,
        rows=[],
        summary=summary,
        thresholds=[0.7],
        output_dir=tmp_path,
        started_at="2026-07-26T10:00:00",
        finished_at="2026-07-26T10:01:00",
    )

    with sqlite3.connect(db_path) as conn:
        assert conn.execute(
            "SELECT universe FROM bsp_probability_scan_runs WHERE id=?", (run_id,)
        ).fetchone() == ("tracked_index",)
