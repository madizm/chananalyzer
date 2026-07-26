import sqlite3
from types import SimpleNamespace

from Debug.strategy_demo7 import get_stock_list_from_cache, normalize_cache_code
from Debug.strategy_demo8 import build_run_config as build_first_run_config
from Debug.strategy_demo9 import build_run_config as build_second_run_config


def test_normalize_cache_code_preserves_security_market_suffix():
    assert normalize_cache_code("000068.SH") == "000068.SH"
    assert normalize_cache_code("000171.csi") == "000171.CSI"
    assert normalize_cache_code("sh.600000") == "600000"


def test_get_stock_list_from_cache_filters_by_industry(tmp_path):
    db_path = tmp_path / "chan.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE stock_info (code TEXT PRIMARY KEY, industry TEXT)")
        conn.execute("CREATE TABLE kline_data (code TEXT, kl_type TEXT)")
        conn.executemany(
            "INSERT INTO stock_info (code, industry) VALUES (?, ?)",
            [
                ("000068.SH", "ETF追踪的指数"),
                ("000001", "全国性银行"),
                ("000171.CSI", "ETF追踪的指数"),
            ],
        )
        conn.executemany(
            "INSERT INTO kline_data (code, kl_type) VALUES (?, ?)",
            [
                ("000068.SH", "30M"),
                ("000068.SH", "30M"),
                ("000001", "30M"),
                ("000171.CSI", "DAY"),
            ],
        )

    assert get_stock_list_from_cache(
        "30M",
        industry="ETF追踪的指数",
        db_path=db_path,
    ) == ["000068.SH"]


def test_probability_model_run_config_records_filtered_industry():
    args = SimpleNamespace(
        random_state=42,
        signal_side="buy",
        begin_time="2025-12-25",
        end_time="2026-07-24",
        label_task="recognition",
        label_mode="point_in_time",
        decision_delay_bars=0,
        stability_bars=16,
        stability_bis=0,
        stability_days=0,
        stability_window_mode="any",
        train_ratio=0.7,
        score_thresholds="0.55,0.60,0.65",
        walk_forward=True,
        walk_forward_test_periods=None,
        walk_forward_min_train_samples=100,
        walk_forward_min_test_samples=50,
        all=True,
        industry="ETF追踪的指数",
        code="sz.000001",
        codes=None,
        signal_workers=4,
    )
    split_info = {"mode": "time", "split_time": "2026/06/01 00:00"}

    assert build_first_run_config(args, ["000068.SH"], split_info)["industry"] == "ETF追踪的指数"
    assert build_second_run_config(args, ["000068.SH"], split_info)["industry"] == "ETF追踪的指数"
