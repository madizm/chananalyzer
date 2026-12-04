from __future__ import annotations

import math
import sqlite3
from types import SimpleNamespace

import pytest

from Common.CEnum import MACD_ALGO
from Common.ModelUniverse import (
    EQUITY_UNIVERSE,
    MODEL_DIRECTORIES,
    QUALITY_MODEL_DIRECTORIES,
    TRACKED_INDEX_UNIVERSE,
)
from Debug.scan_bsp_probability import (
    CONFIG_BY_TARGET_GROUP,
    THIRD_STABILITY_CONFIG,
    parse_target_groups,
    resolve_model_dirs,
)
from Debug.strategy_demo10 import third_bsp_zs_feature
from scripts.train_all_bsp_models import (
    resolve_effective_barriers,
    resolve_groups,
    resolve_output_dir_name,
)
from web.index_payload import build_index_dashboard


class _DummyBar:
    def __init__(self, o: float, h: float, l: float, c: float):
        self.open = o
        self.high = h
        self.low = l
        self.close = c


class _DummyBi:
    def __init__(
        self,
        idx: int,
        low: float,
        high: float,
        *,
        pre=None,
        macd_area: float = 1.0,
        vol_avg: float = 100.0,
    ):
        self.idx = idx
        self._l = low
        self._h = high
        self.pre = pre
        self._macd = macd_area
        self._vol = vol_avg

    def _low(self) -> float:
        return self._l

    def _high(self) -> float:
        return self._h

    def amp(self) -> float:
        return abs(self._h - self._l)

    def cal_macd_metric(self, algo: MACD_ALGO, is_reverse: bool = False) -> float:
        if algo == MACD_ALGO.AREA:
            return self._macd
        if algo == MACD_ALGO.VOLUMN_AVG:
            return self._vol
        return 0.0


class _DummyZS:
    def __init__(
        self,
        *,
        low: float,
        high: float,
        peak_low: float,
        peak_high: float,
        end_bi,
        bi_in=None,
        bi_out=None,
        bi_cnt: int = 3,
        one_bi: bool = False,
    ):
        self.low = low
        self.high = high
        self.mid = (low + high) * 0.5
        self.peak_low = peak_low
        self.peak_high = peak_high
        self.end_bi = end_bi
        self.bi_in = bi_in
        self.bi_out = bi_out
        self.bi_lst = [object()] * bi_cnt
        self._one_bi = one_bi

    def is_one_bi_zs(self) -> bool:
        return self._one_bi


def test_model_universe_registers_third_for_equity_and_tracked_index():
    for universe in (EQUITY_UNIVERSE, TRACKED_INDEX_UNIVERSE):
        for side in ("buy", "sell"):
            assert ("third", side) in MODEL_DIRECTORIES[universe]
            assert ("third", side) in QUALITY_MODEL_DIRECTORIES[universe]

    eq_buy, eq_sell = resolve_model_dirs(THIRD_STABILITY_CONFIG, EQUITY_UNIVERSE)
    assert eq_buy.name == "strategy_demo10_stability_buy"
    assert eq_sell.name == "strategy_demo10_stability_sell"

    idx_buy, idx_sell = resolve_model_dirs(THIRD_STABILITY_CONFIG, TRACKED_INDEX_UNIVERSE)
    assert idx_buy.name == "strategy_demo10_index_stability_buy"
    assert idx_sell.name == "strategy_demo10_index_stability_sell"

    assert "third" in CONFIG_BY_TARGET_GROUP
    assert parse_target_groups("all") == ["first", "second", "third"]
    assert parse_target_groups("first,third") == ["first", "third"]


def test_train_all_routing_for_groups_universes_and_barriers():
    assert resolve_groups("both") == ["first", "second"]
    assert resolve_groups("all") == ["first", "second", "third"]
    assert resolve_groups("third") == ["third"]
    assert resolve_groups("first,third") == ["first", "third"]

    assert resolve_output_dir_name(EQUITY_UNIVERSE, "third", "stability", "buy") == "strategy_demo10_stability_buy"
    assert resolve_output_dir_name(EQUITY_UNIVERSE, "third", "quality", "sell") == "strategy_demo10_quality_sell"
    assert resolve_output_dir_name(TRACKED_INDEX_UNIVERSE, "first", "quality", "buy") == "strategy_demo8_index_quality_buy"
    assert resolve_output_dir_name(TRACKED_INDEX_UNIVERSE, "third", "stability", "sell") == "strategy_demo10_index_stability_sell"

    assert resolve_effective_barriers(EQUITY_UNIVERSE, None, None) == (0.05, 0.03)
    assert resolve_effective_barriers(TRACKED_INDEX_UNIVERSE, None, None) == (0.025, 0.015)
    assert resolve_effective_barriers(TRACKED_INDEX_UNIVERSE, 0.04, 0.02) == (0.04, 0.02)


def test_third_bsp_zs_feature_3a_buy_geometry_and_causality():
    klus = [_DummyBar(10.0, 10.2, 9.8, 10.0) for _ in range(20)]
    bi_in = _DummyBi(1, 9.0, 10.0, macd_area=2.0, vol_avg=80.0)
    zs_end = _DummyBi(4, 10.0, 11.0)
    breakout = _DummyBi(5, 10.5, 13.0, macd_area=3.6, vol_avg=200.0)  # amp=2.5, stronger than bi_in
    pullback = _DummyBi(6, 11.5, 13.0, pre=breakout, macd_area=1.0, vol_avg=90.0)  # stays above ZS high=11.0 & peak_high=11.3

    # Also include a future ZS (end_bi.idx >= pullback.idx) to confirm causality ignores it
    future_zs = _DummyZS(low=12.0, high=13.0, peak_low=11.9, peak_high=13.2, end_bi=_DummyBi(7, 12.0, 13.0))
    prior_zs = _DummyZS(
        low=10.0,
        high=11.0,
        peak_low=9.8,
        peak_high=11.3,
        end_bi=zs_end,
        bi_in=bi_in,
        bi_out=breakout,
        bi_cnt=3,
    )
    level_chan = SimpleNamespace(zs_list=[prior_zs, future_zs])

    feat = third_bsp_zs_feature(klus, 19, pullback, target_is_buy=True, level_chan=level_chan)

    assert feat["third_ref_zs_exists"] == 1.0
    assert feat["third_is_3a_geometry"] == 1.0
    assert feat["third_ref_zs_bi_cnt"] == 3.0
    assert feat["third_not_back_in_zs"] == 1.0
    assert feat["third_clear_of_zs"] == pytest.approx(0.5)  # (11.5 - 11.0) / (11.0 - 10.0)
    assert feat["third_clear_of_zs_peak"] == pytest.approx(0.2)  # (11.5 - 11.3) / 1.0
    assert feat["third_breakout_amp_vs_zs"] == pytest.approx(2.5)
    assert feat["third_pullback_retrace_of_breakout"] == pytest.approx(1.5 / 2.5)
    assert feat["third_breakout_macd_vs_zs_in"] == pytest.approx(1.8)
    assert feat["third_pullback_vol_vs_breakout"] == pytest.approx(0.45)  # volume contraction on retest
    assert feat["third_bi_gap_from_zs_end"] == 2.0
    assert math.isfinite(feat["third_clear_of_zs_in_atr"])


def test_third_bsp_zs_feature_sell_and_missing_zs():
    klus = [_DummyBar(10.0, 10.2, 9.8, 10.0) for _ in range(20)]
    pullback_sell = _DummyBi(8, 8.0, 9.2, pre=_DummyBi(7, 8.0, 10.2))
    prior_zs = _DummyZS(low=10.0, high=11.0, peak_low=9.6, peak_high=11.2, end_bi=_DummyBi(5, 10.0, 11.0))
    level_chan = SimpleNamespace(zs_list=[prior_zs])

    feat = third_bsp_zs_feature(klus, 19, pullback_sell, target_is_buy=False, level_chan=level_chan)
    assert feat["third_ref_zs_exists"] == 1.0
    assert feat["third_is_3a_geometry"] == 0.0  # 3b / non-adjacent
    assert feat["third_not_back_in_zs"] == 1.0
    assert feat["third_clear_of_zs"] == pytest.approx(0.8)  # (10.0 - 9.2) / 1.0
    assert feat["third_clear_of_zs_peak"] == pytest.approx(0.4)  # (9.6 - 9.2) / 1.0

    empty_feat = third_bsp_zs_feature(klus, 19, pullback_sell, target_is_buy=False, level_chan=SimpleNamespace(zs_list=[]))
    assert empty_feat["third_ref_zs_exists"] == 0.0
    assert math.isnan(empty_feat["third_clear_of_zs"])


def test_index_dashboard_exposes_third_and_quality_columns_when_present(tmp_path):
    db_path = tmp_path / "chan.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE stock_info (code TEXT PRIMARY KEY, name TEXT, industry TEXT, area TEXT)")
        conn.execute(
            "CREATE TABLE kline_data (code TEXT, kl_type TEXT, date TEXT, timestamp TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)"
        )
        conn.execute(
            "CREATE TABLE bsp_probability_scan_runs (id INTEGER PRIMARY KEY, universe TEXT, target_group TEXT, finished_at TEXT, min_prob REAL, candidate_count INTEGER, filtered_count INTEGER)"
        )
        conn.execute(
            "CREATE TABLE bsp_probability_scan_signals (run_id INTEGER, code TEXT, target_group TEXT, signal_side TEXT, probability REAL, quality_probability REAL, composite_score REAL, signal_time TEXT, price REAL, hit_min_prob INTEGER)"
        )
        conn.execute("INSERT INTO stock_info VALUES ('000300.SH', '沪深300', 'ETF追踪的指数', '')")
        conn.execute("INSERT INTO kline_data VALUES ('000300.SH', '30M', '2026/12/02 15:00', '2026-12-02 15:00', 4000, 4020, 3990, 4010, 1000)")
        conn.execute("INSERT INTO bsp_probability_scan_runs VALUES (1, 'tracked_index', 'third', '2026-12-02T18:30:00', 0.6, 12, 5)")
        conn.execute("INSERT INTO bsp_probability_scan_signals VALUES (1, '000300.SH', 'third', 'buy', 0.81, 0.44, 0.3564, '2026/12/02 15:00', 4010.0, 1)")

    class _Reg:
        def has_model(self, code, group, side):
            return True

        def describe_model(self, code, group, side):
            return SimpleNamespace(
                as_payload=lambda: {"labelGroup": group, "signalSide": side, "qualityStatus": "usable", "testAuc": 0.72, "dailyCsAuc": 0.69}
            )

    payload = build_index_dashboard(db_path=db_path, model_registry=_Reg())
    assert [m["labelGroup"] for m in payload["stabilityModels"]] == ["first", "first", "second", "second", "third", "third"]
    third_sig = payload["items"][0]["scanSignals"]["third"]
    assert third_sig["signalSide"] == "buy"
    assert third_sig["probability"] == pytest.approx(0.81)
    assert third_sig["qualityProbability"] == pytest.approx(0.44)
    assert third_sig["compositeScore"] == pytest.approx(0.3564)
