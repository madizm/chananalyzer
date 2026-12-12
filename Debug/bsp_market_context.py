"""Market context (T-1 industry breadth + stock RPS) & Chan ZS/normalized geometry features.

All database lookups strictly use trading days `< signal_date` (T-1 close) to prevent
any intraday or future look-ahead leakage during both historical training and live scoring.
"""
from __future__ import annotations

import math
import os
import sqlite3
import threading
from bisect import bisect_left
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from Common.CEnum import MACD_ALGO

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = ROOT_DIR / "chan.db"
TRACKED_INDEX_SECTOR = "ETF追踪的指数"


def _safe_div(num: float, den: float, default: float = 0.0) -> float:
    if den is None or abs(den) <= 1e-12:
        return default
    return float(num) / float(den)


def _norm_div_rate(value: float, cap: float = 20.0) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(num):
        return 0.0
    if math.isinf(num):
        num = cap if num > 0 else 0.0
    return math.log1p(min(max(num, 0.0), cap))


def _normalize_code_candidates(code: str) -> List[str]:
    text = str(code or "").strip()
    lower = text.lower()
    if len(text) == 9 and text[2] == "." and lower[:2] in {"sh", "sz"}:
        text = text[3:]
    elif len(text) == 8 and lower[:2] in {"sh", "sz"}:
        text = text[2:]
    candidates = [text]
    if "." in text:
        candidates.append(text.split(".", 1)[0])
    return candidates


def _date_yyyy_mm_dd(time_text: Any) -> str:
    if hasattr(time_text, "year") and hasattr(time_text, "month") and hasattr(time_text, "day"):
        return f"{int(time_text.year):04d}-{int(time_text.month):02d}-{int(time_text.day):02d}"
    text = str(time_text or "").strip()
    return text[:10].replace("/", "-")


MARKET_CONTEXT_FEATURE_NAMES: Tuple[str, ...] = (
    # Sector price breadth (T-1)
    "ind_price_short",
    "ind_price_mid",
    "ind_price_long",
    "ind_price_pos",
    "ind_price_short_up",
    "ind_price_mid_up",
    "ind_price_long_up",
    "ind_price_short_d5",
    "ind_price_pos_d5",
    # Sector volume breadth (T-1)
    "ind_vol_short",
    "ind_vol_mid",
    "ind_vol_long",
    "ind_vol_pos",
    # Market-level breadth & sector relative strength (T-1)
    "mkt_price_ice_ratio",
    "mkt_price_hot_ratio",
    "ind_vs_mkt_short",
    "ind_vs_mkt_pos",
    "ind_vs_mkt_vol_short",
    # Sector cross-sectional percentile ranks within all industries (T-1, 0..1)
    "ind_price_short_rank",
    "ind_price_pos_rank",
    "ind_vol_short_rank",
    # Stock RPS relative strength (T-1)
    "rps5",
    "rps20",
    "rps50",
    "rps120",
    "rps250",
    "rps_near_high",
    "rps_selected",
    "rps_short_accel",
)


class MarketContextStore:
    """In-memory cached T-1 reader for industry_breadth_daily and stock_rps_daily."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self._mtime: Optional[float] = None
        self._loaded: bool = False
        self._code_to_ind: Dict[str, str] = {}
        self._breadth_dates: List[str] = []
        self._breadth_map: Dict[Tuple[str, str, str], Tuple[float, ...]] = {}
        self._breadth_rank_map: Dict[Tuple[str, str, str], Tuple[float, float]] = {}
        self._market_map: Dict[Tuple[str, str], Tuple[float, ...]] = {}
        self._rps_dates: List[str] = []
        self._has_rps_table: bool = False
        self._rps_cache: Dict[Tuple[str, str], Optional[Tuple[float, ...]]] = {}
        self._tls = threading.local()

    def _get_rps_conn(self) -> sqlite3.Connection:
        conn = getattr(self._tls, "conn", None)
        conn_mtime = getattr(self._tls, "conn_mtime", None)
        if conn is not None and conn_mtime == self._mtime:
            return conn
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        resolved = self.db_path.resolve()
        try:
            conn = sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True)
        except sqlite3.OperationalError:
            conn = sqlite3.connect(resolved)
        conn.execute("PRAGMA cache_size = -8192")
        self._tls.conn = conn
        self._tls.conn_mtime = self._mtime
        return conn

    def _lookup_rps(self, r_date: str, candidates: List[str]) -> Optional[Tuple[float, ...]]:
        if not self._has_rps_table:
            return None
        for cand in candidates:
            key = (r_date, cand)
            if key in self._rps_cache:
                cached = self._rps_cache[key]
                if cached is not None:
                    return cached
                continue
            try:
                conn = self._get_rps_conn()
                row = conn.execute(
                    """
                    SELECT rps5, rps20, rps50, rps120, rps250, near_high, selected
                    FROM stock_rps_daily
                    WHERE code = ? AND date = ?
                    LIMIT 1
                    """,
                    (cand, r_date),
                ).fetchone()
            except sqlite3.Error:
                return None
            if row is None:
                self._rps_cache[key] = None
                continue
            r5, r20, r50, r120, r250, nh, sel = row
            vals = (
                float(r5) if r5 is not None else math.nan,
                float(r20) if r20 is not None else math.nan,
                float(r50) if r50 is not None else math.nan,
                float(r120) if r120 is not None else math.nan,
                float(r250) if r250 is not None else math.nan,
                float(nh) if nh is not None else math.nan,
                float(sel or 0),
            )
            self._rps_cache[key] = vals
            return vals
        return None

    def _ensure_loaded(self) -> None:
        if not self.db_path.exists():
            self._loaded = True
            return
        try:
            current_mtime = self.db_path.stat().st_mtime
        except OSError:
            return
        if self._loaded and self._mtime == current_mtime:
            return

        code_to_ind: Dict[str, str] = {}
        breadth_dates_set = set()
        breadth_map: Dict[Tuple[str, str, str], Tuple[float, ...]] = {}
        sector_rows_by_day_metric: Dict[Tuple[str, str], List[Tuple[str, float, float]]] = {}
        market_acc: Dict[Tuple[str, str], List[Tuple[float, float, float, float]]] = {}
        rps_dates: List[str] = []
        has_rps_table = False

        try:
            with sqlite3.connect(self.db_path) as conn:
                cur = conn.cursor()
                tables = {
                    row[0]
                    for row in cur.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if "stock_info" in tables:
                    for code, ind in cur.execute("SELECT code, industry FROM stock_info"):
                        if ind:
                            code_to_ind[str(code)] = str(ind)

                if "industry_breadth_daily" in tables:
                    for date, sector, metric, s, m, l, pos, su, mu, lu in cur.execute(
                        """
                        SELECT date, sector, metric, short, mid, long, position, short_up, mid_up, long_up
                        FROM industry_breadth_daily
                        WHERE source = 'industry' AND sector != ?
                        """,
                        (TRACKED_INDEX_SECTOR,),
                    ):
                        d = str(date)
                        breadth_dates_set.add(d)
                        vals = (
                            float(s) if s is not None else math.nan,
                            float(m) if m is not None else math.nan,
                            float(l) if l is not None else math.nan,
                            float(pos) if pos is not None else math.nan,
                            float(su or 0),
                            float(mu or 0),
                            float(lu or 0),
                        )
                        breadth_map[(d, str(sector), str(metric))] = vals
                        if s is not None and m is not None and l is not None and pos is not None:
                            market_acc.setdefault((d, str(metric)), []).append(
                                (float(s), float(m), float(l), float(pos))
                            )
                            sector_rows_by_day_metric.setdefault((d, str(metric)), []).append(
                                (str(sector), float(s), float(pos))
                            )

                if "stock_rps_daily" in tables:
                    has_rps_table = True
                    try:
                        rows = cur.execute(
                            """
                            WITH RECURSIVE d(dt) AS (
                                SELECT MIN(date) FROM stock_rps_daily
                                UNION ALL
                                SELECT (SELECT MIN(date) FROM stock_rps_daily WHERE date > dt)
                                FROM d WHERE dt IS NOT NULL
                            )
                            SELECT dt FROM d WHERE dt IS NOT NULL ORDER BY dt
                            """
                        ).fetchall()
                    except sqlite3.Error:
                        rows = cur.execute(
                            "SELECT DISTINCT date FROM stock_rps_daily ORDER BY date"
                        ).fetchall()
                    rps_dates = [str(row[0]) for row in rows if row[0] is not None]
        except sqlite3.Error:
            pass

        market_map: Dict[Tuple[str, str], Tuple[float, ...]] = {}
        for (d, metric), rows in market_acc.items():
            arr = np.asarray(rows, dtype=np.float64)
            market_map[(d, metric)] = (
                float(arr[:, 0].mean()),
                float(arr[:, 1].mean()),
                float(arr[:, 2].mean()),
                float(arr[:, 3].mean()),
                float((arr[:, 0] < 25.0).mean()),
                float((arr[:, 0] > 75.0).mean()),
            )

        breadth_rank_map: Dict[Tuple[str, str, str], Tuple[float, float]] = {}
        for (d, metric), sec_rows in sector_rows_by_day_metric.items():
            n_sec = len(sec_rows)
            if n_sec <= 1:
                for sec, _, _ in sec_rows:
                    breadth_rank_map[(d, sec, metric)] = (0.5, 0.5)
                continue
            s_order = sorted(range(n_sec), key=lambda idx: sec_rows[idx][1])
            p_order = sorted(range(n_sec), key=lambda idx: sec_rows[idx][2])
            s_ranks = [0.0] * n_sec
            p_ranks = [0.0] * n_sec
            for r_pos, orig_i in enumerate(s_order):
                s_ranks[orig_i] = r_pos / (n_sec - 1)
            for r_pos, orig_i in enumerate(p_order):
                p_ranks[orig_i] = r_pos / (n_sec - 1)
            for orig_i, (sec, _, _) in enumerate(sec_rows):
                breadth_rank_map[(d, sec, metric)] = (s_ranks[orig_i], p_ranks[orig_i])

        self._code_to_ind = code_to_ind
        self._breadth_dates = sorted(breadth_dates_set)
        self._breadth_map = breadth_map
        self._breadth_rank_map = breadth_rank_map
        self._market_map = market_map
        self._rps_dates = rps_dates
        self._has_rps_table = has_rps_table
        self._rps_cache = {}
        self._mtime = current_mtime
        self._loaded = True

    def get_features(self, code: str, signal_or_decision_time: Any) -> Dict[str, float]:
        self._ensure_loaded()
        feat: Dict[str, float] = {name: math.nan for name in MARKET_CONTEXT_FEATURE_NAMES}
        day_str = _date_yyyy_mm_dd(signal_or_decision_time)
        if len(day_str) < 10:
            return feat

        candidates = _normalize_code_candidates(code)
        ind = None
        for cand in candidates:
            ind = self._code_to_ind.get(cand)
            if ind:
                break

        if self._breadth_dates:
            b_idx = bisect_left(self._breadth_dates, day_str) - 1
            if b_idx >= 0:
                t1_date = self._breadth_dates[b_idx]
                t6_date = self._breadth_dates[b_idx - 5] if b_idx >= 5 else None

                mp = self._market_map.get((t1_date, "price"))
                mv = self._market_map.get((t1_date, "volume"))
                if mp is not None:
                    feat["mkt_price_ice_ratio"] = mp[4]
                    feat["mkt_price_hot_ratio"] = mp[5]

                if ind:
                    ip = self._breadth_map.get((t1_date, ind, "price"))
                    if ip is not None:
                        feat["ind_price_short"] = ip[0]
                        feat["ind_price_mid"] = ip[1]
                        feat["ind_price_long"] = ip[2]
                        feat["ind_price_pos"] = ip[3]
                        feat["ind_price_short_up"] = ip[4]
                        feat["ind_price_mid_up"] = ip[5]
                        feat["ind_price_long_up"] = ip[6]
                        if t6_date is not None:
                            ip6 = self._breadth_map.get((t6_date, ind, "price"))
                            if ip6 is not None:
                                feat["ind_price_short_d5"] = ip[0] - ip6[0]
                                feat["ind_price_pos_d5"] = ip[3] - ip6[3]
                        if mp is not None:
                            feat["ind_vs_mkt_short"] = ip[0] - mp[0]
                            feat["ind_vs_mkt_pos"] = ip[3] - mp[3]
                        pr = self._breadth_rank_map.get((t1_date, ind, "price"))
                        if pr is not None:
                            feat["ind_price_short_rank"] = pr[0]
                            feat["ind_price_pos_rank"] = pr[1]

                    iv = self._breadth_map.get((t1_date, ind, "volume"))
                    if iv is not None:
                        feat["ind_vol_short"] = iv[0]
                        feat["ind_vol_mid"] = iv[1]
                        feat["ind_vol_long"] = iv[2]
                        feat["ind_vol_pos"] = iv[3]
                        if mv is not None:
                            feat["ind_vs_mkt_vol_short"] = iv[0] - mv[0]
                        vr = self._breadth_rank_map.get((t1_date, ind, "volume"))
                        if vr is not None:
                            feat["ind_vol_short_rank"] = vr[0]

        if self._rps_dates:
            r_idx = bisect_left(self._rps_dates, day_str) - 1
            if r_idx >= 0:
                r_date = self._rps_dates[r_idx]
                rv = self._lookup_rps(r_date, candidates)
                if rv is not None:
                    feat["rps5"] = rv[0]
                    feat["rps20"] = rv[1]
                    feat["rps50"] = rv[2]
                    feat["rps120"] = rv[3]
                    feat["rps250"] = rv[4]
                    feat["rps_near_high"] = rv[5]
                    feat["rps_selected"] = rv[6]
                    if not math.isnan(rv[0]) and not math.isnan(rv[2]):
                        feat["rps_short_accel"] = rv[0] - rv[2]

        return feat


_STORE_CACHE: Dict[Path, MarketContextStore] = {}


def get_market_context_store(db_path: Optional[Path] = None) -> MarketContextStore:
    if db_path is None:
        env_path = os.environ.get("CHAN_CACHE_DB_PATH")
        db_path = Path(env_path) if env_path else DEFAULT_DB_PATH
    resolved = Path(db_path).resolve()
    store = _STORE_CACHE.get(resolved)
    if store is None:
        store = MarketContextStore(db_path=resolved)
        _STORE_CACHE[resolved] = store
    return store


def extract_zs_context_features(
    level_chan: Any,
    bi: Any,
    entry_klu: Any,
) -> Dict[str, float]:
    """Extract Chan ZhongShu (ZS) geometric features visible at or before `bi`."""
    feat: Dict[str, float] = {
        "zs_exists": 0.0,
        "zs_count_in_parent_seg": 0.0,
        "zs_bi_count": 0.0,
        "zs_is_sure": 0.0,
        "zs_height_pct": math.nan,
        "zs_dist_to_high": math.nan,
        "zs_dist_to_low": math.nan,
        "zs_dist_to_mid": math.nan,
        "zs_is_inside": 0.0,
        "zs_break_ratio": math.nan,
        "zs_peak_dist_to_low": math.nan,
        "zs_peak_dist_to_high": math.nan,
    }
    if level_chan is None or entry_klu is None:
        return feat

    parent_seg = getattr(bi, "parent_seg", None)
    seg_zs_lst = list(getattr(parent_seg, "zs_lst", []) or []) if parent_seg is not None else []
    feat["zs_count_in_parent_seg"] = float(len(seg_zs_lst))

    # Pick the latest ZS whose end_bi is at or before current bi (no look-ahead).
    zs_list = list(getattr(level_chan, "zs_list", []) or [])
    cur_bi_idx = int(getattr(bi, "idx", -1))
    latest_zs = None
    for zs in zs_list:
        end_bi = getattr(zs, "end_bi", None)
        begin_bi = getattr(zs, "begin_bi", None)
        if begin_bi is None or end_bi is None:
            continue
        if int(begin_bi.idx) <= cur_bi_idx:
            latest_zs = zs
        else:
            break

    if latest_zs is None:
        return feat

    close = float(entry_klu.close)
    zs_high = float(latest_zs.high)
    zs_low = float(latest_zs.low)
    zs_mid = float(latest_zs.mid)
    zs_height = max(zs_high - zs_low, 1e-7)
    peak_low = float(getattr(latest_zs, "peak_low", zs_low))
    peak_high = float(getattr(latest_zs, "peak_high", zs_high))
    zs_bi_cnt = len(getattr(latest_zs, "bi_lst", []) or [])
    if zs_bi_cnt == 0 and getattr(latest_zs, "begin_bi", None) and getattr(latest_zs, "end_bi", None):
        zs_bi_cnt = max(1, int(latest_zs.end_bi.idx) - int(latest_zs.begin_bi.idx) + 1)

    feat.update(
        {
            "zs_exists": 1.0,
            "zs_bi_count": float(zs_bi_cnt),
            "zs_is_sure": float(bool(getattr(latest_zs, "is_sure", False))),
            "zs_height_pct": _safe_div(zs_high - zs_low, max(abs(zs_mid), 1e-7)),
            "zs_dist_to_high": _safe_div(close - zs_high, max(abs(close), 1e-7)),
            "zs_dist_to_low": _safe_div(close - zs_low, max(abs(close), 1e-7)),
            "zs_dist_to_mid": _safe_div(close - zs_mid, max(abs(close), 1e-7)),
            "zs_is_inside": float(zs_low <= close <= zs_high),
            "zs_break_ratio": _safe_div(close - zs_mid, zs_height),
            "zs_peak_dist_to_low": _safe_div(close - peak_low, max(abs(close), 1e-7)),
            "zs_peak_dist_to_high": _safe_div(close - peak_high, max(abs(close), 1e-7)),
        }
    )
    return feat


def extract_normalized_chan_features(
    bi: Any,
    entry_klu: Any,
    previous_bsp: Any = None,
) -> Dict[str, float]:
    """Scale-invariant Chan geometry & multi-metric divergence features (price-level agnostic)."""
    close = max(abs(float(entry_klu.close)), 1e-7)
    begin_val = max(abs(float(bi.get_begin_val())), 1e-7)
    bi_amp_pct = _safe_div(float(bi.amp()), begin_val)

    feat: Dict[str, float] = {
        "bi_amp_pct": bi_amp_pct,
        "prev_bsp_bi_amp_pct": math.nan,
        "candidate_prev_same_dir_amp_pct": math.nan,
        "candidate_amp_ratio": math.nan,
        "candidate_divergence_area_rate": math.nan,
        "candidate_divergence_amount_rate": math.nan,
        "entry_macd_dif_pct": math.nan,
        "entry_macd_dea_pct": math.nan,
        "entry_macd_hist_pct": math.nan,
    }

    if previous_bsp is not None and getattr(previous_bsp, "bi", None) is not None:
        prev_begin = max(abs(float(previous_bsp.bi.get_begin_val())), 1e-7)
        feat["prev_bsp_bi_amp_pct"] = _safe_div(float(previous_bsp.bi.amp()), prev_begin)

    macd = getattr(entry_klu, "macd", None)
    if macd is not None:
        dif = float(macd.DIF)
        dea = float(macd.DEA)
        feat["entry_macd_dif_pct"] = dif / close
        feat["entry_macd_dea_pct"] = dea / close
        feat["entry_macd_hist_pct"] = (dif - dea) / close

    if bi.idx >= 2 and bi.pre is not None and bi.pre.pre is not None:
        pre_same = bi.pre.pre
        if pre_same.is_down() == bi.is_down():
            pre_begin = max(abs(float(pre_same.get_begin_val())), 1e-7)
            pre_amp_pct = _safe_div(float(pre_same.amp()), pre_begin)
            feat["candidate_prev_same_dir_amp_pct"] = pre_amp_pct
            feat["candidate_amp_ratio"] = _safe_div(bi_amp_pct, max(pre_amp_pct, 1e-7))
            try:
                in_area = float(pre_same.cal_macd_metric(MACD_ALGO.AREA, is_reverse=False))
                out_area = float(bi.cal_macd_metric(MACD_ALGO.AREA, is_reverse=True))
                feat["candidate_divergence_area_rate"] = _norm_div_rate(
                    _safe_div(out_area, in_area + 1e-7)
                )
            except Exception:
                pass
            try:
                in_amt = float(pre_same.cal_macd_metric(MACD_ALGO.AMOUNT, is_reverse=False))
                out_amt = float(bi.cal_macd_metric(MACD_ALGO.AMOUNT, is_reverse=True))
                feat["candidate_divergence_amount_rate"] = _norm_div_rate(
                    _safe_div(out_amt, in_amt + 1e-7)
                )
            except Exception:
                pass

    return feat


def compute_atr_pct(klus: List[Any], pos: int, period: int = 14) -> Optional[float]:
    """Compute causal ATR(period) / close at index `pos` with zero look-ahead."""
    if not klus or pos < 0 or pos >= len(klus):
        return None
    cur_close = float(klus[pos].close)
    if cur_close <= 1e-12:
        return None
    start = max(0, pos - period + 1)
    tr_values: List[float] = []
    for idx in range(start, pos + 1):
        bar = klus[idx]
        high = float(bar.high)
        low = float(bar.low)
        if idx > 0:
            prev_close = float(klus[idx - 1].close)
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        else:
            tr = high - low
        tr_values.append(max(tr, 0.0))
    if not tr_values:
        return None
    atr = sum(tr_values) / len(tr_values)
    return atr / cur_close


def extract_atr_normalized_features(
    klus: List[Any],
    pos: int,
    bi: Any,
    period: int = 14,
) -> Dict[str, float]:
    """Volatility-normalized Chan features comparable across low-vol blue chips and high-vol small caps."""
    atr_pct = compute_atr_pct(klus, pos, period=period)
    if atr_pct is None or atr_pct <= 1e-7:
        return {
            "entry_atr_14_pct": math.nan,
            "bi_amp_in_atr": math.nan,
            "entry_ret_in_atr": math.nan,
        }
    entry_klu = klus[pos]
    begin_val = max(abs(float(bi.get_begin_val())), 1e-7)
    bi_amp_pct = _safe_div(float(bi.amp()), begin_val)
    entry_ret = _safe_div(
        float(entry_klu.close) - float(entry_klu.open),
        max(abs(float(entry_klu.open)), 1e-7),
    )
    return {
        "entry_atr_14_pct": float(atr_pct),
        "bi_amp_in_atr": float(bi_amp_pct / atr_pct),
        "entry_ret_in_atr": float(entry_ret / atr_pct),
    }


DEFAULT_BENCHMARK_CODE = "000300.SH"


def _norm_bar_time(time_str: Any) -> str:
    text = str(time_str or "").strip().replace("-", "/")
    return text[:16]


class BenchmarkBarStore:
    """In-memory cached benchmark 30M bar reader for excess-return Triple-Barrier labeling."""

    def __init__(
        self,
        benchmark_code: str = DEFAULT_BENCHMARK_CODE,
        kl_type: str = "30M",
        db_path: Path = DEFAULT_DB_PATH,
    ):
        self.benchmark_code = benchmark_code
        self.kl_type = kl_type
        self.db_path = Path(db_path)
        self._mtime: Optional[float] = None
        self._loaded: bool = False
        self._times: List[str] = []
        self._close_by_time: Dict[str, float] = {}

    def _ensure_loaded(self) -> None:
        if not self.db_path.exists():
            self._loaded = True
            return
        try:
            current_mtime = self.db_path.stat().st_mtime
        except OSError:
            return
        if self._loaded and self._mtime == current_mtime:
            return

        close_by_time: Dict[str, float] = {}
        try:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    """
                    SELECT date, close
                    FROM kline_data
                    WHERE code = ? AND kl_type = ?
                    ORDER BY date ASC
                    """,
                    (self.benchmark_code, self.kl_type),
                ).fetchall()
            for dt_val, close_val in rows:
                if close_val is None:
                    continue
                close_by_time[_norm_bar_time(dt_val)] = float(close_val)
        except sqlite3.Error:
            pass

        self._close_by_time = close_by_time
        self._times = sorted(close_by_time.keys())
        self._mtime = current_mtime
        self._loaded = True

    def get_close(self, bar_time: Any) -> Optional[float]:
        """Return exact benchmark close at `bar_time`, or latest prior bar close if slightly misaligned."""
        self._ensure_loaded()
        if not self._times:
            return None
        key = _norm_bar_time(bar_time)
        exact = self._close_by_time.get(key)
        if exact is not None:
            return exact
        idx = bisect_left(self._times, key) - 1
        if idx >= 0:
            return self._close_by_time[self._times[idx]]
        return None


_BENCHMARK_CACHE: Dict[Tuple[Path, str, str], BenchmarkBarStore] = {}


def get_benchmark_bar_store(
    benchmark_code: str = DEFAULT_BENCHMARK_CODE,
    kl_type: str = "30M",
    db_path: Path = DEFAULT_DB_PATH,
) -> BenchmarkBarStore:
    key = (Path(db_path).resolve(), str(benchmark_code), str(kl_type))
    store = _BENCHMARK_CACHE.get(key)
    if store is None:
        store = BenchmarkBarStore(benchmark_code=benchmark_code, kl_type=kl_type, db_path=key[0])
        _BENCHMARK_CACHE[key] = store
    return store
