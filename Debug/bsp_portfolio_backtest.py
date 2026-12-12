"""Portfolio-level A-share backtest engine for Chan BSP dual-target ML signals.

Simulates realistic multi-stock execution bar-by-bar on 30M OHLCV bars with:
- Zero-lookahead `next_open` (default) or `same_close` execution
- A-share T+1 settlement lock (shares bought on date D cannot be sold on date D)
- Flat limit-up buy rejection & limit-down / suspension sell deferral
- Board lot rounding (100 shares), commission (+ minimum), stamp duty, transfer fee & slippage
- Optional 30M bar liquidity/capacity participation cap (`max_bar_participation_pct`)
- Concurrent slot contention ranking by `composite_score` / `quality_prob` / `stability_prob`
- Triple-Barrier TP/SL/Horizon exits + optional trailing stop + AI Sell-BSP collaborative exit
- Optional causal market regime filter (CSI300 30M MA trend or T-1 market ice/hot breadth)
"""
from __future__ import annotations

import math
import sqlite3
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from Common.ModelUniverse import (
    EQUITY_UNIVERSE,
    MODEL_DIRECTORIES,
    QUALITY_MODEL_DIRECTORIES,
    resolve_quality_blend_specs,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = ROOT_DIR / "chan.db"
DEFAULT_BENCHMARK_CODE = "000300.SH"

_ALIGN_KEY_COLS = [
    "code",
    "decision_time",
    "bi_begin_time",
    "bi_end_time",
    "bi_direction",
]


def _norm_bar_time(value: Any) -> str:
    text = str(value or "").strip().replace("-", "/")
    return text[:16]


def _norm_date(value: Any) -> str:
    text = str(value or "").strip().replace("/", "-")
    return text[:10]


def _date_to_timestamp_bound(date_text: str, *, end: bool = False) -> str:
    d = _norm_date(date_text)
    return f"{d} 23:59:59" if end else f"{d} 00:00:00"


@dataclass(frozen=True)
class Bar:
    time: str
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    amount_yuan: float = 0.0
    prev_close: Optional[float] = None


@dataclass(frozen=True)
class SignalCandidate:
    code: str
    group: str  # "first" | "second" | "third"
    signal_side: str  # "buy" | "sell"
    signal_time: str  # normalized "YYYY/MM/DD HH:MM" (effective decision timestamp)
    signal_date: str  # normalized "YYYY-MM-DD"
    entry_price: float
    stability_prob: float
    quality_prob: float
    composite_score: float
    bi_end_time: Optional[str] = None
    first_confirmed_time: Optional[str] = None
    scan_time: Optional[str] = None


@dataclass
class BacktestConfig:
    initial_capital: float = 1_000_000.0
    max_positions: int = 10
    position_pct: Optional[float] = None  # defaults to 1.0 / max_positions
    exec_mode: str = "next_open"  # "next_open" | "same_close" | "eod_next_open"
    take_profit: float = 0.05
    stop_loss: float = 0.03
    trailing_stop: Optional[float] = None
    trailing_activate: float = 0.02
    horizon_bars: int = 24
    enforce_t1: bool = True
    lot_size: int = 100
    commission_rate: float = 0.00015
    min_commission: float = 5.0
    stamp_duty_rate: float = 0.0005
    transfer_fee_rate: float = 0.00001
    slippage_bps: float = 5.0
    max_bar_participation_pct: float = 0.05
    limit_move_pct: float = 0.095
    rank_by: str = "composite"  # "composite" | "quality" | "stability"
    allowed_groups: Tuple[str, ...] = ("first", "second", "third")
    min_stability: float = 0.0
    min_quality: float = 0.0
    min_composite: float = 0.0
    min_stability_by_group: Dict[str, float] = field(default_factory=dict)
    min_quality_by_group: Dict[str, float] = field(default_factory=dict)
    min_composite_by_group: Dict[str, float] = field(default_factory=dict)
    # Causal rolling cross-sectional percentile filter (strictly <= signal_time, zero look-ahead)
    quality_top_pct: Optional[float] = None  # e.g. 0.10 keeps top 10% quality_prob in trailing window
    quality_top_pct_by_group: Dict[str, float] = field(default_factory=dict)
    percentile_lookback_days: int = 20
    percentile_min_history: int = 30
    # Causal rolling liquidity universe filter (strictly < signal_date, T-1 zero look-ahead)
    liquidity_top_n: Optional[int] = None  # e.g. 300 or 800 most liquid stocks by trailing daily turnover
    liquidity_lookback_days: int = 20
    min_avg_daily_amount_yuan: float = 0.0
    # Single-industry concentration limits
    max_positions_per_industry: Optional[int] = None  # e.g. 2 limits concurrent holdings per industry
    max_industry_weight: Optional[float] = None  # e.g. 0.25 limits single-industry equity weight
    # Dynamic position sizing ("equal" | "atr_inverse")
    position_sizing_mode: str = "equal"
    atr_period: int = 14
    atr_target_risk_pct: Optional[float] = None  # explicit 1-ATR risk budget; defaults to pos_pct * atr_ref_pct
    atr_ref_pct: float = 0.018  # reference 30M ATR14% (~Top300 median) when atr_target_risk_pct is None
    atr_min_position_pct: float = 0.03
    atr_max_position_pct: float = 0.15
    allow_pyramid: bool = False
    enable_sell_bsp_exit: bool = False
    sell_exit_groups: Tuple[str, ...] = ("first", "second", "third")
    sell_exit_min_stability: float = 0.0
    sell_exit_min_quality: float = 0.45
    regime_mode: str = "none"  # "none" | "csi300_ma" | "avoid_overheated" | "ice_contrarian"
    regime_ma_bars: int = 40
    regime_hot_max: float = 0.85
    regime_ice_min: float = 0.0
    benchmark_code: str = DEFAULT_BENCHMARK_CODE
    start_time: Optional[str] = None
    end_time: Optional[str] = None


@dataclass
class _Position:
    code: str
    group: str
    signal_time: str
    entry_time: str
    entry_date: str
    entry_price: float
    shares: float
    entry_cost: float
    entry_fee: float
    stability_prob: float
    quality_prob: float
    composite_score: float
    high_watermark: float
    bars_held: int = 0
    pending_sell_group: Optional[str] = None
    had_t1_block: bool = False
    industry: str = ""
    entry_atr_pct: Optional[float] = None
    target_weight: Optional[float] = None


@dataclass
class TradeRecord:
    code: str
    group: str
    signal_time: str
    entry_time: str
    exit_time: str
    entry_price: float
    exit_price: float
    shares: float
    gross_pnl: float
    fees: float
    net_pnl: float
    gross_return: float
    net_return: float
    holding_bars: int
    stability_prob: float
    quality_prob: float
    composite_score: float
    exit_reason: str
    industry: str = ""
    entry_atr_pct: Optional[float] = None
    position_weight: Optional[float] = None


@dataclass
class DailyNavPoint:
    date: str
    equity: float
    cash: float
    market_value: float
    open_positions: int
    nav: float
    daily_return: float
    drawdown: float
    benchmark_nav: Optional[float] = None


@dataclass
class BacktestResult:
    metrics: Dict[str, Any]
    trades: List[TradeRecord]
    daily_nav: List[DailyNavPoint]


def _bar_notional_yuan(bar: Bar) -> float:
    if bar.amount_yuan > 0:
        return float(bar.amount_yuan)
    if bar.volume > 0 and bar.close > 0:
        return float(bar.volume) * float(bar.close)
    return 0.0


def _build_causal_bar_notional_map(
    bars_by_code: Dict[str, Sequence[Bar]],
    *,
    lookback_bars: int = 8,
) -> Dict[str, Dict[str, float]]:
    """Build strictly causal prior-bar average notional (RMB) for open-phase capacity caps.

    At bar `ts`, only strictly earlier completed bars (`< ts`) are averaged so an open-phase
    buy order never peeks at the execution bar's full 30M volume/turnover.
    """
    win = max(1, int(lookback_bars))
    result: Dict[str, Dict[str, float]] = {}
    for code, bars in bars_by_code.items():
        if not bars:
            continue
        ordered = sorted(bars, key=lambda b: b.time)
        hist: deque[float] = deque(maxlen=win)
        code_map: Dict[str, float] = {}
        for bar in ordered:
            code_map[bar.time] = (sum(hist) / float(len(hist))) if hist else 0.0
            notional = _bar_notional_yuan(bar)
            if notional > 0.0:
                hist.append(notional)
        result[code] = code_map
    return result


def _is_flat_limit_up(bar: Bar, limit_move_pct: float) -> bool:
    if bar.prev_close is None or bar.prev_close <= 0:
        return False
    if abs(bar.high - bar.low) > 1e-8:
        return False
    return (bar.close - bar.prev_close) / bar.prev_close >= limit_move_pct


def _is_flat_limit_down(bar: Bar, limit_move_pct: float) -> bool:
    if bar.prev_close is None or bar.prev_close <= 0:
        return False
    if abs(bar.high - bar.low) > 1e-8:
        return False
    return (bar.prev_close - bar.close) / bar.prev_close >= limit_move_pct


def _calc_buy_fee(gross_amount: float, cfg: BacktestConfig) -> float:
    if gross_amount <= 0:
        return 0.0
    comm = max(gross_amount * cfg.commission_rate, cfg.min_commission)
    transfer = gross_amount * cfg.transfer_fee_rate
    return float(comm + transfer)


def _calc_sell_fee(gross_amount: float, cfg: BacktestConfig) -> float:
    if gross_amount <= 0:
        return 0.0
    comm = max(gross_amount * cfg.commission_rate, cfg.min_commission)
    stamp = gross_amount * cfg.stamp_duty_rate
    transfer = gross_amount * cfg.transfer_fee_rate
    return float(comm + stamp + transfer)


def _round_lot_shares(raw_shares: float, lot_size: int) -> float:
    if raw_shares <= 0:
        return 0.0
    if lot_size <= 1:
        return float(int(raw_shares))
    lots = int(raw_shares // lot_size)
    return float(lots * lot_size)


def _rank_key(cand: SignalCandidate, rank_by: str) -> Tuple[float, float, str, str]:
    if rank_by == "quality":
        primary = cand.quality_prob
    elif rank_by == "stability":
        primary = cand.stability_prob
    else:
        primary = cand.composite_score
    return (float(primary), float(cand.quality_prob), cand.code, cand.group)


def _passes_buy_thresholds(cand: SignalCandidate, cfg: BacktestConfig) -> bool:
    if cand.group not in cfg.allowed_groups:
        return False
    min_stab = max(cfg.min_stability, float(cfg.min_stability_by_group.get(cand.group, 0.0)))
    min_qual = max(cfg.min_quality, float(cfg.min_quality_by_group.get(cand.group, 0.0)))
    min_comp = max(cfg.min_composite, float(cfg.min_composite_by_group.get(cand.group, 0.0)))
    return (
        cand.stability_prob >= min_stab
        and cand.quality_prob >= min_qual
        and cand.composite_score >= min_comp
    )


def _build_bar_map(bars: Sequence[Bar]) -> Dict[str, Bar]:
    return {bar.time: bar for bar in bars}


def compute_atr_position_weight(
    atr_pct: Optional[float],
    *,
    base_pos_pct: float = 0.10,
    atr_target_risk_pct: Optional[float] = None,
    atr_ref_pct: float = 0.018,
    atr_min_position_pct: float = 0.03,
    atr_max_position_pct: float = 0.15,
) -> float:
    """Compute bounded inverse-volatility target weight from causal ATR%.

    When `atr_target_risk_pct` is None, derives risk budget as `base_pos_pct * atr_ref_pct`
    so a median-volatility stock (`atr_pct == atr_ref_pct`) receives `base_pos_pct`,
    lower-volatility stocks scale up smoothly (up to `atr_max_position_pct`), and
    higher-volatility stocks scale down (floored at `atr_min_position_pct`).
    """
    lo = max(0.0, float(atr_min_position_pct))
    hi = max(lo, float(atr_max_position_pct))
    if atr_pct is None or not math.isfinite(float(atr_pct)) or float(atr_pct) <= 1e-7:
        return float(min(max(base_pos_pct, lo), hi))
    risk_budget = (
        float(atr_target_risk_pct)
        if atr_target_risk_pct is not None and float(atr_target_risk_pct) > 0.0
        else float(base_pos_pct) * max(float(atr_ref_pct), 1e-6)
    )
    raw = risk_budget / float(atr_pct)
    return float(min(max(raw, lo), hi))


def _build_causal_atr_pct_map(
    bars_by_code: Dict[str, Sequence[Bar]],
    *,
    atr_period: int = 14,
) -> Dict[str, Dict[str, Tuple[Optional[float], Optional[float]]]]:
    """Compute strictly causal rolling ATR% per `(code, bar.time)`.

    Returns `{code: {bar.time: (atr_pct_at_close, atr_pct_prior_bar)}}`:
    - `atr_pct_prior_bar` uses ONLY bars strictly earlier than `bar.time` (zero look-ahead for `next_open`).
    - `atr_pct_at_close` uses bars up to and including `bar.time` (for `same_close`).
    """
    period = max(2, int(atr_period))
    result: Dict[str, Dict[str, Tuple[Optional[float], Optional[float]]]] = {}
    for code, bars in bars_by_code.items():
        if not bars:
            continue
        code_map: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        tr_win: deque[float] = deque()
        tr_sum = 0.0
        prev_close: Optional[float] = None
        prev_atr_pct: Optional[float] = None
        for bar in bars:
            ref_prev = prev_close if (prev_close is not None and prev_close > 0) else bar.open
            tr = max(
                float(bar.high) - float(bar.low),
                abs(float(bar.high) - float(ref_prev)),
                abs(float(bar.low) - float(ref_prev)),
            )
            tr_win.append(tr)
            tr_sum += tr
            if len(tr_win) > period:
                tr_sum -= tr_win.popleft()

            cur_atr_pct: Optional[float] = None
            if len(tr_win) >= 2 and bar.close > 0:
                cur_atr_pct = (tr_sum / float(len(tr_win))) / float(bar.close)

            code_map[bar.time] = (cur_atr_pct, prev_atr_pct)
            prev_close = float(bar.close)
            prev_atr_pct = cur_atr_pct
        result[code] = code_map
    return result


def load_industry_map_from_db(db_path: Path = DEFAULT_DB_PATH) -> Dict[str, str]:
    """Load `{code: industry}` mapping from `stock_info` in SQLite."""
    if not Path(db_path).exists():
        return {}
    try:
        with sqlite3.connect(db_path) as conn:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='stock_info'"
            ).fetchone()
            if not has_tbl:
                return {}
            rows = conn.execute("SELECT code, industry FROM stock_info").fetchall()
        return {
            str(r[0]).strip(): str(r[1] or "").strip()
            for r in rows
            if r[0] is not None and str(r[1] or "").strip()
        }
    except sqlite3.Error:
        return {}


def _build_causal_liquidity_filter(
    bars_by_code: Dict[str, Sequence[Bar]],
    timeline: Sequence[str],
    *,
    lookback_days: int = 20,
    top_n: Optional[int] = None,
    min_avg_daily_amount_yuan: float = 0.0,
) -> Dict[str, Optional[Set[str]]]:
    """Build per-date allowed stock sets using strictly T-1 trailing daily turnover (zero look-ahead).

    For each trading date `D`, computes each stock's average daily turnover over the
    most recent `lookback_days` trading dates strictly before `D` (`d < D`).
    Returns `{date: set_of_allowed_codes}` (or `None` when no prior trading date exists).
    """
    if (top_n is None or top_n <= 0) and min_avg_daily_amount_yuan <= 0.0:
        return {}

    daily_turnover: Dict[str, Dict[str, float]] = {}
    for code, bars in bars_by_code.items():
        for bar in bars:
            amt = _bar_notional_yuan(bar)
            if amt <= 0.0:
                continue
            day_map = daily_turnover.setdefault(bar.date, {})
            day_map[code] = day_map.get(code, 0.0) + amt

    all_bar_dates = sorted(daily_turnover.keys())
    target_dates = sorted({_norm_date(ts) for ts in timeline})
    if not all_bar_dates or not target_dates:
        return {}

    win_days = max(1, int(lookback_days))
    window: deque[Tuple[str, Dict[str, float]]] = deque()
    sum_by_code: Dict[str, float] = {}
    cnt_by_code: Dict[str, int] = {}

    bar_ptr = 0
    n_bar_dates = len(all_bar_dates)
    allowed_by_date: Dict[str, Optional[Set[str]]] = {}

    for cur_date in target_dates:
        # Advance strictly past dates < cur_date (T-1 causal boundary)
        while bar_ptr < n_bar_dates and all_bar_dates[bar_ptr] < cur_date:
            d = all_bar_dates[bar_ptr]
            day_map = daily_turnover[d]
            window.append((d, day_map))
            for code, amt in day_map.items():
                sum_by_code[code] = sum_by_code.get(code, 0.0) + amt
                cnt_by_code[code] = cnt_by_code.get(code, 0) + 1
            while len(window) > win_days:
                _, old_map = window.popleft()
                for code, amt in old_map.items():
                    new_cnt = cnt_by_code.get(code, 0) - 1
                    if new_cnt <= 0:
                        cnt_by_code.pop(code, None)
                        sum_by_code.pop(code, None)
                    else:
                        cnt_by_code[code] = new_cnt
                        sum_by_code[code] = max(0.0, sum_by_code.get(code, 0.0) - amt)
            bar_ptr += 1

        if not window:
            allowed_by_date[cur_date] = None
            continue

        scored: List[Tuple[float, str]] = []
        for code, total_amt in sum_by_code.items():
            cnt = cnt_by_code.get(code, 0)
            if cnt <= 0:
                continue
            avg_amt = total_amt / float(cnt)
            if avg_amt >= min_avg_daily_amount_yuan:
                scored.append((avg_amt, code))

        if top_n is not None and top_n > 0 and len(scored) > top_n:
            scored.sort(key=lambda item: (-item[0], item[1]))
            scored = scored[:top_n]
        allowed_by_date[cur_date] = {code for _, code in scored}

    return allowed_by_date


def _filter_candidates_by_rolling_percentile(
    candidates: Sequence[SignalCandidate],
    cfg: BacktestConfig,
    *,
    start_bound: Optional[str],
    end_bound: Optional[str],
) -> Tuple[List[SignalCandidate], int]:
    """Filter buy candidates using a strictly causal rolling quality_prob quantile.

    Evaluates buy candidates of each group chronologically. At timestamp `T`, the
    rolling reference pool contains all buy signals of the same group from the
    trailing `percentile_lookback_days` distinct trading days with timestamp `<= T`
    (zero future bars). Candidates outside `[start_bound, end_bound]` still warm up
    the trailing history if earlier than `start_bound`, and are excluded from output.
    """
    has_pct = (cfg.quality_top_pct is not None and 0.0 < float(cfg.quality_top_pct) < 1.0) or any(
        0.0 < float(v) < 1.0 for v in cfg.quality_top_pct_by_group.values()
    )
    if not has_pct:
        return list(candidates), 0

    win_days = max(1, int(cfg.percentile_lookback_days))
    min_hist = max(1, int(cfg.percentile_min_history))

    # Separate sell candidates (pass through untouched) and buy candidates per group
    kept: List[SignalCandidate] = []
    buys_by_group: Dict[str, List[Tuple[str, str, SignalCandidate]]] = {}
    for cand in candidates:
        if cand.signal_side != "buy":
            kept.append(cand)
            continue
        t_norm = _norm_bar_time(cand.signal_time)
        if end_bound is not None and t_norm > end_bound:
            continue
        buys_by_group.setdefault(cand.group, []).append((t_norm, _norm_date(t_norm), cand))

    blocked_by_percentile = 0

    for grp, items in buys_by_group.items():
        grp_pct = cfg.quality_top_pct_by_group.get(grp, cfg.quality_top_pct)
        if grp_pct is None or not (0.0 < float(grp_pct) < 1.0):
            for _, _, cand in items:
                kept.append(cand)
            continue

        top_pct = float(grp_pct)
        # Group chronologically by exact signal timestamp so same-bar signals share the exact same causal pool
        by_ts: Dict[str, List[SignalCandidate]] = {}
        for t_norm, _, cand in items:
            by_ts.setdefault(t_norm, []).append(cand)

        day_deque: deque[Tuple[str, List[float]]] = deque()
        total_hist = 0

        for ts in sorted(by_ts.keys()):
            d_str = _norm_date(ts)
            bar_cands = by_ts[ts]
            bar_scores = [float(c.quality_prob) for c in bar_cands]

            if day_deque and day_deque[-1][0] == d_str:
                day_deque[-1][1].extend(bar_scores)
            else:
                day_deque.append((d_str, list(bar_scores)))
            total_hist += len(bar_scores)

            while len(day_deque) > win_days:
                _, dropped = day_deque.popleft()
                total_hist -= len(dropped)

            in_window = (start_bound is None or ts >= start_bound) and (end_bound is None or ts <= end_bound)
            if not in_window:
                continue

            if total_hist >= min_hist:
                pool = [val for _, vals in day_deque for val in vals]
                cutoff = float(np.quantile(pool, 1.0 - top_pct))
                for cand in bar_cands:
                    if float(cand.quality_prob) >= cutoff - 1e-12:
                        kept.append(cand)
                    else:
                        blocked_by_percentile += 1
            else:
                kept.extend(bar_cands)

    return kept, blocked_by_percentile


def _compute_csi300_ma_gate(
    benchmark_bars: Optional[Sequence[Bar]],
    ma_bars: int,
) -> Dict[str, bool]:
    if not benchmark_bars:
        return {}
    closes: List[float] = []
    gate: Dict[str, bool] = {}
    win = max(1, int(ma_bars))
    for bar in benchmark_bars:
        closes.append(float(bar.close))
        if len(closes) < win:
            gate[bar.time] = True
        else:
            ma = sum(closes[-win:]) / float(win)
            gate[bar.time] = float(bar.close) >= ma
    return gate


def _build_breadth_regime_gate(
    timeline: Sequence[str],
    cfg: BacktestConfig,
    db_path: Path,
) -> Dict[str, bool]:
    if cfg.regime_mode not in {"avoid_overheated", "ice_contrarian"} or not db_path.exists():
        return {}
    try:
        from Debug.bsp_market_context import get_market_context_store

        store = get_market_context_store(db_path)
        store._ensure_loaded()
    except Exception:
        return {}
    if not store._breadth_dates:
        return {}

    daily_cache: Dict[str, bool] = {}
    gate: Dict[str, bool] = {}
    for ts in timeline:
        day_str = _norm_date(ts)
        if day_str not in daily_cache:
            b_idx = bisect_left(store._breadth_dates, day_str) - 1
            allow = True
            if b_idx >= 0:
                t1_date = store._breadth_dates[b_idx]
                mp = store._market_map.get((t1_date, "price"))
                if mp is not None:
                    ice_ratio = float(mp[4])
                    hot_ratio = float(mp[5])
                    if cfg.regime_mode == "avoid_overheated":
                        allow = hot_ratio <= cfg.regime_hot_max and ice_ratio >= cfg.regime_ice_min
                    elif cfg.regime_mode == "ice_contrarian":
                        allow = ice_ratio >= max(cfg.regime_ice_min, 0.25)
            daily_cache[day_str] = allow
        gate[ts] = daily_cache[day_str]
    return gate


def run_portfolio_backtest(
    candidates: Sequence[SignalCandidate],
    bars_by_code: Dict[str, Sequence[Bar]],
    config: Optional[BacktestConfig] = None,
    *,
    benchmark_bars: Optional[Sequence[Bar]] = None,
    db_path: Path = DEFAULT_DB_PATH,
    industry_by_code: Optional[Dict[str, str]] = None,
    custom_regime_gate: Optional[Dict[str, bool]] = None,
) -> BacktestResult:
    """Execute a chronological, T+1-compliant portfolio simulation over 30M bars.

    Each 30M bar is strictly decomposed into three causal phases:
      1. Bar Open: mark open holdings at `bar.open`, fill `next_open` / `eod_next_open`
         pending buys using only pre-bar cash/slots/industry exposure and causal prior-bar
         notional estimates, then settle open-gap / pending-open exits on pre-existing holdings.
      2. Intraday: settle high/low stop-loss, trailing-stop, and take-profit exits on
         surviving pre-existing holdings (SL strictly before TP), and update HWM.
      3. Bar Close: mark holdings at `bar.close`, settle horizon-timeout / same-close exits,
         evaluate new sell/buy signals arriving at bar close, and record EOD NAV.
    """
    cfg = config or BacktestConfig()
    if cfg.exec_mode not in {"next_open", "same_close", "eod_next_open"}:
        raise ValueError(f"不支持的 exec_mode: {cfg.exec_mode}")
    is_open_entry_mode = cfg.exec_mode in {"next_open", "eod_next_open"}
    if cfg.position_sizing_mode not in {"equal", "atr_inverse"}:
        raise ValueError(f"不支持的 position_sizing_mode: {cfg.position_sizing_mode}")
    if cfg.max_positions <= 0:
        raise ValueError("max_positions 必须大于 0")
    if cfg.initial_capital <= 0:
        raise ValueError("initial_capital 必须大于 0")

    pos_pct = float(cfg.position_pct) if cfg.position_pct is not None else (1.0 / cfg.max_positions)
    slip = float(cfg.slippage_bps) / 10_000.0
    start_bound = _norm_bar_time(cfg.start_time) if cfg.start_time else None
    end_bound = _norm_bar_time(cfg.end_time) if cfg.end_time else None

    bar_map_by_code: Dict[str, Dict[str, Bar]] = {
        code: _build_bar_map(bars) for code, bars in bars_by_code.items()
    }
    bench_map: Dict[str, Bar] = _build_bar_map(benchmark_bars) if benchmark_bars else {}

    time_set = set()
    if benchmark_bars:
        for bar in benchmark_bars:
            if (start_bound is None or bar.time >= start_bound) and (end_bound is None or bar.time <= end_bound):
                time_set.add(bar.time)
    else:
        for bars in bars_by_code.values():
            for bar in bars:
                if (start_bound is None or bar.time >= start_bound) and (end_bound is None or bar.time <= end_bound):
                    time_set.add(bar.time)
    for cand in candidates:
        t_norm = _norm_bar_time(cand.signal_time)
        if (start_bound is None or t_norm >= start_bound) and (end_bound is None or t_norm <= end_bound):
            if cand.code in bar_map_by_code and t_norm in bar_map_by_code[cand.code]:
                time_set.add(t_norm)
    timeline = sorted(time_set)
    if not timeline:
        return BacktestResult(
            metrics={"error": "empty_timeline", "trade_count": 0},
            trades=[],
            daily_nav=[],
        )

    csi_gate = _compute_csi300_ma_gate(benchmark_bars, cfg.regime_ma_bars) if cfg.regime_mode == "csi300_ma" else {}
    breadth_gate = _build_breadth_regime_gate(timeline, cfg, db_path)
    liquidity_allowed_by_date = _build_causal_liquidity_filter(
        bars_by_code,
        timeline,
        lookback_days=cfg.liquidity_lookback_days,
        top_n=cfg.liquidity_top_n,
        min_avg_daily_amount_yuan=cfg.min_avg_daily_amount_yuan,
    )
    resolved_industry_map: Dict[str, str] = (
        {str(k).strip(): str(v or "").strip() for k, v in industry_by_code.items()}
        if industry_by_code is not None
        else load_industry_map_from_db(db_path)
    )
    atr_pct_map = (
        _build_causal_atr_pct_map(bars_by_code, atr_period=cfg.atr_period)
        if cfg.position_sizing_mode == "atr_inverse"
        else {}
    )
    causal_notional_map = (
        _build_causal_bar_notional_map(bars_by_code)
        if (cfg.max_bar_participation_pct > 0 and is_open_entry_mode)
        else {}
    )

    # For `eod_next_open` (18:30 post-market snapshot -> next trading day open), project every
    # intraday-confirmed signal on trading day D onto day D's closing 30M bar (EOD snapshot),
    # strictly preventing same-day intraday backfill fills.
    effective_candidates: Sequence[SignalCandidate] = candidates
    next_trading_date_by_date: Dict[str, str] = {}
    if cfg.exec_mode == "eod_next_open":
        eod_bar_by_date: Dict[str, str] = {}
        ordered_dates: List[str] = []
        for ts in timeline:
            d_str = _norm_date(ts)
            if d_str not in eod_bar_by_date:
                ordered_dates.append(d_str)
            eod_bar_by_date[d_str] = ts
        for idx_d, d_str in enumerate(ordered_dates):
            if idx_d + 1 < len(ordered_dates):
                next_trading_date_by_date[d_str] = ordered_dates[idx_d + 1]

        # Also map warm-up dates prior to `start_bound` using all bar dates so rolling percentile warm-up works
        all_bar_eod_by_date: Dict[str, str] = dict(eod_bar_by_date)
        for bars in bars_by_code.values():
            for bar in bars:
                prev_eod = all_bar_eod_by_date.get(bar.date)
                if prev_eod is None or bar.time > prev_eod:
                    all_bar_eod_by_date[bar.date] = bar.time

        eod_dedup: Dict[Tuple[str, str, str, str], SignalCandidate] = {}
        for cand in candidates:
            t_norm = _norm_bar_time(cand.signal_time)
            c_date = _norm_date(t_norm)
            eod_ts = all_bar_eod_by_date.get(c_date)
            if eod_ts is None:
                continue
            projected = SignalCandidate(
                code=cand.code,
                group=cand.group,
                signal_side=cand.signal_side,
                signal_time=eod_ts,
                signal_date=c_date,
                entry_price=cand.entry_price,
                stability_prob=cand.stability_prob,
                quality_prob=cand.quality_prob,
                composite_score=cand.composite_score,
                bi_end_time=cand.bi_end_time,
                first_confirmed_time=cand.first_confirmed_time or t_norm,
                scan_time=cand.scan_time or eod_ts,
            )
            key = (projected.code, projected.group, projected.signal_side, eod_ts)
            prev = eod_dedup.get(key)
            if prev is None or _rank_key(projected, cfg.rank_by) > _rank_key(prev, cfg.rank_by):
                eod_dedup[key] = projected
        effective_candidates = sorted(
            eod_dedup.values(),
            key=lambda c: (c.signal_time, c.code, c.group, c.signal_side),
        )

    raw_buy_total = 0
    blocked_by_universe_liquidity = 0
    liq_eligible_candidates: List[SignalCandidate] = []
    for cand in effective_candidates:
        t_norm = _norm_bar_time(cand.signal_time)
        in_window = (start_bound is None or t_norm >= start_bound) and (end_bound is None or t_norm <= end_bound)
        if cand.signal_side == "buy":
            if in_window:
                raw_buy_total += 1
            if liquidity_allowed_by_date:
                sig_d = _norm_date(t_norm)
                liq_lookup_d = (
                    next_trading_date_by_date.get(sig_d, sig_d)
                    if cfg.exec_mode == "eod_next_open"
                    else sig_d
                )
                allowed_codes = liquidity_allowed_by_date.get(liq_lookup_d)
                if allowed_codes is not None and cand.code not in allowed_codes:
                    if in_window and cand.group in cfg.allowed_groups:
                        blocked_by_universe_liquidity += 1
                    continue
        liq_eligible_candidates.append(cand)

    pct_filtered_candidates, blocked_by_percentile = _filter_candidates_by_rolling_percentile(
        liq_eligible_candidates,
        cfg,
        start_bound=start_bound,
        end_bound=end_bound,
    )

    buy_by_time: Dict[str, List[SignalCandidate]] = {}
    sell_by_time_code: Dict[Tuple[str, str], SignalCandidate] = {}
    qualified_buy_total = 0

    for cand in pct_filtered_candidates:
        t_norm = _norm_bar_time(cand.signal_time)
        if start_bound is not None and t_norm < start_bound:
            continue
        if end_bound is not None and t_norm > end_bound:
            continue
        if cand.signal_side == "buy":
            if not _passes_buy_thresholds(cand, cfg):
                continue
            qualified_buy_total += 1
            buy_by_time.setdefault(t_norm, []).append(cand)
        elif cand.signal_side == "sell" and cfg.enable_sell_bsp_exit:
            if (
                cand.group in cfg.sell_exit_groups
                and cand.stability_prob >= cfg.sell_exit_min_stability
                and cand.quality_prob >= cfg.sell_exit_min_quality
            ):
                key = (t_norm, cand.code)
                prev = sell_by_time_code.get(key)
                if prev is None or cand.quality_prob > prev.quality_prob:
                    sell_by_time_code[key] = cand

    cash = float(cfg.initial_capital)
    positions: List[_Position] = []
    last_price: Dict[str, float] = {}
    trades: List[TradeRecord] = []
    daily_nav: List[DailyNavPoint] = []
    pending_buys: List[SignalCandidate] = []

    blocked_by_slots = 0
    blocked_by_duplicate = 0
    blocked_by_industry = 0
    blocked_by_limit_up = 0
    blocked_by_suspended = 0
    blocked_by_liquidity = 0
    blocked_by_regime = 0
    blocked_by_lot_cash = 0
    max_single_industry_positions = 0
    max_single_industry_weight = 0.0
    t1_delayed_exits = 0
    limit_down_delayed_exits = 0
    total_fees_paid = 0.0
    total_buy_notional = 0.0
    total_sell_notional = 0.0
    bench_base_close: Optional[float] = None
    last_bench_close: Optional[float] = None
    peak_equity = float(cfg.initial_capital)
    prev_day_equity = float(cfg.initial_capital)

    def _attempt_open(cand: SignalCandidate, bar: Bar, exec_time: str, exec_date: str, is_open_exec: bool) -> None:
        nonlocal cash, total_fees_paid, total_buy_notional
        nonlocal blocked_by_slots, blocked_by_duplicate, blocked_by_industry, blocked_by_limit_up
        nonlocal blocked_by_suspended, blocked_by_liquidity, blocked_by_lot_cash
        nonlocal max_single_industry_positions

        if len(positions) >= cfg.max_positions:
            blocked_by_slots += 1
            return
        if not cfg.allow_pyramid and any(p.code == cand.code for p in positions):
            blocked_by_duplicate += 1
            return
        cand_ind = resolved_industry_map.get(cand.code, "")
        if (
            cfg.max_positions_per_industry is not None
            and int(cfg.max_positions_per_industry) > 0
            and cand_ind
        ):
            same_ind_cnt = sum(1 for p in positions if p.industry == cand_ind)
            if same_ind_cnt >= int(cfg.max_positions_per_industry):
                blocked_by_industry += 1
                return
        if bar is None or bar.close <= 0 or bar.open <= 0:
            blocked_by_suspended += 1
            return
        if _is_flat_limit_up(bar, cfg.limit_move_pct):
            blocked_by_limit_up += 1
            return

        ref_price = float(bar.open if is_open_exec else bar.close)
        fill_price = ref_price * (1.0 + slip)
        if fill_price <= 0:
            blocked_by_suspended += 1
            return

        held_mv = sum(p.shares * last_price.get(p.code, p.entry_price) for p in positions)
        cur_equity = cash + held_mv

        entry_atr_pct: Optional[float] = None
        if cfg.position_sizing_mode == "atr_inverse":
            atr_pair = atr_pct_map.get(cand.code, {}).get(exec_time)
            if atr_pair is not None:
                # Strictly prior bar ATR% for next_open (zero same-bar leakage); current bar for same_close
                entry_atr_pct = atr_pair[1] if is_open_exec else atr_pair[0]
            eff_pos_pct = compute_atr_position_weight(
                entry_atr_pct,
                base_pos_pct=pos_pct,
                atr_target_risk_pct=cfg.atr_target_risk_pct,
                atr_ref_pct=cfg.atr_ref_pct,
                atr_min_position_pct=cfg.atr_min_position_pct,
                atr_max_position_pct=cfg.atr_max_position_pct,
            )
        else:
            eff_pos_pct = pos_pct

        target_budget = min(cash, cur_equity * eff_pos_pct)
        if (
            cfg.max_industry_weight is not None
            and float(cfg.max_industry_weight) > 0.0
            and cand_ind
        ):
            ind_mv = sum(
                p.shares * last_price.get(p.code, p.entry_price)
                for p in positions
                if p.industry == cand_ind
            )
            rem_ind_budget = max(0.0, cur_equity * float(cfg.max_industry_weight) - ind_mv)
            if rem_ind_budget < fill_price * max(1, cfg.lot_size):
                blocked_by_industry += 1
                return
            target_budget = min(target_budget, rem_ind_budget)

        if cfg.max_bar_participation_pct > 0:
            # Open-phase orders strictly use historical prior-bar average turnover (zero same-bar leakage);
            # close-phase orders (`same_close`) may use the completed current bar's turnover.
            bar_yuan = (
                float(causal_notional_map.get(cand.code, {}).get(exec_time, 0.0))
                if is_open_exec
                else _bar_notional_yuan(bar)
            )
            if bar_yuan > 0:
                cap_budget = bar_yuan * float(cfg.max_bar_participation_pct)
                if cap_budget < target_budget:
                    if cap_budget < fill_price * max(1, cfg.lot_size):
                        blocked_by_liquidity += 1
                        return
                    target_budget = cap_budget

        est_fee_rate = cfg.commission_rate + cfg.transfer_fee_rate + 1e-6
        max_afford = max(0.0, (target_budget - cfg.min_commission) / (1.0 + est_fee_rate))
        shares = _round_lot_shares(max_afford / fill_price, cfg.lot_size)
        if shares <= 0:
            blocked_by_lot_cash += 1
            return

        gross_cost = shares * fill_price
        fee = _calc_buy_fee(gross_cost, cfg)
        total_outlay = gross_cost + fee
        if total_outlay > cash + 1e-6:
            shares = _round_lot_shares((cash - cfg.min_commission) / (fill_price * (1.0 + est_fee_rate)), cfg.lot_size)
            if shares <= 0:
                blocked_by_lot_cash += 1
                return
            gross_cost = shares * fill_price
            fee = _calc_buy_fee(gross_cost, cfg)
            total_outlay = gross_cost + fee
            if total_outlay > cash + 1e-6:
                blocked_by_lot_cash += 1
                return

        cash -= total_outlay
        total_fees_paid += fee
        total_buy_notional += gross_cost
        last_price[cand.code] = float(bar.open if is_open_exec else bar.close)
        actual_weight = (gross_cost / cur_equity) if cur_equity > 0 else eff_pos_pct
        positions.append(
            _Position(
                code=cand.code,
                group=cand.group,
                signal_time=_norm_bar_time(cand.signal_time),
                entry_time=exec_time,
                entry_date=exec_date,
                entry_price=fill_price,
                shares=shares,
                entry_cost=total_outlay,
                entry_fee=fee,
                stability_prob=cand.stability_prob,
                quality_prob=cand.quality_prob,
                composite_score=cand.composite_score,
                high_watermark=float(bar.open if is_open_exec else bar.close),
                bars_held=0,
                industry=cand_ind,
                entry_atr_pct=entry_atr_pct,
                target_weight=actual_weight,
            )
        )
        if cand_ind:
            ind_cnt_now = sum(1 for p in positions if p.industry == cand_ind)
            if ind_cnt_now > max_single_industry_positions:
                max_single_industry_positions = ind_cnt_now

    def _close_position(pos: _Position, raw_exit_price: float, exit_time: str, reason: str) -> None:
        nonlocal cash, total_fees_paid, total_sell_notional
        fill_price = max(raw_exit_price * (1.0 - slip), 1e-4)
        gross_proceeds = pos.shares * fill_price
        sell_fee = _calc_sell_fee(gross_proceeds, cfg)
        net_proceeds = gross_proceeds - sell_fee
        cash += net_proceeds
        total_fees_paid += sell_fee
        total_sell_notional += gross_proceeds

        total_fees = pos.entry_fee + sell_fee
        gross_pnl = gross_proceeds - (pos.shares * pos.entry_price)
        net_pnl = net_proceeds - pos.entry_cost
        gross_ret = (fill_price - pos.entry_price) / pos.entry_price
        net_ret = net_pnl / max(pos.entry_cost, 1e-8)

        trades.append(
            TradeRecord(
                code=pos.code,
                group=pos.group,
                signal_time=pos.signal_time,
                entry_time=pos.entry_time,
                exit_time=exit_time,
                entry_price=pos.entry_price,
                exit_price=fill_price,
                shares=pos.shares,
                gross_pnl=gross_pnl,
                fees=total_fees,
                net_pnl=net_pnl,
                gross_return=gross_ret,
                net_return=net_ret,
                holding_bars=pos.bars_held,
                stability_prob=pos.stability_prob,
                quality_prob=pos.quality_prob,
                composite_score=pos.composite_score,
                exit_reason=reason,
                industry=pos.industry,
                entry_atr_pct=pos.entry_atr_pct,
                position_weight=pos.target_weight,
            )
        )

    n_bars = len(timeline)
    for idx_t, ts in enumerate(timeline):
        cur_date = _norm_date(ts)

        # =====================================================================
        # PHASE 1: BAR OPEN (strictly open prices, pre-bar slots & pre-bar cash)
        # =====================================================================
        # Mark existing holdings at `bar.open` (fallback to prior close) — NEVER `bar.close`.
        for pos in positions:
            bar = bar_map_by_code.get(pos.code, {}).get(ts)
            if bar is not None and bar.open > 0:
                last_price[pos.code] = float(bar.open)

        pre_bar_positions: List[_Position] = list(positions)

        # 1a. Execute pending open-entry buy orders BEFORE any same-bar exits can free slots/cash
        if is_open_entry_mode and pending_buys:
            for cand in pending_buys:
                bar = bar_map_by_code.get(cand.code, {}).get(ts)
                _attempt_open(cand, bar, ts, cur_date, is_open_exec=True)
            pending_buys = []
        opened_at_open: List[_Position] = positions[len(pre_bar_positions):]

        # 1b. Process open-price gap / pending-open exits on pre-existing positions
        after_open_pre: List[_Position] = []
        for pos in pre_bar_positions:
            bar = bar_map_by_code.get(pos.code, {}).get(ts)
            if bar is None:
                after_open_pre.append(pos)
                continue

            pos.bars_held += 1
            t1_ok = (not cfg.enforce_t1) or (cur_date > pos.entry_date)
            limit_down = _is_flat_limit_down(bar, cfg.limit_move_pct)
            tp_price = pos.entry_price * (1.0 + cfg.take_profit)
            sl_price = pos.entry_price * (1.0 - cfg.stop_loss)

            exit_price: Optional[float] = None
            exit_reason: Optional[str] = None
            if t1_ok and not limit_down:
                if bar.open <= sl_price:
                    exit_price, exit_reason = float(bar.open), "stop_loss_gap"
                elif (
                    cfg.trailing_stop is not None
                    and pos.high_watermark >= pos.entry_price * (1.0 + cfg.trailing_activate)
                    and bar.open <= pos.high_watermark * (1.0 - cfg.trailing_stop)
                ):
                    exit_price, exit_reason = float(bar.open), "trailing_stop"
                elif bar.open >= tp_price:
                    exit_price, exit_reason = float(bar.open), "take_profit_gap"
                elif pos.pending_sell_group is not None and is_open_entry_mode:
                    exit_price, exit_reason = float(bar.open), f"sell_bsp_{pos.pending_sell_group}"

            if exit_reason is not None and exit_price is not None:
                _close_position(pos, exit_price, ts, exit_reason)
            else:
                after_open_pre.append(pos)

        # =====================================================================
        # PHASE 2: INTRADAY (high/low SL/trailing/TP exits + HWM update)
        # =====================================================================
        after_intraday_pre: List[_Position] = []
        for pos in after_open_pre:
            bar = bar_map_by_code.get(pos.code, {}).get(ts)
            if bar is None:
                after_intraday_pre.append(pos)
                continue

            t1_ok = (not cfg.enforce_t1) or (cur_date > pos.entry_date)
            limit_down = _is_flat_limit_down(bar, cfg.limit_move_pct)
            tp_price = pos.entry_price * (1.0 + cfg.take_profit)
            sl_price = pos.entry_price * (1.0 - cfg.stop_loss)

            exit_price = None
            exit_reason = None
            if not t1_ok:
                if bar.low <= sl_price or bar.high >= tp_price:
                    if not pos.had_t1_block:
                        t1_delayed_exits += 1
                        pos.had_t1_block = True
            elif limit_down:
                limit_down_delayed_exits += 1
            else:
                # Conservative ordering: Stop-Loss checked strictly BEFORE Take-Profit
                if bar.low <= sl_price:
                    exit_price, exit_reason = float(sl_price), "stop_loss"
                elif (
                    cfg.trailing_stop is not None
                    and pos.high_watermark >= pos.entry_price * (1.0 + cfg.trailing_activate)
                    and bar.low <= pos.high_watermark * (1.0 - cfg.trailing_stop)
                ):
                    trail_px = pos.high_watermark * (1.0 - cfg.trailing_stop)
                    exit_price, exit_reason = float(trail_px), "trailing_stop"
                elif bar.high >= tp_price:
                    exit_price, exit_reason = float(tp_price), "take_profit"

            if exit_reason is not None and exit_price is not None:
                _close_position(pos, exit_price, ts, exit_reason)
            else:
                pos.high_watermark = max(pos.high_watermark, float(bar.high))
                after_intraday_pre.append(pos)

        # Update intraday HWM for positions bought at this bar's open
        for pos in opened_at_open:
            bar = bar_map_by_code.get(pos.code, {}).get(ts)
            if bar is not None and bar.high > 0:
                pos.high_watermark = max(pos.high_watermark, float(bar.high))

        # =====================================================================
        # PHASE 3: BAR CLOSE (close marks, timeout exits, close signals, EOD NAV)
        # =====================================================================
        b_bar = bench_map.get(ts)
        if b_bar is not None and b_bar.close > 0:
            if bench_base_close is None:
                bench_base_close = float(b_bar.close)
            last_bench_close = float(b_bar.close)

        # Update close marks for all surviving positions
        for pos in after_intraday_pre:
            bar = bar_map_by_code.get(pos.code, {}).get(ts)
            if bar is not None and bar.close > 0:
                last_price[pos.code] = float(bar.close)
        for pos in opened_at_open:
            bar = bar_map_by_code.get(pos.code, {}).get(ts)
            if bar is not None and bar.close > 0:
                last_price[pos.code] = float(bar.close)

        # 3a. Close-price exits (same_close pending sell BSP & horizon_timeout)
        after_close_pre: List[_Position] = []
        for pos in after_intraday_pre:
            bar = bar_map_by_code.get(pos.code, {}).get(ts)
            if bar is None:
                after_close_pre.append(pos)
                continue
            t1_ok = (not cfg.enforce_t1) or (cur_date > pos.entry_date)
            limit_down = _is_flat_limit_down(bar, cfg.limit_move_pct)
            exit_price = None
            exit_reason = None
            if t1_ok and not limit_down:
                if pos.pending_sell_group is not None and cfg.exec_mode == "same_close":
                    exit_price, exit_reason = float(bar.close), f"sell_bsp_{pos.pending_sell_group}"
                elif cfg.horizon_bars > 0 and pos.bars_held >= cfg.horizon_bars:
                    exit_price, exit_reason = float(bar.close), "horizon_timeout"
            if exit_reason is not None and exit_price is not None:
                _close_position(pos, exit_price, ts, exit_reason)
            else:
                after_close_pre.append(pos)

        positions = after_close_pre + opened_at_open

        # 3b. Evaluate sell BSP triggers arriving at bar `ts` close
        if cfg.enable_sell_bsp_exit and positions:
            new_remaining: List[_Position] = []
            for pos in positions:
                sell_sig = sell_by_time_code.get((ts, pos.code))
                if sell_sig is None:
                    new_remaining.append(pos)
                    continue
                if cfg.exec_mode == "same_close":
                    bar = bar_map_by_code.get(pos.code, {}).get(ts)
                    t1_ok = (not cfg.enforce_t1) or (cur_date > pos.entry_date)
                    if bar is not None and t1_ok and not _is_flat_limit_down(bar, cfg.limit_move_pct):
                        _close_position(pos, float(bar.close), ts, f"sell_bsp_{sell_sig.group}")
                        continue
                    pos.pending_sell_group = sell_sig.group
                else:
                    pos.pending_sell_group = sell_sig.group
                new_remaining.append(pos)
            positions = new_remaining

        # 3c. Evaluate new buy BSP signals arriving at bar `ts` close
        todays_cands = buy_by_time.get(ts)
        if todays_cands:
            allow_regime = True
            if csi_gate and not csi_gate.get(ts, True):
                allow_regime = False
            if breadth_gate and not breadth_gate.get(ts, True):
                allow_regime = False
            if custom_regime_gate is not None and not custom_regime_gate.get(ts, True):
                allow_regime = False

            ranked = sorted(todays_cands, key=lambda c: _rank_key(c, cfg.rank_by), reverse=True)
            if not allow_regime:
                blocked_by_regime += len(ranked)
            elif cfg.exec_mode == "same_close":
                for cand in ranked:
                    bar = bar_map_by_code.get(cand.code, {}).get(ts)
                    _attempt_open(cand, bar, ts, cur_date, is_open_exec=False)
            else:
                # Queue ranked candidates for next bar open (don't queue duplicates of active holdings)
                held_codes = {p.code for p in positions}
                seen_q = set()
                for cand in ranked:
                    if not cfg.allow_pyramid and (cand.code in held_codes or cand.code in seen_q):
                        blocked_by_duplicate += 1
                        continue
                    seen_q.add(cand.code)
                    pending_buys.append(cand)

        # 3d. Daily close mark-to-market snapshot
        is_day_end = (idx_t == n_bars - 1) or (_norm_date(timeline[idx_t + 1]) != cur_date)
        if is_day_end:
            mv = 0.0
            ind_mv_day: Dict[str, float] = {}
            for pos in positions:
                bar = bar_map_by_code.get(pos.code, {}).get(ts)
                px = float(bar.close) if (bar is not None and bar.close > 0) else last_price.get(pos.code, pos.entry_price)
                last_price[pos.code] = px
                pos_mv = pos.shares * px
                mv += pos_mv
                if pos.industry:
                    ind_mv_day[pos.industry] = ind_mv_day.get(pos.industry, 0.0) + pos_mv
            equity = cash + mv
            if equity > 0 and ind_mv_day:
                day_peak_ind_w = max(ind_mv_day.values()) / equity
                if day_peak_ind_w > max_single_industry_weight:
                    max_single_industry_weight = day_peak_ind_w
            peak_equity = max(peak_equity, equity)
            dd = (equity - peak_equity) / peak_equity if peak_equity > 0 else 0.0
            daily_ret = (equity - prev_day_equity) / prev_day_equity if prev_day_equity > 0 else 0.0
            prev_day_equity = equity
            bench_nav = (
                float(last_bench_close / bench_base_close)
                if bench_base_close is not None and last_bench_close is not None and bench_base_close > 0
                else None
            )
            daily_nav.append(
                DailyNavPoint(
                    date=cur_date,
                    equity=float(equity),
                    cash=float(cash),
                    market_value=float(mv),
                    open_positions=len(positions),
                    nav=float(equity / cfg.initial_capital),
                    daily_return=float(daily_ret),
                    drawdown=float(dd),
                    benchmark_nav=bench_nav,
                )
            )

    metrics = _compute_portfolio_metrics(
        cfg=cfg,
        trades=trades,
        daily_nav=daily_nav,
        open_positions=positions,
        raw_buy_total=raw_buy_total,
        qualified_buy_total=qualified_buy_total,
        blocked_by_slots=blocked_by_slots,
        blocked_by_duplicate=blocked_by_duplicate,
        blocked_by_industry=blocked_by_industry,
        blocked_by_limit_up=blocked_by_limit_up,
        blocked_by_suspended=blocked_by_suspended,
        blocked_by_liquidity=blocked_by_liquidity,
        blocked_by_universe_liquidity=blocked_by_universe_liquidity,
        blocked_by_percentile=blocked_by_percentile,
        blocked_by_regime=blocked_by_regime,
        blocked_by_lot_cash=blocked_by_lot_cash,
        max_single_industry_positions=max_single_industry_positions,
        max_single_industry_weight=max_single_industry_weight,
        t1_delayed_exits=t1_delayed_exits,
        limit_down_delayed_exits=limit_down_delayed_exits,
        total_fees_paid=total_fees_paid,
        total_buy_notional=total_buy_notional,
        total_sell_notional=total_sell_notional,
    )
    return BacktestResult(metrics=metrics, trades=trades, daily_nav=daily_nav)


def _max_dd_duration(daily_nav: Sequence[DailyNavPoint]) -> int:
    if not daily_nav:
        return 0
    peak = -math.inf
    cur_dur = 0
    max_dur = 0
    for pt in daily_nav:
        if pt.equity >= peak - 1e-9:
            peak = pt.equity
            cur_dur = 0
        else:
            cur_dur += 1
            if cur_dur > max_dur:
                max_dur = cur_dur
    return int(max_dur)


def _compute_portfolio_metrics(
    *,
    cfg: BacktestConfig,
    trades: Sequence[TradeRecord],
    daily_nav: Sequence[DailyNavPoint],
    open_positions: Sequence[_Position],
    raw_buy_total: int,
    qualified_buy_total: int,
    blocked_by_slots: int,
    blocked_by_duplicate: int,
    blocked_by_industry: int = 0,
    blocked_by_limit_up: int,
    blocked_by_suspended: int,
    blocked_by_liquidity: int,
    blocked_by_universe_liquidity: int = 0,
    blocked_by_percentile: int = 0,
    blocked_by_regime: int = 0,
    blocked_by_lot_cash: int,
    max_single_industry_positions: int = 0,
    max_single_industry_weight: float = 0.0,
    t1_delayed_exits: int,
    limit_down_delayed_exits: int,
    total_fees_paid: float,
    total_buy_notional: float,
    total_sell_notional: float,
) -> Dict[str, Any]:
    n_days = len(daily_nav)
    final_nav = daily_nav[-1].nav if daily_nav else 1.0
    total_return = final_nav - 1.0
    ann_return = (final_nav ** (252.0 / max(n_days, 1))) - 1.0 if n_days > 0 and final_nav > 0 else 0.0
    max_dd = min((pt.drawdown for pt in daily_nav), default=0.0)
    max_dd_dur = _max_dd_duration(daily_nav)

    daily_rets = np.array([pt.daily_return for pt in daily_nav], dtype=float)
    std_ret = float(np.std(daily_rets, ddof=1)) if len(daily_rets) >= 2 else 0.0
    mean_ret = float(np.mean(daily_rets)) if len(daily_rets) >= 1 else 0.0
    sharpe = float((mean_ret / std_ret) * math.sqrt(252.0)) if std_ret > 1e-12 else 0.0

    downside = daily_rets[daily_rets < 0.0]
    down_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
    sortino = float((mean_ret / down_std) * math.sqrt(252.0)) if down_std > 1e-12 else 0.0
    calmar = float(ann_return / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    bench_navs = [pt.benchmark_nav for pt in daily_nav if pt.benchmark_nav is not None]
    bench_ret = (bench_navs[-1] - 1.0) if bench_navs else None
    excess_ret = (total_return - bench_ret) if bench_ret is not None else None

    info_ratio: Optional[float] = None
    if len(daily_nav) >= 2 and all(pt.benchmark_nav is not None for pt in daily_nav):
        b_nav_arr = np.array([pt.benchmark_nav for pt in daily_nav], dtype=float)
        b_rets = np.zeros_like(b_nav_arr)
        b_rets[1:] = (b_nav_arr[1:] - b_nav_arr[:-1]) / np.maximum(b_nav_arr[:-1], 1e-12)
        active = daily_rets - b_rets
        active_std = float(np.std(active[1:], ddof=1)) if len(active) > 2 else 0.0
        if active_std > 1e-12:
            info_ratio = float((np.mean(active[1:]) / active_std) * math.sqrt(252.0))

    n_trades = len(trades)
    wins = [t for t in trades if t.net_pnl > 0]
    losses = [t for t in trades if t.net_pnl <= 0]
    win_rate = len(wins) / n_trades if n_trades > 0 else 0.0
    sum_win = sum(t.net_pnl for t in wins)
    sum_loss = abs(sum(t.net_pnl for t in losses))
    profit_factor = (sum_win / sum_loss) if sum_loss > 1e-9 else (math.inf if sum_win > 0 else 0.0)
    avg_trade_ret = sum(t.net_return for t in trades) / n_trades if n_trades > 0 else 0.0
    avg_gross_ret = sum(t.gross_return for t in trades) / n_trades if n_trades > 0 else 0.0
    avg_hold = sum(t.holding_bars for t in trades) / n_trades if n_trades > 0 else 0.0

    exit_reason_counts: Dict[str, int] = {}
    group_counts: Dict[str, int] = {}
    group_wins: Dict[str, int] = {}
    for t in trades:
        exit_reason_counts[t.exit_reason] = exit_reason_counts.get(t.exit_reason, 0) + 1
        group_counts[t.group] = group_counts.get(t.group, 0) + 1
        if t.net_pnl > 0:
            group_wins[t.group] = group_wins.get(t.group, 0) + 1

    group_stats = {
        g: {
            "trades": cnt,
            "win_rate": round(group_wins.get(g, 0) / cnt, 4),
            "avg_net_return": round(
                sum(t.net_return for t in trades if t.group == g) / cnt, 5
            ),
        }
        for g, cnt in sorted(group_counts.items())
    }
    avg_equity = float(np.mean([pt.equity for pt in daily_nav])) if daily_nav else cfg.initial_capital
    avg_daily_turnover = ((total_buy_notional + total_sell_notional) * 0.5) / max(avg_equity * max(n_days, 1), 1.0)
    avg_exposure = float(np.mean([pt.market_value / max(pt.equity, 1.0) for pt in daily_nav])) if daily_nav else 0.0

    return {
        "start_date": daily_nav[0].date if daily_nav else None,
        "end_date": daily_nav[-1].date if daily_nav else None,
        "trading_days": n_days,
        "initial_capital": cfg.initial_capital,
        "final_equity": round(daily_nav[-1].equity, 2) if daily_nav else cfg.initial_capital,
        "total_return": round(total_return, 5),
        "annualized_return": round(ann_return, 5),
        "benchmark_return": round(bench_ret, 5) if bench_ret is not None else None,
        "excess_return": round(excess_ret, 5) if excess_ret is not None else None,
        "max_drawdown": round(max_dd, 5),
        "max_dd_duration_days": max_dd_dur,
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "calmar_ratio": round(calmar, 3),
        "information_ratio": round(info_ratio, 3) if info_ratio is not None else None,
        "trade_count": n_trades,
        "open_positions_at_end": len(open_positions),
        "win_rate": round(win_rate, 4),
        "profit_factor": round(profit_factor, 3) if math.isfinite(profit_factor) else None,
        "avg_trade_net_return": round(avg_trade_ret, 5),
        "avg_trade_gross_return": round(avg_gross_ret, 5),
        "avg_holding_bars": round(avg_hold, 2),
        "avg_exposure": round(avg_exposure, 4),
        "avg_daily_turnover": round(avg_daily_turnover, 4),
        "total_fees_paid": round(total_fees_paid, 2),
        "fee_drag_pct": round(total_fees_paid / cfg.initial_capital, 5),
        "raw_buy_signals": raw_buy_total,
        "qualified_buy_signals": qualified_buy_total,
        "blocked_by_slots": blocked_by_slots,
        "blocked_by_duplicate": blocked_by_duplicate,
        "blocked_by_industry": blocked_by_industry,
        "blocked_by_limit_up": blocked_by_limit_up,
        "blocked_by_suspended": blocked_by_suspended,
        "blocked_by_liquidity": blocked_by_liquidity,
        "blocked_by_universe_liquidity": blocked_by_universe_liquidity,
        "blocked_by_percentile": blocked_by_percentile,
        "blocked_by_regime": blocked_by_regime,
        "blocked_by_lot_cash": blocked_by_lot_cash,
        "max_single_industry_positions": int(max_single_industry_positions),
        "max_single_industry_weight": round(float(max_single_industry_weight), 4),
        "position_sizing_mode": cfg.position_sizing_mode,
        "t1_delayed_exits": t1_delayed_exits,
        "limit_down_delayed_exits": limit_down_delayed_exits,
        "exit_reason_counts": exit_reason_counts,
        "group_stats": group_stats,
    }


def load_bars_from_db(
    codes: Iterable[str],
    *,
    start_date: str,
    end_date: Optional[str] = None,
    kl_type: str = "30M",
    db_path: Path = DEFAULT_DB_PATH,
    chunk_size: int = 400,
) -> Dict[str, List[Bar]]:
    """Batch-load chronological OHLCV bars for `codes` using `(code, kl_type, timestamp)` index."""
    unique_codes = sorted({str(c).strip() for c in codes if str(c).strip()})
    if not unique_codes or not Path(db_path).exists():
        return {}

    ts_start = _date_to_timestamp_bound(start_date, end=False)
    ts_end = _date_to_timestamp_bound(end_date, end=True) if end_date else None
    result: Dict[str, List[Bar]] = {}

    with sqlite3.connect(db_path) as conn:
        for idx in range(0, len(unique_codes), chunk_size):
            chunk = unique_codes[idx : idx + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            params: List[Any] = [*chunk, kl_type, ts_start]
            end_clause = ""
            if ts_end is not None:
                end_clause = " AND timestamp <= ?"
                params.append(ts_end)
            rows = conn.execute(
                f"""
                SELECT code, date, open, high, low, close, volume, amount
                FROM kline_data
                WHERE code IN ({placeholders})
                  AND kl_type = ?
                  AND timestamp >= ?{end_clause}
                ORDER BY code ASC, date ASC
                """,
                params,
            ).fetchall()

            cur_code: Optional[str] = None
            cur_bars: List[Bar] = []
            prev_close: Optional[float] = None
            for r_code, r_date, r_o, r_h, r_l, r_c, r_v, r_amt in rows:
                c_str = str(r_code)
                if c_str != cur_code:
                    if cur_code is not None:
                        result[cur_code] = cur_bars
                    cur_code = c_str
                    cur_bars = []
                    prev_close = None
                bar_close = float(r_c)
                bar_vol = float(r_v or 0.0)
                amt_yuan = float(r_amt) * 10_000.0 if (r_amt is not None and float(r_amt) > 0) else 0.0
                bar = Bar(
                    time=_norm_bar_time(r_date),
                    date=_norm_date(r_date),
                    open=float(r_o),
                    high=float(r_h),
                    low=float(r_l),
                    close=bar_close,
                    volume=bar_vol,
                    amount_yuan=amt_yuan,
                    prev_close=prev_close,
                )
                cur_bars.append(bar)
                prev_close = bar_close
            if cur_code is not None:
                result[cur_code] = cur_bars

    return result


def load_oos_candidates_from_models(
    *,
    model_root: Path = ROOT_DIR / "Debug" / "model_output",
    universe: str = EQUITY_UNIVERSE,
    groups: Tuple[str, ...] = ("first", "second", "third"),
    sides: Tuple[str, ...] = ("buy", "sell"),
    common_start_time: Optional[str] = None,
    common_end_time: Optional[str] = None,
    use_quality_blend: bool = True,
) -> Tuple[List[SignalCandidate], Optional[str], Optional[str]]:
    """Load strictly out-of-sample (time-split test) dual-target scored BSP candidates.

    Aligns each stability `samples.csv` with its paired quality `samples.csv` using
    `(code, decision_time, bi_begin_time, bi_end_time, bi_direction)`. When
    `use_quality_blend=True` and companion quality models declared in
    `QUALITY_BLEND_MODELS` exist under `model_root`, blends their OOS quality scores
    using the configured weights. When `common_start_time` is omitted, defaults to
    the max split_time across loaded groups so all groups share an identical OOS
    comparison calendar.
    """
    stab_dirs = MODEL_DIRECTORIES[universe]
    qual_dirs = QUALITY_MODEL_DIRECTORIES[universe]

    merged_frames: List[pd.DataFrame] = []
    group_split_times: List[str] = []

    for grp in groups:
        for side in sides:
            s_dir = Path(model_root) / stab_dirs[(grp, side)]
            q_dir = Path(model_root) / qual_dirs[(grp, side)]
            s_csv = s_dir / "samples.csv"
            q_csv = q_dir / "samples.csv"
            if not s_csv.exists() or not q_csv.exists():
                continue

            s_df = pd.read_csv(s_csv, dtype={"code": str})
            q_df = pd.read_csv(q_csv, dtype={"code": str})
            s_df = s_df[s_df["score"].notna()].copy()
            q_df = q_df[q_df["score"].notna()].copy()
            if s_df.empty or q_df.empty:
                continue

            group_split_times.append(_norm_bar_time(q_df["open_time"].min()))
            s_df = s_df.drop_duplicates(subset=_ALIGN_KEY_COLS)
            q_df = q_df.drop_duplicates(subset=_ALIGN_KEY_COLS)

            if use_quality_blend:
                blend_specs = resolve_quality_blend_specs(universe, grp, side)
                if len(blend_specs) > 1:
                    available_parts: List[Tuple[pd.DataFrame, float]] = []
                    for comp_dir_name, comp_weight in blend_specs:
                        comp_csv = Path(model_root) / comp_dir_name / "samples.csv"
                        if not comp_csv.exists():
                            continue
                        cdf = pd.read_csv(comp_csv, dtype={"code": str})
                        cdf = cdf[cdf["score"].notna()].drop_duplicates(subset=_ALIGN_KEY_COLS)
                        if not cdf.empty:
                            available_parts.append((cdf, float(comp_weight)))
                    if len(available_parts) > 1:
                        total_w = sum(w for _, w in available_parts)
                        base_df = q_df[[*_ALIGN_KEY_COLS, "open_time", "entry_price"]].reset_index(drop=True)
                        acc_df = base_df.copy()
                        acc_df["_w_sum"] = 0.0
                        acc_df["_score_acc"] = 0.0
                        for comp_df, comp_w in available_parts:
                            w_norm = comp_w / total_w
                            joined = pd.merge(
                                base_df[_ALIGN_KEY_COLS],
                                comp_df[[*_ALIGN_KEY_COLS, "score"]],
                                on=_ALIGN_KEY_COLS,
                                how="left",
                            )["score"].to_numpy(dtype=np.float64)
                            valid_mask = ~np.isnan(joined)
                            acc_df.loc[valid_mask, "_score_acc"] += w_norm * joined[valid_mask]
                            acc_df.loc[valid_mask, "_w_sum"] += w_norm
                        valid_rows = acc_df["_w_sum"] > 0.0
                        q_df = acc_df[valid_rows].copy()
                        q_df["score"] = q_df["_score_acc"] / q_df["_w_sum"]

            merged = pd.merge(
                q_df[[*_ALIGN_KEY_COLS, "open_time", "entry_price", "score"]],
                s_df[[*_ALIGN_KEY_COLS, "score"]],
                on=_ALIGN_KEY_COLS,
                suffixes=("_q", "_s"),
                how="inner",
            )
            if merged.empty:
                continue
            merged["group"] = grp
            merged["signal_side"] = side
            merged_frames.append(merged)

    if not merged_frames:
        return [], None, None

    eff_start = common_start_time or max(group_split_times)
    eff_start_norm = _norm_bar_time(eff_start)
    eff_end_norm = _norm_bar_time(common_end_time) if common_end_time else None

    full_df = pd.concat(merged_frames, ignore_index=True)
    # Prefer explicit point-in-time `decision_time` (first confirmed 30M bar); fallback to `open_time`.
    time_series = full_df["decision_time"].where(
        full_df["decision_time"].notna() & (full_df["decision_time"].astype(str).str.strip() != ""),
        full_df["open_time"],
    )
    full_df["norm_time"] = time_series.map(_norm_bar_time)
    full_df["norm_bi_end"] = full_df["bi_end_time"].map(_norm_bar_time) if "bi_end_time" in full_df.columns else None
    full_df = full_df[full_df["norm_time"] >= eff_start_norm]
    if eff_end_norm is not None:
        full_df = full_df[full_df["norm_time"] <= eff_end_norm]

    eff_end_actual = str(full_df["norm_time"].max()) if not full_df.empty else eff_end_norm
    candidates: List[SignalCandidate] = []
    for row in full_df.itertuples(index=False):
        s_prob = float(row.score_s)
        q_prob = float(row.score_q)
        bi_end = str(row.norm_bi_end) if getattr(row, "norm_bi_end", None) else None
        candidates.append(
            SignalCandidate(
                code=str(row.code),
                group=str(row.group),
                signal_side=str(row.signal_side),
                signal_time=str(row.norm_time),
                signal_date=_norm_date(row.norm_time),
                entry_price=float(row.entry_price),
                stability_prob=s_prob,
                quality_prob=q_prob,
                composite_score=s_prob * q_prob,
                bi_end_time=bi_end,
                first_confirmed_time=str(row.norm_time),
            )
        )
    return candidates, eff_start_norm, eff_end_actual


def load_candidates_from_scan_db(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    universe: str = EQUITY_UNIVERSE,
    run_ids: Optional[Sequence[int]] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    time_field: str = "decision",  # "decision" (first_confirmed_time) | "scan" (actual scan_time)
) -> Tuple[List[SignalCandidate], Optional[str], Optional[str]]:
    """Load persisted scan signals from `bsp_probability_scan_signals` for portfolio replay."""
    if not Path(db_path).exists():
        return [], None, None

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        sig_cols = {
            row[1]
            for row in conn.execute("PRAGMA table_info(bsp_probability_scan_signals)").fetchall()
        }
        bi_end_expr = "COALESCE(NULLIF(s.bi_end_time, ''), s.open_time)" if "bi_end_time" in sig_cols else "s.open_time"
        first_conf_expr = (
            "COALESCE(NULLIF(s.first_confirmed_time, ''), NULLIF(s.decision_time, ''), s.open_time)"
            if "first_confirmed_time" in sig_cols
            else "COALESCE(NULLIF(s.decision_time, ''), s.open_time)"
        )
        scan_time_expr = (
            "NULLIF(s.scan_time, '')"
            if "scan_time" in sig_cols
            else "NULL"
        )
        if run_ids:
            placeholders = ",".join("?" for _ in run_ids)
            run_filter = f"r.id IN ({placeholders})"
            params: List[Any] = list(run_ids)
        else:
            run_filter = "r.universe = ?"
            params = [universe]

        rows = conn.execute(
            f"""
            SELECT s.code, s.target_group, s.signal_side,
                   {bi_end_expr} AS bi_end_ts,
                   {first_conf_expr} AS first_conf_ts,
                   {scan_time_expr} AS scan_ts,
                   s.price, s.probability, s.quality_probability, s.composite_score
            FROM bsp_probability_scan_signals AS s
            JOIN bsp_probability_scan_runs AS r ON r.id = s.run_id
            WHERE {run_filter}
            """,
            params,
        ).fetchall()

    dedup: Dict[Tuple[str, str, str, str], SignalCandidate] = {}
    start_norm = _norm_bar_time(start_time) if start_time else None
    end_norm = _norm_bar_time(end_time) if end_time else None

    for r in rows:
        bi_end_norm = _norm_bar_time(r["bi_end_ts"]) if r["bi_end_ts"] else None
        first_conf_norm = _norm_bar_time(r["first_conf_ts"]) if r["first_conf_ts"] else None
        scan_norm = _norm_bar_time(r["scan_ts"]) if r["scan_ts"] else None
        if time_field == "scan":
            t_norm = scan_norm or first_conf_norm or bi_end_norm or ""
        else:
            t_norm = first_conf_norm or bi_end_norm or ""
        if not t_norm:
            continue
        if start_norm is not None and t_norm < start_norm:
            continue
        if end_norm is not None and t_norm > end_norm:
            continue
        s_prob = float(r["probability"] or 0.0)
        q_prob = float(r["quality_probability"]) if r["quality_probability"] is not None else 0.0
        comp = float(r["composite_score"]) if r["composite_score"] is not None else (s_prob * q_prob)
        cand = SignalCandidate(
            code=str(r["code"]),
            group=str(r["target_group"]),
            signal_side=str(r["signal_side"]),
            signal_time=t_norm,
            signal_date=_norm_date(t_norm),
            entry_price=float(r["price"] or 0.0),
            stability_prob=s_prob,
            quality_prob=q_prob,
            composite_score=comp,
            bi_end_time=bi_end_norm,
            first_confirmed_time=first_conf_norm,
            scan_time=scan_norm,
        )
        key = (cand.code, cand.group, cand.signal_side, cand.signal_time)
        prev = dedup.get(key)
        if prev is None or cand.composite_score > prev.composite_score:
            dedup[key] = cand

    cands = sorted(dedup.values(), key=lambda c: (c.signal_time, c.code, c.group, c.signal_side))
    if not cands:
        return [], start_norm, end_norm
    return cands, cands[0].signal_time, cands[-1].signal_time


def build_default_strategy_suite(
    *,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    exec_mode: str = "next_open",
    initial_capital: float = 1_000_000.0,
) -> Dict[str, BacktestConfig]:
    """Return a structured comparison suite for Chan BSP ML portfolio ablations."""
    common = {
        "initial_capital": initial_capital,
        "exec_mode": exec_mode,
        "take_profit": 0.05,
        "stop_loss": 0.03,
        "horizon_bars": 24,
        "enforce_t1": True,
        "start_time": start_time,
        "end_time": end_time,
    }
    return {
        "1_unfiltered_12_baseline": BacktestConfig(
            **common,
            max_positions=10,
            allowed_groups=("first", "second"),
            rank_by="composite",
        ),
        "2_stability_only_12": BacktestConfig(
            **common,
            max_positions=10,
            allowed_groups=("first", "second"),
            min_stability=0.65,
            rank_by="stability",
        ),
        "3_quality_only_q058_first": BacktestConfig(
            **common,
            max_positions=10,
            allowed_groups=("first",),
            min_quality=0.58,
            rank_by="quality",
        ),
        "4_second_high_conv_s085_q040": BacktestConfig(
            **common,
            max_positions=10,
            allowed_groups=("second",),
            min_stability=0.85,
            min_quality=0.40,
            rank_by="composite",
        ),
        "5_dual_target_calibrated_12": BacktestConfig(
            **common,
            max_positions=10,
            allowed_groups=("first", "second"),
            min_stability_by_group={"first": 0.0, "second": 0.85},
            min_quality_by_group={"first": 0.58, "second": 0.40},
            rank_by="quality",
        ),
        "6_synergy_with_sell_exit": BacktestConfig(
            **common,
            max_positions=10,
            allowed_groups=("first", "second"),
            min_stability_by_group={"first": 0.0, "second": 0.85},
            min_quality_by_group={"first": 0.58, "second": 0.40},
            rank_by="quality",
            enable_sell_bsp_exit=True,
            sell_exit_groups=("first", "second", "third"),
            sell_exit_min_stability=0.0,
            sell_exit_min_quality=0.45,
        ),
        "7_synergy_add_third_buy": BacktestConfig(
            **common,
            max_positions=10,
            allowed_groups=("first", "second", "third"),
            min_stability_by_group={"first": 0.0, "second": 0.85, "third": 0.65},
            min_quality_by_group={"first": 0.58, "second": 0.40, "third": 0.35},
            rank_by="quality",
            enable_sell_bsp_exit=True,
            sell_exit_groups=("first", "second", "third"),
            sell_exit_min_stability=0.0,
            sell_exit_min_quality=0.45,
        ),
        "8_first_q060_csi300_ma_gate": BacktestConfig(
            **common,
            max_positions=10,
            allowed_groups=("first",),
            min_quality=0.60,
            rank_by="quality",
            regime_mode="csi300_ma",
            regime_ma_bars=40,
        ),
        "9_second_s085_csi300_ma_gate": BacktestConfig(
            **common,
            max_positions=10,
            allowed_groups=("second",),
            min_stability=0.85,
            min_quality=0.40,
            rank_by="composite",
            regime_mode="csi300_ma",
            regime_ma_bars=40,
        ),
        "10_diversified_top20": BacktestConfig(
            **common,
            max_positions=20,
            allowed_groups=("first", "second"),
            min_stability_by_group={"first": 0.0, "second": 0.85},
            min_quality_by_group={"first": 0.58, "second": 0.40},
            rank_by="quality",
        ),
        "11_top300_first_roll05_trail12": BacktestConfig(
            initial_capital=initial_capital,
            exec_mode=exec_mode,
            max_positions=10,
            allowed_groups=("first",),
            quality_top_pct=0.05,
            percentile_lookback_days=20,
            liquidity_top_n=300,
            liquidity_lookback_days=20,
            take_profit=0.12,
            stop_loss=0.04,
            trailing_stop=0.03,
            trailing_activate=0.03,
            horizon_bars=40,
            enforce_t1=True,
            rank_by="quality",
            start_time=start_time,
            end_time=end_time,
        ),
        "12_top300_first_roll05_trail_ma40": BacktestConfig(
            initial_capital=initial_capital,
            exec_mode=exec_mode,
            max_positions=10,
            allowed_groups=("first",),
            quality_top_pct=0.05,
            percentile_lookback_days=20,
            liquidity_top_n=300,
            liquidity_lookback_days=20,
            take_profit=0.12,
            stop_loss=0.04,
            trailing_stop=0.03,
            trailing_activate=0.03,
            horizon_bars=40,
            enforce_t1=True,
            rank_by="quality",
            regime_mode="csi300_ma",
            regime_ma_bars=40,
            start_time=start_time,
            end_time=end_time,
        ),
        "13_top300_first_ind2_atr12": BacktestConfig(
            initial_capital=initial_capital,
            exec_mode=exec_mode,
            max_positions=10,
            allowed_groups=("first",),
            quality_top_pct=0.05,
            percentile_lookback_days=20,
            liquidity_top_n=300,
            liquidity_lookback_days=20,
            max_positions_per_industry=2,
            max_industry_weight=0.20,
            position_sizing_mode="atr_inverse",
            atr_period=14,
            atr_ref_pct=0.018,
            atr_min_position_pct=0.04,
            atr_max_position_pct=0.12,
            take_profit=0.12,
            stop_loss=0.04,
            trailing_stop=0.03,
            trailing_activate=0.03,
            horizon_bars=40,
            enforce_t1=True,
            rank_by="quality",
            start_time=start_time,
            end_time=end_time,
        ),
        "14_top300_first_ind3_ma40": BacktestConfig(
            initial_capital=initial_capital,
            exec_mode=exec_mode,
            max_positions=10,
            allowed_groups=("first",),
            quality_top_pct=0.05,
            percentile_lookback_days=20,
            liquidity_top_n=300,
            liquidity_lookback_days=20,
            max_positions_per_industry=3,
            take_profit=0.12,
            stop_loss=0.04,
            trailing_stop=0.03,
            trailing_activate=0.03,
            horizon_bars=40,
            enforce_t1=True,
            rank_by="quality",
            regime_mode="csi300_ma",
            regime_ma_bars=40,
            start_time=start_time,
            end_time=end_time,
        ),
    }
