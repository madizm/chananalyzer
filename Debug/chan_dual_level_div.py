"""Strictly Causal Dual-Level Divergence Trading Engine (`Big × Sub` Multi-Level Chan Strategy).

Implements the user's exact 2-entry + 1-exit Chan framework with zero look-ahead:
  - Entry 1 (`B1` — Pullback Buy in Higher-Level Uptrend / 大级别上涨 + 小级别底背离低吸):
      Big level uptrend (`bi_up`, `ma60`, or `bi_or_ma60`) AND `sub_bot_div_deg >= sub_bot_thr`.
  - Entry 2 (`B2` — Dual-Level Bottom Resonance / 大级别下跌底背离 + 小级别底背离博弈拐点):
      `big_bot_div_deg >= big_bot_thr` AND `sub_bot_div_deg >= sub_bot_thr`.
  - Exit (`TopDiv` — Top Divergence Exit / 发生顶背离卖出):
      * `sub_top`:       exit 100% when `sub_top_div_deg >= sub_top_thr`
      * `big_top`:       exit 100% when `big_top_div_deg >= big_top_thr`
      * `staged_50_100`: trim 50% on `sub_top_div_deg >= sub_top_thr`, exit remaining on `big_top_div_deg >= big_top_thr`
      * `both_top`:      exit 100% when `big_top_div_deg >= big_top_thr` AND `sub_top_div_deg >= sub_top_thr`

Supports BOTH:
  - Pair A: `K_WEEK × K_DAY` (9 full years, 2018-03 ~ 2026-12)
  - Pair B: `K_DAY × K_60M` (2026 1 year; builds exact 60M bars from 30M bars when 60M isn't stored directly,
            and strictly uses `T-1` completed daily state + optional `T+1` lock for A-share ETFs)
  - Single-asset event/trade backtest AND 26-sector Cross-Sectional Top-K Rotation Portfolio backtest!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from Debug.chan_risk_control import paired_block_bootstrap_risk_test
from Debug.chan_t0_intraday import IntradayBar
from Debug.etf_rotation import DailyBar, compute_sma


def compute_causal_atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, win: int = 20) -> np.ndarray:
    """Strictly causal rolling Average True Range (uses bars `<= i` only)."""
    n = len(closes)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    tr = np.zeros(n, dtype=np.float64)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
    atr = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - win + 1)
        atr[i] = float(np.mean(tr[lo : i + 1]))
    return atr


def build_weekly_daily_dual_bars(
    daily_bars: Sequence[DailyBar],
    sigs: Dict[str, Dict[str, float]],
    *,
    start_date: str = "",
    low_lookback: int = 10,
) -> List[DualBar]:
    """Assemble strictly causal `K_WEEK × K_DAY` `DualBar` series with structural bottom low & ATR20."""
    if not daily_bars:
        return []
    hi = np.array([b.high for b in daily_bars], dtype=np.float64)
    lo = np.array([b.low for b in daily_bars], dtype=np.float64)
    cl = np.array([b.close for b in daily_bars], dtype=np.float64)
    ma5 = compute_sma(cl, 5)
    ma20 = compute_sma(cl, 20)
    ma60 = compute_sma(cl, 60)
    atr20 = compute_causal_atr(hi, lo, cl, 20)

    out: List[DualBar] = []
    for i, b in enumerate(daily_bars):
        if start_date and b.date < start_date:
            continue
        s = sigs.get(b.date) or {}
        s_low = float(np.min(lo[max(0, i - low_lookback + 1) : i + 1]))
        out.append(
            DualBar(
                ts=b.date,
                date=b.date,
                open=float(b.open),
                high=float(b.high),
                low=float(b.low),
                close=float(b.close),
                big_bi_dir=float(s.get("wk_bi_dir", 0.0)),
                big_above_ma=bool(math.isfinite(ma60[i]) and b.close > ma60[i]),
                big_bot_div=float(s.get("wk_bot_div_deg", 0.0)),
                big_top_div=float(s.get("wk_top_div_deg", 0.0)),
                sub_bot_div=float(s.get("day_bot_div_deg", 0.0)),
                sub_top_div=float(s.get("day_top_div_deg", 0.0)),
                struct_low=s_low,
                atr20=float(atr20[i]),
                ma20=float(ma20[i]) if math.isfinite(ma20[i]) else 0.0,
                ma5=float(ma5[i]) if math.isfinite(ma5[i]) else 0.0,
                prev_close=float(cl[i - 1]) if i > 0 else 0.0,
                prev_high=float(hi[i - 1]) if i > 0 else 0.0,
                prev_low=float(lo[i - 1]) if i > 0 else 0.0,
                sub_bi_dir=float(s.get("day_bi_dir", 0.0)),
                sub_down_bi_id=int(round(float(s.get("day_down_bi_start_idx", -1.0)))),
                big_below_zd=bool(float(s.get("wk_below_zd", 0.0)) >= 0.5),
                big_above_zg=bool(float(s.get("wk_above_zg", 0.0)) >= 0.5),
            )
        )
    return out


@dataclass(frozen=True)
class DualBar:
    ts: str  # "YYYY-MM-DD" for DAY, "YYYY-MM-DD HH:MM" for 60M
    date: str  # "YYYY-MM-DD"
    open: float
    high: float
    low: float
    close: float
    big_bi_dir: float  # +1 up, -1 down, 0 unknown
    big_above_ma: bool  # True if close > big MA60 (strictly causal)
    big_bot_div: float  # [0, 1]
    big_top_div: float  # [0, 1]
    sub_bot_div: float  # [0, 1]
    sub_top_div: float  # [0, 1]
    struct_low: float = 0.0  # Causal recent structural bottom low (e.g. lowest low of recent 10 bars) for buy-point falsification
    atr20: float = 0.0  # Causal 20-bar ATR for volatility-stop comparison
    ma20: float = 0.0  # Causal 20-bar SMA for trend-trailing profit protection
    ma5: float = 0.0  # Causal 5-bar SMA for right-side bottom-fractal confirmation
    prev_close: float = 0.0  # Previous bar close (strictly causal)
    prev_high: float = 0.0  # Previous bar high (for Chan bottom-fractal pause confirmation)
    prev_low: float = 0.0  # Previous bar low (for higher-low confirmation)
    sub_bi_dir: float = 0.0  # Causal sub-level latest bi direction (+1 up, -1 down)
    sub_down_bi_id: int = -1  # Causal sub-level latest down-bi begin_klu.idx (stable while same down-bi extends)
    big_below_zd: bool = False  # True if close < Weekly ZhongShu Low (ZD_W)
    big_above_zg: bool = False  # True if close > Weekly ZhongShu High (ZG_W)


@dataclass(frozen=True)
class DualDivConfig:
    entry_mode: str = "B1_and_B2"  # "B1_only" | "B2_only" | "B1_and_B2"
    big_trend_def: str = "bi_up"  # "bi_up" | "ma60" | "bi_or_ma60"
    entry_confirm: str = "none"  # "none" | "bull_close" | "above_ma5" | "break_prev_high" | "higher_low_bull"
    stop_cooldown_days: int = 0  # Cooldown trading days after buy-point falsification stop before same symbol can re-enter
    reentry_mode: str = "none"  # "none" | "new_bi" | "div_reset" | "bi_flip_reset"
    max_stop_dist_pct: float = 0.0  # If > 0, reject entries where (close - struct_low)/close > max_stop_dist_pct
    b1_block_big_top_thr: float = 0.0  # If > 0, reject B1 entries when big_top_div >= threshold
    b1_require_not_below_zd: bool = False  # If True, reject B1 entries below big ZhongShu low (ZD_W)
    b1_sub_bot_thr: float = 0.0  # If > 0, stricter sub_bot_div threshold specifically for B1
    exit_mode: str = "sub_top"  # "sub_top" | "big_top" | "staged_50_100" | "both_top"
    stop_mode: str = "none"  # "none" | "struct_low" | "struct_low_or_big_flip" | "atr" | "time" | "struct_low_and_time"
    stop_buffer: float = 0.0  # e.g. 0.0 (exact break of entry structural low) or 0.03 (3% anti-whipsaw buffer)
    b2_stop_buffer: Optional[float] = None  # Optional separate tighter stop buffer for B2 entries inside B1_and_B2
    atr_stop_mult: float = 2.0  # for stop_mode="atr"
    max_hold_days: int = 60  # for stop_mode="time" / "struct_low_and_time"
    time_stop_max_gain: Optional[float] = None  # If set (e.g. 0.05), STOP_TIME only fires when unrealized gain <= threshold
    trail_mode: str = "none"  # "none" | "breakeven" | "struct_ratchet" | "chandelier" | "ma20" | "peak_dd" | "sub_top_ratchet"
    trail_activate_gain: float = 0.08  # MFE gain required before trailing/breakeven activates
    trail_buffer: float = 0.0  # buffer for struct_ratchet / sub_top_ratchet
    trail_atr_mult: float = 2.5  # ATR multiple below peak_close for chandelier
    trail_dd_pct: float = 0.10  # drawdown from peak_close for peak_dd
    sub_bot_thr: float = 0.35
    big_bot_thr: float = 0.30
    sub_top_thr: float = 0.35
    big_top_thr: float = 0.45
    both_big_top_thr: float = 0.30
    one_way_cost: float = 0.00045
    enforce_t1: bool = True  # A-share T+1 lock (if bought on date D, cannot sell until date > D)
    flat_eod_hhmm: str = ""  # Optional intraday flat cutoff (e.g. "14:55"): exit all at cutoff close -> next bar open, zero overnight gap!


def aggregate_30m_to_60m_bars(bars_30m: Sequence[IntradayBar]) -> List[IntradayBar]:
    """Deterministically aggregate A-share 30M bars (`10:00..15:00`) into exact 60M bars (`10:30, 11:30, 14:00, 15:00`)."""
    slot_map = {
        "10:00": "10:30",
        "10:30": "10:30",
        "11:00": "11:30",
        "11:30": "11:30",
        "13:30": "14:00",
        "14:00": "14:00",
        "14:30": "15:00",
        "15:00": "15:00",
    }
    buckets: Dict[str, List[IntradayBar]] = {}
    order: List[str] = []
    for b in bars_30m:
        hhmm = b.ts[11:16]
        tgt = slot_map.get(hhmm)
        if tgt is None:
            continue
        key = f"{b.date} {tgt}"
        if key not in buckets:
            buckets[key] = []
            order.append(key)
        buckets[key].append(b)

    out: List[IntradayBar] = []
    for key in order:
        grp = buckets[key]
        out.append(
            IntradayBar(
                ts=key,
                date=grp[0].date,
                open=grp[0].open,
                high=max(x.high for x in grp),
                low=min(x.low for x in grp),
                close=grp[-1].close,
                volume=sum(x.volume for x in grp),
            )
        )
    return out


def check_dual_entry(bar: DualBar, cfg: DualDivConfig) -> Tuple[bool, str]:
    """Evaluate strictly causal Entry 1 (`B1`) and Entry 2 (`B2`) on bar close (+ optional right-side confirm)."""
    sub_bot_ok = bar.sub_bot_div >= cfg.sub_bot_thr
    if not sub_bot_ok:
        return False, ""

    if float(cfg.max_stop_dist_pct) > 0.0 and bar.close > 1e-12:
        sl_ref = bar.struct_low if bar.struct_low > 0 else bar.low
        stop_px = sl_ref * (1.0 - float(cfg.stop_buffer))
        stop_dist = (bar.close - stop_px) / bar.close
        if stop_dist > float(cfg.max_stop_dist_pct):
            return False, ""

    ec = cfg.entry_confirm
    if ec != "none":
        if ec == "bull_close":
            if not (bar.close > bar.open and (bar.prev_close <= 0.0 or bar.close > bar.prev_close)):
                return False, ""
        elif ec == "above_ma5":
            if not (bar.ma5 > 0.0 and bar.close > bar.ma5):
                return False, ""
        elif ec == "break_prev_high":
            if not (bar.prev_high > 0.0 and bar.close > bar.prev_high):
                return False, ""
        elif ec == "higher_low_bull":
            if not (
                bar.close > bar.open
                and (bar.prev_low <= 0.0 or bar.low > bar.prev_low)
                and (bar.prev_close <= 0.0 or bar.close > bar.prev_close)
            ):
                return False, ""
        else:
            raise ValueError(f"Unsupported entry_confirm: {ec}")

    if cfg.big_trend_def == "bi_up":
        big_up = bar.big_bi_dir > 0.0
    elif cfg.big_trend_def == "ma60":
        big_up = bool(bar.big_above_ma)
    elif cfg.big_trend_def == "bi_or_ma60":
        big_up = (bar.big_bi_dir > 0.0) or bool(bar.big_above_ma)
    else:
        raise ValueError(f"Unsupported big_trend_def: {cfg.big_trend_def}")

    b1_sub_ok = bar.sub_bot_div >= (float(cfg.b1_sub_bot_thr) if float(cfg.b1_sub_bot_thr) > 0.0 else float(cfg.sub_bot_thr))
    b1_top_ok = not (float(cfg.b1_block_big_top_thr) > 0.0 and bar.big_top_div >= float(cfg.b1_block_big_top_thr))
    b1_zd_ok = not (bool(cfg.b1_require_not_below_zd) and bool(bar.big_below_zd))
    b1_hit = big_up and b1_sub_ok and b1_top_ok and b1_zd_ok
    b2_hit = (bar.big_bot_div >= cfg.big_bot_thr) and sub_bot_ok

    if cfg.entry_mode == "B1_only":
        return (True, "B1") if b1_hit else (False, "")
    if cfg.entry_mode == "B2_only":
        return (True, "B2") if b2_hit else (False, "")
    if cfg.entry_mode == "B1_and_B2":
        if b2_hit:
            return True, "B2"
        if b1_hit:
            return True, "B1"
        return False, ""
    raise ValueError(f"Unsupported entry_mode: {cfg.entry_mode}")


def check_dual_exit_target_weight(bar: DualBar, cur_w: float, cfg: DualDivConfig) -> Optional[float]:
    """Return new target weight (`0.0` or `0.5`) if top-divergence exit triggers, else `None` (keep holding)."""
    if cur_w <= 1e-6:
        return None
    sub_top = bar.sub_top_div >= cfg.sub_top_thr
    big_top = bar.big_top_div >= cfg.big_top_thr

    if cfg.exit_mode == "sub_top":
        return 0.0 if sub_top else None
    if cfg.exit_mode == "big_top":
        return 0.0 if big_top else None
    if cfg.exit_mode == "staged_50_100":
        if big_top:
            return 0.0
        if sub_top and cur_w > 0.55:
            return 0.5
        return None
    if cfg.exit_mode == "both_top":
        both_hit = (bar.big_top_div >= cfg.both_big_top_thr) and sub_top
        return 0.0 if both_hit else None
    raise ValueError(f"Unsupported exit_mode: {cfg.exit_mode}")


def check_buy_point_falsified(
    bar: DualBar,
    *,
    entry_tag: str,
    entry_price: float,
    entry_struct_low: float,
    entry_atr: float,
    hold_days: float,
    cfg: DualDivConfig,
) -> Tuple[bool, str]:
    """Strictly causal buy-point falsification / hard stop check at bar close."""
    sm = cfg.stop_mode
    if sm == "none":
        return False, ""

    low_ref = entry_struct_low if entry_struct_low > 0 else entry_price
    eff_buf = float(cfg.b2_stop_buffer) if (entry_tag == "B2" and cfg.b2_stop_buffer is not None) else float(cfg.stop_buffer)
    low_break = (low_ref > 0) and (bar.close < low_ref * (1.0 - eff_buf))

    def _time_falsified() -> bool:
        if hold_days < float(cfg.max_hold_days):
            return False
        if cfg.time_stop_max_gain is not None and entry_price > 1e-12:
            unr = (bar.close / entry_price) - 1.0
            if unr > float(cfg.time_stop_max_gain):
                return False
        return True

    if sm == "struct_low":
        return (True, "STOP_STRUCT_LOW") if low_break else (False, "")
    if sm == "struct_low_or_big_flip":
        if low_break:
            return True, "STOP_STRUCT_LOW"
        if entry_tag == "B1" and bar.big_bi_dir < 0.0:
            return True, "STOP_BIG_FLIP"
        return False, ""
    if sm == "atr":
        if entry_atr > 0 and bar.close < (entry_price - float(cfg.atr_stop_mult) * entry_atr):
            return True, "STOP_ATR"
        return False, ""
    if sm == "time":
        if _time_falsified():
            return True, "STOP_TIME"
        return False, ""
    if sm == "struct_low_and_time":
        if low_break:
            return True, "STOP_STRUCT_LOW"
        if _time_falsified():
            return True, "STOP_TIME"
        return False, ""
    raise ValueError(f"Unsupported stop_mode: {sm}")


def update_and_check_trailing_take_profit(
    bar: DualBar,
    em: Dict[str, Any],
    cfg: DualDivConfig,
) -> Tuple[bool, str]:
    """Strictly causal trailing take-profit / profit-protection stop evaluated at bar close.

    Mutates `em["peak_close"]`, `em["trail_floor"]`, and `em["sub_top_seen"]` using only data `<= bar` close.
    """
    tm = cfg.trail_mode
    e_px = float(em.get("price", bar.close))
    prev_peak = float(em.get("peak_close", e_px))
    peak = max(prev_peak, float(bar.close))
    em["peak_close"] = peak

    if tm == "none" or e_px <= 1e-12:
        return False, ""

    mfe = (peak / e_px) - 1.0
    activated = mfe >= float(cfg.trail_activate_gain)

    if tm == "breakeven":
        if activated:
            floor = max(float(em.get("trail_floor", 0.0)), e_px)
            em["trail_floor"] = floor
            if bar.close < floor:
                return True, "TRAIL_BREAKEVEN"
        return False, ""

    if tm == "struct_ratchet":
        if activated:
            cur_low = bar.struct_low if bar.struct_low > 0 else bar.low
            # Ratchet floor monotonically upward using causal structural pullback lows
            prev_floor = float(em.get("trail_floor", float(em.get("struct_low", 0.0))))
            new_floor = max(prev_floor, cur_low * (1.0 - float(cfg.trail_buffer)))
            em["trail_floor"] = new_floor
            if bar.close < new_floor:
                return True, "TRAIL_STRUCT_LOW"
        return False, ""

    if tm == "chandelier":
        if activated and bar.atr20 > 0:
            prev_floor = float(em.get("trail_floor", 0.0))
            new_floor = max(prev_floor, peak - float(cfg.trail_atr_mult) * bar.atr20)
            em["trail_floor"] = new_floor
            if bar.close < new_floor:
                return True, "TRAIL_CHANDELIER"
        return False, ""

    if tm == "ma20":
        if activated and bar.ma20 > 0 and bar.close < bar.ma20:
            return True, "TRAIL_MA20"
        return False, ""

    if tm == "peak_dd":
        if activated and bar.close < peak * (1.0 - float(cfg.trail_dd_pct)):
            return True, "TRAIL_PEAK_DD"
        return False, ""

    if tm == "sub_top_ratchet":
        if bar.sub_top_div >= float(cfg.sub_top_thr):
            em["sub_top_seen"] = True
            cur_low = bar.struct_low if bar.struct_low > 0 else bar.low
            cand_floor = max(e_px, cur_low * (1.0 - float(cfg.trail_buffer)))
            em["trail_floor"] = max(float(em.get("trail_floor", 0.0)), cand_floor)
        elif em.get("sub_top_seen"):
            cur_low = bar.struct_low if bar.struct_low > 0 else bar.low
            em["trail_floor"] = max(float(em.get("trail_floor", 0.0)), cur_low * (1.0 - float(cfg.trail_buffer)))
        if em.get("sub_top_seen") and float(em.get("trail_floor", 0.0)) > 0 and bar.close < float(em["trail_floor"]):
            return True, "TRAIL_SUB_TOP_RATCHET"
        return False, ""

    raise ValueError(f"Unsupported trail_mode: {tm}")


def run_dual_level_single_asset_backtest(
    bars: Sequence[DualBar],
    cfg: DualDivConfig,
    *,
    safe_close_by_ts: Optional[Dict[str, float]] = None,
    start_idx: int = 0,
    bars_per_day: int = 1,
    compute_bootstrap: bool = True,
) -> Dict[str, Any]:
    """Strictly causal single-asset backtest (signal at bar `i` close -> execution at bar `i+1` open).

    If `safe_close_by_ts` is provided, idle weight `1 - w` earns `Bond_10Y` return (paying swap friction);
    otherwise idle cash earns 0%.
    """
    n = len(bars)
    if start_idx >= n - 2:
        return {"error": "insufficient_bars"}

    nav = 1.0
    cur_w = 0.0
    pending_w: Optional[float] = None
    pending_tag = ""
    pending_struct_low = 0.0
    pending_atr = 0.0
    hit0, tag0 = check_dual_entry(bars[start_idx], cfg)
    if hit0:
        pending_w = 1.0
        pending_tag = tag0
        pending_struct_low = bars[start_idx].struct_low if bars[start_idx].struct_low > 0 else bars[start_idx].low
        pending_atr = bars[start_idx].atr20
    entry_date: Optional[str] = None
    entry_nav_ref = 1.0
    entry_px_ref = 0.0
    entry_low_ref = 0.0
    entry_atr_ref = 0.0
    entry_bar_idx = -1
    entry_tag = ""

    nav_list = [1.0]
    date_list = [bars[start_idx].date]
    w_list = [0.0]
    trades: List[Dict[str, Any]] = []

    def _safe_px(idx: int) -> float:
        if safe_close_by_ts is None:
            return 1.0
        return float(safe_close_by_ts.get(bars[idx].ts, safe_close_by_ts.get(bars[idx].date, 1.0)))

    for i in range(start_idx + 1, n):
        b_prev, b_cur = bars[i - 1], bars[i]
        ra_gap = b_cur.open / max(b_prev.close, 1e-12) - 1.0
        if safe_close_by_ts is not None:
            # Approximate safe gap + intraday cleanly via close-to-close split (safe_open ~= prev_close)
            rs_tot = _safe_px(i) / max(_safe_px(i - 1), 1e-12) - 1.0
            rs_gap = 0.0
            rs_int = rs_tot
        else:
            rs_gap = 0.0
            rs_int = 0.0

        r_gap = cur_w * ra_gap + (1.0 - cur_w) * rs_gap
        nav_open = nav * (1.0 + r_gap)
        if abs(1.0 + r_gap) > 1e-12:
            cur_w = float(np.clip(cur_w * (1.0 + ra_gap) / (1.0 + r_gap), 0.0, 1.0))

        # Execute pending T+1 / next-bar open order
        if pending_w is not None:
            can_exec = True
            if pending_w < cur_w and cfg.enforce_t1 and entry_date is not None and b_cur.date <= entry_date:
                can_exec = False  # A-share T+1 lock: defer sell to next day
            if can_exec:
                dw = abs(pending_w - cur_w)
                if dw >= 0.05:
                    leg_mult = 2.0 if safe_close_by_ts is not None else 1.0
                    nav_open *= max(0.0, 1.0 - leg_mult * dw * cfg.one_way_cost)
                    if cur_w <= 1e-6 and pending_w > 0.0:
                        entry_date = b_cur.date
                        entry_nav_ref = nav_open
                        entry_px_ref = b_cur.open
                        entry_low_ref = pending_struct_low if pending_struct_low > 0 else b_cur.open
                        entry_atr_ref = pending_atr
                        entry_bar_idx = i
                        entry_tag = pending_tag
                    elif cur_w > 1e-6 and pending_w <= 1e-6:
                        tr_ret = nav_open / max(entry_nav_ref, 1e-12) - 1.0
                        trades.append(
                            {
                                "entry_ts": bars[entry_bar_idx].ts if entry_bar_idx >= 0 else b_cur.ts,
                                "exit_ts": b_cur.ts,
                                "entry_tag": entry_tag,
                                "exit_reason": pending_tag or "EXIT_TOP",
                                "hold_days": max(1.0, (i - entry_bar_idx) / float(max(1, bars_per_day))),
                                "net_return": float(tr_ret),
                            }
                        )
                        entry_date = None
                        entry_bar_idx = -1
                        entry_tag = ""
                    cur_w = pending_w
                pending_w = None
                pending_tag = ""

        ra_int = b_cur.close / max(b_cur.open, 1e-12) - 1.0
        r_int = cur_w * ra_int + (1.0 - cur_w) * rs_int
        nav = nav_open * (1.0 + r_int)
        if abs(1.0 + r_int) > 1e-12:
            cur_w = float(np.clip(cur_w * (1.0 + ra_int) / (1.0 + r_int), 0.0, 1.0))

        nav_list.append(nav)
        date_list.append(b_cur.date)
        w_list.append(cur_w)

        # Decide strictly at bar `i` close for next bar's open
        if i < n - 1 and pending_w is None:
            if cur_w <= 1e-6:
                hit, tag = check_dual_entry(b_cur, cfg)
                if hit:
                    pending_w = 1.0
                    pending_tag = tag
                    pending_struct_low = b_cur.struct_low if b_cur.struct_low > 0 else b_cur.low
                    pending_atr = b_cur.atr20
            else:
                h_days = (i - entry_bar_idx) / float(max(1, bars_per_day)) if entry_bar_idx >= 0 else 0.0
                falsified, stop_reason = check_buy_point_falsified(
                    b_cur,
                    entry_tag=entry_tag,
                    entry_price=entry_px_ref,
                    entry_struct_low=entry_low_ref,
                    entry_atr=entry_atr_ref,
                    hold_days=h_days,
                    cfg=cfg,
                )
                if falsified:
                    pending_w = 0.0
                    pending_tag = stop_reason
                else:
                    exit_w = check_dual_exit_target_weight(b_cur, cur_w, cfg)
                    if exit_w is not None and abs(exit_w - cur_w) >= 0.05:
                        pending_w = exit_w
                        pending_tag = "EXIT_TOP"

    # Close any open position at final close for trade statistics (does NOT alter NAV!)
    if cur_w > 1e-6 and entry_bar_idx >= 0:
        trades.append(
            {
                "entry_ts": bars[entry_bar_idx].ts,
                "exit_ts": bars[-1].ts,
                "entry_tag": entry_tag,
                "exit_reason": "OPEN_END",
                "hold_days": max(1.0, (n - 1 - entry_bar_idx) / float(max(1, bars_per_day))),
                "net_return": float(nav / max(entry_nav_ref, 1e-12) - 1.0),
            }
        )

    # Aggregate to daily NAV for consistent annualized Sharpe/MDD/Bootstrap
    day_nav_map: Dict[str, float] = {}
    for d, v in zip(date_list, nav_list):
        day_nav_map[d] = v
    u_days = sorted(day_nav_map.keys())
    day_nav = np.array([day_nav_map[d] for d in u_days], dtype=np.float64)
    day_rets = np.diff(day_nav) / day_nav[:-1]

    yrs = max(len(u_days) / 252.0, 1e-4)
    tot = float(day_nav[-1] - 1.0)
    ann = float((1.0 + tot) ** (1.0 / yrs) - 1.0) if tot > -1.0 else -1.0
    pk = np.maximum.accumulate(day_nav)
    mdd = float(np.min((day_nav - pk) / pk))
    sd = float(np.std(day_rets, ddof=1)) if len(day_rets) > 1 else 0.0
    sh = float((np.mean(day_rets) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    avg_w = float(np.mean(w_list))

    # Exact Same-Exposure Static Benchmark Acid Test
    a_day_map = {b.date: b.close for b in bars[start_idx:]}
    a_dn = np.array([a_day_map[d] for d in u_days], dtype=np.float64)
    a_dr = np.diff(a_dn) / a_dn[:-1]
    if safe_close_by_ts is not None:
        s_day_map = {b.date: float(safe_close_by_ts.get(b.ts, safe_close_by_ts.get(b.date, 1.0))) for b in bars[start_idx:]}
        s_dn = np.array([s_day_map[d] for d in u_days], dtype=np.float64)
        s_dr = np.diff(s_dn) / s_dn[:-1]
    else:
        s_dr = np.zeros_like(a_dr)
    st_dr = avg_w * a_dr + (1.0 - avg_w) * s_dr
    st_nav = np.concatenate([[1.0], np.cumprod(1.0 + st_dr)])
    st_ann = float(st_nav[-1] ** (1.0 / yrs) - 1.0)
    st_mdd = float(np.min(st_nav / np.maximum.accumulate(st_nav) - 1.0))
    st_sd = float(np.std(st_dr, ddof=1)) if len(st_dr) > 1 else 0.0
    st_sh = float((np.mean(st_dr) / st_sd) * math.sqrt(252.0)) if st_sd > 1e-12 else 0.0

    wins = [t["net_return"] for t in trades if t["net_return"] > 0]
    losses = [abs(t["net_return"]) for t in trades if t["net_return"] <= 0]
    wr = len(wins) / float(len(trades)) if trades else 0.0
    payoff = (float(np.mean(wins)) / max(float(np.mean(losses)), 1e-8)) if (wins and losses) else (float(np.mean(wins)) / 0.01 if wins else 0.0)
    avg_hold = float(np.mean([t["hold_days"] for t in trades])) if trades else 0.0
    exp_per_tr = float(np.mean([t["net_return"] for t in trades])) if trades else 0.0
    stop_cnt = sum(1 for t in trades if str(t.get("exit_reason", "")).startswith("STOP_"))

    bt = paired_block_bootstrap_risk_test(day_rets, st_dr, block_size=5, n_boot=1000) if (compute_bootstrap and len(day_rets) >= 20) else {}

    return {
        "dates": u_days,
        "daily_nav": day_nav,
        "daily_returns": day_rets,
        "static_daily_returns": st_dr,
        "ann_return": round(ann, 5),
        "max_drawdown": round(mdd, 5),
        "sharpe": round(sh, 3),
        "calmar": round(ann / max(abs(mdd), 1e-6), 3),
        "avg_exposure": round(avg_w, 4),
        "n_trades": len(trades),
        "n_stops": stop_cnt,
        "win_rate": round(wr, 4),
        "payoff_ratio": round(payoff, 2),
        "avg_hold_days": round(avg_hold, 1),
        "avg_trade_ret": round(exp_per_tr, 5),
        "static_ann": round(st_ann, 5),
        "static_mdd": round(st_mdd, 5),
        "static_sharpe": round(st_sh, 3),
        "diff_ann_vs_static": round(ann - st_ann, 5),
        "diff_mdd_vs_static": round(mdd - st_mdd, 5),
        "diff_sh_vs_static": round(sh - st_sh, 3),
        "p_sh_gt_static": bt.get("prob_beat_sharpe"),
        "trades": trades,
    }


def run_dual_level_portfolio_rotation(
    bars_by_code: Dict[str, List[DualBar]],
    cfg: DualDivConfig,
    *,
    max_positions: int = 3,
    safe_close_by_ts: Optional[Dict[str, float]] = None,
    start_ts: Optional[str] = None,
    bars_per_day: int = 1,
) -> Dict[str, Any]:
    """Cross-sectional Top-K portfolio across 26 sectors: enter strongest B1/B2 triggers, exit on top divergence!

    Strict causality:
      - At bar `i` close, check exits for held sectors (top divergence) and new B1/B2 entries for free slots.
      - Rank new candidates by `sub_bot_div + 0.5 * big_bot_div` (pure structural conviction).
      - Execute all sells & buys strictly at bar `i+1` open; unfilled slots earn `0%` cash (or `Bond_10Y` if provided).
    """
    bmap = {c: {b.ts: b for b in bl} for c, bl in bars_by_code.items()}
    all_ts = sorted({b.ts for bl in bars_by_code.values() for b in bl})
    if start_ts:
        all_ts = [t for t in all_ts if t >= start_ts]
    if len(all_ts) < 5:
        return {"error": "insufficient_ts"}

    slot_w = 1.0 / float(max(1, max_positions))
    holdings: Dict[str, float] = {}  # code -> target/current weight
    entry_date: Dict[str, str] = {}
    entry_meta: Dict[str, Dict[str, Any]] = {}  # code -> {tag, price, struct_low, atr, bar_idx}
    cooldown_until: Dict[str, int] = {}  # code -> earliest bar index allowed to re-enter after falsification stop
    stopped_bi_id: Dict[str, int] = {}  # code -> sub_down_bi_id at time of falsification stop (for reentry_mode="new_bi")
    need_reset: Dict[str, bool] = {}  # code -> True after stop until div_reset or bi_flip_reset clears it
    pending_target: Optional[Dict[str, float]] = None
    pending_meta: Dict[str, Dict[str, Any]] = {}

    # Check initial bar `all_ts[0]` close for entries on `all_ts[1]` open
    init_cands = []
    for c, bm in bmap.items():
        bc0 = bm.get(all_ts[0])
        if bc0 is None:
            continue
        hit0, tag0 = check_dual_entry(bc0, cfg)
        if hit0:
            init_cands.append((bc0.sub_bot_div + 0.5 * bc0.big_bot_div + (0.15 if tag0 == "B2" else 0.0), c, tag0, bc0))
    if init_cands:
        init_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
        pending_target = {}
        for _sc, c, tag0, bc0 in init_cands[:max_positions]:
            pending_target[c] = slot_w
            pending_meta[c] = {
                "tag": tag0,
                "struct_low": bc0.struct_low if bc0.struct_low > 0 else bc0.low,
                "atr": bc0.atr20,
            }

    nav = 1.0
    nav_list = [1.0]
    date_list = [all_ts[0][:10]]
    exp_list = [0.0]
    n_trades = 0
    n_stops = 0
    n_trails = 0
    trade_events: List[Dict[str, Any]] = []
    pending_reasons: Dict[str, str] = {}
    if pending_target:
        for c_init in pending_target:
            pm0 = pending_meta.get(c_init, {})
            sl0 = float(pm0.get("struct_low", 0.0)) * (1.0 - float(cfg.stop_buffer))
            pending_reasons[c_init] = f"[{pm0.get('tag', 'B1')}] 双级别底背离买入 (止损 {sl0:.2f})"

    _reason_zh = {
        "STOP_STRUCT_LOW": "跌破结构低点·买点证伪止损",
        "STOP_BIG_FLIP": "周线向下笔·买点证伪止损",
        "STOP_ATR": "跌破ATR止损线",
        "STOP_TIME": f"持仓满{int(cfg.max_hold_days)}日时间证伪离场",
        "TRAIL_SUB_TOP_RATCHET": "日顶背离锁底追踪止盈",
        "TRAIL_BREAKEVEN": "浮盈保本止损离场",
        "TRAIL_STRUCT_LOW": "结构低点抬升追踪止盈",
        "TRAIL_CHANDELIER": "吊灯ATR追踪止盈",
        "TRAIL_MA20": "盈利后跌破MA20追踪止盈",
        "TRAIL_PEAK_DD": "高点回撤追踪止盈",
        "EXIT_TOP_DIV": "周线顶背离清仓止盈" if cfg.exit_mode in ("big_top", "staged_50_100") else "顶背离清仓止盈",
        "TRIM_50_SUB_TOP": "日线顶背离锁利减半仓",
    }

    for i in range(1, len(all_ts)):
        t_prev, t_cur = all_ts[i - 1], all_ts[i]
        d_cur = t_cur[:10]

        # 1. Close(i-1) -> Open(i)
        tot_w = sum(holdings.values())
        idle_w = max(0.0, 1.0 - tot_w)
        r_gap = 0.0
        indiv_gap: Dict[str, float] = {}
        for c, w in holdings.items():
            bp = bmap[c].get(t_prev)
            bc = bmap[c].get(t_cur)
            rg = (bc.open / max(bp.close, 1e-12) - 1.0) if (bp and bc) else 0.0
            indiv_gap[c] = rg
            r_gap += w * rg
        nav_open = nav * (1.0 + r_gap)
        if abs(1.0 + r_gap) > 1e-12:
            holdings = {c: w * (1.0 + indiv_gap[c]) / (1.0 + r_gap) for c, w in holdings.items()}

        # 2. Execute pending rebalance at Open(i)
        if pending_target is not None:
            eff_tgt: Dict[str, float] = {}
            all_c = set(holdings.keys()) | set(pending_target.keys())
            turnover = 0.0
            for c in all_c:
                cw = holdings.get(c, 0.0)
                tw = pending_target.get(c, 0.0)
                if tw < cw and cfg.enforce_t1 and entry_date.get(c, "") >= d_cur:
                    tw = cw  # T+1 lock
                if abs(tw - cw) >= 0.02:
                    turnover += abs(tw - cw)
                    n_trades += 1
                    bc_now = bmap[c].get(t_cur)
                    exec_px = float(bc_now.open) if bc_now else 0.0
                    side_str = "buy" if tw > cw else "sell"
                    reason_str = pending_reasons.get(c, "双级别信号调仓")
                    ep_ref = float((entry_meta.get(c) or {}).get("price", 0.0))
                    realized_ret: Optional[float] = None
                    if side_str == "sell" and ep_ref > 1e-12 and exec_px > 0:
                        realized_ret = (exec_px / ep_ref) - 1.0
                        reason_str = f"{reason_str} (开盘成交 {exec_px:.2f} / 成本 {ep_ref:.2f} / 盈亏 {realized_ret:+.1%})"
                    elif side_str == "buy" and exec_px > 0:
                        reason_str = f"{reason_str} (开盘成交 {exec_px:.2f})"
                    trade_events.append(
                        {
                            "signal_date": t_prev[:10],
                            "exec_date": d_cur,
                            "code": c,
                            "side": side_str,
                            "prev_weight": round(float(cw), 4),
                            "target_weight": round(float(tw), 4),
                            "delta_weight": round(float(tw - cw), 4),
                            "exec_price": round(exec_px, 4),
                            "entry_price": round(ep_ref, 4) if side_str == "sell" else round(exec_px, 4),
                            "realized_return": round(float(realized_ret), 5) if realized_ret is not None else None,
                            "reason": reason_str,
                        }
                    )
                    if cw <= 1e-6 and tw > 0.0:
                        entry_date[c] = d_cur
                        pm = pending_meta.get(c, {})
                        entry_meta[c] = {
                            "tag": pm.get("tag", "B1"),
                            "price": exec_px,
                            "struct_low": pm.get("struct_low", exec_px),
                            "atr": pm.get("atr", 0.0),
                            "bar_idx": i,
                            "peak_close": exec_px,
                            "trail_floor": 0.0,
                            "sub_top_seen": False,
                        }
                    elif tw <= 1e-6:
                        entry_date.pop(c, None)
                        entry_meta.pop(c, None)
                if tw > 1e-6:
                    eff_tgt[c] = tw
            if turnover > 0.0:
                leg_mult = 2.0 if safe_close_by_ts is not None else 1.0
                nav_open *= max(0.0, 1.0 - leg_mult * turnover * cfg.one_way_cost)
            holdings = eff_tgt
            pending_target = None
            pending_meta = {}
            pending_reasons = {}

        # 3. Open(i) -> Close(i)
        tot_w = sum(holdings.values())
        idle_w = max(0.0, 1.0 - tot_w)
        r_int = 0.0
        indiv_int: Dict[str, float] = {}
        for c, w in holdings.items():
            bc = bmap[c].get(t_cur)
            ri = (bc.close / max(bc.open, 1e-12) - 1.0) if bc else 0.0
            indiv_int[c] = ri
            r_int += w * ri
        if safe_close_by_ts is not None and idle_w > 1e-6:
            sp0 = float(safe_close_by_ts.get(t_prev, safe_close_by_ts.get(t_prev[:10], 1.0)))
            sp1 = float(safe_close_by_ts.get(t_cur, safe_close_by_ts.get(d_cur, 1.0)))
            r_int += idle_w * (sp1 / max(sp0, 1e-12) - 1.0)
        nav = nav_open * (1.0 + r_int)
        if abs(1.0 + r_int) > 1e-12:
            holdings = {c: w * (1.0 + indiv_int[c]) / (1.0 + r_int) for c, w in holdings.items()}

        nav_list.append(nav)
        date_list.append(d_cur)
        exp_list.append(sum(holdings.values()))

        # 4. Decide at bar `i` close
        if i < len(all_ts) - 1:
            next_tgt: Dict[str, float] = {}
            next_reasons: Dict[str, str] = {}
            changed = False
            hhmm_cur = t_cur[11:16] if len(t_cur) >= 16 else ""
            force_eod_flat = bool(cfg.flat_eod_hhmm and hhmm_cur >= cfg.flat_eod_hhmm)
            for c, w in holdings.items():
                if force_eod_flat:
                    changed = True
                    next_reasons[c] = f"日内{cfg.flat_eod_hhmm}强平(零隔夜跳空)"
                    continue
                bc = bmap[c].get(t_cur)
                if bc is None:
                    next_tgt[c] = w
                    continue
                em = entry_meta.get(c, {})
                h_days = (i - int(em.get("bar_idx", i))) / float(max(1, bars_per_day))
                falsified, sr_code = check_buy_point_falsified(
                    bc,
                    entry_tag=str(em.get("tag", "B1")),
                    entry_price=float(em.get("price", bc.close)),
                    entry_struct_low=float(em.get("struct_low", bc.low)),
                    entry_atr=float(em.get("atr", 0.0)),
                    hold_days=h_days,
                    cfg=cfg,
                )
                if falsified:
                    changed = True
                    n_stops += 1
                    if int(cfg.stop_cooldown_days) > 0:
                        cooldown_until[c] = i + int(cfg.stop_cooldown_days) * max(1, bars_per_day)
                    if cfg.reentry_mode == "new_bi":
                        stopped_bi_id[c] = int(bc.sub_down_bi_id)
                    elif cfg.reentry_mode in ("div_reset", "bi_flip_reset"):
                        need_reset[c] = True
                    next_reasons[c] = _reason_zh.get(sr_code, sr_code)
                    continue
                trailed, tr_code = update_and_check_trailing_take_profit(bc, em, cfg)
                if trailed:
                    changed = True
                    n_trails += 1
                    tf_px = float(em.get("trail_floor", 0.0))
                    base_r = _reason_zh.get(tr_code, tr_code)
                    next_reasons[c] = f"{base_r} (触发锁底线 {tf_px:.2f})" if tf_px > 0 else base_r
                    continue
                ew = check_dual_exit_target_weight(bc, 1.0 if w > 0.6 * slot_w else 0.5, cfg)
                if ew is None:
                    next_tgt[c] = w
                elif ew <= 1e-6:
                    changed = True
                    next_reasons[c] = _reason_zh["EXIT_TOP_DIV"]
                else:
                    next_tgt[c] = slot_w * ew
                    changed = True
                    next_reasons[c] = _reason_zh["TRIM_50_SUB_TOP"]

            # Update structural reset flags for symbols stopped earlier
            if cfg.reentry_mode in ("div_reset", "bi_flip_reset") and need_reset:
                for rc in list(need_reset.keys()):
                    if not need_reset.get(rc):
                        continue
                    rbc = bmap[rc].get(t_cur)
                    if rbc is None:
                        continue
                    if cfg.reentry_mode == "div_reset" and rbc.sub_bot_div < 0.20:
                        need_reset[rc] = False
                    elif cfg.reentry_mode == "bi_flip_reset" and rbc.sub_bi_dir > 0.0:
                        need_reset[rc] = False

            free_slots = 0 if force_eod_flat else max(0, max_positions - len(next_tgt))
            new_meta: Dict[str, Dict[str, Any]] = {}
            if free_slots > 0:
                cands = []
                for c, bm in bmap.items():
                    if c in next_tgt or c in holdings:
                        continue
                    if i < cooldown_until.get(c, -1):
                        continue
                    bc = bm.get(t_cur)
                    if bc is None:
                        continue
                    if cfg.reentry_mode == "new_bi" and c in stopped_bi_id:
                        if int(bc.sub_down_bi_id) <= int(stopped_bi_id[c]):
                            continue
                    if cfg.reentry_mode in ("div_reset", "bi_flip_reset") and need_reset.get(c, False):
                        continue
                    hit, tag = check_dual_entry(bc, cfg)
                    if hit:
                        score = bc.sub_bot_div + 0.5 * bc.big_bot_div + (0.15 if tag == "B2" else 0.0)
                        cands.append((score, c, tag, bc))
                cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
                picked = cands[:free_slots]
                if picked:
                    avail_w = max(0.0, 1.0 - sum(next_tgt.values()))
                    each_w = min(slot_w, avail_w / float(len(picked)))
                    if each_w >= 0.02:
                        for _sc, c, tag, bc in picked:
                            next_tgt[c] = each_w
                            sl_val = bc.struct_low if bc.struct_low > 0 else bc.low
                            new_meta[c] = {
                                "tag": tag,
                                "struct_low": sl_val,
                                "atr": bc.atr20,
                            }
                            stop_px = sl_val * (1.0 - float(cfg.stop_buffer))
                            tag_desc = "周+日大底共振买入" if tag == "B2" else "周向上笔+日底背离买入"
                            next_reasons[c] = f"[{tag}] {tag_desc} (结构止损 {stop_px:.2f})"
                            changed = True

            if changed:
                pending_target = next_tgt
                pending_meta = new_meta
                pending_reasons = next_reasons

    day_nav_map: Dict[str, float] = {}
    for d, v in zip(date_list, nav_list):
        day_nav_map[d] = v
    u_days = sorted(day_nav_map.keys())
    day_nav = np.array([day_nav_map[d] for d in u_days], dtype=np.float64)
    day_rets = np.diff(day_nav) / day_nav[:-1]
    yrs = max(len(u_days) / 252.0, 1e-4)
    ann = float(day_nav[-1] ** (1.0 / yrs) - 1.0)
    mdd = float(np.min(day_nav / np.maximum.accumulate(day_nav) - 1.0))
    sh = float((np.mean(day_rets) / max(np.std(day_rets, ddof=1), 1e-12)) * math.sqrt(252.0)) if len(day_rets) > 1 else 0.0
    avg_exp = float(np.mean(exp_list))

    # Same-exposure Equal-Weight 26-sector static benchmark
    ew_by_d: Dict[str, List[float]] = {}
    for c, bl in bars_by_code.items():
        d_cl = {b.date: b.close for b in bl}
        if u_days[0] in d_cl and d_cl[u_days[0]] > 0:
            b0 = d_cl[u_days[0]]
            for d in u_days:
                if d in d_cl:
                    ew_by_d.setdefault(d, []).append(d_cl[d] / b0)
    ew_nav = np.array([float(np.mean(ew_by_d[d])) for d in u_days], dtype=np.float64)
    ew_r = np.diff(ew_nav) / ew_nav[:-1]
    if safe_close_by_ts is not None:
        s_dn = np.array([float(safe_close_by_ts.get(d, 1.0)) for d in u_days], dtype=np.float64)
        s_dr = np.diff(s_dn) / s_dn[:-1]
    else:
        s_dr = np.zeros_like(ew_r)
    st_r = avg_exp * ew_r + (1.0 - avg_exp) * s_dr
    st_nav = np.concatenate([[1.0], np.cumprod(1.0 + st_r)])
    st_ann = float(st_nav[-1] ** (1.0 / yrs) - 1.0)
    st_mdd = float(np.min(st_nav / np.maximum.accumulate(st_nav) - 1.0))
    st_sh = float((np.mean(st_r) / max(np.std(st_r, ddof=1), 1e-12)) * math.sqrt(252.0)) if len(st_r) > 1 else 0.0
    bt = paired_block_bootstrap_risk_test(day_rets, st_r, block_size=5, n_boot=1000) if len(day_rets) >= 20 else {}

    mid = len(day_rets) // 2
    h1_sh = float((np.mean(day_rets[:mid]) / max(np.std(day_rets[:mid], ddof=1), 1e-12)) * math.sqrt(252.0)) if mid >= 5 else 0.0
    h2_sh = float((np.mean(day_rets[mid:]) / max(np.std(day_rets[mid:], ddof=1), 1e-12)) * math.sqrt(252.0)) if len(day_rets) - mid >= 5 else 0.0

    # Snapshot live positions + next-open signals as of final bar `all_ts[-1]` close (strictly causal)
    t_last = all_ts[-1]
    last_idx = len(all_ts) - 1
    latest_positions: List[Dict[str, Any]] = []
    next_kept_cnt = 0
    next_kept_w = 0.0
    for c, w in sorted(holdings.items(), key=lambda kv: kv[1], reverse=True):
        if w <= 1e-5:
            continue
        bc = bmap[c].get(t_last)
        em = entry_meta.get(c, {})
        h_days = (last_idx - int(em.get("bar_idx", last_idx))) / float(max(1, bars_per_day))
        e_low = float(em.get("struct_low", bc.low if bc else 0.0))
        e_px = float(em.get("price", bc.close if bc else 0.0))
        e_atr = float(em.get("atr", 0.0))
        stop_px = round(e_low * (1.0 - float(cfg.stop_buffer)), 4) if e_low > 0 else 0.0
        next_act = "HOLD"
        if bc is not None:
            falsified, sr = check_buy_point_falsified(
                bc,
                entry_tag=str(em.get("tag", "B1")),
                entry_price=e_px,
                entry_struct_low=e_low,
                entry_atr=e_atr,
                hold_days=h_days,
                cfg=cfg,
            )
            if falsified:
                next_act = sr
            else:
                trailed, tr_r = update_and_check_trailing_take_profit(bc, em, cfg)
                if trailed:
                    next_act = tr_r
                else:
                    ew = check_dual_exit_target_weight(bc, 1.0 if w > 0.6 * slot_w else 0.5, cfg)
                    if ew is not None and ew <= 1e-6:
                        next_act = "EXIT_TOP_DIV"
                    elif ew is not None:
                        next_act = "TRIM_50_SUB_TOP"
                        next_kept_cnt += 1
                        next_kept_w += slot_w * ew
                    else:
                        next_kept_cnt += 1
                        next_kept_w += w
                tf = float(em.get("trail_floor", 0.0))
                if tf > stop_px:
                    stop_px = round(tf, 4)
        else:
            next_kept_cnt += 1
            next_kept_w += w

        latest_positions.append(
            {
                "code": c,
                "weight": round(float(w), 4),
                "entry_tag": str(em.get("tag", "B1")),
                "entry_date": str(entry_date.get(c, "")),
                "entry_price": round(e_px, 4),
                "stop_price": stop_px,
                "close": round(float(bc.close), 4) if bc else 0.0,
                "hold_days": int(round(h_days)),
                "sub_top_div": round(float(bc.sub_top_div), 3) if bc else 0.0,
                "big_top_div": round(float(bc.big_top_div), 3) if bc else 0.0,
                "stage": "50%" if w <= 0.6 * slot_w else "100%",
                "next_action": next_act,
            }
        )

    latest_new_entries: List[Dict[str, Any]] = []
    free_last = max(0, max_positions - next_kept_cnt)
    if free_last > 0:
        cands_last = []
        for c, bm in bmap.items():
            if c in holdings:
                continue
            if last_idx < cooldown_until.get(c, -1):
                continue
            bc = bm.get(t_last)
            if bc is None:
                continue
            if cfg.reentry_mode == "new_bi" and c in stopped_bi_id:
                if int(bc.sub_down_bi_id) <= int(stopped_bi_id[c]):
                    continue
            if cfg.reentry_mode in ("div_reset", "bi_flip_reset") and need_reset.get(c, False):
                continue
            hit, tag = check_dual_entry(bc, cfg)
            if hit:
                sc = bc.sub_bot_div + 0.5 * bc.big_bot_div + (0.15 if tag == "B2" else 0.0)
                cands_last.append((sc, c, tag, bc))
        cands_last.sort(key=lambda x: (x[0], x[1]), reverse=True)
        picked_last = cands_last[:free_last]
        if picked_last:
            avail_w_last = max(0.0, 1.0 - next_kept_w)
            each_w_last = min(slot_w, avail_w_last / float(len(picked_last)))
            if each_w_last >= 0.02:
                for _sc, c, tag, bc in picked_last:
                    sl = bc.struct_low if bc.struct_low > 0 else bc.low
                    latest_new_entries.append(
                        {
                            "code": c,
                            "entry_tag": tag,
                            "target_weight": round(float(each_w_last), 4),
                            "close": round(float(bc.close), 4),
                            "stop_price": round(float(sl * (1.0 - float(cfg.stop_buffer))), 4),
                            "sub_bot_div": round(float(bc.sub_bot_div), 3),
                            "big_bot_div": round(float(bc.big_bot_div), 3),
                        }
                    )

    return {
        "dates": u_days,
        "daily_nav": day_nav,
        "daily_returns": day_rets,
        "ann_return": round(ann, 5),
        "max_drawdown": round(mdd, 5),
        "sharpe": round(sh, 3),
        "calmar": round(ann / max(abs(mdd), 1e-6), 3),
        "avg_exposure": round(avg_exp, 4),
        "n_trades": n_trades,
        "n_stops": n_stops,
        "n_trails": n_trails,
        "h1_sharpe": round(h1_sh, 3),
        "h2_sharpe": round(h2_sh, 3),
        "static_ann": round(st_ann, 5),
        "static_mdd": round(st_mdd, 5),
        "static_sharpe": round(st_sh, 3),
        "diff_ann_vs_static": round(ann - st_ann, 5),
        "diff_mdd_vs_static": round(mdd - st_mdd, 5),
        "diff_sh_vs_static": round(sh - st_sh, 3),
        "p_sh_gt_static": bt.get("prob_beat_sharpe"),
        "latest_date": t_last[:10],
        "latest_positions": latest_positions,
        "latest_new_entries": latest_new_entries,
        "latest_idle_weight": round(max(0.0, 1.0 - sum(holdings.values())), 4),
        "trade_events": trade_events,
    }
