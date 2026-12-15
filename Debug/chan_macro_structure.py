"""Higher-Timeframe Causal Chan Structure Engine (Daily Segment + Weekly Bi/ZS + Continuous Divergence)
and Asymmetric Structural-Stop / Trailing-ZhongShu Backtester (Directions 1 + 2).

Zero Look-Ahead Guarantee:
  - Daily `CKLine_List(KL_TYPE.K_DAY)` is fed strictly one bar at a time (`0..T`).
  - Weekly `CKLine_List(KL_TYPE.K_WEEK)` ONLY receives a completed ISO week bar AFTER that week
    finishes (on the first day of the next week, or on the exact last bar when next bar's ISO week
    changes) —Wait: to avoid peeking at `bars[T+1]` to know whether `T` is Friday/holiday-end-of-week,
    we commit the previous ISO week strictly when the ISO week key `(iso_year, iso_week)` changes on
    bar `T` (so on Monday `T`, the prior Friday's completed week enters `wk_kl_list`, 100% causal with
    zero peek at `T+1`!), while evaluating day `T`'s live `close` against the committed Weekly `ZG_W/ZD_W`!
  - Continuous divergence degree in `[0.0, 1.0]` measures exact MACD area/peak shrinkage across
    consecutive same-direction Weekly Bi's or Daily multi-ZS trends (`zs_cnt >= 2`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ChanConfig import CChanConfig
from Common.CEnum import BSP_TYPE, DATA_FIELD, KL_TYPE, MACD_ALGO
from Common.CTime import CTime
from Debug.etf_rotation import DailyBar, compute_sma
from KLine.KLine_List import CKLine_List
from KLine.KLine_Unit import CKLine_Unit


def _iso_week_key(date_str: str) -> Tuple[int, int]:
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    iso = dt.isocalendar()
    return int(iso[0]), int(iso[1])


def _bi_divergence_degree(curr_bi, prev_bi, *, is_top: bool) -> float:
    """Continuous divergence degree in `[0.0, 1.0]`: `1 - min(curr_area/prev_area, curr_peak/prev_peak)`.

    Returns 0.0 if price did not make a new extreme (higher high for top, lower low for bottom)
    or if MACD force expanded instead of shrinking.
    """
    if is_top:
        if curr_bi._high() <= prev_bi._high():
            return 0.0
    else:
        if curr_bi._low() >= prev_bi._low():
            return 0.0
    try:
        c_area = float(curr_bi.cal_macd_metric(MACD_ALGO.AREA, is_reverse=False))
        p_area = float(prev_bi.cal_macd_metric(MACD_ALGO.AREA, is_reverse=False))
        c_peak = float(curr_bi.cal_macd_metric(MACD_ALGO.PEAK, is_reverse=False))
        p_peak = float(prev_bi.cal_macd_metric(MACD_ALGO.PEAK, is_reverse=False))
    except Exception:
        return 0.0
    ratios = []
    if p_area > 1e-8 and c_area >= 0.0:
        ratios.append(c_area / p_area)
    if p_peak > 1e-8 and c_peak >= 0.0:
        ratios.append(c_peak / p_peak)
    if not ratios:
        return 0.0
    best_ratio = min(ratios)
    return float(max(0.0, min(1.0, 1.0 - best_ratio)))


def compute_causal_weekly_and_dayseg_signals(bars: Sequence[DailyBar]) -> Dict[str, Dict[str, float]]:
    """Replay both `K_DAY` (Segments + SegZS + Double-ZS) and `K_WEEK` (Weekly Bi/ZS/BSP/Divergence) strictly causally.

    STRICT ZERO LOOK-AHEAD:
      - Never inspects `bars[idx + 1]`!
      - Weekly bars are committed strictly when `(iso_year, iso_week)` advances on bar `idx`, meaning
        all weekly structure available at day `idx` close uses ONLY completed prior weeks (`< current week`).
      - Daily `b.close` is compared live against both Weekly `ZG_W/ZD_W` and Daily Segment `ZG_seg/ZD_seg`.
    """
    day_conf = CChanConfig(
        {
            "bi_strict": True,
            "trigger_step": False,
            "bs_type": "1,1p,2,2s,3a,3b",
            "divergence_rate": 0.9,
            "min_zs_cnt": 1,
        }
    )
    wk_conf = CChanConfig(
        {
            "bi_strict": True,
            "trigger_step": False,
            "bs_type": "1,1p,2,2s,3a,3b",
            "divergence_rate": 0.9,
            "min_zs_cnt": 1,
        }
    )
    day_kl = CKLine_List(KL_TYPE.K_DAY, conf=day_conf)
    wk_kl = CKLine_List(KL_TYPE.K_WEEK, conf=wk_conf)

    # Incremental weekly bar accumulator
    cur_wk_key: Optional[Tuple[int, int]] = None
    cur_wk_bar: Optional[Dict[str, Any]] = None
    wk_idx = 0

    # Cached latest weekly structural snapshot (updated only when a completed week commits)
    wk_state: Dict[str, float] = {
        "wk_bi_dir": 0.0,
        "wk_zs_high": math.nan,
        "wk_zs_low": math.nan,
        "wk_zs_cnt": 0.0,
        "wk_last_low": math.nan,
        "wk_last_high": math.nan,
        "wk_buy1": 0.0,
        "wk_buy2": 0.0,
        "wk_buy3": 0.0,
        "wk_sell_any": 0.0,
        "wk_bot_div_deg": 0.0,
        "wk_top_div_deg": 0.0,
    }

    out: Dict[str, Dict[str, float]] = {}

    for idx, b in enumerate(bars):
        # 1. Strictly causal weekly commit when ISO week rolls forward (NO peek at idx+1!)
        wkey = _iso_week_key(b.date)
        if cur_wk_key is None:
            cur_wk_key = wkey
            cur_wk_bar = {
                "date": b.date,
                "open": b.open,
                "high": b.high,
                "low": b.low,
                "close": b.close,
                "volume": b.volume,
            }
        elif wkey != cur_wk_key:
            # Previous ISO week is now 100% completed -> commit into `wk_kl`!
            yr, mo, dy = (int(p) for p in cur_wk_bar["date"].split("-"))
            w_klu = CKLine_Unit(
                {
                    DATA_FIELD.FIELD_TIME: CTime(yr, mo, dy, 0, 0),
                    DATA_FIELD.FIELD_OPEN: cur_wk_bar["open"],
                    DATA_FIELD.FIELD_HIGH: cur_wk_bar["high"],
                    DATA_FIELD.FIELD_LOW: cur_wk_bar["low"],
                    DATA_FIELD.FIELD_CLOSE: cur_wk_bar["close"],
                    DATA_FIELD.FIELD_VOLUME: cur_wk_bar["volume"],
                }
            )
            w_klu.set_idx(wk_idx)
            wk_kl.add_single_klu(w_klu)
            if wk_idx >= 10:
                wk_kl.cal_seg_and_zs()

            # Update cached weekly structure
            w_bi_dir = 0.0
            for bi in reversed(wk_kl.bi_list):
                if bi.is_sure:
                    w_bi_dir = 1.0 if bi.is_up() else -1.0
                    break
            w_zs_lst = getattr(wk_kl.zs_list, "zs_lst", [])
            w_zs_high = float(w_zs_lst[-1].high) if w_zs_lst else math.nan
            w_zs_low = float(w_zs_lst[-1].low) if w_zs_lst else math.nan
            w_zs_cnt = 0.0
            if wk_kl.seg_list:
                w_zs_cnt = float(len(getattr(wk_kl.seg_list[-1], "zs_lst", []) or []))

            # Recent weekly swing low/high
            down_wbis = [bi for bi in wk_kl.bi_list if bi.is_down()]
            up_wbis = [bi for bi in wk_kl.bi_list if bi.is_up()]
            w_last_low = float(down_wbis[-1]._low()) if down_wbis else math.nan
            w_last_high = float(up_wbis[-1]._high()) if up_wbis else math.nan

            # Continuous weekly bottom/top divergence degree (fresh within 3 weekly bars!)
            w_bot_div = 0.0
            if len(down_wbis) >= 2 and (wk_idx - int(down_wbis[-1].get_end_klu().idx)) <= 3:
                w_bot_div = _bi_divergence_degree(down_wbis[-1], down_wbis[-2], is_top=False)
            w_top_div = 0.0
            if len(up_wbis) >= 2 and (wk_idx - int(up_wbis[-1].get_end_klu().idx)) <= 3:
                w_top_div = _bi_divergence_degree(up_wbis[-1], up_wbis[-2], is_top=True)

            # Weekly BSP within 4 weekly bars
            w_b1 = w_b2 = w_b3 = w_sell = 0.0
            w_bsps = wk_kl.bs_point_lst.getSortedBspList()
            if w_bsps:
                lb = w_bsps[-1]
                wage = wk_idx - int(lb.klu.idx)
                btypes = set(lb.type or [])
                if 0 <= wage <= 4:
                    if lb.is_buy:
                        if btypes & {BSP_TYPE.T1, BSP_TYPE.T1P}:
                            w_b1 = 1.0
                        if btypes & {BSP_TYPE.T2, BSP_TYPE.T2S}:
                            w_b2 = 1.0
                        if btypes & {BSP_TYPE.T3A, BSP_TYPE.T3B}:
                            w_b3 = 1.0
                    else:
                        w_sell = 1.0

            wk_state = {
                "wk_bi_dir": w_bi_dir,
                "wk_zs_high": w_zs_high,
                "wk_zs_low": w_zs_low,
                "wk_zs_cnt": w_zs_cnt,
                "wk_last_low": w_last_low,
                "wk_last_high": w_last_high,
                "wk_buy1": w_b1,
                "wk_buy2": w_b2,
                "wk_buy3": w_b3,
                "wk_sell_any": w_sell,
                "wk_bot_div_deg": w_bot_div,
                "wk_top_div_deg": w_top_div,
            }
            wk_idx += 1
            cur_wk_key = wkey
            cur_wk_bar = {
                "date": b.date,
                "open": b.open,
                "high": b.high,
                "low": b.low,
                "close": b.close,
                "volume": b.volume,
            }
        else:
            # Update in-progress current week bar
            cur_wk_bar["date"] = b.date
            cur_wk_bar["high"] = max(cur_wk_bar["high"], b.high)
            cur_wk_bar["low"] = min(cur_wk_bar["low"], b.low)
            cur_wk_bar["close"] = b.close
            cur_wk_bar["volume"] += b.volume

        # 2. Strictly causal daily update (Daily Segments + Segment ZS + Double-ZS Trend Divergence!)
        yr, mo, dy = (int(p) for p in b.date.split("-"))
        d_klu = CKLine_Unit(
            {
                DATA_FIELD.FIELD_TIME: CTime(yr, mo, dy, 0, 0),
                DATA_FIELD.FIELD_OPEN: b.open,
                DATA_FIELD.FIELD_HIGH: b.high,
                DATA_FIELD.FIELD_LOW: b.low,
                DATA_FIELD.FIELD_CLOSE: b.close,
                DATA_FIELD.FIELD_VOLUME: b.volume,
            }
        )
        d_klu.set_idx(idx)
        day_kl.add_single_klu(d_klu)
        if idx >= 10:
            day_kl.cal_seg_and_zs()

        # Daily Bi direction (latest confirmed daily bi)
        day_bi_dir = 0.0
        for bi in reversed(day_kl.bi_list):
            if bi.is_sure:
                day_bi_dir = 1.0 if bi.is_up() else -1.0
                break

        # Daily Segment direction & internal ZhongShu count (`zs_cnt >= 2` = true trend a+A+b+B+c!)
        seg_dir = 0.0
        cur_seg_zs_cnt = 0.0
        for sg in reversed(day_kl.seg_list):
            if sg.is_sure:
                seg_dir = 1.0 if sg.is_up() else -1.0
                break
        if day_kl.seg_list:
            cur_seg_zs_cnt = float(len(getattr(day_kl.seg_list[-1], "zs_lst", []) or []))

        # Segment-level ZhongShu (`segzs_list`) & Bi-level ZhongShu (`zs_list`)
        seg_zs_lst = getattr(day_kl.segzs_list, "zs_lst", [])
        seg_zs_high = float(seg_zs_lst[-1].high) if seg_zs_lst else math.nan
        seg_zs_low = float(seg_zs_lst[-1].low) if seg_zs_lst else math.nan

        bi_zs_lst = getattr(day_kl.zs_list, "zs_lst", [])
        bi_zs_high = float(bi_zs_lst[-1].high) if bi_zs_lst else math.nan
        bi_zs_low = float(bi_zs_lst[-1].low) if bi_zs_lst else math.nan

        # Segment-level BSP (`seg_bs_point_lst`) within 20 daily bars
        seg_buy_bsp = seg_sell_bsp = 0.0
        seg_bsps = day_kl.seg_bs_point_lst.getSortedBspList()
        if seg_bsps:
            lsb = seg_bsps[-1]
            sage = idx - int(lsb.klu.idx)
            if 0 <= sage <= 20:
                if lsb.is_buy:
                    seg_buy_bsp = 1.0
                else:
                    seg_sell_bsp = 1.0

        # Daily Bi-level BSP (3rd buy & 1st/2nd buy) + Continuous Double-ZS Trend Divergence
        day_buy12 = day_buy3 = day_sell_any = 0.0
        d_bsps = day_kl.bs_point_lst.getSortedBspList()
        if d_bsps:
            ldb = d_bsps[-1]
            dage = idx - int(ldb.klu.idx)
            dtypes = set(ldb.type or [])
            if 0 <= dage <= 10:
                if ldb.is_buy:
                    if dtypes & {BSP_TYPE.T1, BSP_TYPE.T1P, BSP_TYPE.T2, BSP_TYPE.T2S}:
                        day_buy12 = 1.0
                    if dtypes & {BSP_TYPE.T3A, BSP_TYPE.T3B}:
                        day_buy3 = 1.0
                else:
                    day_sell_any = 1.0

        # Continuous daily divergence degree across consecutive same-direction bi's (gated on double-ZS trend!)
        down_dbis = [bi for bi in day_kl.bi_list if bi.is_down()]
        up_dbis = [bi for bi in day_kl.bi_list if bi.is_up()]
        day_bot_div_deg = 0.0
        day_last_low = float(down_dbis[-1]._low()) if down_dbis else math.nan
        day_down_bi_start_idx = float(down_dbis[-1].get_begin_klu().idx) if down_dbis else -1.0
        if len(down_dbis) >= 2 and (idx - int(down_dbis[-1].get_end_klu().idx)) <= 5:
            day_bot_div_deg = _bi_divergence_degree(down_dbis[-1], down_dbis[-2], is_top=False)
        day_top_div_deg = 0.0
        if len(up_dbis) >= 2 and (idx - int(up_dbis[-1].get_end_klu().idx)) <= 5:
            day_top_div_deg = _bi_divergence_degree(up_dbis[-1], up_dbis[-2], is_top=True)

        double_zs_bot_div = day_bot_div_deg if cur_seg_zs_cnt >= 2.0 else 0.0
        double_zs_top_div = day_top_div_deg if cur_seg_zs_cnt >= 2.0 else 0.0

        # Live daily close vs Weekly ZS & Segment ZS
        wk_above_zg = 1.0 if (math.isfinite(wk_state["wk_zs_high"]) and b.close > wk_state["wk_zs_high"]) else 0.0
        wk_below_zd = 1.0 if (math.isfinite(wk_state["wk_zs_low"]) and b.close < wk_state["wk_zs_low"]) else 0.0
        seg_above_zg = 1.0 if (math.isfinite(seg_zs_high) and b.close > seg_zs_high) else 0.0
        seg_below_zd = 1.0 if (math.isfinite(seg_zs_low) and b.close < seg_zs_low) else 0.0
        bi_above_zg = 1.0 if (math.isfinite(bi_zs_high) and b.close > bi_zs_high) else 0.0
        bi_below_zd = 1.0 if (math.isfinite(bi_zs_low) and b.close < bi_zs_low) else 0.0

        out[b.date] = {
            **wk_state,
            "wk_above_zg": wk_above_zg,
            "wk_below_zd": wk_below_zd,
            "day_bi_dir": day_bi_dir,
            "seg_dir": seg_dir,
            "cur_seg_zs_cnt": cur_seg_zs_cnt,
            "seg_zs_high": seg_zs_high,
            "seg_zs_low": seg_zs_low,
            "seg_above_zg": seg_above_zg,
            "seg_below_zd": seg_below_zd,
            "seg_buy_bsp": seg_buy_bsp,
            "seg_sell_bsp": seg_sell_bsp,
            "bi_zs_high": bi_zs_high,
            "bi_zs_low": bi_zs_low,
            "bi_above_zg": bi_above_zg,
            "bi_below_zd": bi_below_zd,
            "day_buy12": day_buy12,
            "day_buy3": day_buy3,
            "day_sell_any": day_sell_any,
            "day_last_low": day_last_low,
            "day_down_bi_start_idx": day_down_bi_start_idx,
            "day_bot_div_deg": day_bot_div_deg,
            "day_top_div_deg": day_top_div_deg,
            "double_zs_bot_div": double_zs_bot_div,
            "double_zs_top_div": double_zs_top_div,
        }

    return out


@dataclass(frozen=True)
class AsymmetricChanConfig:
    """Configuration for Direction-2 geometry-driven structural trading (no fixed holding horizon)."""

    mode: str = "3rd_buy_zg_trail"  # "3rd_buy_zg_trail" | "trend_div_1st_buy" | "combined_asym" | "weekly_zs_breakout"
    div_threshold: float = 0.35     # Continuous divergence degree threshold for 1st-buy / top-div exit
    exit_on_top_div: bool = False   # Whether to exit open trend on high-conviction weekly/double-ZS top divergence
    top_div_exit_thr: float = 0.50
    one_way_cost: float = 0.00045   # ETF friction: 1.5bp comm + 3bp slip, zero stamp duty
    stop_buffer_pct: float = 0.005  # 0.5% cushion below structural invalidation anchor (`ZG` / `ZD` / `low`)


def run_asymmetric_chan_single_asset_backtest(
    bars: Sequence[DailyBar],
    signals: Dict[str, Dict[str, float]],
    cfg: AsymmetricChanConfig,
    *,
    start_date: str,
    end_date: str,
) -> Dict[str, Any]:
    """Run strictly causal (`T` close decision -> `T+1` open execution) geometry-driven structural backtest on one ETF.

    Key difference from fixed-horizon ML:
      - Entry occurs ONLY on structural geometry (3rd-Buy above `ZG`, or Double-ZS / Weekly Bottom Divergence).
      - Initial stop is anchored strictly to the geometric invalidation level (`ZG` for 3rd-buy, prior swing low for 1st-buy).
      - No arbitrary fixed `H=5d` or fixed `TP=12%` cap: as higher ZhongShus form during an uptrend, the structural
        trailing stop ratchets UPWARD to each newly confirmed `ZD` (中枢下沿), capturing open-ended 3:1~6:1 right tails!
    """
    sub_bars = [b for b in bars if start_date <= b.date <= end_date]
    if len(sub_bars) < 20:
        return {"error": "insufficient_bars"}

    closes = np.array([b.close for b in bars], dtype=np.float64)
    ma20_arr = compute_sma(closes, 20)
    ma20_map = {bars[i].date: float(ma20_arr[i]) for i in range(len(bars))}

    in_pos = False
    pending_action: Optional[str] = None  # "buy" | "sell"
    pending_stop_anchor: float = 0.0
    pending_entry_reason: str = ""
    pending_exit_reason: str = ""

    entry_price = 0.0
    entry_date = ""
    entry_reason = ""
    struct_stop = 0.0
    shares = 0.0
    cash = 1_000_000.0
    nav_list: List[float] = []
    exp_list: List[float] = []
    trades: List[Dict[str, Any]] = []
    bh_base = float(sub_bars[0].close)

    for idx, b in enumerate(sub_bars):
        # 1. Execute pending decision strictly at day `T+1` OPEN
        if pending_action == "buy" and not in_pos and b.open > 0:
            buy_px = float(b.open) * (1.0 + cfg.one_way_cost)
            shares = cash / buy_px
            cash = 0.0
            in_pos = True
            entry_price = buy_px
            entry_date = b.date
            entry_reason = pending_entry_reason
            struct_stop = min(pending_stop_anchor, float(b.open) * 0.96) if pending_stop_anchor > 0 else float(b.open) * 0.94
            pending_action = None
        elif pending_action == "sell" and in_pos and b.open > 0:
            sell_px = float(b.open) * (1.0 - cfg.one_way_cost)
            cash = shares * sell_px
            net_ret = sell_px / max(entry_price, 1e-8) - 1.0
            trades.append(
                {
                    "entry_date": entry_date,
                    "exit_date": b.date,
                    "entry_reason": entry_reason,
                    "exit_reason": pending_exit_reason,
                    "net_return": float(net_ret),
                }
            )
            shares = 0.0
            in_pos = False
            struct_stop = 0.0
            pending_action = None

        # Mark to market at day `T` CLOSE
        eq = (shares * float(b.close)) if in_pos else cash
        nav_list.append(eq / 1_000_000.0)
        exp_list.append(1.0 if in_pos else 0.0)

        if idx >= len(sub_bars) - 1:
            break

        # 2. Evaluate strictly causal structural rules at day `T` CLOSE for `T+1` OPEN
        s = signals.get(b.date)
        if s is None:
            continue

        wk_zg = s["wk_zs_high"]
        wk_zd = s["wk_zs_low"]
        bi_zg = s["bi_zs_high"]
        bi_zd = s["bi_zs_low"]
        seg_zd = s["seg_zs_low"]
        ma20 = ma20_map.get(b.date, math.nan)
        above_ma20 = bool(math.isfinite(ma20) and b.close > ma20)

        if in_pos:
            # Ratchet structural stop UPWARD as higher ZhongShu lower bounds (`ZD`) confirm!
            for zd_cand in (bi_zd, wk_zd, seg_zd):
                if math.isfinite(zd_cand) and zd_cand > 0 and b.close > zd_cand * 1.01:
                    new_stop = zd_cand * (1.0 - cfg.stop_buffer_pct)
                    if new_stop > struct_stop:
                        struct_stop = new_stop

            # Check structural invalidation or high-conviction macro top exhaustion
            if b.close < struct_stop:
                pending_action = "sell"
                pending_exit_reason = "struct_zd_stop"
            elif cfg.exit_on_top_div and (
                s["wk_top_div_deg"] >= cfg.top_div_exit_thr
                or s["double_zs_top_div"] >= cfg.top_div_exit_thr
                or s["wk_sell_any"] >= 0.5
            ):
                pending_action = "sell"
                pending_exit_reason = "wk_top_div_or_sell"
        else:
            # Entry triggers by mode
            trig_3rd = False
            stop_3rd = 0.0
            if (s["wk_buy3"] >= 0.5 or (s["day_buy3"] >= 0.5 and s["wk_above_zg"] >= 0.5)) and above_ma20:
                trig_3rd = True
                anchor = wk_zg if (math.isfinite(wk_zg) and b.close > wk_zg) else bi_zg
                stop_3rd = anchor * (1.0 - cfg.stop_buffer_pct) if math.isfinite(anchor) else b.close * 0.95
            elif cfg.mode == "weekly_zs_breakout" and s["wk_above_zg"] >= 0.5 and above_ma20:
                trig_3rd = True
                stop_3rd = wk_zg * (1.0 - cfg.stop_buffer_pct) if math.isfinite(wk_zg) else b.close * 0.95

            trig_1st = False
            stop_1st = 0.0
            if (
                s["wk_bot_div_deg"] >= cfg.div_threshold
                or s["double_zs_bot_div"] >= cfg.div_threshold
                or s["wk_buy1"] >= 0.5
                or s["wk_buy2"] >= 0.5
                or s["seg_buy_bsp"] >= 0.5
            ):
                # Require price turning up (either daily close > open or daily bi/MA stabilization)
                if b.close > b.open or above_ma20:
                    trig_1st = True
                    low_anchor = s["wk_last_low"] if math.isfinite(s["wk_last_low"]) else s["day_last_low"]
                    stop_1st = low_anchor * (1.0 - cfg.stop_buffer_pct) if (math.isfinite(low_anchor) and low_anchor < b.close) else b.close * 0.93

            if cfg.mode in ("3rd_buy_zg_trail", "weekly_zs_breakout") and trig_3rd:
                pending_action = "buy"
                pending_stop_anchor = stop_3rd
                pending_entry_reason = "3rd_buy_zg"
            elif cfg.mode == "trend_div_1st_buy" and trig_1st:
                pending_action = "buy"
                pending_stop_anchor = stop_1st
                pending_entry_reason = "trend_div_1st"
            elif cfg.mode == "combined_asym":
                if trig_3rd:
                    pending_action = "buy"
                    pending_stop_anchor = stop_3rd
                    pending_entry_reason = "3rd_buy_zg"
                elif trig_1st:
                    pending_action = "buy"
                    pending_stop_anchor = stop_1st
                    pending_entry_reason = "trend_div_1st"

    nav_arr = np.array(nav_list, dtype=np.float64)
    rets = np.diff(nav_arr) / np.maximum(nav_arr[:-1], 1e-12)
    yrs = len(nav_arr) / 252.0
    tot = float(nav_arr[-1] - 1.0)
    ann = float((1.0 + tot) ** (1.0 / yrs) - 1.0) if (1.0 + tot) > 0 else -1.0
    pk = np.maximum.accumulate(nav_arr)
    mdd = float(np.min((nav_arr - pk) / pk))
    sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = float((np.mean(rets) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    avg_exp = float(np.mean(exp_list))

    # Same-Exposure Static Buy-and-Hold Acid Test on the exact same ETF!
    bh_nav = np.array([b.close / bh_base for b in sub_bars], dtype=np.float64)
    bh_rets = np.diff(bh_nav) / np.maximum(bh_nav[:-1], 1e-12)
    sc_rets = avg_exp * bh_rets
    sc_nav = np.concatenate([[1.0], np.cumprod(1.0 + sc_rets)])
    sc_ann = float(sc_nav[-1] ** (1.0 / yrs) - 1.0)
    sc_pk = np.maximum.accumulate(sc_nav)
    sc_mdd = float(np.min((sc_nav - sc_pk) / sc_pk))
    sc_sd = float(np.std(sc_rets, ddof=1)) if len(sc_rets) > 1 else 0.0
    sc_sh = float((np.mean(sc_rets) / sc_sd) * math.sqrt(252.0)) if sc_sd > 1e-12 else 0.0

    wins = [t["net_return"] for t in trades if t["net_return"] > 0]
    losses = [t["net_return"] for t in trades if t["net_return"] <= 0]
    win_rate = len(wins) / len(trades) if trades else 0.0
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = abs(float(np.mean(losses))) if losses else 0.0
    payoff_ratio = (avg_win / avg_loss) if avg_loss > 1e-9 else 0.0
    pf = (sum(wins) / abs(sum(losses))) if losses and abs(sum(losses)) > 1e-9 else (99.0 if wins else 0.0)

    return {
        "dates": [b.date for b in sub_bars],
        "nav": nav_arr,
        "daily_returns": rets,
        "total_return": round(tot, 5),
        "ann_return": round(ann, 5),
        "max_drawdown": round(mdd, 5),
        "sharpe": round(sharpe, 3),
        "calmar": round(ann / max(abs(mdd), 1e-6), 3),
        "avg_exposure": round(avg_exp, 4),
        "n_trades": len(trades),
        "win_rate": round(win_rate, 4),
        "avg_win": round(avg_win, 4),
        "avg_loss": round(avg_loss, 4),
        "payoff_ratio": round(payoff_ratio, 2),
        "profit_factor": round(pf, 2),
        "same_exp_bh_ann": round(sc_ann, 5),
        "same_exp_bh_mdd": round(sc_mdd, 5),
        "same_exp_bh_sharpe": round(sc_sh, 3),
        "alpha_vs_same_exp_bh": round(ann - sc_ann, 5),
    }
