"""Direction 4 (`T+0` Macro ETFs) + Direction 3B (`K_DAY × K_60M / K_30M` Intraday Nesting / 区间套).

Provides:
  1. `load_intraday_bars_by_codes()`: Loads `60M` / `30M` QFQ bars from `chan.db` (`kline_data`).
  2. `compute_causal_intraday_chan_signals()`: Strictly causal bar-by-bar `CChan` playback on `60M`/`30M`,
     extracting continuous intraday bottom/top divergence degrees (`intra_bot_div_deg`, `intra_top_div_deg`),
     confirmed bi direction, 1B/2B/3B & 1S/2S/3S BSP flags, and ZhongShu boundary state.
  3. `simulate_t0_intraday_strategy()`: Strictly causal `T+0` intraday bar-by-bar simulator:
     - Decision at bar `i` close -> execution at bar `i+1` open (`open_{i+1}`).
     - Idle weight allocated to `T+0` safe-haven ETF (`511260.SH` 10Y Treasury or `511880.SH` MMF).
     - Exact Same-Exposure Static Bond Blend acid test + friction sensitivity + paired block bootstrap.
"""
from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ChanConfig import CChanConfig
from Common.CEnum import BSP_TYPE, DATA_FIELD, KL_TYPE
from Common.CTime import CTime
from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from Debug.chan_macro_structure import _bi_divergence_degree
from Debug.chan_risk_control import paired_block_bootstrap_risk_test
from KLine.KLine_List import CKLine_List
from KLine.KLine_Unit import CKLine_Unit


@dataclass(frozen=True)
class IntradayBar:
    ts: str  # "YYYY-MM-DD HH:MM"
    date: str  # "YYYY-MM-DD"
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


def load_intraday_bars_by_codes(
    codes: Sequence[str],
    *,
    kl_type: str = "60M",
    db_path: Path = DEFAULT_DB_PATH,
) -> Dict[str, List[IntradayBar]]:
    """Load `60M` or `30M` bars sorted chronologically from `chan.db`."""
    out: Dict[str, List[IntradayBar]] = {}
    if not codes:
        return out
    placeholders = ",".join("?" for _ in codes)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT code, timestamp, open, high, low, close, volume
            FROM kline_data
            WHERE kl_type = ? AND code IN ({placeholders})
            ORDER BY code ASC, timestamp ASC
            """,
            (kl_type, *codes),
        ).fetchall()
    for code, ts, o, h, l, c, v in rows:
        if c is None or float(c) <= 0:
            continue
        ts_str = str(ts)[:16]
        out.setdefault(str(code), []).append(
            IntradayBar(
                ts=ts_str,
                date=ts_str[:10],
                open=float(o) if o and float(o) > 0 else float(c),
                high=float(h) if h and float(h) > 0 else float(c),
                low=float(l) if l and float(l) > 0 else float(c),
                close=float(c),
                volume=float(v or 0.0),
            )
        )
    return out


def _bar_to_klu(bar: IntradayBar, kl_enum: KL_TYPE) -> CKLine_Unit:
    yr, mo, dy = int(bar.ts[0:4]), int(bar.ts[5:7]), int(bar.ts[8:10])
    hr, mn = int(bar.ts[11:13]), int(bar.ts[14:16])
    return CKLine_Unit(
        {
            DATA_FIELD.FIELD_TIME: CTime(yr, mo, dy, hr, mn),
            DATA_FIELD.FIELD_OPEN: float(bar.open),
            DATA_FIELD.FIELD_HIGH: float(bar.high),
            DATA_FIELD.FIELD_LOW: float(bar.low),
            DATA_FIELD.FIELD_CLOSE: float(bar.close),
            DATA_FIELD.FIELD_VOLUME: float(bar.volume),
        },
        autofix=True,
    )


def compute_causal_intraday_chan_signals(
    bars: Sequence[IntradayBar],
    *,
    kl_type: str = "60M",
    recent_bsp_bars: int = 8,
) -> Dict[str, Dict[str, float]]:
    """Run strictly causal bar-by-bar `CKLine_List` on `60M` or `30M` bars (zero look-ahead).

    Returns `{bar.ts: {intra_bot_div_deg, intra_top_div_deg, intra_bi_dir, intra_buy12, intra_buy3,
                       intra_sell12, intra_sell3, below_zs_low, above_zs_high}}`.
    """
    if not bars:
        return {}
    kl_map = {
        "60M": KL_TYPE.K_60M,
        "30M": KL_TYPE.K_30M,
        "15M": KL_TYPE.K_15M,
        "5M": KL_TYPE.K_5M,
    }
    if kl_type not in kl_map:
        raise ValueError(f"Unsupported intraday kl_type: {kl_type}")
    kl_enum = kl_map[kl_type]
    conf = CChanConfig(
        {
            "bi_strict": True,
            "trigger_step": False,
            "bs_type": "1,1p,2,2s,3a,3b",
            "divergence_rate": 0.9,
            "min_zs_cnt": 1,
        }
    )
    kl_list = CKLine_List(kl_enum, conf=conf)
    prev_klu: Optional[CKLine_Unit] = None

    out: Dict[str, Dict[str, float]] = {}
    for idx, bar in enumerate(bars):
        klu = _bar_to_klu(bar, kl_enum)
        klu.set_idx(idx)
        if prev_klu is not None:
            klu.set_pre_klu(prev_klu)
        prev_klu = klu
        kl_list.add_single_klu(klu)
        if idx >= 15:
            kl_list.cal_seg_and_zs()

        down_bis = [bi for bi in kl_list.bi_list if bi.is_down()]
        up_bis = [bi for bi in kl_list.bi_list if bi.is_up()]
        down_bi_start_idx = float(down_bis[-1].get_begin_klu().idx) if down_bis else -1.0
        bot_div = 0.0
        if len(down_bis) >= 2 and (idx - int(down_bis[-1].get_end_klu().idx)) <= recent_bsp_bars:
            bot_div = _bi_divergence_degree(down_bis[-1], down_bis[-2], is_top=False)
        top_div = 0.0
        if len(up_bis) >= 2 and (idx - int(up_bis[-1].get_end_klu().idx)) <= recent_bsp_bars:
            top_div = _bi_divergence_degree(up_bis[-1], up_bis[-2], is_top=True)

        bi_dir = 0.0
        for b in reversed(kl_list.bi_list):
            if b.is_sure:
                bi_dir = 1.0 if b.is_up() else -1.0
                break

        buy12 = 0.0
        buy3 = 0.0
        sell12 = 0.0
        sell3 = 0.0
        for bsp in kl_list.bs_point_lst.getSortedBspList()[-8:]:
            if not bsp.bi.is_sure:
                continue
            age = idx - int(bsp.klu.idx)
            if age < 0 or age > recent_bsp_bars:
                continue
            tset = set(bsp.type)
            if bsp.is_buy:
                if tset & {BSP_TYPE.T1, BSP_TYPE.T1P, BSP_TYPE.T2, BSP_TYPE.T2S}:
                    buy12 = 1.0
                if tset & {BSP_TYPE.T3A, BSP_TYPE.T3B}:
                    buy3 = 1.0
            else:
                if tset & {BSP_TYPE.T1, BSP_TYPE.T1P, BSP_TYPE.T2, BSP_TYPE.T2S}:
                    sell12 = 1.0
                if tset & {BSP_TYPE.T3A, BSP_TYPE.T3B}:
                    sell3 = 1.0

        below_zs_low = 0.0
        above_zs_high = 0.0
        zs_lst = getattr(kl_list.zs_list, "zs_lst", [])
        if zs_lst:
            last_zs = zs_lst[-1]
            if bar.close < last_zs.low:
                below_zs_low = 1.0
            elif bar.close > last_zs.high:
                above_zs_high = 1.0

        out[bar.ts] = {
            "intra_bot_div_deg": round(float(bot_div), 4),
            "intra_top_div_deg": round(float(top_div), 4),
            "intra_bi_dir": bi_dir,
            "intra_down_bi_start_idx": down_bi_start_idx,
            "intra_buy12": buy12,
            "intra_buy3": buy3,
            "intra_sell12": sell12,
            "intra_sell3": sell3,
            "below_zs_low": below_zs_low,
            "above_zs_high": above_zs_high,
        }
    return out


def align_intraday_asset_and_safe(
    asset_bars: Sequence[IntradayBar],
    safe_bars: Sequence[IntradayBar],
) -> Tuple[List[IntradayBar], List[IntradayBar]]:
    """Align offensive `T+0` ETF bars and safe-haven `T+0` ETF (`Bond_10Y`) bars by exact timestamp."""
    amap = {b.ts: b for b in asset_bars}
    smap = {b.ts: b for b in safe_bars}
    common_ts = sorted(set(amap.keys()) & set(smap.keys()))
    return [amap[t] for t in common_ts], [smap[t] for t in common_ts]


def simulate_t0_intraday_strategy(
    *,
    asset_bars: Sequence[IntradayBar],
    safe_bars: Sequence[IntradayBar],
    target_weight_fn: Callable[[int, Sequence[IntradayBar], float], float],
    start_idx: int = 0,
    one_way_cost: float = 0.00045,
    min_trade_delta: float = 0.05,
    bars_per_day: int = 4,
) -> Dict[str, Any]:
    """Strictly causal `T+0` intraday bar-by-bar simulator.

    Execution semantics:
      - At bar `i` close, `target_weight_fn(i, asset_bars, current_weight)` decides target asset weight `w_tgt in [0, 1]`.
      - Remaining weight `1 - w_tgt` is invested in `safe_bars` (`Bond_10Y` `T+0` ETF).
      - Rebalance executes at bar `i+1` OPEN (`open_{i+1}`) with `one_way_cost` applied to turnover `|w_tgt - w_cur|`.
      - Between bar `i` close and bar `i+1` open, position earns overnight/inter-bar gap under `w_cur`;
        between bar `i+1` open and bar `i+1` close, position earns intraday return under the NEW weight!
    """
    n = len(asset_bars)
    if n != len(safe_bars) or start_idx >= n - 2:
        raise ValueError("Aligned asset_bars & safe_bars must have equal length and sufficient bars")

    nav = 1.0
    cur_w = float(np.clip(target_weight_fn(start_idx, asset_bars, 0.0), 0.0, 1.0))
    pending_w: Optional[float] = None

    nav_list: List[float] = [1.0]
    ts_list: List[str] = [asset_bars[start_idx].ts]
    date_list: List[str] = [asset_bars[start_idx].date]
    w_list: List[float] = [cur_w]
    bar_rets: List[float] = []
    n_trades = 0
    total_turnover = 0.0

    for i in range(start_idx + 1, n):
        a_prev, a_cur = asset_bars[i - 1], asset_bars[i]
        s_prev, s_cur = safe_bars[i - 1], safe_bars[i]

        # 1. Close(i-1) -> Open(i) under `cur_w`
        ra_gap = a_cur.open / max(a_prev.close, 1e-12) - 1.0
        rs_gap = s_cur.open / max(s_prev.close, 1e-12) - 1.0
        r_gap = cur_w * ra_gap + (1.0 - cur_w) * rs_gap
        nav_open = nav * (1.0 + r_gap)
        if abs(1.0 + r_gap) > 1e-12:
            cur_w = cur_w * (1.0 + ra_gap) / (1.0 + r_gap)
            cur_w = float(np.clip(cur_w, 0.0, 1.0))

        # 2. Execute T+0 rebalance at Open(i) if scheduled at bar (i-1) close
        if pending_w is not None:
            dw = abs(pending_w - cur_w)
            if dw >= min_trade_delta:
                # Two-leg swap (sell asset -> buy safe, or vice versa): turnover = dw on each leg -> 2 * dw * one_way_cost
                # Wait: ETF switch charges `one_way_cost` on sold notional + `one_way_cost` on bought notional = 2 * dw * one_way_cost
                nav_open *= max(0.0, 1.0 - 2.0 * dw * one_way_cost)
                cur_w = pending_w
                n_trades += 1
                total_turnover += 2.0 * dw
            pending_w = None

        # 3. Open(i) -> Close(i) under updated `cur_w`
        ra_int = a_cur.close / max(a_cur.open, 1e-12) - 1.0
        rs_int = s_cur.close / max(s_cur.open, 1e-12) - 1.0
        r_int = cur_w * ra_int + (1.0 - cur_w) * rs_int
        new_nav = nav_open * (1.0 + r_int)
        if abs(1.0 + r_int) > 1e-12:
            cur_w = cur_w * (1.0 + ra_int) / (1.0 + r_int)
            cur_w = float(np.clip(cur_w, 0.0, 1.0))

        bar_r = new_nav / max(nav, 1e-12) - 1.0
        nav = new_nav
        nav_list.append(nav)
        ts_list.append(a_cur.ts)
        date_list.append(a_cur.date)
        w_list.append(cur_w)
        bar_rets.append(bar_r)

        # 4. Decide at bar `i` close for execution at bar `i+1` open
        if i < n - 1:
            tgt = float(np.clip(target_weight_fn(i, asset_bars, cur_w), 0.0, 1.0))
            if abs(tgt - cur_w) >= min_trade_delta:
                pending_w = tgt

    nav_arr = np.asarray(nav_list, dtype=np.float64)
    rets_arr = np.asarray(bar_rets, dtype=np.float64)
    w_arr = np.asarray(w_list, dtype=np.float64)

    # Aggregate to daily NAV (end-of-day bar per unique date) for apples-to-apples Sharpe/MDD/Bootstrap
    day_nav_map: Dict[str, float] = {}
    for d, v in zip(date_list, nav_list):
        day_nav_map[d] = v
    unique_days = sorted(day_nav_map.keys())
    day_nav = np.array([day_nav_map[d] for d in unique_days], dtype=np.float64)
    day_rets = np.diff(day_nav) / day_nav[:-1] if len(day_nav) >= 2 else np.array([], dtype=np.float64)

    tot = float(nav_arr[-1] - 1.0)
    yrs = max(len(unique_days) / 252.0, 1e-4)
    ann = float((1.0 + tot) ** (1.0 / yrs) - 1.0) if tot > -1.0 else -1.0
    pk = np.maximum.accumulate(day_nav)
    mdd = float(np.min((day_nav - pk) / pk)) if len(day_nav) else 0.0
    sd = float(np.std(day_rets, ddof=1)) if len(day_rets) > 1 else 0.0
    sharpe = float((np.mean(day_rets) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    calmar = ann / max(abs(mdd), 1e-6)

    # Same-Exposure Static Bond Blend Acid Test (exact average exposure `avg_w`)
    avg_w = float(np.mean(w_arr))
    a_day_map = {b.date: b.close for b in asset_bars[start_idx:]}
    s_day_map = {b.date: b.close for b in safe_bars[start_idx:]}
    a_dn = np.array([a_day_map[d] for d in unique_days], dtype=np.float64)
    s_dn = np.array([s_day_map[d] for d in unique_days], dtype=np.float64)
    a_dr = np.diff(a_dn) / a_dn[:-1]
    s_dr = np.diff(s_dn) / s_dn[:-1]
    st_dr = avg_w * a_dr + (1.0 - avg_w) * s_dr
    st_nav = np.concatenate([[1.0], np.cumprod(1.0 + st_dr)])
    st_tot = float(st_nav[-1] - 1.0)
    st_ann = float((1.0 + st_tot) ** (1.0 / yrs) - 1.0)
    st_pk = np.maximum.accumulate(st_nav)
    st_mdd = float(np.min((st_nav - st_pk) / st_pk))
    st_sd = float(np.std(st_dr, ddof=1)) if len(st_dr) > 1 else 0.0
    st_sh = float((np.mean(st_dr) / st_sd) * math.sqrt(252.0)) if st_sd > 1e-12 else 0.0

    # H1 / H2 split Sharpe
    mid = len(day_rets) // 2
    def _seg_sh(arr: np.ndarray) -> float:
        if len(arr) < 5:
            return 0.0
        s_ = float(np.std(arr, ddof=1))
        return float((np.mean(arr) / s_) * math.sqrt(252.0)) if s_ > 1e-12 else 0.0

    boot_vs_static = (
        paired_block_bootstrap_risk_test(day_rets, st_dr, block_size=5, n_boot=1000)
        if len(day_rets) >= 20
        else {}
    )

    return {
        "dates": unique_days,
        "daily_nav": day_nav,
        "daily_returns": day_rets,
        "static_daily_returns": st_dr,
        "total_return": round(tot, 5),
        "ann_return": round(ann, 5),
        "max_drawdown": round(mdd, 5),
        "sharpe": round(sharpe, 3),
        "calmar": round(calmar, 3),
        "avg_exposure": round(avg_w, 4),
        "n_trades": int(n_trades),
        "total_turnover": round(total_turnover, 3),
        "h1_sharpe": round(_seg_sh(day_rets[:mid]), 3),
        "h2_sharpe": round(_seg_sh(day_rets[mid:]), 3),
        "static_ann": round(st_ann, 5),
        "static_mdd": round(st_mdd, 5),
        "static_sharpe": round(st_sh, 3),
        "diff_ann_vs_static": round(ann - st_ann, 5),
        "diff_mdd_vs_static": round(mdd - st_mdd, 5),
        "diff_sharpe_vs_static": round(sharpe - st_sh, 3),
        "p_sh_gt_static": boot_vs_static.get("prob_beat_sharpe"),
        "p_mdd_gt_static": boot_vs_static.get("prob_shallower_mdd"),
    }
