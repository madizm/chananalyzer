"""Direction 5: Cross-Sectional Chan Structure Breadth Thermometer (26 Orthogonal A-Share Sectors).

Aggregates strictly causal per-sector daily/weekly Chan structural states (from
`Debug.chan_macro_structure.compute_causal_weekly_and_dayseg_signals`) across all 26 sectors on each
trading day `T` (using ONLY data `<= T` close, zero look-ahead) into market-level macro breadth indicators:
  - `pct_wk_top_div`:      fraction of active sectors with `wk_top_div_deg >= div_thr` (systemic top exhaustion)
  - `pct_wk_bot_div`:      fraction of active sectors with `wk_bot_div_deg >= div_thr` (systemic bottom capitulation)
  - `mean_wk_top_div`:     cross-sectional mean continuous weekly top divergence degree
  - `mean_wk_bot_div`:     cross-sectional mean continuous weekly bottom divergence degree
  - `net_wk_div_breadth`:  `mean_wk_bot_div - mean_wk_top_div`
  - `pct_wk_above_zg`:     fraction of sectors above Weekly ZhongShu High (`ZG_W`)
  - `pct_wk_below_zd`:     fraction of sectors below Weekly ZhongShu Low (`ZD_W`)
  - `net_wk_zs_breadth`:   `pct_wk_above_zg - pct_wk_below_zd`
  - `pct_wk_up_bi`:        fraction of sectors whose latest confirmed Weekly Bi is UP
  - `pct_day_seg_up`:      fraction of sectors whose latest confirmed Daily Segment is UP
  - `pct_day_top_div`:     fraction of sectors with `day_top_div_deg >= div_thr`
  - `pct_day_bot_div`:     fraction of sectors with `day_bot_div_deg >= div_thr`

Also provides:
  - `build_breadth_adaptive_dual_nav()`: Dynamically tilts A-share Dual-Engine allocation between
    right-side `MultiMom` and left-side `WkBotDiv` proportional to `pct_wk_bot_div` (eliminating
    idle cash drag when zero sectors are bottoming!).
  - `make_breadth_enhanced_allweather_fn()`: Wraps any All-Weather weighter with systemic 26-sector
    weekly top-divergence breadth trim (`pct_wk_top_div >= thr`) into safe-haven `Bond_10Y`.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def compute_cross_sectional_chan_breadth(
    sector_sigs_by_code: Dict[str, Dict[str, Dict[str, float]]],
    *,
    div_thr: float = 0.35,
    min_active_sectors: int = 10,
) -> Dict[str, Dict[str, float]]:
    """Compute strictly causal daily cross-sectional Chan breadth metrics across all sectors.

    Every metric on date `d` depends ONLY on `sector_sigs_by_code[code][d]` (which itself uses only
    bars `<= d`), guaranteeing strict zero look-ahead.
    """
    all_dates = sorted({d for sigs in sector_sigs_by_code.values() for d in sigs.keys()})
    out: Dict[str, Dict[str, float]] = {}

    for d in all_dates:
        n_act = 0
        wk_top_cnt = 0
        wk_bot_cnt = 0
        wk_top_sum = 0.0
        wk_bot_sum = 0.0
        wk_abv_zg = 0
        wk_blw_zd = 0
        wk_up_bi = 0
        day_seg_up = 0
        day_top_cnt = 0
        day_bot_cnt = 0

        for sigs in sector_sigs_by_code.values():
            s = sigs.get(d)
            if s is None:
                continue
            n_act += 1
            wt = float(s.get("wk_top_div_deg", 0.0))
            wb = float(s.get("wk_bot_div_deg", 0.0))
            wk_top_sum += wt
            wk_bot_sum += wb
            if wt >= div_thr:
                wk_top_cnt += 1
            if wb >= div_thr:
                wk_bot_cnt += 1
            if float(s.get("wk_above_zg", 0.0)) >= 0.5:
                wk_abv_zg += 1
            if float(s.get("wk_below_zd", 0.0)) >= 0.5:
                wk_blw_zd += 1
            if float(s.get("wk_bi_dir", 0.0)) > 0.0:
                wk_up_bi += 1
            if float(s.get("seg_dir", s.get("day_seg_dir", 0.0))) > 0.0:
                day_seg_up += 1
            if float(s.get("day_top_div_deg", 0.0)) >= div_thr:
                day_top_cnt += 1
            if float(s.get("day_bot_div_deg", 0.0)) >= div_thr:
                day_bot_cnt += 1

        if n_act < min_active_sectors:
            continue

        inv_n = 1.0 / float(n_act)
        pct_wt = wk_top_cnt * inv_n
        pct_wb = wk_bot_cnt * inv_n
        mean_wt = wk_top_sum * inv_n
        mean_wb = wk_bot_sum * inv_n
        pct_zg = wk_abv_zg * inv_n
        pct_zd = wk_blw_zd * inv_n

        out[d] = {
            "n_sectors": float(n_act),
            "pct_wk_top_div": round(pct_wt, 5),
            "pct_wk_bot_div": round(pct_wb, 5),
            "mean_wk_top_div": round(mean_wt, 5),
            "mean_wk_bot_div": round(mean_wb, 5),
            "net_wk_div_breadth": round(mean_wb - mean_wt, 5),
            "pct_wk_above_zg": round(pct_zg, 5),
            "pct_wk_below_zd": round(pct_zd, 5),
            "net_wk_zs_breadth": round(pct_zg - pct_zd, 5),
            "pct_wk_up_bi": round(wk_up_bi * inv_n, 5),
            "pct_day_seg_up": round(day_seg_up * inv_n, 5),
            "pct_day_top_div": round(day_top_cnt * inv_n, 5),
            "pct_day_bot_div": round(day_bot_cnt * inv_n, 5),
        }

    return out


def build_breadth_adaptive_dual_nav(
    *,
    common_dates: Sequence[str],
    mm_nav: Sequence[float],
    bot_nav: Sequence[float],
    breadth_by_date: Dict[str, Dict[str, float]],
    scale_mult: float = 1.5,
    max_left_weight: float = 0.40,
    min_left_weight: float = 0.0,
    one_way_cost: float = 0.00045,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal Breadth-Adaptive Dual-Engine A-share NAV.

    On day `i` close, sets next-day left-side (`WkBotDiv`) weight to:
      `w_left(i+1) = clip(scale_mult * pct_wk_bot_div(i), min_left_weight, max_left_weight)`
    and right-side (`MultiMom`) weight to `1 - w_left(i+1)`.
    When zero sectors have weekly bottom divergence, 100% stays in `MultiMom` (zero idle cash drag);
    when systemic bottom divergence surges across sectors, up to `max_left_weight` shifts dynamically
    into the left-side contrarian sleeve!
    """
    n = len(common_dates)
    mm_arr = np.asarray(mm_nav, dtype=np.float64)
    bot_arr = np.asarray(bot_nav, dtype=np.float64)
    mm_r = np.diff(mm_arr) / mm_arr[:-1]
    bot_r = np.diff(bot_arr) / bot_arr[:-1]

    nav = np.ones(n, dtype=np.float64)
    rets = np.zeros(n - 1, dtype=np.float64)
    w_left_series = np.zeros(n - 1, dtype=np.float64)

    cur_wl = min_left_weight
    for i in range(n - 1):
        # Strictly causal: decide weight for day `i -> i+1` using breadth as of day `i` close!
        b_sig = breadth_by_date.get(common_dates[i]) or {}
        tgt_wl = float(np.clip(scale_mult * float(b_sig.get("pct_wk_bot_div", 0.0)), min_left_weight, max_left_weight))
        dw = abs(tgt_wl - cur_wl)
        cost = 2.0 * dw * one_way_cost if dw >= 0.02 else 0.0
        if dw >= 0.02:
            cur_wl = tgt_wl
        day_r = (1.0 - cur_wl) * mm_r[i] + cur_wl * bot_r[i] - cost
        rets[i] = day_r
        w_left_series[i] = cur_wl
        nav[i + 1] = nav[i] * (1.0 + day_r)

    return nav, rets, w_left_series


def make_breadth_enhanced_allweather_fn(
    *,
    base_weight_fn: Callable[[int, Sequence[str], Dict[str, np.ndarray]], Dict[str, float]],
    a_share_sleeve: str,
    safe_haven_sleeve: str,
    breadth_by_date: Dict[str, Dict[str, float]],
    top_breadth_thr: float = 0.20,
    trim_frac: float = 0.40,
    zs_below_thr: Optional[float] = None,
    zs_trim_frac: float = 0.30,
):
    """Wrap an All-Weather weighter with strictly causal 26-sector A-share Chan Breadth risk trim into Bond_10Y."""
    def _fn(t_idx: int, dates: Sequence[str], sleeve_navs: Dict[str, np.ndarray]) -> Dict[str, float]:
        d = dates[t_idx]
        w = dict(base_weight_fn(t_idx, dates, sleeve_navs))
        b = breadth_by_date.get(d) or {}
        a_w = float(w.get(a_share_sleeve, 0.0))
        if a_w <= 1e-6:
            return w

        eff_trim = 0.0
        if float(b.get("pct_wk_top_div", 0.0)) >= top_breadth_thr:
            eff_trim = max(eff_trim, float(trim_frac))
        if zs_below_thr is not None and float(b.get("pct_wk_below_zd", 0.0)) >= zs_below_thr:
            eff_trim = max(eff_trim, float(zs_trim_frac))

        if eff_trim > 0.0:
            cut = a_w * min(eff_trim, 1.0)
            w[a_share_sleeve] = a_w - cut
            w[safe_haven_sleeve] = float(w.get(safe_haven_sleeve, 0.0)) + cut
        return w

    return _fn
