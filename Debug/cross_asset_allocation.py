"""Strictly Causal Cross-Asset All-Weather Allocation Engine (T close -> T+1 open).

Combines the validated 9-year A-share 5-Tranche Sector ETF Rotation sleeve (`MultiMom + InvVol`)
with real pre-2018 A-share tradable defensive & global ETFs:
  - Gold (`518880.SH`), China 10Y/5Y Treasury Bonds (`511260.SH` / `511010.SH`),
    Money Market (`511880.SH`), S&P 500 (`513500.SH`), Nasdaq 100 (`513100.SH`),
    Hang Seng (`159920.SZ`), CSI Dividend (`510880.SH`), CSI 300 (`510300.SH`).

Supports 4 zero-look-ahead multi-asset architectures:
  1. Static All-Weather fixed target weights (monthly rebalanced)
  2. Causal Risk Parity (`w_i ∝ 1 / trailing_vol_60d_i`, optional single-asset cap)
  3. Trend-Protected Cross-Asset Rotation (each offensive sleeve shifts into 10Y Treasury Bond
     safe haven independently whenever its own trend turns negative)
  4. Idle-Cash Parking (parks unallocated A-share rotation cash in MMF or 10Y Treasury ETF)

Every sleeve uses strictly causal signals at day `T` close and executes rebalances at `T+1` open
(or daily sleeve return alignment for pre-simulated 5-Tranche equity sleeves with realistic ETF friction).
"""
from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH, _norm_date
from Debug.etf_rotation import (
    DailyBar,
    compute_multi_horizon_momentum,
    compute_realized_vol,
    compute_sma,
)


def load_etf_daily_bars_by_codes(
    codes: Sequence[str],
    *,
    db_path: Path = DEFAULT_DB_PATH,
) -> Dict[str, List[DailyBar]]:
    """Load `DAY` bars for explicit ETF codes from `chan.db`."""
    uniq = sorted({str(c).strip() for c in codes if str(c).strip()})
    if not uniq:
        return {}
    placeholders = ",".join("?" for _ in uniq)
    out: Dict[str, List[DailyBar]] = {}
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT code, date, open, high, low, close, COALESCE(volume, 0.0)
            FROM kline_data
            WHERE kl_type = 'DAY' AND code IN ({placeholders})
            ORDER BY code ASC, date ASC
            """,
            uniq,
        ).fetchall()
    for code, d_raw, o, h, l, c, v in rows:
        if c is None or float(c) <= 0:
            continue
        out.setdefault(str(code), []).append(
            DailyBar(
                date=_norm_date(d_raw),
                open=float(o or c),
                high=float(h or c),
                low=float(l or c),
                close=float(c),
                volume=float(v or 0.0),
            )
        )
    return out


def align_sleeve_nav_series(
    raw_nav_maps: Dict[str, Dict[str, float]],
    *,
    start_date: str,
    end_date: str,
) -> Tuple[List[str], Dict[str, np.ndarray]]:
    """Align multiple asset/strategy NAV series onto their exact common trading calendar, normalized to 1.0."""
    common_dates = sorted(
        d
        for d in set.intersection(*(set(m.keys()) for m in raw_nav_maps.values()))
        if start_date <= d <= end_date
    )
    if len(common_dates) < 2:
        raise ValueError("Insufficient common trading dates across sleeves")
    aligned: Dict[str, np.ndarray] = {}
    for k, m in raw_nav_maps.items():
        base = float(m[common_dates[0]])
        aligned[k] = np.array([float(m[d]) / max(base, 1e-12) for d in common_dates], dtype=np.float64)
    return common_dates, aligned


def compute_sleeve_correlation_matrix(
    aligned_navs: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, float]]:
    """Compute pairwise daily return correlation matrix across sleeves."""
    keys = list(aligned_navs.keys())
    rets = {k: np.diff(v) / np.maximum(v[:-1], 1e-12) for k, v in aligned_navs.items()}
    mat: Dict[str, Dict[str, float]] = {}
    for k1 in keys:
        mat[k1] = {}
        for k2 in keys:
            c = float(np.corrcoef(rets[k1], rets[k2])[0, 1])
            mat[k1][k2] = round(c, 3) if math.isfinite(c) else 0.0
    return mat


def compute_portfolio_metrics(
    dates: Sequence[str],
    nav: np.ndarray,
    *,
    ann_turnover: float = 0.0,
    avg_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compute standardized multi-cycle portfolio KPIs + yearly & half-sample breakdown."""
    rets = np.diff(nav) / np.maximum(nav[:-1], 1e-12)
    tot = float(nav[-1] / nav[0] - 1.0)
    yrs = len(dates) / 252.0
    ann = float((1.0 + tot) ** (1.0 / yrs) - 1.0) if (1.0 + tot) > 0 else -1.0
    pk = np.maximum.accumulate(nav)
    dd_arr = (nav - pk) / np.maximum(pk, 1e-12)
    mdd = float(np.min(dd_arr))
    sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    ann_vol = sd * math.sqrt(252.0)
    sharpe = float((np.mean(rets) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    down = rets[rets < 0]
    down_sd = float(np.std(down, ddof=1)) if len(down) > 1 else 0.0
    sortino = float((np.mean(rets) / down_sd) * math.sqrt(252.0)) if down_sd > 1e-12 else 0.0
    calmar = ann / max(abs(mdd), 1e-6)

    # Calendar year breakdown
    by_year: Dict[str, float] = {}
    years = sorted({d[:4] for d in dates})
    for yr in years:
        idxs = [i for i, d in enumerate(dates) if d.startswith(yr)]
        if len(idxs) < 2:
            continue
        i0 = max(0, idxs[0] - 1)
        by_year[yr] = round(float(nav[idxs[-1]] / nav[i0] - 1.0), 5)

    # First-half (2018-2022-06) vs Second-half (2022-07-2026) stability split
    mid = len(dates) // 2
    def _half_stats(sub_nav: np.ndarray) -> Tuple[float, float, float]:
        sr = np.diff(sub_nav) / np.maximum(sub_nav[:-1], 1e-12)
        sy = len(sub_nav) / 252.0
        sa = float((sub_nav[-1] / sub_nav[0]) ** (1.0 / sy) - 1.0)
        sp = np.maximum.accumulate(sub_nav)
        sm = float(np.min((sub_nav - sp) / sp))
        ss = float((np.mean(sr) / max(np.std(sr, ddof=1), 1e-12)) * math.sqrt(252.0))
        return round(sa, 5), round(sm, 5), round(ss, 3)

    h1_ann, h1_mdd, h1_sh = _half_stats(nav[: mid + 1])
    h2_ann, h2_mdd, h2_sh = _half_stats(nav[mid:])

    return {
        "total_return": round(tot, 5),
        "ann_return": round(ann, 5),
        "ann_vol": round(ann_vol, 5),
        "max_drawdown": round(mdd, 5),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "calmar": round(calmar, 3),
        "worst_year": round(min(by_year.values()), 5) if by_year else 0.0,
        "pos_years": sum(1 for v in by_year.values() if v > 0),
        "total_years": len(by_year),
        "ann_turnover": round(ann_turnover, 2),
        "h1_ann": h1_ann,
        "h1_mdd": h1_mdd,
        "h1_sharpe": h1_sh,
        "h2_ann": h2_ann,
        "h2_mdd": h2_mdd,
        "h2_sharpe": h2_sh,
        "by_year": by_year,
        "avg_weights": {k: round(v, 4) for k, v in (avg_weights or {}).items()},
        "daily_returns": rets,
        "nav": nav,
    }


def simulate_causal_multi_asset_portfolio(
    *,
    dates: Sequence[str],
    sleeve_navs: Dict[str, np.ndarray],
    weight_schedule_fn,
    rebalance_freq_days: int = 20,
    one_way_cost: float = 0.00045,  # 1.5bp commission + 3bp slippage (zero stamp duty)
    min_rebalance_drift: float = 0.02,
    initial_warmup_idx: int = 0,
) -> Dict[str, Any]:
    """Strictly causal sleeve allocator: weights decided at day `t` close apply from day `t+1` return onward.

    To guarantee ZERO look-ahead:
      - `weight_schedule_fn(t_idx, dates, sleeve_navs)` may ONLY inspect data `<= t_idx`.
      - When a rebalance is scheduled on day `t_idx` close, the turnover cost is charged on day `t_idx + 1`
        (representing `T+1` open execution) and the new weights earn day `t_idx + 1 -> t_idx + 2` returns
        (using conservative close-to-close execution lag so no same-day `t -> t+1` close jump is stolen!).
    Wait: On day `t` close we decide `w_target`; at day `t+1` open we rebalance, so day `t -> t+1`
    still earns old weights `w_cur` and from day `t+1` onward earns `w_target`! That is 100% causal!
    """
    n = len(dates)
    keys = list(sleeve_navs.keys())
    # Precompute daily simple returns `r[k][i] = nav[k][i] / nav[k][i-1] - 1` for i >= 1
    sleeve_rets = {
        k: np.concatenate([[0.0], np.diff(sleeve_navs[k]) / np.maximum(sleeve_navs[k][:-1], 1e-12)])
        for k in keys
    }

    nav = np.ones(n, dtype=np.float64)
    # Initial weights decided strictly at index 0 (using history up to index 0, already pre-warmed if needed)
    cur_w: Dict[str, float] = dict(weight_schedule_fn(0, dates, sleeve_navs))
    pending_w: Optional[Dict[str, float]] = None
    total_turnover = 0.0
    weight_sum = {k: 0.0 for k in keys}
    freq = max(1, int(rebalance_freq_days))

    for i in range(1, n):
        # 1. Day i earns returns under weights held from day i-1 -> day i
        day_r = sum(cur_w.get(k, 0.0) * float(sleeve_rets[k][i]) for k in keys)
        nav_i = nav[i - 1] * (1.0 + day_r)

        # Drift weights naturally with day i returns
        if abs(1.0 + day_r) > 1e-12:
            cur_w = {k: cur_w.get(k, 0.0) * (1.0 + float(sleeve_rets[k][i])) / (1.0 + day_r) for k in keys}

        # 2. Execute pending rebalance (decided at day i-1 close) on day i
        if pending_w is not None:
            l1_diff = sum(abs(pending_w.get(k, 0.0) - cur_w.get(k, 0.0)) for k in keys)
            if l1_diff >= min_rebalance_drift:
                # Two-sided turnover = 0.5 * L1_diff (buy side == sell side); charge one_way_cost on full L1_diff
                fee_drag = l1_diff * one_way_cost
                nav_i *= max(0.0, 1.0 - fee_drag)
                total_turnover += 0.5 * l1_diff
                cur_w = {k: float(pending_w.get(k, 0.0)) for k in keys}
            pending_w = None

        nav[i] = nav_i
        for k in keys:
            weight_sum[k] += cur_w.get(k, 0.0)

        # 3. At day i close, decide next rebalance target weights (strictly <= i)
        if i >= initial_warmup_idx and (i % freq == 0) and i < n - 1:
            pending_w = dict(weight_schedule_fn(i, dates, sleeve_navs))

    yrs = max(n / 252.0, 1e-6)
    avg_w = {k: weight_sum[k] / max(1, n - 1) for k in keys}
    return compute_portfolio_metrics(dates, nav, ann_turnover=total_turnover / yrs, avg_weights=avg_w)


def make_static_weight_fn(weights: Dict[str, float]):
    norm_tot = sum(max(0.0, float(v)) for v in weights.values())
    w_norm = {k: max(0.0, float(v)) / max(norm_tot, 1e-12) for k, v in weights.items()}

    def _fn(t_idx: int, dates: Sequence[str], sleeve_navs: Dict[str, np.ndarray]) -> Dict[str, float]:
        return dict(w_norm)

    return _fn


def make_causal_risk_parity_fn(
    *,
    sleeves: Sequence[str],
    full_vol_series: Dict[str, Dict[str, float]],
    max_weight_by_sleeve: Optional[Dict[str, float]] = None,
    min_vol_floor: float = 0.03,
):
    """Strictly causal inverse-volatility Risk Parity weighter (`w_i ∝ 1 / vol_60d_i`) with optional asset caps."""
    caps = max_weight_by_sleeve or {}

    def _fn(t_idx: int, dates: Sequence[str], sleeve_navs: Dict[str, np.ndarray]) -> Dict[str, float]:
        d = dates[t_idx]
        inv_v = {}
        for k in sleeves:
            v = full_vol_series.get(k, {}).get(d, math.nan)
            eff_v = max(v if (math.isfinite(v) and v > 1e-4) else 0.15, min_vol_floor)
            inv_v[k] = 1.0 / eff_v
        tot = sum(inv_v.values())
        w = {k: inv_v[k] / tot for k in sleeves}

        # Iteratively enforce per-sleeve caps (e.g. cap ultra-low-vol Treasury bond at <= 45% or <= 55%)
        if caps:
            for _ in range(5):
                excess = 0.0
                uncapped = []
                for k in sleeves:
                    cap = caps.get(k, 1.0)
                    if w[k] > cap + 1e-9:
                        excess += w[k] - cap
                        w[k] = cap
                    elif w[k] < cap - 1e-9:
                        uncapped.append(k)
                if excess <= 1e-9 or not uncapped:
                    break
                sum_u = sum(w[k] for k in uncapped)
                for k in uncapped:
                    w[k] += excess * (w[k] / max(sum_u, 1e-12))
        return w

    return _fn


def make_trend_protected_risk_parity_fn(
    *,
    offensive_sleeves: Sequence[str],
    safe_haven_sleeve: str,
    full_vol_series: Dict[str, Dict[str, float]],
    full_trend_ok: Dict[str, Dict[str, bool]],
    max_safe_base_weight: float = 0.40,
    min_vol_floor: float = 0.03,
):
    """Causal Risk Parity + Independent Trend Protection:
    First computes Risk Parity weights across `[offensive_sleeves + safe_haven_sleeve]`.
    Then any offensive sleeve whose OWN causal trend is negative (`close <= MA_N`) automatically
    transfers its weight into `safe_haven_sleeve` (e.g. China 10Y Treasury ETF)!
    """
    all_sl = list(offensive_sleeves) + [safe_haven_sleeve]
    base_rp = make_causal_risk_parity_fn(
        sleeves=all_sl,
        full_vol_series=full_vol_series,
        max_weight_by_sleeve={safe_haven_sleeve: max_safe_base_weight},
        min_vol_floor=min_vol_floor,
    )

    def _fn(t_idx: int, dates: Sequence[str], sleeve_navs: Dict[str, np.ndarray]) -> Dict[str, float]:
        d = dates[t_idx]
        w = base_rp(t_idx, dates, sleeve_navs)
        safe_extra = 0.0
        out = dict(w)
        for k in offensive_sleeves:
            ok = full_trend_ok.get(k, {}).get(d, True)
            if not ok:
                safe_extra += out[k]
                out[k] = 0.0
        out[safe_haven_sleeve] = out.get(safe_haven_sleeve, 0.0) + safe_extra
        return out

    return _fn


def make_dual_mom_cross_asset_fn(
    *,
    offensive_sleeves: Sequence[str],
    safe_haven_sleeve: str,
    top_k: int,
    full_mom_series: Dict[str, Dict[str, float]],
    full_vol_series: Dict[str, Dict[str, float]],
    full_trend_ok: Dict[str, Dict[str, bool]],
    min_vol_floor: float = 0.05,
):
    """Cross-Asset Dual Momentum: pick Top-K offensive sleeves passing own trend filter (InvVol weighted);
    any unfilled slot parks in `safe_haven_sleeve` (10Y Treasury ETF)!
    """
    def _fn(t_idx: int, dates: Sequence[str], sleeve_navs: Dict[str, np.ndarray]) -> Dict[str, float]:
        d = dates[t_idx]
        cands = []
        for k in offensive_sleeves:
            m = full_mom_series.get(k, {}).get(d, math.nan)
            ok = full_trend_ok.get(k, {}).get(d, False)
            if math.isfinite(m) and m > 0.0 and ok:
                cands.append((k, m))
        cands.sort(key=lambda x: x[1], reverse=True)
        picked = [k for k, _ in cands[:top_k]]
        out = {k: 0.0 for k in list(offensive_sleeves) + [safe_haven_sleeve]}
        if not picked:
            out[safe_haven_sleeve] = 1.0
            return out
        invested = len(picked) / float(top_k)
        inv_v = {}
        for k in picked:
            v = full_vol_series.get(k, {}).get(d, math.nan)
            inv_v[k] = 1.0 / max(v if (math.isfinite(v) and v > 1e-4) else 0.15, min_vol_floor)
        sum_iv = sum(inv_v.values())
        for k in picked:
            out[k] = invested * (inv_v[k] / sum_iv)
        out[safe_haven_sleeve] = max(0.0, 1.0 - invested)
        return out

    return _fn


def precompute_sleeve_signals(
    nav_map_by_sleeve: Dict[str, Dict[str, float]],
    *,
    vol_window: int = 60,
    trend_ma_days: int = 60,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, bool]], Dict[str, Dict[str, float]]]:
    """Precompute strictly causal `(vol_60d, trend_ok, multi_mom)` maps for each sleeve over its full history."""
    vol_maps: Dict[str, Dict[str, float]] = {}
    trend_maps: Dict[str, Dict[str, bool]] = {}
    mom_maps: Dict[str, Dict[str, float]] = {}

    for k, nmap in nav_map_by_sleeve.items():
        dates = sorted(nmap.keys())
        arr = np.array([float(nmap[d]) for d in dates], dtype=np.float64)
        vol = compute_realized_vol(arr, vol_window)
        ma = compute_sma(arr, trend_ma_days)
        mom = compute_multi_horizon_momentum(arr)
        vol_maps[k] = {d: float(vol[i]) for i, d in enumerate(dates)}
        trend_maps[k] = {d: bool(not math.isfinite(ma[i]) or arr[i] > ma[i]) for i, d in enumerate(dates)}
        mom_maps[k] = {d: float(mom[i]) for i, d in enumerate(dates)}
    return vol_maps, trend_maps, mom_maps
