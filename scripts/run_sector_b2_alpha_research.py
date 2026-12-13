"""Empirical Study: Sector ETF Rotation + High-Liquidity Stock 2nd-BSP Alpha Enhancement.

Tests the exact multi-layer architecture strictly causally (8-fold purged monthly Walk-Forward,
`2026-04-01 ~ 2026-12-10`):

  Layer 1: Sector ETF Momentum (`MultiMom 10/20/40D` + own `close > MA20`) as of `T-1` close -> Top 3 / Top 5 strong sectors
  Layer 2: High-Liquidity Constituents (`CausalLiquidityUniverse` Top 800 / Top 300 strictly `< T`)
  Layer 3: Daily Uptrend Confirmation (`close > MA20`, rising `MA20`, `MA20 > MA60`) as of `T-1` close
  Layer 4: 30M 2nd-BSP Pullback Confirmation (`strategy_demo9_quality_buy`)
  Layer 5: Pure Cross-Sectional Sector-Relative Alpha Model predicting:
             y = Stock_Net_Ret(T+1 open -> T+1+H close) - Matched_Sector_ETF_Net_Ret(T+1 open -> T+1+H close)

Every stage and model is audited against BOTH:
  - Holding the Matched Sector ETF directly (`Alpha_vs_ETF > 0`, 5-day moving-block bootstrap 95% CI & `P(Alpha > 0)`)
  - Randomly picking a constituent inside the exact same strong-sector pool (200-seed fixed-slot permutation `p-value`)
  - End-to-end daily-marked portfolio showdown against Pure 5-Tranche `MultiMom + InvVol` Sector ETF!
"""
from __future__ import annotations

import json
import math
import sys
import time
from bisect import bisect_left
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Common.ModelUniverse import EQUITY_UNIVERSE, QUALITY_MODEL_DIRECTORIES
from Debug.bsp_liquidity_pool import CausalLiquidityUniverse
from Debug.bsp_portfolio_backtest import (
    DEFAULT_DB_PATH,
    _norm_bar_time,
    _norm_date,
    load_industry_map_from_db,
)
from Debug.bsp_two_layer_model import strip_market_timing_columns
from Debug.etf_rotation import (
    CURATED_SECTOR_POOL,
    RotationConfig,
    build_score_matrix,
    load_tracked_index_daily_bars,
    run_etf_rotation_backtest,
)
from Debug.sector_stock_alpha import (
    SECTOR_TO_TDX_INDUSTRIES,
    build_causal_stock_sector_features_and_labels,
    build_industry_to_sectors_map,
    compute_causal_sector_rankings,
    load_stock_daily_bars_map,
    match_stock_to_active_strong_sector,
    precompute_causal_daily_series,
)
from scripts.run_liquidity_pool_ablation import load_libsvm_matrix

MODEL_ROOT = ROOT_DIR / "Debug" / "model_output"
OUT_DIR = MODEL_ROOT / "sector_b2_alpha_research"

SF_FEATURE_COLS: Tuple[str, ...] = (
    "sf_dist_ma20",
    "sf_dist_ma60",
    "sf_ma20_slope5",
    "sf_rel_ret_5d",
    "sf_rel_ret_10d",
    "sf_rel_ret_20d",
    "sf_stock_ret_5d",
    "sf_stock_ret_20d",
    "sf_rel_vol_20d",
    "sf_vol20_stock",
    "sf_amt_ratio_5_20",
    "sf_log_amt20",
)

MONTHLY_FOLDS: Tuple[Tuple[str, str, str], ...] = (
    ("2026-04", "2026-04-01", "2026-04-30"),
    ("2026-05", "2026-05-01", "2026-05-31"),
    ("2026-06", "2026-06-01", "2026-06-30"),
    ("2026-07", "2026-07-01", "2026-07-31"),
    ("2026-08", "2026-08-01", "2026-08-31"),
    ("2026-09", "2026-09-01", "2026-09-30"),
    ("2026-10", "2026-10-01", "2026-10-31"),
    ("2026-11_12", "2026-11-01", "2026-12-10"),
)


def _block_bootstrap_daily_mean(
    df_sub: pd.DataFrame,
    val_col: str,
    *,
    date_col: str = "decision_date",
    block_size: int = 5,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """5-day moving-block bootstrap on daily mean `val_col` (respects same-day cross-sectional correlation!)."""
    if df_sub.empty:
        return {"ci95_low": None, "ci95_high": None, "prob_pos": None, "n_days": 0}
    day_means = df_sub.groupby(date_col)[val_col].mean().sort_index().to_numpy(dtype=np.float64)
    n_days = len(day_means)
    if n_days < 5:
        return {"ci95_low": None, "ci95_high": None, "prob_pos": None, "n_days": int(n_days)}

    rng = np.random.default_rng(seed)
    blk = max(1, min(block_size, n_days))
    n_blocks = int(math.ceil(n_days / blk))
    max_start = max(1, n_days - blk + 1)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + blk) for s in starts])[:n_days]
        boot_means[b] = float(np.mean(day_means[idx]))
    return {
        "ci95_low": round(float(np.percentile(boot_means, 2.5)), 5),
        "ci95_high": round(float(np.percentile(boot_means, 97.5)), 5),
        "prob_pos": round(float(np.mean(boot_means > 0.0)), 4),
        "n_days": int(n_days),
    }


def _summarize_alpha_slice(df_slice: pd.DataFrame, horizon: int) -> Dict[str, Any]:
    s_col = f"stock_net_ret_{horizon}d"
    e_col = f"etf_net_ret_{horizon}d"
    a_col = f"alpha_vs_etf_{horizon}d"
    valid = df_slice[df_slice[a_col].notna()].copy()
    if valid.empty:
        return {"n": 0, "n_days": 0}
    boot = _block_bootstrap_daily_mean(valid, a_col)
    day_mean_alpha = float(valid.groupby("decision_date")[a_col].mean().mean())
    return {
        "n": int(len(valid)),
        "n_days": int(valid["decision_date"].nunique()),
        "mean_stock_bps": round(float(valid[s_col].mean()) * 10_000.0, 1),
        "mean_etf_bps": round(float(valid[e_col].mean()) * 10_000.0, 1),
        "mean_alpha_bps": round(float(valid[a_col].mean()) * 10_000.0, 1),
        "day_mean_alpha_bps": round(day_mean_alpha * 10_000.0, 1),
        "median_alpha_bps": round(float(valid[a_col].median()) * 10_000.0, 1),
        "win_vs_etf": round(float((valid[a_col] > 0.0).mean()), 4),
        "alpha_ci95_low_bps": round(boot["ci95_low"] * 10_000.0, 1) if boot["ci95_low"] is not None else None,
        "alpha_ci95_high_bps": round(boot["ci95_high"] * 10_000.0, 1) if boot["ci95_high"] is not None else None,
        "prob_alpha_pos": boot["prob_pos"],
    }


def _within_day_permutation_test(
    df_pool: pd.DataFrame,
    score_col: str,
    alpha_col: str,
    *,
    top_pct: float = 0.25,
    min_score: Optional[float] = 0.0,
    n_seeds: int = 200,
) -> Dict[str, Any]:
    """Audit pure ML stock selection inside strong sectors: lock exact daily pick counts, randomize stocks."""
    work = df_pool[df_pool[score_col].notna() & df_pool[alpha_col].notna()].copy()
    if work.empty:
        return {"sel_n": 0}

    sel_idx: List[int] = []
    day_counts: Dict[str, int] = {}
    day_groups: Dict[str, np.ndarray] = {}
    for d, grp in work.groupby("decision_date"):
        arr_a = grp[alpha_col].to_numpy(dtype=np.float64)
        day_groups[str(d)] = arr_a
        grp_s = grp.sort_values(score_col, ascending=False)
        k = max(1, int(math.ceil(len(grp_s) * float(top_pct))))
        top_part = grp_s.iloc[:k]
        if min_score is not None:
            top_part = top_part[top_part[score_col] >= float(min_score)]
        if len(top_part) > 0:
            sel_idx.extend(top_part.index.tolist())
            day_counts[str(d)] = len(top_part)

    if not sel_idx:
        return {"sel_n": 0}

    sel = work.loc[sel_idx]
    sel_alpha = float(sel[alpha_col].mean())
    sel_day_alpha = float(sel.groupby("decision_date")[alpha_col].mean().mean())
    boot = _block_bootstrap_daily_mean(sel, alpha_col)

    # 200-seed fixed-slot random permutation inside exact same dates & pool
    rng = np.random.default_rng(2026)
    perm_means = np.empty(n_seeds, dtype=np.float64)
    active_days = list(day_counts.keys())
    for s in range(n_seeds):
        picks_sum = 0.0
        picks_n = 0
        for d in active_days:
            arr = day_groups[d]
            k = day_counts[d]
            if k >= len(arr):
                picks_sum += float(np.sum(arr))
                picks_n += len(arr)
            else:
                idx = rng.choice(len(arr), size=k, replace=False)
                picks_sum += float(np.sum(arr[idx]))
                picks_n += k
        perm_means[s] = picks_sum / max(picks_n, 1)

    p_val = float((1 + np.sum(perm_means >= sel_alpha)) / (n_seeds + 1))

    # Daily Spearman Rank IC
    ics = []
    for _d, grp in work.groupby("decision_date"):
        if len(grp) < 6:
            continue
        sc = grp[score_col].to_numpy(dtype=float)
        al = grp[alpha_col].to_numpy(dtype=float)
        if np.std(sc) < 1e-12 or np.std(al) < 1e-12:
            continue
        rho, _ = spearmanr(sc, al)
        if math.isfinite(rho):
            ics.append(float(rho))

    return {
        "sel_n": int(len(sel)),
        "sel_days": int(sel["decision_date"].nunique()),
        "daily_ic_mean": round(float(np.mean(ics)), 4) if ics else None,
        "daily_ic_ir": round(float(np.mean(ics) / max(np.std(ics, ddof=1), 1e-9)), 3) if len(ics) > 1 else None,
        "sel_stock_bps": round(float(sel[alpha_col.replace("alpha_vs_etf", "stock_net_ret")].mean()) * 10_000.0, 1),
        "sel_etf_bps": round(float(sel[alpha_col.replace("alpha_vs_etf", "etf_net_ret")].mean()) * 10_000.0, 1),
        "sel_alpha_bps": round(sel_alpha * 10_000.0, 1),
        "sel_day_alpha_bps": round(sel_day_alpha * 10_000.0, 1),
        "win_vs_etf": round(float((sel[alpha_col] > 0.0).mean()), 4),
        "perm_mean_bps": round(float(np.mean(perm_means)) * 10_000.0, 1),
        "ml_lift_vs_perm_bps": round((sel_alpha - float(np.mean(perm_means))) * 10_000.0, 1),
        "perm_p_value": round(p_val, 4),
        "alpha_ci95_low_bps": round(boot["ci95_low"] * 10_000.0, 1) if boot["ci95_low"] is not None else None,
        "alpha_ci95_high_bps": round(boot["ci95_high"] * 10_000.0, 1) if boot["ci95_high"] is not None else None,
        "prob_alpha_pos": boot["prob_pos"],
    }


def _simulate_rolling_stock_etf_portfolio(
    *,
    eval_dates: List[str],
    etf_nav_by_date: Dict[str, float],
    picks_by_entry_date: Dict[str, List[Dict[str, Any]]],
    stock_series_map: Dict[str, Dict[str, Any]],
    hold_days: int = 5,
    max_positions: int = 6,
    satellite_weight: float = 1.0,
    stock_comm: float = 0.00015,
    stock_stamp: float = 0.0005,
    stock_slip_bps: float = 5.0,
) -> Dict[str, Any]:
    """Simulate a daily-marked portfolio where `satellite_weight` rotates into selected 2nd-BSP stocks
    (held `hold_days`, exact A-share stock friction) and any remaining capital (`1 - deployed`) stays
    invested in the 5-Tranche Sector ETF benchmark (`etf_nav_by_date`) — ZERO idle cash drag!

    When `satellite_weight = 1.0` and `idle_in_etf = False`, idle cash earns 0%.
    Here we report BOTH pure-stock (idle=0%) and Core-Satellite (idle in Pure Sector ETF) modes cleanly!
    """
    if not eval_dates:
        return {}
    # We run two exact accounting tracks in one pass:
    # 1. `idle_in_etf=True` (Core-Satellite: unallocated capital stays in Pure 5-Tranche Sector ETF!)
    # 2. `idle_in_etf=False` (Standalone Stock Sleeve: unallocated capital sits in 0% cash)
    results = {}
    slip = stock_slip_bps / 10_000.0

    for mode_name, idle_in_etf in (("core_satellite", True), ("standalone_cash", False)):
        cash_or_etf_units = 1_000_000.0
        etf0 = etf_nav_by_date.get(eval_dates[0], 1.0)
        if idle_in_etf:
            cash_or_etf_units = 1_000_000.0 / max(etf0, 1e-8)

        open_pos: List[Dict[str, Any]] = []  # {code, shares, exit_date, entry_open}
        nav_vals: List[float] = []
        exposures: List[float] = []
        n_trades = 0
        prev_etf_nav = etf0

        for idx_d, d in enumerate(eval_dates):
            cur_etf_nav = etf_nav_by_date.get(d, prev_etf_nav)
            prev_etf_nav = cur_etf_nav

            # 1. Buy new entries scheduled for today's OPEN (`entry_date == d`)
            cands = picks_by_entry_date.get(d, [])
            held_codes = {p["code"] for p in open_pos}
            # Compute current total equity at today's open (approx via prev close / open)
            def _cur_idle_val() -> float:
                return (cash_or_etf_units * cur_etf_nav) if idle_in_etf else cash_or_etf_units

            open_mv = 0.0
            for p in open_pos:
                ss = stock_series_map.get(p["code"])
                if ss and d in ss["date_to_idx"]:
                    open_mv += p["shares"] * ss["opens"][ss["date_to_idx"][d]]
                else:
                    open_mv += p["shares"] * p["last_px"]
            eq_open = _cur_idle_val() + open_mv
            slot_budget = (eq_open * float(satellite_weight)) / float(max_positions)

            for cand in cands:
                if len(open_pos) >= max_positions:
                    break
                c = cand["code"]
                if c in held_codes:
                    continue
                ss = stock_series_map.get(c)
                if not ss or d not in ss["date_to_idx"]:
                    continue
                i_ent = ss["date_to_idx"][d]
                op = float(ss["opens"][i_ent])
                if op <= 0:
                    continue
                avail = _cur_idle_val()
                spend = min(slot_budget, avail)
                if spend < 1000.0:
                    continue
                buy_px = op * (1.0 + slip)
                shares = (spend / (1.0 + stock_comm)) / buy_px
                cost = shares * buy_px * (1.0 + stock_comm)
                if idle_in_etf:
                    cash_or_etf_units = max(0.0, cash_or_etf_units - cost / max(cur_etf_nav, 1e-8))
                else:
                    cash_or_etf_units = max(0.0, cash_or_etf_units - cost)
                exit_idx = min(len(ss["dates"]) - 1, i_ent + hold_days - 1)
                open_pos.append(
                    {
                        "code": c,
                        "shares": shares,
                        "exit_date": ss["dates"][exit_idx],
                        "last_px": op,
                    }
                )
                held_codes.add(c)
                n_trades += 1

            # 2. Mark to market at CLOSE & close matured positions (`exit_date <= d`)
            still_open: List[Dict[str, Any]] = []
            stock_mv_close = 0.0
            for p in open_pos:
                ss = stock_series_map.get(p["code"])
                cl = p["last_px"]
                if ss and d in ss["date_to_idx"]:
                    cl = float(ss["closes"][ss["date_to_idx"][d]])
                    p["last_px"] = cl
                if d >= p["exit_date"]:
                    sell_px = cl * (1.0 - slip)
                    net_proc = p["shares"] * sell_px * (1.0 - stock_comm - stock_stamp)
                    if idle_in_etf:
                        cash_or_etf_units += net_proc / max(cur_etf_nav, 1e-8)
                    else:
                        cash_or_etf_units += net_proc
                else:
                    stock_mv_close += p["shares"] * cl
                    still_open.append(p)
            open_pos = still_open

            idle_close = (cash_or_etf_units * cur_etf_nav) if idle_in_etf else cash_or_etf_units
            tot_eq = idle_close + stock_mv_close
            nav_vals.append(tot_eq / 1_000_000.0)
            exposures.append(stock_mv_close / max(tot_eq, 1e-8))

        arr = np.array(nav_vals, dtype=np.float64)
        rets = np.diff(arr) / arr[:-1] if len(arr) > 1 else np.array([0.0])
        pk = np.maximum.accumulate(arr)
        mdd = float(np.min((arr - pk) / pk))
        sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
        sharpe = float((np.mean(rets) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
        results[mode_name] = {
            "total_return": round(float(arr[-1] - 1.0), 5),
            "max_drawdown": round(mdd, 5),
            "sharpe": round(sharpe, 3),
            "avg_stock_weight": round(float(np.mean(exposures)), 4),
            "n_trades": int(n_trades),
        }
    return results


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 80, flush=True)
    print("行业 ETF 轮动 + 个股 30M 二买超额收益（Stock - Sector ETF）严格因果 8 折 WF 实证", flush=True)
    print("=" * 80, flush=True)

    # 1. Load 26 curated sector ETF indices & compute strictly causal MultiMom daily rankings
    all_sec_bars, sec_names = load_tracked_index_daily_bars(codes=None, db_path=DEFAULT_DB_PATH)
    cur_sec_bars = {c: all_sec_bars[c] for c in CURATED_SECTOR_POOL if c in all_sec_bars}
    bench_bars = all_sec_bars["000300.SH"]
    sec_dates, sec_ranked_by_date = compute_causal_sector_rankings(cur_sec_bars, strategy_type="multi_mom", abs_ma_days=20)
    sec_series_map = {
        c: precompute_causal_daily_series({b.date: (b.open, b.high, b.low, b.close, b.volume) for b in blist})
        for c, blist in cur_sec_bars.items()
    }
    ind_to_sectors = build_industry_to_sectors_map(SECTOR_TO_TDX_INDUSTRIES)
    industry_map = load_industry_map_from_db(DEFAULT_DB_PATH)
    print(f"加载 26 正交行业指数完成 ({len(cur_sec_bars)} 只, {len(sec_dates)} 日)", flush=True)

    # 2. Load 30M 2nd-BSP dataset (`strategy_demo9_quality_buy`, 96,808 rows) + stripped pure CS features
    dir_name = QUALITY_MODEL_DIRECTORIES[EQUITY_UNIVERSE][("second", "buy")]
    model_dir = MODEL_ROOT / dir_name
    meta: Dict[str, int] = json.loads((model_dir / "feature.meta.json").read_text(encoding="utf-8"))
    df = pd.read_csv(model_dir / "samples.csv", dtype={"code": str})
    df["norm_decision_time"] = df["decision_time"].map(_norm_bar_time)
    df["decision_date"] = df["norm_decision_time"].map(_norm_date)
    X_full = load_libsvm_matrix(model_dir / "samples.libsvm", len(df), len(meta))
    X_chan_cs, chan_feat_names = strip_market_timing_columns(X_full, meta)
    print(f"加载 30M 二买样本: {len(df)} 行, 纯截面缠论特征: {len(chan_feat_names)} 维", flush=True)

    # Deduplicate same-stock same-day signals (keep latest causal decision_time on day T, exact EOD parity)
    df["orig_idx"] = np.arange(len(df), dtype=np.int32)
    df = df.sort_values(["decision_date", "code", "norm_decision_time"]).drop_duplicates(
        subset=["decision_date", "code"], keep="last"
    ).reset_index(drop=True)
    X_chan_cs = X_chan_cs[df["orig_idx"].to_numpy()]
    print(f"按(日期, 股票)去重后唯一 2 买日截面事件: {len(df)} 行 ({df['decision_date'].min()} ~ {df['decision_date'].max()})", flush=True)

    # 3. Causal liquidity universe (strictly < T)
    liq_uni = CausalLiquidityUniverse.from_db(
        df["decision_date"].unique().tolist(),
        db_path=DEFAULT_DB_PATH,
        lookback_days=20,
    )
    df["industry"] = df["code"].map(lambda c: industry_map.get(c, ""))
    df["liq_rank_t1"] = [liq_uni.rank_of(c, d) or 999_999 for c, d in zip(df["code"], df["decision_date"])]

    # Map every row to its T-1 sector ranking (both "best active Top-5/Top-3 strong sector" AND "any own sector")
    sec_dates_sorted = sorted(sec_ranked_by_date.keys())
    top5_sec_code: List[str] = []
    top5_sec_rank: List[int] = []
    top5_sec_score: List[float] = []
    own_sec_code: List[str] = []
    own_sec_rank: List[int] = []

    for ind, d in zip(df["industry"].tolist(), df["decision_date"].tolist()):
        pos = bisect_left(sec_dates_sorted, d)
        if pos <= 0 or not ind:
            top5_sec_code.append("")
            top5_sec_rank.append(99)
            top5_sec_score.append(math.nan)
            own_sec_code.append("")
            own_sec_rank.append(99)
            continue
        prev_d = sec_dates_sorted[pos - 1]
        prev_rank = sec_ranked_by_date[prev_d]
        m_top5 = match_stock_to_active_strong_sector(ind, prev_rank, top_k=5, require_abs_ok=True, ind_to_sectors=ind_to_sectors)
        if m_top5 is not None:
            top5_sec_code.append(m_top5[0])
            top5_sec_rank.append(m_top5[1])
            top5_sec_score.append(m_top5[2])
        else:
            top5_sec_code.append("")
            top5_sec_rank.append(99)
            top5_sec_score.append(math.nan)
        # Also match best own sector across ALL 26 sectors (for training-pool ablation)
        m_any = match_stock_to_active_strong_sector(ind, prev_rank, top_k=26, require_abs_ok=False, ind_to_sectors=ind_to_sectors)
        if m_any is not None:
            own_sec_code.append(m_any[0])
            own_sec_rank.append(m_any[1])
        else:
            own_sec_code.append("")
            own_sec_rank.append(99)

    df["top5_sector_code"] = top5_sec_code
    df["top5_sector_rank"] = top5_sec_rank
    df["top5_sector_score"] = top5_sec_score
    df["own_sector_code"] = own_sec_code
    df["own_sector_rank"] = own_sec_rank

    # Keep only rows that map to at least one of the 26 sectors AND are inside Top 1200 liquidity (speeds up daily load)
    mapped_mask = (df["own_sector_code"] != "") & (df["liq_rank_t1"] <= 1200)
    df = df[mapped_mask].reset_index(drop=True)
    X_chan_cs = X_chan_cs[mapped_mask.to_numpy()]
    print(f"映射至 26 行业且进入 Top1200 流动性池的二买事件: {len(df)} 行 ({df['code'].nunique()} 只股票)", flush=True)

    # 4. Load daily bars for these stocks & compute causal relative features + exact friction-adjusted Alpha_vs_ETF
    t_load = time.time()
    stock_bars_raw = load_stock_daily_bars_map(df["code"].unique().tolist(), db_path=DEFAULT_DB_PATH, start_date="2025-09-01")
    stock_series_map = {c: precompute_causal_daily_series(bd) for c, bd in stock_bars_raw.items()}
    print(f"加载个股日线并预计算因果指标完成 ({len(stock_series_map)} 只, {time.time() - t_load:.1f}s)", flush=True)

    feat_records: List[Optional[Dict[str, Any]]] = []
    for code, sig_d, sec_t5, sec_any in zip(
        df["code"].tolist(),
        df["decision_date"].tolist(),
        df["top5_sector_code"].tolist(),
        df["own_sector_code"].tolist(),
    ):
        bench_sec = sec_t5 if sec_t5 else sec_any
        s_ser = stock_series_map.get(code)
        e_ser = sec_series_map.get(bench_sec)
        if s_ser is None or e_ser is None:
            feat_records.append(None)
            continue
        feat_records.append(
            build_causal_stock_sector_features_and_labels(
                stock_series=s_ser,
                sector_series=e_ser,
                signal_date=sig_d,
                horizons=(5, 10, 20),
            )
        )

    valid_idx = [i for i, r in enumerate(feat_records) if r is not None]
    df = df.iloc[valid_idx].reset_index(drop=True)
    X_chan_cs = X_chan_cs[valid_idx]
    feat_df = pd.DataFrame([feat_records[i] for i in valid_idx])
    df = pd.concat([df, feat_df], axis=1)
    print(f"对齐 T+1 开盘个股 vs 对应行业 ETF 净收益样本: {len(df)} 行", flush=True)

    # ==================== PART 1: Funnel Diagnostic ====================
    print("\n" + "=" * 80, flush=True)
    print("PART 1: 逐层漏斗诊断 — 强势行业内买 30M 二买个股 vs 直接持有对应行业 ETF（扣真实成本与印花税）", flush=True)
    print("=" * 80, flush=True)
    eval_mask = (df["decision_date"] >= "2026-04-01") & (df["decision_date"] <= "2026-12-10")
    df_ev = df[eval_mask].copy()

    stages = [
        ("S0_AllMapped_Top800", df_ev["liq_rank_t1"] <= 800),
        ("S1_Top5Sec_Top800", (df_ev["top5_sector_rank"] <= 5) & (df_ev["liq_rank_t1"] <= 800)),
        ("S2_Top3Sec_Top800", (df_ev["top5_sector_rank"] <= 3) & (df_ev["liq_rank_t1"] <= 800)),
        ("S3_Top5Sec_Top800_MA20", (df_ev["top5_sector_rank"] <= 5) & (df_ev["liq_rank_t1"] <= 800) & df_ev["daily_above_ma20"]),
        ("S4_Top5Sec_Top800_MA20Rise", (df_ev["top5_sector_rank"] <= 5) & (df_ev["liq_rank_t1"] <= 800) & df_ev["daily_above_ma20"] & df_ev["daily_ma20_rising"]),
        ("S5_Top5Sec_Top800_BullAlign", (df_ev["top5_sector_rank"] <= 5) & (df_ev["liq_rank_t1"] <= 800) & df_ev["daily_bull_align"]),
        ("S6_Top3Sec_Top800_MA20", (df_ev["top5_sector_rank"] <= 3) & (df_ev["liq_rank_t1"] <= 800) & df_ev["daily_above_ma20"]),
        ("S7_Top5Sec_Top300_MA20", (df_ev["top5_sector_rank"] <= 5) & (df_ev["liq_rank_t1"] <= 300) & df_ev["daily_above_ma20"]),
        ("S8_Top3Sec_Top300_MA20", (df_ev["top5_sector_rank"] <= 3) & (df_ev["liq_rank_t1"] <= 300) & df_ev["daily_above_ma20"]),
    ]

    funnel_rows: List[Dict[str, Any]] = []
    for h in (5, 10, 20):
        print(f"\n--- 持有期 H = {h} 交易日 (2026-04 ~ 2026-12 OOS 期) ---", flush=True)
        for sname, smask in stages:
            st = _summarize_alpha_slice(df_ev[smask], h)
            funnel_rows.append({"horizon_d": h, "stage": sname, **st})
            if st["n"] > 0:
                print(
                    f"  {sname:<28} N={st['n']:5d} ({st['n_days']:3d}d) | "
                    f"Stock={st['mean_stock_bps']:+6.1f}bp vs ETF={st['mean_etf_bps']:+6.1f}bp | "
                    f"Alpha={st['mean_alpha_bps']:+6.1f}bp (DayMean={st['day_mean_alpha_bps']:+6.1f}bp, "
                    f"Med={st['median_alpha_bps']:+6.1f}bp, Win>ETF={st['win_vs_etf']:.1%}) | "
                    f"95%CI=[{st['alpha_ci95_low_bps']:+.1f},{st['alpha_ci95_high_bps']:+.1f}]bp P(>0)={st['prob_alpha_pos']:.1%}",
                    flush=True,
                )
    pd.DataFrame(funnel_rows).to_csv(OUT_DIR / "part1_funnel_alpha_vs_etf.csv", index=False)

    # ==================== PART 2: 8-Fold Purged Walk-Forward ML Sector-Relative Alpha ====================
    print("\n" + "=" * 80, flush=True)
    print("PART 2: 8 折月度 Purged Walk-Forward 纯截面超额收益模型 (Target: Stock_Net - Sector_ETF_Net)", flush=True)
    print("=" * 80, flush=True)

    X_sf = df[list(SF_FEATURE_COLS)].to_numpy(dtype=np.float64)
    X_comb = np.hstack([X_chan_cs, X_sf])
    comb_names = list(chan_feat_names) + list(SF_FEATURE_COLS)

    # Zero-ML Pullback-Leader Rule (standardized within-day):
    # favors stocks with 20D sector outperformance + short-term 5D relative pullback + volume contraction
    df["rule_pullback_score"] = (
        0.5 * df["sf_rel_ret_20d"].fillna(0.0)
        - 1.0 * df["sf_rel_ret_5d"].fillna(0.0)
        - 0.1 * (df["sf_amt_ratio_5_20"].fillna(1.0) - 1.0)
    )

    # Train 8-fold purged WF models for H = 5d and H = 10d
    wf_rows: List[Dict[str, Any]] = []
    fold_detail_rows: List[Dict[str, Any]] = []
    oos_preds: Dict[str, np.ndarray] = {}

    for h in (5, 10):
        a_col = f"alpha_vs_etf_{h}d"
        ex_col = f"exit_date_{h}d"
        y_all = df[a_col].to_numpy(dtype=np.float64)
        ex_all = df[ex_col].astype(str).to_numpy()
        d_all = df["decision_date"].astype(str).to_numpy()
        is_top800_ma20 = ((df["liq_rank_t1"] <= 800) & df["daily_above_ma20"]).to_numpy()
        is_top5_sec = (df["top5_sector_rank"] <= 5).to_numpy()

        model_keys = (
            f"M2_Ridge_Top5Only_{h}d",
            f"M3_Ridge_AllSec_{h}d",
            f"M4_HGB_AllSec_{h}d",
            f"M5_SFOnly_Ridge_{h}d",
            f"M6_Blend_RidgeHGB_{h}d",
        )
        for mk in model_keys:
            oos_preds[mk] = np.full(len(df), np.nan, dtype=np.float64)

        for fname, f_start, f_end in MONTHLY_FOLDS:
            test_mask = (d_all >= f_start) & (d_all <= f_end)
            # Strict purge: training rows must EXIT strictly before fold start
            base_tr = (ex_all != "") & (ex_all < f_start) & np.isfinite(y_all) & is_top800_ma20
            tr_top5 = base_tr & is_top5_sec
            tr_all = base_tr

            # Winsorize heavy-tail single-stock alpha at +-15% for robust regression
            y_clip = np.clip(y_all, -0.15, 0.15)

            if np.sum(tr_top5) >= 80:
                p_r_t5 = Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("reg", Ridge(alpha=500.0)),
                ])
                p_r_t5.fit(X_comb[tr_top5], y_clip[tr_top5])
                oos_preds[f"M2_Ridge_Top5Only_{h}d"][test_mask] = p_r_t5.predict(X_comb[test_mask])

            if np.sum(tr_all) >= 200:
                p_r_all = Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("reg", Ridge(alpha=1000.0)),
                ])
                p_r_all.fit(X_comb[tr_all], y_clip[tr_all])
                pred_r = p_r_all.predict(X_comb[test_mask])
                oos_preds[f"M3_Ridge_AllSec_{h}d"][test_mask] = pred_r

                p_sf = Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("reg", Ridge(alpha=300.0)),
                ])
                p_sf.fit(X_sf[tr_all], y_clip[tr_all])
                oos_preds[f"M5_SFOnly_Ridge_{h}d"][test_mask] = p_sf.predict(X_sf[test_mask])

                hgb = HistGradientBoostingRegressor(
                    max_depth=3,
                    max_leaf_nodes=12,
                    min_samples_leaf=80,
                    learning_rate=0.04,
                    max_iter=150,
                    l2_regularization=10.0,
                    random_state=42,
                )
                hgb.fit(X_comb[tr_all], y_clip[tr_all])
                pred_h = hgb.predict(X_comb[test_mask])
                oos_preds[f"M4_HGB_AllSec_{h}d"][test_mask] = pred_h
                oos_preds[f"M6_Blend_RidgeHGB_{h}d"][test_mask] = 0.5 * pred_r + 0.5 * pred_h

        for mk in model_keys:
            df[mk] = oos_preds[mk]

        # Evaluate ALL models on OOS Top-5 Strong Sector × Top800 × Daily MA20 pool (AND Top-3 Strong Sector)
        for pool_label, pool_cond in (
            ("Top5Sec_Top800_MA20", eval_mask & (df["top5_sector_rank"] <= 5) & (df["liq_rank_t1"] <= 800) & df["daily_above_ma20"]),
            ("Top3Sec_Top800_MA20", eval_mask & (df["top5_sector_rank"] <= 3) & (df["liq_rank_t1"] <= 800) & df["daily_above_ma20"]),
        ):
            sub_pool = df[pool_cond].copy()
            print(f"\n--- H={h}d | OOS 池: {pool_label} (N={len(sub_pool)}) ---", flush=True)
            base_st = _summarize_alpha_slice(sub_pool, h)
            print(
                f"  [M0_All_Filtered       ] N={base_st['n']:4d} | Stock={base_st['mean_stock_bps']:+6.1f}bp "
                f"ETF={base_st['mean_etf_bps']:+6.1f}bp | Alpha={base_st['mean_alpha_bps']:+6.1f}bp "
                f"Win>ETF={base_st['win_vs_etf']:.1%} P(>0)={base_st['prob_alpha_pos']:.1%}",
                flush=True,
            )
            eval_models = (
                ("M1_Rule_Pullback", "rule_pullback_score", None),
                ("M2_Ridge_Top5Only", f"M2_Ridge_Top5Only_{h}d", 0.0),
                ("M3_Ridge_AllSec", f"M3_Ridge_AllSec_{h}d", 0.0),
                ("M4_HGB_AllSec", f"M4_HGB_AllSec_{h}d", 0.0),
                ("M5_SFOnly_Ridge", f"M5_SFOnly_Ridge_{h}d", 0.0),
                ("M6_Blend_RidgeHGB", f"M6_Blend_RidgeHGB_{h}d", 0.0),
            )
            for mlabel, scol, min_sc in eval_models:
                res_m = _within_day_permutation_test(sub_pool, scol, a_col, top_pct=0.25, min_score=min_sc, n_seeds=200)
                wf_rows.append({"horizon_d": h, "pool": pool_label, "model": mlabel, **res_m})
                if res_m.get("sel_n", 0) > 0:
                    print(
                        f"  [{mlabel:<22}] IC={res_m['daily_ic_mean']:+.4f} (IR={res_m['daily_ic_ir']:+.2f}) | "
                        f"Top25% N={res_m['sel_n']:4d} ({res_m['sel_days']:3d}d) | "
                        f"Stock={res_m['sel_stock_bps']:+6.1f}bp ETF={res_m['sel_etf_bps']:+6.1f}bp | "
                        f"Alpha={res_m['sel_alpha_bps']:+6.1f}bp (95%CI[{res_m['alpha_ci95_low_bps']:+.0f},{res_m['alpha_ci95_high_bps']:+.0f}], "
                        f"P>0={res_m['prob_alpha_pos']:.1%}) | PermLift={res_m['ml_lift_vs_perm_bps']:+6.1f}bp p={res_m['perm_p_value']:.3f}",
                        flush=True,
                    )

            # Per-fold breakdown for M6_Blend_RidgeHGB on Top5Sec_Top800_MA20
            if pool_label == "Top5Sec_Top800_MA20":
                scol_b = f"M6_Blend_RidgeHGB_{h}d"
                for fname, f_start, f_end in MONTHLY_FOLDS:
                    fsub = sub_pool[(sub_pool["decision_date"] >= f_start) & (sub_pool["decision_date"] <= f_end)]
                    fst = _within_day_permutation_test(fsub, scol_b, a_col, top_pct=0.25, min_score=0.0, n_seeds=50)
                    fold_detail_rows.append({"horizon_d": h, "fold": fname, "pool_n": len(fsub), **fst})

    pd.DataFrame(wf_rows).to_csv(OUT_DIR / "part2_wf_models_alpha_vs_etf.csv", index=False)
    pd.DataFrame(fold_detail_rows).to_csv(OUT_DIR / "part2_wf_fold_breakdown.csv", index=False)

    # ==================== PART 3: End-to-End Portfolio Showdown vs Pure 5-Tranche Sector ETF ====================
    print("\n" + "=" * 80, flush=True)
    print("PART 3: 组合端到端实盘对决 (2026-04-01 ~ 2026-12-10) — 纯 5-Tranche 行业 ETF vs 二买增强组合", flush=True)
    print("=" * 80, flush=True)

    # Compute exact Pure 5-Tranche MultiMom + InvVol ETF NAV over `2026-04-01 ~ 2026-12-10`
    eval_dates = sorted(b.date for b in bench_bars if "2026-04-01" <= b.date <= "2026-12-10")
    _, sc_etf, ab_etf, vol_etf = build_score_matrix(cur_sec_bars, strategy_type="multi_mom", abs_ma_days=20)
    phase_res = [
        run_etf_rotation_backtest(
            cur_sec_bars,
            sc_etf,
            ab_etf,
            vol_etf,
            RotationConfig(
                top_k=3,
                hold_rank_buffer=5,
                rebalance_freq_days=5,
                absolute_trend_filter=True,
                abs_ma_days=20,
                sizing_mode="inv_vol",
                start_date=eval_dates[off],
                end_date="2026-12-10",
            ),
            benchmark_bars=bench_bars,
        )
        for off in range(5)
    ]
    common_d = sorted(set.intersection(*[{p.date for p in r.daily_nav} for r in phase_res]))
    nav_maps = [{p.date: p.nav for p in r.daily_nav} for r in phase_res]
    bases = [nm[common_d[0]] for nm in nav_maps]
    etf_5t_nav = {d: float(np.mean([nm[d] / b for nm, b in zip(nav_maps, bases)])) for d in common_d}
    etf_arr = np.array([etf_5t_nav[d] for d in common_d], dtype=np.float64)
    etf_rets = np.diff(etf_arr) / etf_arr[:-1]
    etf_pk = np.maximum.accumulate(etf_arr)
    etf_mdd = float(np.min((etf_arr - etf_pk) / etf_pk))
    etf_sh = float((np.mean(etf_rets) / np.std(etf_rets, ddof=1)) * math.sqrt(252.0))
    b_map = {b.date: b.close for b in bench_bars}
    csi_ret_oos = float(b_map[common_d[-1]] / b_map[common_d[0]] - 1.0)
    print(
        f"  [P0_Pure_ETF_5Tranche  ] ret={etf_arr[-1]-1:+.2%} mdd={etf_mdd:+.2%} sh={etf_sh:+.2f} | "
        f"(同期沪深300: {csi_ret_oos:+.2%})",
        flush=True,
    )

    portfolio_rows: List[Dict[str, Any]] = [
        {
            "portfolio": "P0_Pure_ETF_5Tranche",
            "mode": "pure_etf",
            "horizon_d": 5,
            "total_return": round(float(etf_arr[-1] - 1.0), 5),
            "excess_vs_etf": 0.0,
            "max_drawdown": round(etf_mdd, 5),
            "sharpe": round(etf_sh, 3),
            "avg_stock_weight": 0.0,
            "n_trades": 0,
        }
    ]

    pool_oos = df[eval_mask & (df["top5_sector_rank"] <= 5) & (df["liq_rank_t1"] <= 800) & df["daily_above_ma20"]].copy()
    for h in (5, 10):
        for pname, scol, top_pct, min_sc, sat_w in (
            (f"P1_AllStrongB2_H{h}", None, 1.0, None, 0.50),
            (f"P2_MLBlend_Top25_Sat50_H{h}", f"M6_Blend_RidgeHGB_{h}d", 0.25, 0.0, 0.50),
            (f"P3_MLBlend_Top25_Sat100_H{h}", f"M6_Blend_RidgeHGB_{h}d", 0.25, 0.0, 1.00),
            (f"P4_RidgeAll_Top25_Sat50_H{h}", f"M3_Ridge_AllSec_{h}d", 0.25, 0.0, 0.50),
            (f"P5_RulePullback_Top25_Sat50_H{h}", "rule_pullback_score", 0.25, None, 0.50),
        ):
            picks_by_entry: Dict[str, List[Dict[str, Any]]] = {}
            for d_sig, grp in pool_oos.groupby("decision_date"):
                if scol is None:
                    sub = grp.sort_values("liq_rank_t1", ascending=True)
                else:
                    g2 = grp[grp[scol].notna()].sort_values(scol, ascending=False)
                    k = max(1, int(math.ceil(len(g2) * top_pct)))
                    sub = g2.iloc[:k]
                    if min_sc is not None:
                        sub = sub[sub[scol] >= min_sc]
                for _, r in sub.iterrows():
                    ed = str(r["entry_date"])
                    if ed in etf_5t_nav:
                        picks_by_entry.setdefault(ed, []).append({"code": str(r["code"])})

            sim = _simulate_rolling_stock_etf_portfolio(
                eval_dates=common_d,
                etf_nav_by_date=etf_5t_nav,
                picks_by_entry_date=picks_by_entry,
                stock_series_map=stock_series_map,
                hold_days=h,
                max_positions=6,
                satellite_weight=sat_w,
            )
            for mode_k in ("core_satellite", "standalone_cash"):
                st = sim[mode_k]
                ex_etf = round(st["total_return"] - float(etf_arr[-1] - 1.0), 5)
                portfolio_rows.append(
                    {
                        "portfolio": pname,
                        "mode": mode_k,
                        "horizon_d": h,
                        **st,
                        "excess_vs_etf": ex_etf,
                    }
                )
            cs = sim["core_satellite"]
            sc_only = sim["standalone_cash"]
            print(
                f"  [{pname:<30}] CoreSat(ETF底仓+二买卫星): ret={cs['total_return']:+.2%} "
                f"(vsETF={cs['total_return']-(etf_arr[-1]-1):+.2%}) mdd={cs['max_drawdown']:+.2%} sh={cs['sharpe']:+.2f} "
                f"stkW={cs['avg_stock_weight']:.0%} tr={cs['n_trades']} | "
                f"Standalone(纯个股): ret={sc_only['total_return']:+.2%} mdd={sc_only['max_drawdown']:+.2%} sh={sc_only['sharpe']:+.2f}",
                flush=True,
            )

    pd.DataFrame(portfolio_rows).to_csv(OUT_DIR / "part3_portfolio_showdown.csv", index=False)

    # Save concise JSON summary
    summary = {
        "eval_window": [common_d[0], common_d[-1]],
        "trading_days": len(common_d),
        "csi300_return": round(csi_ret_oos, 5),
        "pure_etf_5tranche": {
            "total_return": round(float(etf_arr[-1] - 1.0), 5),
            "max_drawdown": round(etf_mdd, 5),
            "sharpe": round(etf_sh, 3),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n研究全部完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
