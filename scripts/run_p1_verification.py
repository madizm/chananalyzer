"""P1.1 & P1.2 Verification Suite (post-P0 causality fixes).

Implements the exact audit experiments specified in `docs/bsp_ml_research_report.md` Section 7.3:
  - P1.1: Fixed-candidate, fixed-risk-control comparison of `all` vs `top800` vs `50/50 blend`
          on the production OOS window (`2026/09/10 ~ 2026/12/09`, actual end `12/09 15:00`)
          under BOTH `next_open` (intraday 30M) and `eod_next_open` (18:30 post-market -> next day open).
  - P1.2a: Within-timestamp fixed-count rank permutation ablation (20 seeds) isolating pure
           cross-sectional stock-selection net Alpha from exposure/timing effects.
  - P1.2b: Strictly non-overlapping expanding monthly Walk-Forward (`2026-04` .. `2026-11/12`,
           8 folds, ~170 trading days) with exact label-end-time purging (`window_close_time < fold_start`),
           stitched portfolio backtests (`next_open` & `eod_next_open`), within-timestamp permutation
           over the full 8-month WF stream, and 5-trading-day moving-block bootstrap uncertainty CIs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Common.ModelUniverse import EQUITY_UNIVERSE, MODEL_DIRECTORIES, QUALITY_MODEL_DIRECTORIES
from Debug.bsp_liquidity_pool import CausalLiquidityUniverse
from Debug.bsp_model_core import (
    HGB_MODEL_PARAMS,
    build_bsp_estimator,
    compute_daily_cs_auc,
    compute_quality_sample_weights,
    fit_estimator_with_weights,
)
from Debug.bsp_portfolio_backtest import (
    DEFAULT_BENCHMARK_CODE,
    DEFAULT_DB_PATH,
    BacktestConfig,
    Bar,
    DailyNavPoint,
    SignalCandidate,
    _ALIGN_KEY_COLS,
    _filter_candidates_by_rolling_percentile,
    _norm_bar_time,
    _norm_date,
    load_bars_from_db,
    load_industry_map_from_db,
    run_portfolio_backtest,
)
from scripts.run_liquidity_pool_ablation import _build_lightweight_samples, load_group_dataset

MODEL_ROOT = ROOT_DIR / "Debug" / "model_output"
OUT_DIR = MODEL_ROOT / "p1_verification"


def _build_frozen_presets(
    *,
    start_time: str,
    end_time: str,
    exec_mode: str,
    quality_top_pct: Optional[float] = 0.05,
    liquidity_top_n: Optional[int] = 300,
) -> Dict[str, BacktestConfig]:
    """Frozen production-candidate presets (11, 12, 13, 14) with identical risk controls."""
    common = dict(
        initial_capital=1_000_000.0,
        exec_mode=exec_mode,
        max_positions=10,
        allowed_groups=("first",),
        quality_top_pct=quality_top_pct,
        percentile_lookback_days=20,
        percentile_min_history=30,
        liquidity_top_n=liquidity_top_n,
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
    )
    return {
        "11_top300_roll05": BacktestConfig(**common, regime_mode="none"),
        "12_top300_ma40": BacktestConfig(**common, regime_mode="csi300_ma", regime_ma_bars=40),
        "13_top300_ind2_atr12": BacktestConfig(
            **common,
            regime_mode="none",
            max_positions_per_industry=2,
            max_industry_weight=0.20,
            position_sizing_mode="atr_inverse",
            atr_period=14,
            atr_ref_pct=0.018,
            atr_min_position_pct=0.04,
            atr_max_position_pct=0.12,
        ),
        "14_top300_ind3_ma40": BacktestConfig(
            **common,
            regime_mode="csi300_ma",
            regime_ma_bars=40,
            max_positions_per_industry=3,
        ),
    }


def _block_bootstrap_daily_diff(
    nav_a: Sequence[DailyNavPoint],
    nav_b: Sequence[DailyNavPoint],
    *,
    block_size: int = 5,
    n_boot: int = 1000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Moving-block bootstrap on aligned daily returns for `A - B` cumulative & Sharpe diff."""
    map_a = {pt.date: float(pt.daily_return) for pt in nav_a}
    map_b = {pt.date: float(pt.daily_return) for pt in nav_b}
    dates = sorted(set(map_a) & set(map_b))
    if len(dates) < 5:
        return {"days": len(dates)}

    ra = np.array([map_a[d] for d in dates], dtype=np.float64)
    rb = np.array([map_b[d] for d in dates], dtype=np.float64)
    diff = ra - rb
    n = len(dates)
    blk = max(1, min(int(block_size), n))
    n_blocks = int(math.ceil(n / blk))

    rng = np.random.default_rng(seed)
    cum_diffs = np.empty(n_boot, dtype=np.float64)
    mean_diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        starts = rng.integers(0, n - blk + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + blk) for s in starts])[:n]
        ra_s = ra[idx]
        rb_s = rb[idx]
        cum_a = float(np.prod(1.0 + ra_s) - 1.0)
        cum_b = float(np.prod(1.0 + rb_s) - 1.0)
        cum_diffs[i] = cum_a - cum_b
        mean_diffs[i] = float(np.mean(ra_s - rb_s))

    obs_cum_diff = float((np.prod(1.0 + ra) - 1.0) - (np.prod(1.0 + rb) - 1.0))
    return {
        "days": n,
        "block_size": blk,
        "obs_cum_diff": round(obs_cum_diff, 5),
        "boot_ci95_low": round(float(np.quantile(cum_diffs, 0.025)), 5),
        "boot_ci95_high": round(float(np.quantile(cum_diffs, 0.975)), 5),
        "prob_a_beats_b": round(float(np.mean(cum_diffs > 0.0)), 4),
        "daily_diff_bps_mean": round(float(np.mean(diff) * 10_000.0), 2),
        "daily_diff_bps_ci95_low": round(float(np.quantile(mean_diffs, 0.025) * 10_000.0), 2),
        "daily_diff_bps_ci95_high": round(float(np.quantile(mean_diffs, 0.975) * 10_000.0), 2),
    }


def _block_bootstrap_single_nav(
    nav: Sequence[DailyNavPoint],
    *,
    block_size: int = 5,
    n_boot: int = 1000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Moving-block bootstrap CI for single-strategy cumulative return and Sharpe."""
    if len(nav) < 5:
        return {"days": len(nav)}
    r = np.array([float(pt.daily_return) for pt in nav], dtype=np.float64)
    n = len(r)
    blk = max(1, min(int(block_size), n))
    n_blocks = int(math.ceil(n / blk))
    rng = np.random.default_rng(seed)
    cums = np.empty(n_boot, dtype=np.float64)
    sharpes = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        starts = rng.integers(0, n - blk + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + blk) for s in starts])[:n]
        rs = r[idx]
        cums[i] = float(np.prod(1.0 + rs) - 1.0)
        sd = float(np.std(rs, ddof=1))
        sharpes[i] = float((np.mean(rs) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    return {
        "days": n,
        "ret_ci95_low": round(float(np.quantile(cums, 0.025)), 5),
        "ret_ci95_high": round(float(np.quantile(cums, 0.975)), 5),
        "sharpe_ci95_low": round(float(np.quantile(sharpes, 0.025)), 3),
        "sharpe_ci95_high": round(float(np.quantile(sharpes, 0.975)), 3),
        "prob_positive": round(float(np.mean(cums > 0.0)), 4),
    }


def _load_identical_prod_oos_candidates() -> Tuple[Dict[str, List[SignalCandidate]], str, str]:
    """Load strictly identical inner-aligned OOS 1st-BSP buy candidates for `all`, `top800`, and `blend`."""
    s_csv = MODEL_ROOT / MODEL_DIRECTORIES[EQUITY_UNIVERSE][("first", "buy")] / "samples.csv"
    q_all_csv = MODEL_ROOT / QUALITY_MODEL_DIRECTORIES[EQUITY_UNIVERSE][("first", "buy")] / "samples.csv"
    q_top800_csv = MODEL_ROOT / "strategy_demo8_quality_buy_top800" / "samples.csv"

    s_df = pd.read_csv(s_csv, dtype={"code": str})
    q_all = pd.read_csv(q_all_csv, dtype={"code": str})
    q_t8 = pd.read_csv(q_top800_csv, dtype={"code": str})

    s_df = s_df[s_df["score"].notna()].drop_duplicates(subset=_ALIGN_KEY_COLS)
    q_all = q_all[q_all["score"].notna()].drop_duplicates(subset=_ALIGN_KEY_COLS)
    q_t8 = q_t8[q_t8["score"].notna()].drop_duplicates(subset=_ALIGN_KEY_COLS)

    # Inner-join `all` and `stability` first, then LEFT-join `top800` (for stocks outside Top800,
    # top800 standalone has no score, while Top300 OOS is 100% covered by BOTH `all` and `top800`!).
    merged = pd.merge(
        q_all[[*_ALIGN_KEY_COLS, "open_time", "entry_price", "score"]],
        s_df[[*_ALIGN_KEY_COLS, "score"]],
        on=_ALIGN_KEY_COLS,
        suffixes=("_all", "_s"),
        how="inner",
    )
    merged = pd.merge(
        merged,
        q_t8[[*_ALIGN_KEY_COLS, "score"]].rename(columns={"score": "score_top800"}),
        on=_ALIGN_KEY_COLS,
        how="left",
    )
    # Use `decision_time` (first confirmed bar)
    merged["norm_time"] = merged["decision_time"].map(_norm_bar_time)
    merged["norm_bi_end"] = merged["bi_end_time"].map(_norm_bar_time)
    eff_start = str(merged["norm_time"].min())
    eff_end = str(merged["norm_time"].max())

    # Strictly identical rows where BOTH `all` and `top800` have valid scores (100% of Top800 / Top300 OOS)
    common_df = merged[merged["score_top800"].notna()].copy()
    common_df["score_blend"] = 0.5 * common_df["score_all"] + 0.5 * common_df["score_top800"]

    out: Dict[str, List[SignalCandidate]] = {"all": [], "top800": [], "blend_50_50": []}
    for row in common_df.itertuples(index=False):
        s_prob = float(row.score_s)
        t_norm = str(row.norm_time)
        d_norm = _norm_date(t_norm)
        bi_end = str(row.norm_bi_end)
        for tag, col_val in (
            ("all", float(row.score_all)),
            ("top800", float(row.score_top800)),
            ("blend_50_50", float(row.score_blend)),
        ):
            out[tag].append(
                SignalCandidate(
                    code=str(row.code),
                    group="first",
                    signal_side="buy",
                    signal_time=t_norm,
                    signal_date=d_norm,
                    entry_price=float(row.entry_price),
                    stability_prob=s_prob,
                    quality_prob=col_val,
                    composite_score=s_prob * col_val,
                    bi_end_time=bi_end,
                    first_confirmed_time=t_norm,
                )
            )
    return out, eff_start, eff_end


def _run_within_timestamp_permutation(
    *,
    candidates: Sequence[SignalCandidate],
    cfg: BacktestConfig,
    bars_by_code: Dict[str, Sequence[Bar]],
    bench_bars: Sequence[Bar],
    industry_map: Dict[str, str],
    n_seeds: int = 20,
    base_seed: int = 1001,
) -> Dict[str, Any]:
    """Isolate cross-sectional stock-selection Alpha via within-timestamp fixed-count rank permutation.

    Steps:
      1. Run exact ML backtest (`cfg`) to get observed ML return, exposure, MDD, Sharpe.
      2. Project candidates to exact decision timestamps (`signal_time` for `next_open`, EOD bar for `eod_next_open`),
         apply the EXACT same causal T-1 liquidity pool filter, and run `_filter_candidates_by_rolling_percentile`
         to record the EXACT selection count `k(ts)` that ML picked at each timestamp `ts`.
      3. For each random seed, at every timestamp `ts` with `k(ts) > 0`, randomly pick `k(ts)` candidates
         without replacement from the SAME timestamp's Top300 pool (with random tie-breaking rank scores)
         and run `run_portfolio_backtest` with `quality_top_pct=None` and `liquidity_top_n=None` (already pool-filtered).
      This locks the exact timing calendar and selection counts `k(ts)` at every single bar, isolating pure
      stock-selection net return Alpha from market timing / exposure differences.
    """
    ml_res = run_portfolio_backtest(
        candidates,
        bars_by_code,
        cfg,
        benchmark_bars=bench_bars,
        industry_by_code=industry_map,
    )

    # Reconstruct exact timestamp-grouped Top300 pool matching `run_portfolio_backtest`
    from Debug.bsp_portfolio_backtest import _build_causal_liquidity_filter

    start_bound = _norm_bar_time(cfg.start_time) if cfg.start_time else None
    end_bound = _norm_bar_time(cfg.end_time) if cfg.end_time else None
    timeline = sorted(
        b.time
        for b in bench_bars
        if (start_bound is None or b.time >= start_bound) and (end_bound is None or b.time <= end_bound)
    )
    liq_allowed = _build_causal_liquidity_filter(
        bars_by_code,
        timeline,
        lookback_days=cfg.liquidity_lookback_days,
        top_n=cfg.liquidity_top_n,
        min_avg_daily_amount_yuan=cfg.min_avg_daily_amount_yuan,
    )

    eff_cands = list(candidates)
    next_td_by_date: Dict[str, str] = {}
    if cfg.exec_mode == "eod_next_open":
        eod_by_date: Dict[str, str] = {}
        ordered_dates: List[str] = []
        for ts in timeline:
            d_s = _norm_date(ts)
            if d_s not in eod_by_date:
                ordered_dates.append(d_s)
            eod_by_date[d_s] = ts
        for i_d, d_s in enumerate(ordered_dates):
            if i_d + 1 < len(ordered_dates):
                next_td_by_date[d_s] = ordered_dates[i_d + 1]
        all_eod = dict(eod_by_date)
        for blist in bars_by_code.values():
            for b in blist:
                if b.date not in all_eod or b.time > all_eod[b.date]:
                    all_eod[b.date] = b.time
        dedup: Dict[Tuple[str, str], SignalCandidate] = {}
        for c in candidates:
            eod_ts = all_eod.get(_norm_date(c.signal_time))
            if not eod_ts:
                continue
            proj = SignalCandidate(
                code=c.code,
                group=c.group,
                signal_side=c.signal_side,
                signal_time=eod_ts,
                signal_date=_norm_date(eod_ts),
                entry_price=c.entry_price,
                stability_prob=c.stability_prob,
                quality_prob=c.quality_prob,
                composite_score=c.composite_score,
            )
            k = (proj.code, eod_ts)
            if k not in dedup or proj.quality_prob > dedup[k].quality_prob:
                dedup[k] = proj
        eff_cands = list(dedup.values())

    pool_cands: List[SignalCandidate] = []
    for c in eff_cands:
        if c.signal_side != "buy":
            continue
        sig_d = _norm_date(c.signal_time)
        liq_d = next_td_by_date.get(sig_d, sig_d) if cfg.exec_mode == "eod_next_open" else sig_d
        allowed = liq_allowed.get(liq_d)
        if allowed is not None and c.code not in allowed:
            continue
        pool_cands.append(c)

    ml_kept, _ = _filter_candidates_by_rolling_percentile(
        pool_cands, cfg, start_bound=start_bound, end_bound=end_bound
    )

    pool_by_ts: Dict[str, List[SignalCandidate]] = {}
    for c in pool_cands:
        t_n = _norm_bar_time(c.signal_time)
        if (start_bound is None or t_n >= start_bound) and (end_bound is None or t_n <= end_bound):
            pool_by_ts.setdefault(t_n, []).append(c)

    k_by_ts: Dict[str, int] = {}
    for c in ml_kept:
        t_n = _norm_bar_time(c.signal_time)
        k_by_ts[t_n] = k_by_ts.get(t_n, 0) + 1

    # Subset `bars_by_code` to ONLY codes present in `pool_cands` for permutation runs
    # (mathematically identical since `liquidity_top_n=None` in `perm_cfg`, and ~15x faster!)
    pool_codes = {c.code for c in pool_cands}
    bars_perm = {code: blist for code, blist in bars_by_code.items() if code in pool_codes}

    # Permutation config: disable rolling pct & liquidity filter (already locked per-timestamp)
    perm_cfg = BacktestConfig(**{
        **cfg.__dict__,
        "quality_top_pct": None,
        "quality_top_pct_by_group": {},
        "liquidity_top_n": None,
        "min_avg_daily_amount_yuan": 0.0,
    })

    perm_rets: List[float] = []
    perm_exps: List[float] = []
    perm_mdds: List[float] = []
    perm_sharpes: List[float] = []
    for s_idx in range(n_seeds):
        rng = np.random.default_rng(base_seed + s_idx)
        perm_cands: List[SignalCandidate] = []
        for ts, k_cnt in k_by_ts.items():
            ts_pool = pool_by_ts.get(ts, [])
            if not ts_pool or k_cnt <= 0:
                continue
            pick_n = min(k_cnt, len(ts_pool))
            chosen_idx = rng.choice(len(ts_pool), size=pick_n, replace=False)
            # Assign random rank scores in (0.5, 1.0) so slot-contention ordering is also permuted
            rand_scores = rng.uniform(0.5, 1.0, size=pick_n)
            for idx_val, r_sc in zip(chosen_idx, rand_scores):
                orig = ts_pool[int(idx_val)]
                perm_cands.append(
                    SignalCandidate(
                        code=orig.code,
                        group=orig.group,
                        signal_side=orig.signal_side,
                        signal_time=orig.signal_time,
                        signal_date=orig.signal_date,
                        entry_price=orig.entry_price,
                        stability_prob=orig.stability_prob,
                        quality_prob=float(r_sc),
                        composite_score=float(r_sc),
                    )
                )
        pres = run_portfolio_backtest(
            perm_cands,
            bars_perm,
            perm_cfg,
            benchmark_bars=bench_bars,
            industry_by_code=industry_map,
        )
        perm_rets.append(float(pres.metrics["total_return"]))
        perm_exps.append(float(pres.metrics["avg_exposure"]))
        perm_mdds.append(float(pres.metrics["max_drawdown"]))
        perm_sharpes.append(float(pres.metrics["sharpe_ratio"]))

    ml_ret = float(ml_res.metrics["total_return"])
    perm_arr = np.array(perm_rets, dtype=np.float64)
    p_val = float((1 + np.sum(perm_arr >= ml_ret)) / (len(perm_arr) + 1))

    return {
        "ml_return": round(ml_ret, 5),
        "ml_mdd": round(float(ml_res.metrics["max_drawdown"]), 5),
        "ml_sharpe": round(float(ml_res.metrics["sharpe_ratio"]), 3),
        "ml_exposure": round(float(ml_res.metrics["avg_exposure"]), 4),
        "ml_trades": int(ml_res.metrics["trade_count"]),
        "perm_mean_return": round(float(np.mean(perm_arr)), 5),
        "perm_median_return": round(float(np.median(perm_arr)), 5),
        "perm_std_return": round(float(np.std(perm_arr, ddof=1)), 5) if len(perm_arr) > 1 else 0.0,
        "perm_p05_return": round(float(np.quantile(perm_arr, 0.05)), 5),
        "perm_p95_return": round(float(np.quantile(perm_arr, 0.95)), 5),
        "perm_mean_mdd": round(float(np.mean(perm_mdds)), 5),
        "perm_mean_exposure": round(float(np.mean(perm_exps)), 4),
        "alpha_net_return": round(ml_ret - float(np.mean(perm_arr)), 5),
        "perm_p_value": round(p_val, 4),
        "n_seeds": n_seeds,
    }


def _evaluate_same_ts_lift(df_sub: pd.DataFrame, score_col: str, *, top_pct: float = 0.05) -> Dict[str, Any]:
    """Compute rolling 20D Top5% hit rate vs same-timestamp baseline & lift on a Top300 dataframe."""
    if df_sub.empty:
        return {}
    work = df_sub.copy()
    work["ts_base"] = work.groupby("norm_decision_time")["label"].transform("mean")
    cands = [
        SignalCandidate(
            code=str(r.code),
            group="first",
            signal_side="buy",
            signal_time=str(r.norm_decision_time),
            signal_date=str(r.decision_date),
            entry_price=float(r.entry_price),
            stability_prob=1.0,
            quality_prob=float(getattr(r, score_col)),
            composite_score=float(getattr(r, score_col)),
        )
        for r in work.itertuples(index=False)
    ]
    kept, _ = _filter_candidates_by_rolling_percentile(
        cands,
        BacktestConfig(
            allowed_groups=("first",),
            quality_top_pct=top_pct,
            percentile_lookback_days=20,
            percentile_min_history=30,
        ),
        start_bound=None,
        end_bound=None,
    )
    kept_keys = {(c.code, c.signal_time) for c in kept}
    sel_mask = [
        (str(c), str(t)) in kept_keys
        for c, t in zip(work["code"], work["norm_decision_time"])
    ]
    sel = work[sel_mask]
    y = work["label"].to_numpy(dtype=int)
    p = work[score_col].to_numpy(dtype=float)
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) >= 2 else float("nan")
    day_aucs: List[float] = []
    for _d, grp in work.groupby("decision_date"):
        if len(grp) < 10:
            continue
        yg = grp["label"].to_numpy(dtype=int)
        if len(np.unique(yg)) < 2:
            continue
        day_aucs.append(float(roc_auc_score(yg, grp[score_col].to_numpy(dtype=float))))
    cs_auc = float(np.mean(day_aucs)) if day_aucs else float("nan")
    hit = float(sel["label"].mean()) if len(sel) > 0 else float("nan")
    base = float(sel["ts_base"].mean()) if len(sel) > 0 else float("nan")
    return {
        "n_pool": int(len(work)),
        "auc": round(auc, 4) if math.isfinite(auc) else None,
        "daily_cs_auc": round(float(cs_auc), 4) if math.isfinite(cs_auc) else None,
        "roll_top5_n": int(len(sel)),
        "roll_top5_days": int(sel["decision_date"].nunique()) if len(sel) > 0 else 0,
        "roll_top5_hit": round(hit, 4) if math.isfinite(hit) else None,
        "same_ts_base": round(base, 4) if math.isfinite(base) else None,
        "lift_pp": round((hit - base) * 100.0, 2) if (math.isfinite(hit) and math.isfinite(base)) else None,
    }


def main():
    parser = argparse.ArgumentParser(description="P1.1 & P1.2 verification suite.")
    parser.add_argument("--part", choices=["all", "ab", "c"], default="all")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    bench_all = load_bars_from_db([DEFAULT_BENCHMARK_CODE], start_date="2026-01-01", end_date="2026-12-12", kl_type="30M").get(
        DEFAULT_BENCHMARK_CODE, []
    )
    industry_map = load_industry_map_from_db(DEFAULT_DB_PATH)

    oos_start: Optional[str] = None
    oos_end: Optional[str] = None
    p11_boot: Dict[str, Any] = {}
    perm_oos_rows: List[Dict[str, Any]] = []

    if args.part in {"all", "ab"}:
        # =====================================================================
        # PART A: P1.1 — Fixed OOS Comparison (`all` vs `top800` vs `blend_50_50`)
        # =====================================================================
        print("=" * 72, flush=True)
        print("PART A (P1.1): 固定候选 + 固定风控对照 (all vs top800 vs 50/50 blend)", flush=True)
        print("=" * 72, flush=True)

        oos_by_model, oos_start, oos_end = _load_identical_prod_oos_candidates()
        print(
            f"对齐后共同 OOS 候选数: {len(oos_by_model['all'])} | 窗口: {oos_start} ~ {oos_end}",
            flush=True,
        )

        oos_codes = sorted({c.code for c in oos_by_model["all"]})
        bars_oos = load_bars_from_db(oos_codes, start_date="2026-08-05", end_date="2026-12-12", kl_type="30M")

        p11_rows: List[Dict[str, Any]] = []
        p11_nav_cache: Dict[Tuple[str, str, str], List[DailyNavPoint]] = {}
        for exec_mode in ("next_open", "eod_next_open"):
            presets = _build_frozen_presets(start_time=oos_start, end_time=oos_end, exec_mode=exec_mode)
            for preset_name, cfg in presets.items():
                for model_tag in ("all", "top800", "blend_50_50"):
                    res = run_portfolio_backtest(
                        oos_by_model[model_tag],
                        bars_oos,
                        cfg,
                        benchmark_bars=bench_all,
                        industry_by_code=industry_map,
                    )
                    m = res.metrics
                    p11_nav_cache[(exec_mode, preset_name, model_tag)] = res.daily_nav
                    p11_rows.append(
                        {
                            "exec_mode": exec_mode,
                            "preset": preset_name,
                            "model": model_tag,
                            "start_date": m["start_date"],
                            "end_date": m["end_date"],
                            "total_return": m["total_return"],
                            "excess_return": m["excess_return"],
                            "max_drawdown": m["max_drawdown"],
                            "sharpe_ratio": m["sharpe_ratio"],
                            "calmar_ratio": m["calmar_ratio"],
                            "trade_count": m["trade_count"],
                            "win_rate": m["win_rate"],
                            "profit_factor": m["profit_factor"],
                            "avg_exposure": m["avg_exposure"],
                            "fee_drag_pct": m["fee_drag_pct"],
                        }
                    )
                    print(
                        f"  [{exec_mode:<13} | {preset_name:<21} | {model_tag:<11}] "
                        f"ret={m['total_return']:+.2%} mdd={m['max_drawdown']:+.2%} "
                        f"sharpe={m['sharpe_ratio']:+.2f} win={m['win_rate']:.1%} "
                        f"trades={m['trade_count']:3d} exp={m['avg_exposure']:.1%}",
                        flush=True,
                    )

        p11_df = pd.DataFrame(p11_rows)
        p11_df.to_csv(OUT_DIR / "p1_1_oos_fixed_comparison.csv", index=False)

        for exec_mode in ("next_open", "eod_next_open"):
            for preset_name in ("11_top300_roll05", "13_top300_ind2_atr12", "14_top300_ind3_ma40"):
                nav_all = p11_nav_cache[(exec_mode, preset_name, "all")]
                nav_t8 = p11_nav_cache[(exec_mode, preset_name, "top800")]
                nav_bl = p11_nav_cache[(exec_mode, preset_name, "blend_50_50")]
                p11_boot[f"{exec_mode}__{preset_name}__blend_minus_all"] = _block_bootstrap_daily_diff(nav_bl, nav_all)
                p11_boot[f"{exec_mode}__{preset_name}__top800_minus_all"] = _block_bootstrap_daily_diff(nav_t8, nav_all)

        # =====================================================================
        # PART B: P1.2a — Within-Timestamp Fixed-Count Rank Permutation on OOS
        # =====================================================================
        print("\n" + "=" * 72, flush=True)
        print("PART B (P1.2a): 同时刻固定入选数随机置换消融 (20 seeds, OOS 09/10~12/09)", flush=True)
        print("=" * 72, flush=True)

        for exec_mode in ("next_open", "eod_next_open"):
            presets = _build_frozen_presets(start_time=oos_start, end_time=oos_end, exec_mode=exec_mode)
            for preset_name in ("11_top300_roll05", "13_top300_ind2_atr12", "14_top300_ind3_ma40"):
                cfg = presets[preset_name]
                for model_tag in ("all", "blend_50_50"):
                    pres = _run_within_timestamp_permutation(
                        candidates=oos_by_model[model_tag],
                        cfg=cfg,
                        bars_by_code=bars_oos,
                        bench_bars=bench_all,
                        industry_map=industry_map,
                        n_seeds=20,
                    )
                    row = {"window": "OOS_0910_1209", "exec_mode": exec_mode, "preset": preset_name, "model": model_tag, **pres}
                    perm_oos_rows.append(row)
                    print(
                        f"  [{exec_mode:<13} | {preset_name:<21} | {model_tag:<11}] "
                        f"ML={pres['ml_return']:+.2%} (exp={pres['ml_exposure']:.1%}) vs "
                        f"Perm={pres['perm_mean_return']:+.2%}±{pres['perm_std_return']:.2%} (exp={pres['perm_mean_exposure']:.1%}) | "
                        f"Alpha={pres['alpha_net_return']:+.2%} p={pres['perm_p_value']:.3f}",
                        flush=True,
                    )
        pd.DataFrame(perm_oos_rows).to_csv(OUT_DIR / "p1_2_permutation_oos.csv", index=False)

    if args.part == "ab":
        return

    # =========================================================================
    # PART C: P1.2b — Non-Overlapping Monthly Expanding Walk-Forward (8 Folds)
    # =========================================================================
    print("\n" + "=" * 72, flush=True)
    print("PART C (P1.2b): 不重叠月度前推 Walk-Forward (8 Folds, 2026-04 ~ 2026-12/09, 精确标签结束时间清除)", flush=True)
    print("=" * 72, flush=True)

    ds = load_group_dataset("first", db_path=DEFAULT_DB_PATH)
    df = ds.df
    X = ds.X
    y_all = df["label"].to_numpy(dtype=np.int32)
    weight_mode = str(ds.run_config.get("quality_weight_mode") or "pnl_mag")
    stop_loss_val = float(ds.run_config.get("stop_loss") or 0.03)

    # Causal T-1 20D liquidity rank for every row (NOTE: signature is `rank_of(code, date_str)`)
    distinct_dates = sorted(df["decision_date"].unique().tolist())
    liq_uni = CausalLiquidityUniverse.from_db(distinct_dates, db_path=DEFAULT_DB_PATH, lookback_days=20)
    liq_ranks = np.array(
        [liq_uni.rank_of(c, d) or 999_999 for c, d in zip(df["code"].tolist(), df["decision_date"].tolist())],
        dtype=np.int32,
    )
    df["liq_rank_t1"] = liq_ranks

    # 8 strictly non-overlapping OOS monthly folds covering Apr -> Dec 2026
    monthly_folds: List[Tuple[str, str, str]] = [
        ("2026-04", "2026/04/01 00:00", "2026/04/30 23:59"),
        ("2026-05", "2026/05/01 00:00", "2026/05/31 23:59"),
        ("2026-06", "2026/06/01 00:00", "2026/06/30 23:59"),
        ("2026-07", "2026/07/01 00:00", "2026/07/31 23:59"),
        ("2026-08", "2026/08/01 00:00", "2026/08/31 23:59"),
        ("2026-09", "2026/09/01 00:00", "2026/09/30 23:59"),
        ("2026-10", "2026/10/01 00:00", "2026/10/31 23:59"),
        ("2026-11_12", "2026/11/01 00:00", "2026/12/09 15:00"),
    ]

    wf_pred_all = np.full(len(df), np.nan, dtype=np.float64)
    wf_pred_top800 = np.full(len(df), np.nan, dtype=np.float64)
    wf_fold_label = np.full(len(df), "", dtype=object)
    fold_summary_rows: List[Dict[str, Any]] = []

    wct = df["window_close_time"].astype(str).to_numpy()
    dec_t = df["norm_decision_time"].astype(str).to_numpy()

    for fold_name, f_start, f_end in monthly_folds:
        t_f = time.time()
        # Exact label-end-time purge: ONLY train on samples whose actual exit bar is STRICTLY `< f_start`
        train_base = (wct != "") & (wct < f_start)
        test_mask = (dec_t >= f_start) & (dec_t <= f_end)
        train_all_mask = train_base
        train_t8_mask = train_base & (liq_ranks <= 800)

        w_all_fold = compute_quality_sample_weights(
            _build_lightweight_samples(df[train_all_mask], stop_loss=stop_loss_val),
            mode=weight_mode,
        )
        est_all = build_bsp_estimator(
            model_type="hgb",
            calibration="none",
            random_state=42,
            sample_count=int(np.sum(train_all_mask)),
        )
        fit_estimator_with_weights(est_all, X[train_all_mask], y_all[train_all_mask], w_all_fold)
        p_all = est_all.predict_proba(X[test_mask])[:, 1]

        w_t8_fold = compute_quality_sample_weights(
            _build_lightweight_samples(df[train_t8_mask], stop_loss=stop_loss_val),
            mode=weight_mode,
        )
        est_t8 = build_bsp_estimator(
            model_type="hgb",
            calibration="none",
            random_state=42,
            sample_count=int(np.sum(train_t8_mask)),
        )
        fit_estimator_with_weights(est_t8, X[train_t8_mask], y_all[train_t8_mask], w_t8_fold)
        p_t8 = est_t8.predict_proba(X[test_mask])[:, 1]

        wf_pred_all[test_mask] = p_all
        wf_pred_top800[test_mask] = p_t8
        wf_fold_label[test_mask] = fold_name

        # Fold-level Top300 OOS diagnostics
        fold_top300 = df[test_mask & (liq_ranks <= 300)].copy()
        fold_top300["p_all"] = wf_pred_all[test_mask & (liq_ranks <= 300)]
        fold_top300["p_top800"] = wf_pred_top800[test_mask & (liq_ranks <= 300)]
        fold_top300["p_blend"] = 0.5 * fold_top300["p_all"] + 0.5 * fold_top300["p_top800"]

        m_all = _evaluate_same_ts_lift(fold_top300, "p_all")
        m_t8 = _evaluate_same_ts_lift(fold_top300, "p_top800")
        m_bl = _evaluate_same_ts_lift(fold_top300, "p_blend")
        purged_cnt = int(np.sum((dec_t < f_start) & (~train_base)))
        fold_summary_rows.append(
            {
                "fold": fold_name,
                "train_all_n": int(np.sum(train_all_mask)),
                "train_top800_n": int(np.sum(train_t8_mask)),
                "purged_cross_boundary_n": purged_cnt,
                "test_top300_n": int(len(fold_top300)),
                "auc_all": m_all.get("auc"),
                "auc_top800": m_t8.get("auc"),
                "auc_blend": m_bl.get("auc"),
                "cs_auc_all": m_all.get("daily_cs_auc"),
                "cs_auc_top800": m_t8.get("daily_cs_auc"),
                "cs_auc_blend": m_bl.get("daily_cs_auc"),
                "lift_pp_all": m_all.get("lift_pp"),
                "lift_pp_top800": m_t8.get("lift_pp"),
                "lift_pp_blend": m_bl.get("lift_pp"),
            }
        )
        print(
            f"  [Fold {fold_name:<10}] train_all={int(np.sum(train_all_mask)):6d} (purged={purged_cnt:4d}) | "
            f"Top300 n={len(fold_top300):4d} | AUC all={m_all.get('auc')} t800={m_t8.get('auc')} blend={m_bl.get('auc')} | "
            f"CS-AUC all={m_all.get('daily_cs_auc')} t800={m_t8.get('daily_cs_auc')} blend={m_bl.get('daily_cs_auc')} ({time.time()-t_f:.1f}s)",
            flush=True,
        )

    pd.DataFrame(fold_summary_rows).to_csv(OUT_DIR / "p1_2_monthly_wf_folds.csv", index=False)

    # Stitched 8-month Walk-Forward Top300 OOS diagnostics
    wf_mask = (wf_fold_label != "") & (liq_ranks <= 300)
    wf_top300_df = df[wf_mask].copy()
    wf_top300_df["p_all"] = wf_pred_all[wf_mask]
    wf_top300_df["p_top800"] = wf_pred_top800[wf_mask]
    wf_top300_df["p_blend"] = 0.5 * wf_top300_df["p_all"] + 0.5 * wf_top300_df["p_top800"]

    stitched_diag = {
        tag: _evaluate_same_ts_lift(wf_top300_df, col)
        for tag, col in (("all", "p_all"), ("top800", "p_top800"), ("blend_50_50", "p_blend"))
    }
    print("\n--- Stitched 8-Month WF (2026-04 ~ 2026-12/09) Top300 OOS Diagnostics ---", flush=True)
    for tag, d in stitched_diag.items():
        print(f"  [{tag:<11}] {d}", flush=True)

    # Build stitched WF SignalCandidates (over Top300+Top800 universe — all Top300 covered)
    wf_cand_mask = (wf_fold_label != "") & (liq_ranks <= 800)
    wf_sub = df[wf_cand_mask].copy()
    wf_sub["p_all"] = wf_pred_all[wf_cand_mask]
    wf_sub["p_top800"] = wf_pred_top800[wf_cand_mask]
    wf_sub["p_blend"] = 0.5 * wf_sub["p_all"] + 0.5 * wf_sub["p_top800"]

    wf_cands_by_model: Dict[str, List[SignalCandidate]] = {"all": [], "top800": [], "blend_50_50": []}
    for r in wf_sub.itertuples(index=False):
        t_n = str(r.norm_decision_time)
        d_n = str(r.decision_date)
        for tag, col_val in (
            ("all", float(r.p_all)),
            ("top800", float(r.p_top800)),
            ("blend_50_50", float(r.p_blend)),
        ):
            wf_cands_by_model[tag].append(
                SignalCandidate(
                    code=str(r.code),
                    group="first",
                    signal_side="buy",
                    signal_time=t_n,
                    signal_date=d_n,
                    entry_price=float(r.entry_price),
                    stability_prob=1.0,
                    quality_prob=col_val,
                    composite_score=col_val,
                )
            )

    wf_codes = sorted(wf_sub["code"].unique().tolist())
    print(f"\n加载 WF 8个月 30M 行情: codes={len(wf_codes)} (2026-03-01 ~ 2026-12-12)...", flush=True)
    bars_wf = load_bars_from_db(wf_codes, start_date="2026-03-01", end_date="2026-12-12", kl_type="30M")

    wf_start = "2026/04/01 10:00"
    wf_end = "2026/12/09 15:00"
    wf_bt_rows: List[Dict[str, Any]] = []
    wf_nav_cache: Dict[Tuple[str, str, str], List[DailyNavPoint]] = {}

    print("\n--- Stitched 8-Month WF Portfolio Backtests (2026-04-01 ~ 2026-12-09) ---", flush=True)
    for exec_mode in ("next_open", "eod_next_open"):
        presets = _build_frozen_presets(start_time=wf_start, end_time=wf_end, exec_mode=exec_mode)
        for preset_name, cfg in presets.items():
            for model_tag in ("all", "top800", "blend_50_50"):
                res = run_portfolio_backtest(
                    wf_cands_by_model[model_tag],
                    bars_wf,
                    cfg,
                    benchmark_bars=bench_all,
                    industry_by_code=industry_map,
                )
                m = res.metrics
                boot_single = _block_bootstrap_single_nav(res.daily_nav)
                wf_nav_cache[(exec_mode, preset_name, model_tag)] = res.daily_nav
                wf_bt_rows.append(
                    {
                        "exec_mode": exec_mode,
                        "preset": preset_name,
                        "model": model_tag,
                        "trading_days": m["trading_days"],
                        "total_return": m["total_return"],
                        "benchmark_return": m["benchmark_return"],
                        "excess_return": m["excess_return"],
                        "max_drawdown": m["max_drawdown"],
                        "sharpe_ratio": m["sharpe_ratio"],
                        "calmar_ratio": m["calmar_ratio"],
                        "trade_count": m["trade_count"],
                        "win_rate": m["win_rate"],
                        "profit_factor": m["profit_factor"],
                        "avg_exposure": m["avg_exposure"],
                        "ret_ci95_low": boot_single.get("ret_ci95_low"),
                        "ret_ci95_high": boot_single.get("ret_ci95_high"),
                        "prob_positive": boot_single.get("prob_positive"),
                    }
                )
                print(
                    f"  [{exec_mode:<13} | {preset_name:<21} | {model_tag:<11}] "
                    f"ret={m['total_return']:+.2%} (95%CI [{boot_single.get('ret_ci95_low',0):+.1%},{boot_single.get('ret_ci95_high',0):+.1%}]) "
                    f"mdd={m['max_drawdown']:+.2%} sharpe={m['sharpe_ratio']:+.2f} "
                    f"win={m['win_rate']:.1%} trades={m['trade_count']:3d} exp={m['avg_exposure']:.1%}",
                    flush=True,
                )

    pd.DataFrame(wf_bt_rows).to_csv(OUT_DIR / "p1_2_monthly_wf_portfolio.csv", index=False)

    # Paired 5-day block bootstrap diffs across full 8-month WF (~170 trading days!)
    wf_boot_diffs: Dict[str, Any] = {}
    print("\n--- 8-Month WF Paired 5-Day Block Bootstrap Diffs (`blend - all` & `top800 - all`) ---", flush=True)
    for exec_mode in ("next_open", "eod_next_open"):
        for preset_name in ("11_top300_roll05", "13_top300_ind2_atr12", "14_top300_ind3_ma40"):
            nav_all = wf_nav_cache[(exec_mode, preset_name, "all")]
            nav_t8 = wf_nav_cache[(exec_mode, preset_name, "top800")]
            nav_bl = wf_nav_cache[(exec_mode, preset_name, "blend_50_50")]
            d_bl = _block_bootstrap_daily_diff(nav_bl, nav_all)
            d_t8 = _block_bootstrap_daily_diff(nav_t8, nav_all)
            wf_boot_diffs[f"{exec_mode}__{preset_name}__blend_minus_all"] = d_bl
            wf_boot_diffs[f"{exec_mode}__{preset_name}__top800_minus_all"] = d_t8
            print(
                f"  [{exec_mode:<13} | {preset_name:<21}] "
                f"blend-all={d_bl['obs_cum_diff']:+.2%} CI[{d_bl['boot_ci95_low']:+.2%},{d_bl['boot_ci95_high']:+.2%}] P>0={d_bl['prob_a_beats_b']:.2f} | "
                f"t800-all={d_t8['obs_cum_diff']:+.2%} CI[{d_t8['boot_ci95_low']:+.2%},{d_t8['boot_ci95_high']:+.2%}] P>0={d_t8['prob_a_beats_b']:.2f}",
                flush=True,
            )

    # Within-timestamp permutation over the FULL 8-month Walk-Forward stream!
    print("\n--- Stitched 8-Month WF Within-Timestamp Rank Permutation (20 seeds) ---", flush=True)
    perm_wf_rows: List[Dict[str, Any]] = []
    for exec_mode in ("next_open", "eod_next_open"):
        presets = _build_frozen_presets(start_time=wf_start, end_time=wf_end, exec_mode=exec_mode)
        for preset_name in ("11_top300_roll05", "13_top300_ind2_atr12", "14_top300_ind3_ma40"):
            cfg = presets[preset_name]
            for model_tag in ("all", "blend_50_50"):
                pres = _run_within_timestamp_permutation(
                    candidates=wf_cands_by_model[model_tag],
                    cfg=cfg,
                    bars_by_code=bars_wf,
                    bench_bars=bench_all,
                    industry_map=industry_map,
                    n_seeds=20,
                )
                row = {"window": "WF_8M_0401_1209", "exec_mode": exec_mode, "preset": preset_name, "model": model_tag, **pres}
                perm_wf_rows.append(row)
                print(
                    f"  [{exec_mode:<13} | {preset_name:<21} | {model_tag:<11}] "
                    f"ML={pres['ml_return']:+.2%} (exp={pres['ml_exposure']:.1%}) vs "
                    f"Perm={pres['perm_mean_return']:+.2%}±{pres['perm_std_return']:.2%} (exp={pres['perm_mean_exposure']:.1%}) | "
                    f"Alpha={pres['alpha_net_return']:+.2%} p={pres['perm_p_value']:.3f}",
                    flush=True,
                )

    pd.DataFrame(perm_wf_rows).to_csv(OUT_DIR / "p1_2_permutation_wf.csv", index=False)
    if perm_oos_rows:
        pd.DataFrame(perm_oos_rows + perm_wf_rows).to_csv(OUT_DIR / "p1_2_permutation_ablation.csv", index=False)

    summary_payload = {
        "oos_window": [oos_start, oos_end],
        "wf_window": [wf_start, wf_end],
        "stitched_wf_top300_diagnostics": stitched_diag,
        "p1_1_oos_block_bootstrap_diffs": p11_boot,
        "p1_2_wf_block_bootstrap_diffs": wf_boot_diffs,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "p1_verification_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nP1.1 & P1.2 验证全部完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
