"""Comprehensive 2nd-BSP Verification & Explicit Two-Layer Decoupled Model Evaluation.

Runs two strictly causal, P0-fixed, 8-fold non-overlapping monthly Walk-Forward studies
(`2026-04-01 ~ 2026-12-09`, 170 trading days, exact `exit_time < fold_start` purge):

  Part 1 — Full 2nd-BSP (`second`) P1.2 + P1.3 Audit (`strategy_demo9_quality_buy`, 96,808 rows):
    - Exact P0 single-trade forward simulation under BOTH `R_fix53` (TP5/SL3/24bar) and
      `R_trail12` (TP12/SL4/trail3/40bar).
    - 5 controlled HGB target variants (`M1`..`M5`) evaluated on Top300 AND Top800 pools
      for Daily Spearman Rank IC, rolling Top5% & within-session Top20% net-return lift.

  Part 2 — Explicit Two-Layer Decoupled Model (`Layer 1 Timing × Layer 2 Pure Cross-Sectional Ranker`):
    - Layer 1 Timing Gates: `T0_always_on`, `T1_csi300_ma40`, `T2_ma40_or_ice`, `T3_ml_timing_wf`
      (strictly purged expanding-window L2 logistic model on 6 market-only features).
    - Layer 2 Pure Cross-Sectional Ranker: strips `mkt_price_ice_ratio` & `mkt_price_hot_ratio`,
      trained strictly on day-demeaned excess net return, selecting within-session Top20% (`score >= 0`).
    - Evaluated on BOTH `second` (Top300 & Top800) and `first` (Top300) under BOTH `next_open`
      and `eod_next_open`, with 20-seed within-timestamp fixed-count rank permutation isolating
      pure Layer-2 stock-selection Alpha and 5-trading-day moving-block bootstrap 95% CIs.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Common.ModelUniverse import EQUITY_UNIVERSE, QUALITY_MODEL_DIRECTORIES
from Debug.bsp_liquidity_pool import CausalLiquidityUniverse
from Debug.bsp_model_core import compute_quality_sample_weights
from Debug.bsp_portfolio_backtest import (
    DEFAULT_BENCHMARK_CODE,
    DEFAULT_DB_PATH,
    BacktestConfig,
    Bar,
    SignalCandidate,
    _norm_bar_time,
    _norm_date,
    load_bars_from_db,
    load_industry_map_from_db,
    run_portfolio_backtest,
)
from Debug.bsp_two_layer_model import (
    PureCrossSectionalRanker,
    build_causal_market_features,
    build_rule_timing_gate,
    filter_candidates_within_session_topk,
    fit_ml_timing_gate_for_fold,
    strip_market_timing_columns,
)
from scripts.run_liquidity_pool_ablation import _build_lightweight_samples, load_libsvm_matrix
from scripts.run_p1_3_target_alignment import (
    _evaluate_top300_single_trade_lift,
    _make_hgb_classifier,
    _make_hgb_regressor,
    _simulate_both_rules_for_dataset,
)
from scripts.run_p1_verification import _block_bootstrap_single_nav

MODEL_ROOT = ROOT_DIR / "Debug" / "model_output"
OUT_DIR = MODEL_ROOT / "p2_second_and_decoupled"

MONTHLY_FOLDS: List[Tuple[str, str, str]] = [
    ("2026-04", "2026/04/01 00:00", "2026/04/30 23:59"),
    ("2026-05", "2026/05/01 00:00", "2026/05/31 23:59"),
    ("2026-06", "2026/06/01 00:00", "2026/06/30 23:59"),
    ("2026-07", "2026/07/01 00:00", "2026/07/31 23:59"),
    ("2026-08", "2026/08/01 00:00", "2026/08/31 23:59"),
    ("2026-09", "2026/09/01 00:00", "2026/09/30 23:59"),
    ("2026-10", "2026/10/01 00:00", "2026/10/31 23:59"),
    ("2026-11_12", "2026/11/01 00:00", "2026/12/09 15:00"),
]


def _evaluate_within_session_lift(
    df_pool: pd.DataFrame,
    score_col: str,
    ret_col: str,
    *,
    top_pct: float = 0.20,
    min_score: float = 0.0,
) -> Dict[str, Any]:
    """Evaluate pure within-day Top20% (score >= min_score) single-trade net return vs same-day baseline."""
    work = df_pool[df_pool[score_col].notna() & df_pool[ret_col].notna()].copy()
    if work.empty:
        return {}
    work["day_base_ret"] = work.groupby("decision_date")[ret_col].transform("mean")
    work["day_base_win"] = work.groupby("decision_date")[ret_col].transform(lambda s: (s > 0).mean())

    picked_idx: List[int] = []
    for _d, grp in work.groupby("decision_date"):
        grp_s = grp.sort_values(score_col, ascending=False)
        k = max(1, int(math.ceil(len(grp_s) * float(top_pct))))
        top_part = grp_s.iloc[:k]
        top_part = top_part[top_part[score_col] >= float(min_score)]
        picked_idx.extend(top_part.index.tolist())

    sel = work.loc[picked_idx] if picked_idx else work.iloc[:0]
    ics: List[float] = []
    for _d, grp in work.groupby("decision_date"):
        if len(grp) < 10:
            continue
        sc = grp[score_col].to_numpy(dtype=float)
        rt = grp[ret_col].to_numpy(dtype=float)
        if np.std(sc) < 1e-12 or np.std(rt) < 1e-12:
            continue
        rho, _ = spearmanr(sc, rt)
        if math.isfinite(rho):
            ics.append(float(rho))

    sel_ret = float(sel[ret_col].mean()) if len(sel) > 0 else float("nan")
    base_ret = float(sel["day_base_ret"].mean()) if len(sel) > 0 else float("nan")
    sel_win = float((sel[ret_col] > 0).mean()) if len(sel) > 0 else float("nan")
    base_win = float(sel["day_base_win"].mean()) if len(sel) > 0 else float("nan")

    return {
        "n_pool": int(len(work)),
        "daily_ic_mean": round(float(np.mean(ics)), 4) if ics else None,
        "daily_ic_ir": round(float(np.mean(ics) / max(np.std(ics, ddof=1), 1e-9)), 3) if len(ics) > 1 else None,
        "sel_n": int(len(sel)),
        "sel_days": int(sel["decision_date"].nunique()) if len(sel) > 0 else 0,
        "sel_net_ret_bps": round(sel_ret * 10_000.0, 1) if math.isfinite(sel_ret) else None,
        "day_base_ret_bps": round(base_ret * 10_000.0, 1) if math.isfinite(base_ret) else None,
        "ret_lift_bps": round((sel_ret - base_ret) * 10_000.0, 1) if (math.isfinite(sel_ret) and math.isfinite(base_ret)) else None,
        "win_lift_pp": round((sel_win - base_win) * 100.0, 2) if (math.isfinite(sel_win) and math.isfinite(base_win)) else None,
    }


def _run_two_layer_backtest_with_permutation(
    *,
    pool_candidates: Sequence[SignalCandidate],
    layer1_gate: Dict[str, bool],
    rule: str,  # "fix53" | "trail12"
    exec_mode: str,  # "next_open" | "eod_next_open"
    bars_pool: Dict[str, Sequence[Bar]],
    bench_bars: Sequence[Bar],
    industry_map: Dict[str, str],
    start_time: str,
    end_time: str,
    top_pct: float = 0.20,
    min_score: float = 0.0,
    max_per_session: int = 5,
    n_seeds: int = 20,
    base_seed: int = 3001,
) -> Dict[str, Any]:
    """Run decoupled Layer-1 × Layer-2 portfolio backtest + 20-seed within-session Layer-2 permutation.

    Locks Layer 1's exact active gate AND exact selection count `k(session)` on every session,
    permuting ONLY Layer-2 stock choice within the same session pool!
    """
    if rule == "fix53":
        exit_kw = dict(take_profit=0.05, stop_loss=0.03, trailing_stop=None, trailing_activate=0.02, horizon_bars=24)
    else:
        exit_kw = dict(take_profit=0.12, stop_loss=0.04, trailing_stop=0.03, trailing_activate=0.03, horizon_bars=40)

    cfg = BacktestConfig(
        initial_capital=1_000_000.0,
        exec_mode=exec_mode,
        max_positions=10,
        allowed_groups=("first", "second"),
        quality_top_pct=None,  # Layer 2 does pure within-session selection!
        liquidity_top_n=None,  # Pool is already strictly causal T-1 filtered
        max_positions_per_industry=2,
        max_industry_weight=0.20,
        position_sizing_mode="atr_inverse",
        atr_period=14,
        atr_ref_pct=0.018,
        atr_min_position_pct=0.04,
        atr_max_position_pct=0.12,
        enforce_t1=True,
        rank_by="quality",
        regime_mode="none",  # Layer 1 injected via `custom_regime_gate`
        start_time=start_time,
        end_time=end_time,
        **exit_kw,
    )

    group_by = "date" if exec_mode == "eod_next_open" else "timestamp"
    # Deduplicate same-day stock signals for `eod_next_open` BEFORE Layer-2 ranking so
    # within-day Top20% ranks distinct stocks (exact parity with 18:30 EOD snapshot).
    if exec_mode == "eod_next_open":
        dedup: Dict[Tuple[str, str], SignalCandidate] = {}
        for c in pool_candidates:
            k = (c.code, _norm_date(c.signal_time))
            if k not in dedup or c.quality_prob > dedup[k].quality_prob:
                dedup[k] = c
        session_pool = list(dedup.values())
    else:
        session_pool = list(pool_candidates)

    ml_selected = filter_candidates_within_session_topk(
        session_pool,
        top_pct=top_pct,
        min_score=min_score,
        max_per_session=max_per_session,
        group_by=group_by,
    )

    ml_res = run_portfolio_backtest(
        ml_selected,
        bars_pool,
        cfg,
        benchmark_bars=bench_bars,
        industry_by_code=industry_map,
        custom_regime_gate=layer1_gate,
    )
    boot = _block_bootstrap_single_nav(ml_res.daily_nav)

    # Lock exact session counts `k(session)` for 20-seed within-session permutation
    pool_by_sess: Dict[str, List[SignalCandidate]] = {}
    for c in session_pool:
        sk = _norm_date(c.signal_time) if group_by == "date" else _norm_bar_time(c.signal_time)
        pool_by_sess.setdefault(sk, []).append(c)

    k_by_sess: Dict[str, int] = {}
    for c in ml_selected:
        sk = _norm_date(c.signal_time) if group_by == "date" else _norm_bar_time(c.signal_time)
        k_by_sess[sk] = k_by_sess.get(sk, 0) + 1

    perm_rets: List[float] = []
    perm_exps: List[float] = []
    for s_i in range(n_seeds):
        rng = np.random.default_rng(base_seed + s_i)
        p_cands: List[SignalCandidate] = []
        for sk, k_cnt in k_by_sess.items():
            grp = pool_by_sess.get(sk, [])
            if not grp or k_cnt <= 0:
                continue
            pick_n = min(k_cnt, len(grp))
            chosen = rng.choice(len(grp), size=pick_n, replace=False)
            r_scores = rng.uniform(0.01, 1.0, size=pick_n)
            for idx_v, r_sc in zip(chosen, r_scores):
                orig = grp[int(idx_v)]
                p_cands.append(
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
            p_cands,
            bars_pool,
            cfg,
            benchmark_bars=bench_bars,
            industry_by_code=industry_map,
            custom_regime_gate=layer1_gate,
        )
        perm_rets.append(float(pres.metrics["total_return"]))
        perm_exps.append(float(pres.metrics["avg_exposure"]))

    ml_ret = float(ml_res.metrics["total_return"])
    perm_arr = np.array(perm_rets, dtype=np.float64)
    p_val = float((1 + np.sum(perm_arr >= ml_ret)) / (len(perm_arr) + 1))

    return {
        "ml_return": round(ml_ret, 5),
        "excess_vs_csi300": round(float(ml_res.metrics["excess_return"]), 5),
        "ml_mdd": round(float(ml_res.metrics["max_drawdown"]), 5),
        "ml_sharpe": round(float(ml_res.metrics["sharpe_ratio"]), 3),
        "ml_win_rate": round(float(ml_res.metrics["win_rate"]), 4),
        "ml_pf": ml_res.metrics["profit_factor"],
        "ml_trades": int(ml_res.metrics["trade_count"]),
        "ml_exposure": round(float(ml_res.metrics["avg_exposure"]), 4),
        "ret_ci95_low": boot.get("ret_ci95_low"),
        "ret_ci95_high": boot.get("ret_ci95_high"),
        "perm_mean_return": round(float(np.mean(perm_arr)), 5),
        "perm_std_return": round(float(np.std(perm_arr, ddof=1)), 5) if len(perm_arr) > 1 else 0.0,
        "perm_mean_exposure": round(float(np.mean(perm_exps)), 4),
        "layer2_alpha_net": round(ml_ret - float(np.mean(perm_arr)), 5),
        "layer2_perm_p": round(p_val, 4),
    }


def _build_ml_timing_wf_gate(
    df_all: pd.DataFrame,
    *,
    ret_col: str,
    exit_col: str,
    bench_bars: Sequence[Bar],
    market_features: Dict[str, Dict[str, float]],
    prob_threshold: float = 0.50,
) -> Dict[str, bool]:
    """Build stitched 8-fold expanding Walk-Forward Layer-1 ML timing gate (strictly purged by day max exit)."""
    # Aggregate daily market outcome from all A-share signals of this group
    valid = df_all[df_all[ret_col].notna() & (df_all[exit_col].astype(str) != "")].copy()
    # Map each date to its EOD benchmark bar
    eod_by_date: Dict[str, str] = {}
    bars_by_date: Dict[str, List[str]] = {}
    for b in sorted(bench_bars, key=lambda x: x.time):
        eod_by_date[b.date] = b.time
        bars_by_date.setdefault(b.date, []).append(b.time)

    day_agg = valid.groupby("decision_date").agg(
        mean_ret=(ret_col, "mean"),
        max_exit=(exit_col, "max"),
    )
    train_day_records: List[Tuple[str, str, float]] = []
    for d_str, r in day_agg.iterrows():
        eod_ts = eod_by_date.get(str(d_str))
        if eod_ts:
            train_day_records.append((eod_ts, str(r["max_exit"]), float(r["mean_ret"])))

    full_gate: Dict[str, bool] = {b.time: True for b in bench_bars}
    for _fname, f_start, f_end in MONTHLY_FOLDS:
        test_times = [b.time for b in bench_bars if f_start <= b.time <= f_end]
        fold_gate, _probs = fit_ml_timing_gate_for_fold(
            train_day_records=train_day_records,
            fold_start=f_start,
            test_bar_times=test_times,
            market_features=market_features,
            prob_threshold=prob_threshold,
            min_train_days=20,
        )
        full_gate.update(fold_gate)
    return full_gate


def _train_group_wf_models(
    *,
    group: str,
    bars_by_code: Dict[str, List[Bar]],
    liq_uni: CausalLiquidityUniverse,
    train_all_5: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], np.ndarray]:
    """Load `group` dataset, replay P0 single-trade returns, and train 8-fold WF models."""
    dir_name = QUALITY_MODEL_DIRECTORIES[EQUITY_UNIVERSE][(group, "buy")]
    model_dir = MODEL_ROOT / dir_name
    meta: Dict[str, int] = json.loads((model_dir / "feature.meta.json").read_text(encoding="utf-8"))

    df = pd.read_csv(model_dir / "samples.csv", dtype={"code": str})
    df["norm_open_time"] = df["open_time"].map(_norm_bar_time)
    df["norm_decision_time"] = df["decision_time"].map(_norm_bar_time)
    df["decision_date"] = df["norm_decision_time"].map(_norm_date)

    print(f"\n[{group.upper()}] 加载特征矩阵: rows={len(df)}, features={len(meta)}...", flush=True)
    X_full = load_libsvm_matrix(model_dir / "samples.libsvm", len(df), len(meta))
    X_cs, kept_names = strip_market_timing_columns(X_full, meta)
    print(f"  [{group.upper()}] 去大盘择时纯截面特征数: {len(kept_names)} / {len(meta)}", flush=True)

    df = _simulate_both_rules_for_dataset(df, bars_by_code)
    liq_ranks = np.array(
        [liq_uni.rank_of(c, d) or 999_999 for c, d in zip(df["code"].tolist(), df["decision_date"].tolist())],
        dtype=np.int32,
    )
    df["liq_rank_t1"] = liq_ranks

    model_names = (
        ("M1_orig_cls_tp53", "M2_aligned_cls_trail12", "M3_aligned_reg_netret_trail12", "M4_cs_excess_reg_trail12", "M5_cs_excess_reg_fix53")
        if train_all_5
        else ("M4_cs_excess_reg_trail12", "M5_cs_excess_reg_fix53")
    )
    preds: Dict[str, np.ndarray] = {m: np.full(len(df), np.nan, dtype=np.float64) for m in model_names}
    wf_fold_label = np.full(len(df), "", dtype=object)

    dec_t = df["norm_decision_time"].astype(str).to_numpy()
    exit_fix = df["exit_fix53"].astype(str).to_numpy()
    exit_tr = df["exit_trail12"].astype(str).to_numpy()
    r_fix = df["ret_fix53"].to_numpy(dtype=np.float64)
    r_tr = df["ret_trail12"].to_numpy(dtype=np.float64)
    cs_fix = df["cs_excess_fix53"].to_numpy(dtype=np.float64)
    cs_tr = df["cs_excess_trail12"].to_numpy(dtype=np.float64)
    y_orig = df["label"].to_numpy(dtype=np.int32)

    for fold_name, f_start, f_end in MONTHLY_FOLDS:
        tf = time.time()
        test_mask = (dec_t >= f_start) & (dec_t <= f_end)
        wf_fold_label[test_mask] = fold_name

        tr_fix = (exit_fix != "") & (exit_fix < f_start) & np.isfinite(r_fix)
        tr_tr = (exit_tr != "") & (exit_tr < f_start) & np.isfinite(r_tr)

        if train_all_5:
            df_m1 = df[tr_fix].copy()
            df_m1["realized_return"] = r_fix[tr_fix]
            df_m1["r_multiple"] = r_fix[tr_fix] / 0.03
            w_m1 = compute_quality_sample_weights(_build_lightweight_samples(df_m1, stop_loss=0.03), mode="pnl_mag")
            m1 = _make_hgb_classifier()
            m1.fit(X_full[tr_fix], y_orig[tr_fix], sample_weight=w_m1)
            preds["M1_orig_cls_tp53"][test_mask] = m1.predict_proba(X_full[test_mask])[:, 1]

            m2 = _make_hgb_classifier()
            m2.fit(X_full[tr_tr], (r_tr[tr_tr] > 0.0).astype(np.int32))
            preds["M2_aligned_cls_trail12"][test_mask] = m2.predict_proba(X_full[test_mask])[:, 1]

            m3 = _make_hgb_regressor()
            m3.fit(X_full[tr_tr], np.clip(r_tr[tr_tr], -0.10, 0.15))
            preds["M3_aligned_reg_netret_trail12"][test_mask] = m3.predict(X_full[test_mask])

        tr_cs_tr = tr_tr & np.isfinite(cs_tr)
        m4 = PureCrossSectionalRanker(clip_low=-0.10, clip_high=0.15).fit(X_cs[tr_cs_tr], cs_tr[tr_cs_tr])
        preds["M4_cs_excess_reg_trail12"][test_mask] = m4.predict(X_cs[test_mask])

        tr_cs_fix = tr_fix & np.isfinite(cs_fix)
        m5 = PureCrossSectionalRanker(clip_low=-0.08, clip_high=0.08).fit(X_cs[tr_cs_fix], cs_fix[tr_cs_fix])
        preds["M5_cs_excess_reg_fix53"][test_mask] = m5.predict(X_cs[test_mask])

        print(
            f"  [{group.upper()} Fold {fold_name:<10}] tr_fix={int(tr_fix.sum()):6d} tr_tr={int(tr_tr.sum()):6d} "
            f"test={int(test_mask.sum()):5d} ({time.time() - tf:.1f}s)",
            flush=True,
        )

    return df, preds, wf_fold_label


def _df_to_candidates(df_slice: pd.DataFrame, group: str, score_col: str) -> List[SignalCandidate]:
    out: List[SignalCandidate] = []
    for r in df_slice.itertuples(index=False):
        sc = float(getattr(r, score_col))
        if not math.isfinite(sc):
            continue
        out.append(
            SignalCandidate(
                code=str(r.code),
                group=group,
                signal_side="buy",
                signal_time=str(r.norm_decision_time),
                signal_date=str(r.decision_date),
                entry_price=float(r.entry_price),
                stability_prob=1.0,
                quality_prob=sc,
                composite_score=sc,
            )
        )
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Collect union of codes & dates across 1st and 2nd BSP so we load 30M bars & liquidity ONCE!
    sec_csv = MODEL_ROOT / QUALITY_MODEL_DIRECTORIES[EQUITY_UNIVERSE][("second", "buy")] / "samples.csv"
    fst_csv = MODEL_ROOT / QUALITY_MODEL_DIRECTORIES[EQUITY_UNIVERSE][("first", "buy")] / "samples.csv"
    sec_meta_df = pd.read_csv(sec_csv, usecols=["code", "decision_time"], dtype={"code": str})
    fst_meta_df = pd.read_csv(fst_csv, usecols=["code", "decision_time"], dtype={"code": str})

    all_codes = sorted(set(sec_meta_df["code"]) | set(fst_meta_df["code"]))
    all_dates = sorted(
        {_norm_date(t) for t in sec_meta_df["decision_time"]}
        | {_norm_date(t) for t in fst_meta_df["decision_time"]}
    )
    print(f"加载全A 30M 行情与因果 T-1 流动性池 (codes={len(all_codes)}, dates={len(all_dates)})...", flush=True)
    bars_by_code = load_bars_from_db(all_codes, start_date="2026-01-01", end_date="2026-12-12", kl_type="30M")
    bench_bars = load_bars_from_db([DEFAULT_BENCHMARK_CODE], start_date="2026-01-01", end_date="2026-12-12", kl_type="30M").get(
        DEFAULT_BENCHMARK_CODE, []
    )
    industry_map = load_industry_map_from_db(DEFAULT_DB_PATH)
    liq_uni = CausalLiquidityUniverse.from_db(all_dates, db_path=DEFAULT_DB_PATH, lookback_days=20)
    market_features = build_causal_market_features(bench_bars, db_path=DEFAULT_DB_PATH, ma_bars=40)

    # =========================================================================
    # PART 1: Full 2nd-BSP (`second`) 8-Fold WF Target-Alignment & IC Audit
    # =========================================================================
    print("\n" + "=" * 72, flush=True)
    print("PART 1: 二买 (second) 8折不重叠月度 WF + 5目标对齐验证", flush=True)
    print("=" * 72, flush=True)

    df_sec, preds_sec, fold_sec = _train_group_wf_models(
        group="second", bars_by_code=bars_by_code, liq_uni=liq_uni, train_all_5=True
    )
    for m_name, arr in preds_sec.items():
        df_sec[m_name] = arr
    df_sec["wf_fold"] = fold_sec

    sec_wf_mask = df_sec["wf_fold"] != ""
    sec_diag_rows: List[Dict[str, Any]] = []
    print("\n--- 二买 8个月拼接单笔净收益 Rank IC 与同时刻增量 (Top300 & Top800) ---", flush=True)
    for pool_name, rank_cap in (("Top300", 300), ("Top800", 800)):
        sub_pool = df_sec[sec_wf_mask & (df_sec["liq_rank_t1"] <= rank_cap)]
        for m_name in preds_sec.keys():
            for rule_tag, ret_col in (("R_fix53", "ret_fix53"), ("R_trail12", "ret_trail12")):
                d_roll = _evaluate_top300_single_trade_lift(sub_pool, m_name, ret_col, top_pct=0.05)
                d_sess = _evaluate_within_session_lift(sub_pool, m_name, ret_col, top_pct=0.20, min_score=0.0)
                row = {
                    "pool": pool_name,
                    "model": m_name,
                    "eval_rule": rule_tag,
                    "daily_ic_mean": d_roll.get("daily_ic_mean"),
                    "daily_ic_ir": d_roll.get("daily_ic_ir"),
                    "roll_top5_n": d_roll.get("roll_top5_n"),
                    "roll_top5_net_bps": d_roll.get("top5_net_ret_bps"),
                    "roll_top5_lift_bps": d_roll.get("ret_lift_bps"),
                    "roll_top5_win_lift_pp": d_roll.get("win_lift_pp"),
                    "sess_top20_n": d_sess.get("sel_n"),
                    "sess_top20_net_bps": d_sess.get("sel_net_ret_bps"),
                    "sess_top20_lift_bps": d_sess.get("ret_lift_bps"),
                    "sess_top20_win_lift_pp": d_sess.get("win_lift_pp"),
                }
                sec_diag_rows.append(row)
                print(
                    f"  [{pool_name:<6} | {m_name:<29} | {rule_tag:<9}] "
                    f"IC={row['daily_ic_mean']:+.4f} (IR={row['daily_ic_ir']:+.2f}) | "
                    f"Roll5% lift={row['roll_top5_lift_bps']:+.1f}bp (net={row['roll_top5_net_bps']:+.1f}bp) | "
                    f"Sess20% lift={row['sess_top20_lift_bps']:+.1f}bp (net={row['sess_top20_net_bps']:+.1f}bp)",
                    flush=True,
                )
    pd.DataFrame(sec_diag_rows).to_csv(OUT_DIR / "part1_second_single_trade_diagnostics.csv", index=False)

    # Also train Layer-2 pure cross-sectional rankers (`M4`, `M5`) on `first` for two-layer decoupled comparison
    print("\n" + "=" * 72, flush=True)
    print("准备一买 (first) 纯截面 Layer-2 排序器 (M4/M5, 8折不重叠月度 WF)", flush=True)
    print("=" * 72, flush=True)
    df_fst, preds_fst, fold_fst = _train_group_wf_models(
        group="first", bars_by_code=bars_by_code, liq_uni=liq_uni, train_all_5=False
    )
    for m_name, arr in preds_fst.items():
        df_fst[m_name] = arr
    df_fst["wf_fold"] = fold_fst
    fst_wf_mask = df_fst["wf_fold"] != ""

    # =========================================================================
    # PART 2: Explicit Two-Layer Decoupled Model (Layer 1 Timing × Layer 2 Pure CS)
    # =========================================================================
    print("\n" + "=" * 72, flush=True)
    print("PART 2: 显式双层解耦模型验证 (Layer 1 择时门控 × Layer 2 纯截面排序, 8个月 WF + 20种子置换)", flush=True)
    print("=" * 72, flush=True)

    # Layer-1 Timing Gates (all 100% causal)
    gate_always = build_rule_timing_gate("always_on", bench_bars, db_path=DEFAULT_DB_PATH)
    gate_ma40 = build_rule_timing_gate("csi300_ma40", bench_bars, db_path=DEFAULT_DB_PATH, ma_bars=40)
    gate_ma40_ice = build_rule_timing_gate("ma40_or_ice", bench_bars, db_path=DEFAULT_DB_PATH, ma_bars=40, ice_threshold=0.25)
    gate_ml_sec_tr = _build_ml_timing_wf_gate(
        df_sec, ret_col="ret_trail12", exit_col="exit_trail12", bench_bars=bench_bars, market_features=market_features
    )
    gate_ml_sec_fix = _build_ml_timing_wf_gate(
        df_sec, ret_col="ret_fix53", exit_col="exit_fix53", bench_bars=bench_bars, market_features=market_features
    )
    gate_ml_fst_tr = _build_ml_timing_wf_gate(
        df_fst, ret_col="ret_trail12", exit_col="exit_trail12", bench_bars=bench_bars, market_features=market_features
    )

    wf_start = "2026/04/01 10:00"
    wf_end = "2026/12/09 15:00"

    # Prepare pool-filtered candidates & matching bar subsets (fast!)
    sec_t300_df = df_sec[sec_wf_mask & (df_sec["liq_rank_t1"] <= 300)]
    sec_t800_df = df_sec[sec_wf_mask & (df_sec["liq_rank_t1"] <= 800)]
    fst_t300_df = df_fst[fst_wf_mask & (df_fst["liq_rank_t1"] <= 300)]

    pools: Dict[str, Tuple[pd.DataFrame, str, Dict[str, List[Bar]]]] = {
        "second_Top300": (
            sec_t300_df,
            "second",
            {c: bars_by_code[c] for c in set(sec_t300_df["code"]) if c in bars_by_code},
        ),
        "second_Top800": (
            sec_t800_df,
            "second",
            {c: bars_by_code[c] for c in set(sec_t800_df["code"]) if c in bars_by_code},
        ),
        "first_Top300": (
            fst_t300_df,
            "first",
            {c: bars_by_code[c] for c in set(fst_t300_df["code"]) if c in bars_by_code},
        ),
    }

    decoupled_rows: List[Dict[str, Any]] = []
    # Matrix of two-layer decoupled runs covering both execution cadences, rules, and timing layers
    matrix_specs: List[Tuple[str, str, str, str, str, Dict[str, bool]]] = [
        # (pool_key, rule, score_col, exec_mode, timing_name, timing_gate)
        # --- 2nd-BSP Top300 ---
        ("second_Top300", "trail12", "M4_cs_excess_reg_trail12", "next_open", "T0_always_on", gate_always),
        ("second_Top300", "trail12", "M4_cs_excess_reg_trail12", "next_open", "T1_csi300_ma40", gate_ma40),
        ("second_Top300", "trail12", "M4_cs_excess_reg_trail12", "next_open", "T2_ma40_or_ice", gate_ma40_ice),
        ("second_Top300", "trail12", "M4_cs_excess_reg_trail12", "next_open", "T3_ml_timing_wf", gate_ml_sec_tr),
        ("second_Top300", "trail12", "M4_cs_excess_reg_trail12", "eod_next_open", "T0_always_on", gate_always),
        ("second_Top300", "trail12", "M4_cs_excess_reg_trail12", "eod_next_open", "T1_csi300_ma40", gate_ma40),
        ("second_Top300", "trail12", "M4_cs_excess_reg_trail12", "eod_next_open", "T2_ma40_or_ice", gate_ma40_ice),
        ("second_Top300", "trail12", "M4_cs_excess_reg_trail12", "eod_next_open", "T3_ml_timing_wf", gate_ml_sec_tr),
        ("second_Top300", "fix53", "M5_cs_excess_reg_fix53", "next_open", "T1_csi300_ma40", gate_ma40),
        ("second_Top300", "fix53", "M5_cs_excess_reg_fix53", "eod_next_open", "T1_csi300_ma40", gate_ma40),
        ("second_Top300", "fix53", "M5_cs_excess_reg_fix53", "eod_next_open", "T3_ml_timing_wf", gate_ml_sec_fix),
        # --- 2nd-BSP Top800 (broader cross-sectional breadth for Layer 2) ---
        ("second_Top800", "trail12", "M4_cs_excess_reg_trail12", "next_open", "T0_always_on", gate_always),
        ("second_Top800", "trail12", "M4_cs_excess_reg_trail12", "next_open", "T1_csi300_ma40", gate_ma40),
        ("second_Top800", "trail12", "M4_cs_excess_reg_trail12", "next_open", "T2_ma40_or_ice", gate_ma40_ice),
        ("second_Top800", "trail12", "M4_cs_excess_reg_trail12", "next_open", "T3_ml_timing_wf", gate_ml_sec_tr),
        ("second_Top800", "trail12", "M4_cs_excess_reg_trail12", "eod_next_open", "T0_always_on", gate_always),
        ("second_Top800", "trail12", "M4_cs_excess_reg_trail12", "eod_next_open", "T1_csi300_ma40", gate_ma40),
        ("second_Top800", "trail12", "M4_cs_excess_reg_trail12", "eod_next_open", "T2_ma40_or_ice", gate_ma40_ice),
        ("second_Top800", "trail12", "M4_cs_excess_reg_trail12", "eod_next_open", "T3_ml_timing_wf", gate_ml_sec_tr),
        # --- 1st-BSP Top300 (Decoupled Layer 1 × Layer 2 vs P1.3 coupled baseline) ---
        ("first_Top300", "trail12", "M4_cs_excess_reg_trail12", "next_open", "T0_always_on", gate_always),
        ("first_Top300", "trail12", "M4_cs_excess_reg_trail12", "next_open", "T1_csi300_ma40", gate_ma40),
        ("first_Top300", "trail12", "M4_cs_excess_reg_trail12", "next_open", "T2_ma40_or_ice", gate_ma40_ice),
        ("first_Top300", "trail12", "M4_cs_excess_reg_trail12", "next_open", "T3_ml_timing_wf", gate_ml_fst_tr),
        ("first_Top300", "trail12", "M4_cs_excess_reg_trail12", "eod_next_open", "T1_csi300_ma40", gate_ma40),
        ("first_Top300", "trail12", "M4_cs_excess_reg_trail12", "eod_next_open", "T2_ma40_or_ice", gate_ma40_ice),
        ("first_Top300", "fix53", "M5_cs_excess_reg_fix53", "next_open", "T2_ma40_or_ice", gate_ma40_ice),
    ]

    for pool_key, rule, score_col, exec_mode, timing_name, t_gate in matrix_specs:
        p_df, grp_name, p_bars = pools[pool_key]
        p_cands = _df_to_candidates(p_df, grp_name, score_col)
        res = _run_two_layer_backtest_with_permutation(
            pool_candidates=p_cands,
            layer1_gate=t_gate,
            rule=rule,
            exec_mode=exec_mode,
            bars_pool=p_bars,
            bench_bars=bench_bars,
            industry_map=industry_map,
            start_time=wf_start,
            end_time=wf_end,
            top_pct=0.20,
            min_score=0.0,
            max_per_session=5,
            n_seeds=20,
        )
        row = {
            "pool": pool_key,
            "rule": rule,
            "layer2_model": score_col,
            "exec_mode": exec_mode,
            "layer1_timing": timing_name,
            **res,
        }
        decoupled_rows.append(row)
        print(
            f"  [{pool_key:<13} | {rule:<7} | {exec_mode:<13} | {timing_name:<15}] "
            f"ML={res['ml_return']:+.2%} (mdd={res['ml_mdd']:+.1%}, sh={res['ml_sharpe']:+.2f}, tr={res['ml_trades']:3d}, exp={res['ml_exposure']:.1%}) | "
            f"Perm={res['perm_mean_return']:+.2%}±{res['perm_std_return']:.2%} | "
            f"L2_Alpha={res['layer2_alpha_net']:+.2%} p={res['layer2_perm_p']:.3f}",
            flush=True,
        )

    # Also test Combined `1st + 2nd` Top300 Pool with Explicit Two-Layer Decoupled Model!
    print("\n--- 组合池 (1st + 2nd Top300) 显式双层解耦验证 ---", flush=True)
    comb_cands_tr = _df_to_candidates(fst_t300_df, "first", "M4_cs_excess_reg_trail12") + _df_to_candidates(
        sec_t300_df, "second", "M4_cs_excess_reg_trail12"
    )
    comb_bars = {**pools["first_Top300"][2], **pools["second_Top300"][2]}
    for exec_mode in ("next_open", "eod_next_open"):
        for timing_name, t_gate in (
            ("T0_always_on", gate_always),
            ("T1_csi300_ma40", gate_ma40),
            ("T2_ma40_or_ice", gate_ma40_ice),
        ):
            res = _run_two_layer_backtest_with_permutation(
                pool_candidates=comb_cands_tr,
                layer1_gate=t_gate,
                rule="trail12",
                exec_mode=exec_mode,
                bars_pool=comb_bars,
                bench_bars=bench_bars,
                industry_map=industry_map,
                start_time=wf_start,
                end_time=wf_end,
                top_pct=0.20,
                min_score=0.0,
                max_per_session=5,
                n_seeds=20,
            )
            row = {
                "pool": "combined_12_Top300",
                "rule": "trail12",
                "layer2_model": "M4_cs_excess_reg_trail12",
                "exec_mode": exec_mode,
                "layer1_timing": timing_name,
                **res,
            }
            decoupled_rows.append(row)
            print(
                f"  [{'comb12_Top300':<13} | {'trail12':<7} | {exec_mode:<13} | {timing_name:<15}] "
                f"ML={res['ml_return']:+.2%} (mdd={res['ml_mdd']:+.1%}, sh={res['ml_sharpe']:+.2f}, tr={res['ml_trades']:3d}, exp={res['ml_exposure']:.1%}) | "
                f"Perm={res['perm_mean_return']:+.2%}±{res['perm_std_return']:.2%} | "
                f"L2_Alpha={res['layer2_alpha_net']:+.2%} p={res['layer2_perm_p']:.3f}",
                flush=True,
            )

    pd.DataFrame(decoupled_rows).to_csv(OUT_DIR / "part2_two_layer_decoupled_results.csv", index=False)
    (OUT_DIR / "p2_summary.json").write_text(
        json.dumps(
            {
                "wf_window": [wf_start, wf_end],
                "elapsed_sec": round(time.time() - t0, 1),
                "second_single_trade_diagnostics": sec_diag_rows,
                "two_layer_decoupled_results": decoupled_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n二买验证与显式双层解耦模型全部完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
