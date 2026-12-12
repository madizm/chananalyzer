"""Ablation study: Dedicated Liquidity-Pool (Top800 / Top300) vs Full-Market (All-A) Quality Models.

Strictly causal, zero-lookahead experiment comparing:
1. Full-market (`all`, ~5,300 stocks) quality model (production baseline)
2. Causal T-1 20D `top800` liquid-pool dedicated quality model
3. Causal T-1 20D `top300` large-cap liquid-pool dedicated quality model
4. Probability blends (`blend_all_top800`, `blend_all_top300`) and Top300 leaf-size check

Evaluates on:
- Identical OOS test slices (Top300 OOS, Top800 OOS, All-A OOS) for 1st, 2nd, and 3rd BSP buy quality
- Strict Q2 Bull Walk-Forward (trained strictly on `< 2026/03/26`, tested on `2026/04/01 ~ 06/30`)
- Full A-share T+1 Portfolio Backtests across Bear (`09/22~12/09`), Nov Rebound (`11/02~11/30`),
  Q2 Main Wave (`04/07~06/22`), and Q2 Full (`04/01~06/30`).
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Common.ModelUniverse import EQUITY_UNIVERSE, MODEL_DIRECTORIES, QUALITY_MODEL_DIRECTORIES
from Debug.bsp_liquidity_pool import CausalLiquidityUniverse
from Debug.bsp_model_core import (
    HGB_MODEL_PARAMS,
    build_bsp_estimator,
    compute_daily_cs_auc,
    compute_feature_importance,
    compute_quality_sample_weights,
    expected_calibration_error,
    fit_estimator_with_weights,
    safe_brier_score,
)
from Debug.bsp_point_in_time_label import PendingQualitySample, evaluate_quality_step
from Debug.bsp_portfolio_backtest import (
    DEFAULT_BENCHMARK_CODE,
    DEFAULT_DB_PATH,
    BacktestConfig,
    Bar,
    SignalCandidate,
    load_bars_from_db,
    run_portfolio_backtest,
)
from Debug.strategy_demo7 import SignalSample, write_feature_importance

MODEL_ROOT = ROOT_DIR / "Debug" / "model_output"
ABLATION_OUT_ROOT = MODEL_ROOT / "ablation_liquidity_pool"


def _norm_time(ts: object) -> str:
    return str(ts or "").strip().replace("-", "/")[:16]


def _norm_date(ts: object) -> str:
    return str(ts or "").strip().replace("/", "-")[:10]


def _shift_date(date_str: str, delta_days: int) -> str:
    dt = datetime.strptime(_norm_date(date_str), "%Y-%m-%d")
    return (dt + timedelta(days=delta_days)).strftime("%Y-%m-%d")


@dataclass
class LoadedDataset:
    group: str
    model_dir: Path
    df: pd.DataFrame
    X: np.ndarray
    feature_meta: Dict[str, int]
    run_config: Dict[str, Any]
    split_time: str
    prod_metrics: Dict[str, Any]


def load_libsvm_matrix(path: Path, n_rows: int, n_cols: int) -> np.ndarray:
    """Fast loader for libsvm feature matrix preserving exact NaN entries."""
    mat = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
    with path.open("r", encoding="utf-8") as fid:
        for row_idx, line in enumerate(fid):
            if row_idx >= n_rows:
                break
            parts = line.strip().split()
            for tok in parts[1:]:
                sep = tok.find(":")
                if sep <= 0:
                    continue
                col = int(tok[:sep])
                if 0 <= col < n_cols:
                    val = float(tok[sep + 1 :])
                    if not math.isnan(val) and not math.isinf(val):
                        mat[row_idx, col] = val
    return mat


def load_group_dataset(group: str, *, db_path: Path = DEFAULT_DB_PATH) -> LoadedDataset:
    """Load exact features, metadata, and reconstruct Triple-Barrier outcomes from 30M bars."""
    dir_name = QUALITY_MODEL_DIRECTORIES[EQUITY_UNIVERSE][(group, "buy")]
    model_dir = MODEL_ROOT / dir_name
    meta = json.loads((model_dir / "feature.meta.json").read_text(encoding="utf-8"))
    prod_metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    run_config = prod_metrics.get("run_config", {})
    split_time = _norm_time(prod_metrics["split_time"])

    df = pd.read_csv(model_dir / "samples.csv", dtype={"code": str})
    df["norm_open_time"] = df["open_time"].map(_norm_time)
    df["norm_decision_time"] = df["decision_time"].map(_norm_time)
    df["decision_date"] = df["norm_decision_time"].map(_norm_date)

    t0 = time.time()
    X = load_libsvm_matrix(model_dir / "samples.libsvm", len(df), len(meta))
    print(
        f"[{group.upper()}] 加载 {dir_name}: rows={len(df)}, features={len(meta)}, "
        f"split={split_time} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    # Reconstruct exact window_close_time, realized_return, r_multiple, max_gain, max_drawdown
    _reconstruct_triple_barrier_details(df, run_config, db_path=db_path)
    return LoadedDataset(
        group=group,
        model_dir=model_dir,
        df=df,
        X=X,
        feature_meta=meta,
        run_config=run_config,
        split_time=split_time,
        prod_metrics=prod_metrics,
    )


def _reconstruct_triple_barrier_details(
    df: pd.DataFrame,
    run_config: Dict[str, Any],
    *,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Replay `evaluate_quality_step` on 30M bars to attach exact purge times & pnl_mag fields."""
    exec_mode = str(run_config.get("quality_exec_mode") or "same_close")
    take_profit = float(run_config.get("take_profit") or 0.05)
    stop_loss = float(run_config.get("stop_loss") or 0.03)
    horizon_bars = int(run_config.get("quality_horizon_bars") or 24)
    cost_drag = float(run_config.get("quality_cost_drag") if run_config.get("quality_cost_drag") is not None else 0.0)
    gap_aware = bool(run_config.get("quality_gap_aware") if run_config.get("quality_gap_aware") is not None else False)
    quality_mode = str(run_config.get("quality_mode") or "fixed")
    benchmark_code = str(run_config.get("benchmark_code") or DEFAULT_BENCHMARK_CODE)

    min_date = _shift_date(df["decision_date"].min(), -5)
    max_date = _shift_date(df["decision_date"].max(), 15)
    codes = sorted(df["code"].unique().tolist())

    t0 = time.time()
    bars_by_code = load_bars_from_db(codes, start_date=min_date, end_date=max_date, kl_type="30M", db_path=db_path)
    bench_bars = load_bars_from_db(
        [benchmark_code], start_date=min_date, end_date=max_date, kl_type="30M", db_path=db_path
    ).get(benchmark_code, [])
    bench_close_by_time = {b.time: float(b.close) for b in bench_bars}

    n = len(df)
    window_close_times = [""] * n
    realized_returns = np.full(n, np.nan, dtype=np.float64)
    r_multiples = np.full(n, np.nan, dtype=np.float64)
    max_gains = np.full(n, np.nan, dtype=np.float64)
    max_drawdowns = np.full(n, np.nan, dtype=np.float64)
    excess_returns = np.full(n, np.nan, dtype=np.float64)
    matched_labels = 0
    total_replayed = 0

    # Group row indices by code for single-pass lookup
    grouped_indices = df.groupby("code", sort=False).indices
    dec_times = df["norm_decision_time"].to_numpy()
    labels_arr = df["label"].to_numpy()
    entry_prices_arr = df["entry_price"].to_numpy()

    for code, row_indices in grouped_indices.items():
        bars = bars_by_code.get(code)
        if not bars:
            continue
        time_to_pos = {b.time: idx for idx, b in enumerate(bars)}
        for r_idx in row_indices:
            d_time = dec_times[r_idx]
            pos = time_to_pos.get(d_time)
            if pos is None:
                continue
            dec_bar = bars[pos]
            dummy_sample = SignalSample(
                code=code,
                bsp_klu_idx=pos,
                open_klu_idx=pos,
                open_time=d_time,
                entry_price=float(dec_bar.close),
                feature={},
            )
            pending = PendingQualitySample(
                sample=dummy_sample,
                sample_key=(code, "buy", "", "", "down"),
                decision_klu_idx=pos,
                decision_date=dec_bar.date,
                entry_price=float(dec_bar.close),
                target_is_buy=True,
                eff_take_profit=take_profit,
                eff_stop_loss=stop_loss,
                benchmark_entry_price=bench_close_by_time.get(dec_bar.time),
                exec_mode=exec_mode,
                entry_pending=(exec_mode == "next_open"),
                entry_date=dec_bar.date if exec_mode == "same_close" else None,
                entry_klu_idx=pos if exec_mode == "same_close" else None,
                cost_drag=cost_drag,
                gap_aware=gap_aware,
            )
            closed = None
            close_time = ""
            max_scan = min(len(bars), pos + horizon_bars + 20)
            for nxt_pos in range(pos + 1, max_scan):
                b = bars[nxt_pos]
                res = evaluate_quality_step(
                    pending=pending,
                    bar_high=b.high,
                    bar_low=b.low,
                    bar_close=b.close,
                    current_date=b.date,
                    decision_klu_idx=nxt_pos,
                    horizon_bars=horizon_bars,
                    enforce_t1=True,
                    quality_mode=quality_mode,
                    benchmark_close=bench_close_by_time.get(b.time),
                    bar_open=b.open,
                    prev_bar_close=b.prev_close,
                )
                if res is not None:
                    closed = res
                    close_time = b.time
                    break
            if closed is not None and not closed.get("drop", False):
                total_replayed += 1
                if int(closed["label"]) == int(labels_arr[r_idx]):
                    matched_labels += 1
                window_close_times[r_idx] = close_time
                realized_returns[r_idx] = float(closed["realized_return"])
                r_multiples[r_idx] = float(closed["r_multiple"])
                max_gains[r_idx] = float(closed["max_gain"])
                max_drawdowns[r_idx] = float(closed["max_drawdown"])
                excess_returns[r_idx] = float(closed["excess_return"])
            else:
                # Fallback estimate if bar was near end of db
                est_pos = min(len(bars) - 1, pos + horizon_bars)
                window_close_times[r_idx] = bars[est_pos].time
                ep = float(entry_prices_arr[r_idx])
                if int(labels_arr[r_idx]) == 1:
                    realized_returns[r_idx] = take_profit - cost_drag
                    r_multiples[r_idx] = (take_profit - cost_drag) / stop_loss
                else:
                    realized_returns[r_idx] = -stop_loss - cost_drag if ep > 0 else -stop_loss
                    r_multiples[r_idx] = realized_returns[r_idx] / stop_loss

    df["window_close_time"] = window_close_times
    df["realized_return"] = realized_returns
    df["r_multiple"] = r_multiples
    df["max_gain"] = max_gains
    df["max_drawdown"] = max_drawdowns
    df["excess_return"] = excess_returns
    match_rate = matched_labels / max(1, total_replayed)
    print(
        f"  -> 重建 Triple-Barrier 窗口与收益: replayed={total_replayed}/{n}, "
        f"label_exact_match={match_rate:.5%} ({time.time() - t0:.1f}s)",
        flush=True,
    )


def attach_causal_liquidity_ranks(
    datasets: Dict[str, LoadedDataset],
    *,
    lookback_days: int = 20,
    db_path: Path = DEFAULT_DB_PATH,
) -> CausalLiquidityUniverse:
    """Compute causal T-1 20D turnover ranks once across all dates and attach to datasets."""
    all_dates = set()
    for ds in datasets.values():
        all_dates.update(ds.df["decision_date"].unique().tolist())

    t0 = time.time()
    liq_universe = CausalLiquidityUniverse.from_db(
        all_dates,
        db_path=db_path,
        lookback_days=lookback_days,
    )
    print(
        f"构建因果 T-1 {lookback_days}D 流动性排名池完成: dates={len(all_dates)} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    for grp, ds in datasets.items():
        ranks = [
            liq_universe.rank_of(code, d_str)
            for code, d_str in zip(ds.df["code"].tolist(), ds.df["decision_date"].tolist())
        ]
        ds.df["liq_rank_t1"] = [float(r) if r is not None else np.nan for r in ranks]
        in_800 = int((ds.df["liq_rank_t1"] <= 800).sum())
        in_300 = int((ds.df["liq_rank_t1"] <= 300).sum())
        print(
            f"  [{grp.upper()}] 全A={len(ds.df)} | 因果Top800={in_800} ({in_800/len(ds.df):.1%}) "
            f"| 因果Top300={in_300} ({in_300/len(ds.df):.1%})",
            flush=True,
        )
    return liq_universe


@dataclass
class _LightweightSample:
    open_time: str
    label: int
    exit_reason: str
    realized_return: Optional[float]
    r_multiple: Optional[float]
    eff_stop_loss: float = 0.03


def _build_lightweight_samples(df_slice: pd.DataFrame, stop_loss: float = 0.03) -> List[_LightweightSample]:
    return [
        _LightweightSample(
            open_time=str(row.norm_open_time),
            label=int(row.label),
            exit_reason=str(row.exit_reason or ""),
            realized_return=None if pd.isna(row.realized_return) else float(row.realized_return),
            r_multiple=None if pd.isna(row.r_multiple) else float(row.r_multiple),
            eff_stop_loss=stop_loss,
        )
        for row in df_slice.itertuples(index=False)
    ]


def train_pool_model(
    ds: LoadedDataset,
    *,
    train_mask: np.ndarray,
    test_start_time: str,
    pool_top_n: Optional[int],
    weight_mode: str = "pnl_mag",
    random_state: int = 42,
    min_samples_leaf_override: Optional[int] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Train HGB quality model on chronological train slice filtered by causal T-1 pool_top_n."""
    df = ds.df
    pool_mask = (
        np.ones(len(df), dtype=bool)
        if (pool_top_n is None or pool_top_n <= 0)
        else (df["liq_rank_t1"].to_numpy() <= float(pool_top_n))
    )
    cand_mask = train_mask & pool_mask

    # Sort chronologically to match exact training order of `split_by_time`
    cand_indices = np.flatnonzero(cand_mask)
    cand_df = df.iloc[cand_indices].copy()
    cand_df["_orig_idx"] = cand_indices
    cand_df.sort_values(by=["norm_open_time", "code", "open_klu_idx"], kind="mergesort", inplace=True)

    # Exact boundary purge: drop training samples with window_close_time >= test_start_time
    wct = cand_df["window_close_time"].astype(str).to_numpy()
    keep_purge = ~((wct != "") & (wct >= test_start_time))
    purged_cnt = int((~keep_purge).sum())
    kept_df = cand_df.iloc[np.flatnonzero(keep_purge)]

    orig_idx = kept_df["_orig_idx"].to_numpy()
    X_train = ds.X[orig_idx].astype(np.float64, copy=False)
    y_train = kept_df["label"].to_numpy(dtype=np.int64)

    stop_loss = float(ds.run_config.get("stop_loss") or 0.03)
    lw_samples = _build_lightweight_samples(kept_df, stop_loss=stop_loss)
    sample_weight = compute_quality_sample_weights(lw_samples, mode=weight_mode)

    model = build_bsp_estimator(
        model_type="hgb",
        calibration="none",
        random_state=random_state,
        sample_count=len(y_train),
    )
    if min_samples_leaf_override is not None:
        model.set_params(min_samples_leaf=int(min_samples_leaf_override))

    t0 = time.time()
    fit_estimator_with_weights(model, X_train, y_train, sample_weight)
    train_sec = time.time() - t0

    meta_info = {
        "train_samples": int(len(y_train)),
        "purged_train_samples": purged_cnt,
        "train_positive_rate": float(y_train.mean()) if len(y_train) else 0.0,
        "train_code_count": int(kept_df["code"].nunique()),
        "train_sec": round(train_sec, 2),
        "min_samples_leaf": int(getattr(model, "min_samples_leaf", HGB_MODEL_PARAMS["min_samples_leaf"])),
        "n_iter": int(getattr(model, "n_iter_", 0)),
    }
    return model, meta_info


def evaluate_predictions(
    df_eval: pd.DataFrame,
    probs: np.ndarray,
    *,
    min_daily_samples: int = 10,
) -> Dict[str, Any]:
    """Compute comprehensive OOS metrics on an evaluation slice."""
    y_true = df_eval["label"].to_numpy(dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    n = len(y_true)
    if n == 0 or len(np.unique(y_true)) < 2:
        return {"test_samples": n, "error": "insufficient_classes"}

    lw = _build_lightweight_samples(df_eval)
    auc = float(roc_auc_score(y_true, p))
    cs_auc = compute_daily_cs_auc(lw, p, min_daily_samples=min_daily_samples)
    ap = float(average_precision_score(y_true, p))
    brier = safe_brier_score(y_true, p)
    ece = expected_calibration_error(y_true, p)

    order = np.argsort(-p, kind="mergesort")
    realized = df_eval["realized_return"].to_numpy(dtype=np.float64)
    excess = df_eval["excess_return"].to_numpy(dtype=np.float64)

    buckets: Dict[str, Dict[str, Any]] = {}
    for pct in (0.05, 0.10, 0.20):
        k = max(1, int(n * pct))
        idx = order[:k]
        valid_ret = realized[idx]
        valid_ret = valid_ret[~np.isnan(valid_ret)]
        valid_exc = excess[idx]
        valid_exc = valid_exc[~np.isnan(valid_exc)]
        key = f"top{int(pct * 100)}"
        buckets[key] = {
            "count": int(k),
            "min_score": round(float(p[idx[-1]]), 4),
            "avg_score": round(float(p[idx].mean()), 4),
            "hit_rate": round(float(y_true[idx].mean()), 4),
            "avg_ret": round(float(valid_ret.mean()), 5) if len(valid_ret) else None,
            "avg_excess": round(float(valid_exc.mean()), 5) if len(valid_exc) else None,
        }

    return {
        "test_samples": int(n),
        "pos_rate": round(float(y_true.mean()), 4),
        "auc": round(auc, 4),
        "cs_auc": round(float(cs_auc), 4) if cs_auc is not None else None,
        "ap": round(ap, 4),
        "brier": round(float(brier), 4) if brier is not None else None,
        "ece": round(float(ece), 4) if ece is not None else None,
        "buckets": buckets,
    }


def save_dedicated_model_artifact(
    out_dir: Path,
    model: Any,
    ds: LoadedDataset,
    train_meta: Dict[str, Any],
    eval_results: Dict[str, Any],
    test_mask: np.ndarray,
    test_probs: np.ndarray,
    *,
    pool_label: str,
    pool_top_n: Optional[int],
    lookback_days: int = 20,
) -> List[Dict[str, Any]]:
    """Save dedicated pool model artifact compatible with StabilityModelRegistry."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "model.pkl").open("wb") as fid:
        pickle.dump(model, fid)
    (out_dir / "feature.meta.json").write_text(
        json.dumps(ds.feature_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Feature baseline (median on pool training samples)
    train_mask = ds.df["norm_open_time"].to_numpy() < ds.split_time
    if pool_top_n is not None and pool_top_n > 0:
        train_mask = train_mask & (ds.df["liq_rank_t1"].to_numpy() <= float(pool_top_n))
    X_tr = ds.X[train_mask]
    baseline = {}
    for name, col_idx in ds.feature_meta.items():
        col = X_tr[:, col_idx]
        valid = col[~np.isnan(col)]
        baseline[name] = float(np.median(valid)) if len(valid) > 0 else math.nan
    (out_dir / "feature_baseline.json").write_text(
        json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Permutation feature importance on target pool OOS (or Top300 OOS)
    eval_pool_mask = test_mask
    if pool_top_n is not None and pool_top_n > 0:
        eval_pool_mask = test_mask & (ds.df["liq_rank_t1"].to_numpy() <= float(pool_top_n))
    X_ev = ds.X[eval_pool_mask].astype(np.float64, copy=False)
    y_ev = ds.df.loc[eval_pool_mask, "label"].to_numpy(dtype=np.int64)
    feat_imp = compute_feature_importance(model, ds.feature_meta, x_eval=X_ev, y_eval=y_ev, random_state=42)
    (out_dir / "feature_importance.json").write_text(
        json.dumps(feat_imp, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_feature_importance(out_dir / "feature_importance.csv", feat_imp)

    summary_payload = {
        "group": ds.group,
        "pool_label": pool_label,
        "liquidity_top_n": pool_top_n,
        "liquidity_lookback_days": lookback_days,
        "split_time": ds.split_time,
        "train_meta": train_meta,
        "eval_results": eval_results,
        "top15_features": feat_imp[:15],
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Write scored samples CSV for backtesting compatibility
    out_df = ds.df[
        [
            "open_time",
            "decision_time",
            "signal_time",
            "code",
            "open_klu_idx",
            "bsp_klu_idx",
            "bi_begin_time",
            "bi_end_time",
            "bi_direction",
            "entry_price",
            "label",
            "label_mode",
            "label_source",
            "exit_reason",
            "liq_rank_t1",
        ]
    ].copy()
    scores_col = np.full(len(out_df), np.nan, dtype=np.float64)
    scores_col[test_mask] = test_probs
    out_df["score"] = scores_col
    out_df.to_csv(out_dir / "samples.csv", index=False)
    return feat_imp


def build_candidates_for_backtest(
    df_slice: pd.DataFrame,
    quality_probs: np.ndarray,
    *,
    group: str = "first",
    stability_df: Optional[pd.DataFrame] = None,
) -> List[SignalCandidate]:
    """Build SignalCandidate list aligning quality scores with stability scores (if available)."""
    align_cols = ["code", "decision_time", "bi_begin_time", "bi_end_time", "bi_direction"]
    work = df_slice[[*align_cols, "norm_open_time", "entry_price"]].copy()
    work["score_q"] = np.asarray(quality_probs, dtype=np.float64)
    work = work.drop_duplicates(subset=align_cols)

    if stability_df is not None and not stability_df.empty:
        s_sub = stability_df[[*align_cols, "score"]].drop_duplicates(subset=align_cols).rename(columns={"score": "score_s"})
        merged = pd.merge(work, s_sub, on=align_cols, how="left")
        merged["score_s"] = merged["score_s"].fillna(0.5)
    else:
        merged = work
        merged["score_s"] = 0.5

    candidates: List[SignalCandidate] = []
    for row in merged.itertuples(index=False):
        s_prob = float(row.score_s)
        q_prob = float(row.score_q)
        t_norm = str(row.norm_open_time)
        candidates.append(
            SignalCandidate(
                code=str(row.code),
                group=group,
                signal_side="buy",
                signal_time=t_norm,
                signal_date=_norm_date(t_norm),
                entry_price=float(row.entry_price),
                stability_prob=s_prob,
                quality_prob=q_prob,
                composite_score=s_prob * q_prob,
            )
        )
    return candidates


def run_portfolio_ablation_windows(
    model_candidates: Dict[str, List[SignalCandidate]],
    *,
    windows: List[Tuple[str, str, str]],
    pool_configs: List[Tuple[str, int, str]],
    bars_by_code: Dict[str, List[Bar]],
    benchmark_bars: List[Bar],
    db_path: Path = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """Run identical T+1 portfolio backtests across models, windows, and pool/gate configs."""
    rows: List[Dict[str, Any]] = []
    for win_name, start_t, end_t in windows:
        for cfg_label, liq_n, regime_mode in pool_configs:
            for model_label, cands in model_candidates.items():
                cfg = BacktestConfig(
                    initial_capital=1_000_000.0,
                    exec_mode="next_open",
                    max_positions=10,
                    allowed_groups=("first",),
                    quality_top_pct=0.05,
                    percentile_lookback_days=20,
                    liquidity_top_n=liq_n,
                    liquidity_lookback_days=20,
                    take_profit=0.12,
                    stop_loss=0.04,
                    trailing_stop=0.03,
                    trailing_activate=0.03,
                    horizon_bars=40,
                    enforce_t1=True,
                    rank_by="quality",
                    regime_mode=regime_mode,
                    regime_ma_bars=40,
                    start_time=start_t,
                    end_time=end_t,
                )
                res = run_portfolio_backtest(
                    cands,
                    bars_by_code,
                    cfg,
                    benchmark_bars=benchmark_bars,
                    db_path=db_path,
                )
                m = res.metrics
                rows.append(
                    {
                        "window": win_name,
                        "start_time": start_t,
                        "end_time": end_t,
                        "portfolio_cfg": cfg_label,
                        "trade_pool": f"Top{liq_n}",
                        "regime_mode": regime_mode,
                        "model": model_label,
                        "total_return": m.get("total_return"),
                        "benchmark_return": m.get("benchmark_return"),
                        "excess_return": m.get("excess_return"),
                        "max_drawdown": m.get("max_drawdown"),
                        "sharpe_ratio": m.get("sharpe_ratio"),
                        "trade_count": m.get("trade_count"),
                        "win_rate": m.get("win_rate"),
                        "profit_factor": m.get("profit_factor"),
                        "avg_exposure": m.get("avg_exposure"),
                        "avg_trade_net_return": m.get("avg_trade_net_return"),
                    }
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Top800/Top300 流动性大盘池独立质量模型训练与全周期消融实验")
    parser.add_argument("--groups", default="first,second,third", help="要对比的买点组，默认 first,second,third")
    parser.add_argument("--lookback-days", type=int, default=20)
    parser.add_argument("--skip-portfolio", action="store_true")
    parser.add_argument("--output-dir", default=str(ABLATION_OUT_ROOT))
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]

    print("=== Step 1: 加载全市场样本矩阵并重建 Triple-Barrier 明细 ===", flush=True)
    datasets: Dict[str, LoadedDataset] = {}
    for grp in groups:
        datasets[grp] = load_group_dataset(grp)

    print("\n=== Step 2: 计算零泄露因果 T-1 20D 流动性排名 ===", flush=True)
    attach_causal_liquidity_ranks(datasets, lookback_days=args.lookback_days)

    print("\n=== Step 3: 主 OOS 切分 (01~09 训练 -> 09~12 纯样本外) 模型层消融 ===", flush=True)
    model_ablation_summary: Dict[str, Any] = {}
    first_oos_probs_by_model: Dict[str, np.ndarray] = {}
    first_oos_test_mask: Optional[np.ndarray] = None
    first_feat_imp_by_model: Dict[str, List[Dict[str, Any]]] = {}

    pool_variants: List[Tuple[str, Optional[int], Optional[int]]] = [
        ("all", None, None),
        ("top800", 800, None),
        ("top300", 300, None),
        ("top300_leaf40", 300, 40),
    ]

    for grp in groups:
        ds = datasets[grp]
        weight_mode = str(ds.run_config.get("quality_weight_mode") or "none")
        train_mask = ds.df["norm_open_time"].to_numpy() < ds.split_time
        test_mask = ~train_mask
        df_test = ds.df.iloc[np.flatnonzero(test_mask)]
        X_test = ds.X[test_mask].astype(np.float64, copy=False)

        top300_mask_in_test = df_test["liq_rank_t1"].to_numpy() <= 300.0
        top800_mask_in_test = df_test["liq_rank_t1"].to_numpy() <= 800.0

        eval_slices = {
            "eval_top300": (df_test.iloc[np.flatnonzero(top300_mask_in_test)], top300_mask_in_test, 5),
            "eval_top800": (df_test.iloc[np.flatnonzero(top800_mask_in_test)], top800_mask_in_test, 8),
            "eval_all": (df_test, np.ones(len(df_test), dtype=bool), 10),
        }

        grp_results: Dict[str, Any] = {
            "split_time": ds.split_time,
            "weight_mode": weight_mode,
            "prod_reference": {
                "train_samples": ds.prod_metrics.get("train_samples"),
                "purged": ds.prod_metrics.get("purged_train_samples"),
                "test_auc": round(float(ds.prod_metrics.get("test_auc") or 0.0), 4),
                "test_daily_cs_auc": round(float(ds.prod_metrics.get("test_daily_cs_auc") or 0.0), 4),
            },
            "models": {},
        }

        probs_store: Dict[str, np.ndarray] = {}
        for label, pool_n, leaf_ov in pool_variants:
            model, train_meta = train_pool_model(
                ds,
                train_mask=train_mask,
                test_start_time=ds.split_time,
                pool_top_n=pool_n,
                weight_mode=weight_mode,
                random_state=42,
                min_samples_leaf_override=leaf_ov,
            )
            test_probs = model.predict_proba(X_test)[:, 1]
            probs_store[label] = test_probs

            eval_out = {}
            for ev_name, (ev_df, ev_mask, min_d) in eval_slices.items():
                eval_out[ev_name] = evaluate_predictions(ev_df, test_probs[ev_mask], min_daily_samples=min_d)

            grp_results["models"][label] = {
                "train_meta": train_meta,
                "eval": eval_out,
            }
            t300 = eval_out["eval_top300"]
            t800 = eval_out["eval_top800"]
            tall = eval_out["eval_all"]
            print(
                f"[{grp.upper()} | {label:13s}] train={train_meta['train_samples']:6d} (purged={train_meta['purged_train_samples']:4d}, leaf={train_meta['min_samples_leaf']:2d}, iter={train_meta['n_iter']:3d}) | "
                f"Top300: AUC={t300['auc']:.4f} CS={t300['cs_auc']} T5%={t300['buckets']['top5']['hit_rate']:.1%}({t300['buckets']['top5']['avg_ret']:+.2%}) | "
                f"Top800: AUC={t800['auc']:.4f} CS={t800['cs_auc']} T5%={t800['buckets']['top5']['hit_rate']:.1%}({t800['buckets']['top5']['avg_ret']:+.2%}) | "
                f"All: AUC={tall['auc']:.4f}",
                flush=True,
            )

            # Save dedicated top800 / top300 models (and compute feature importance for first)
            if grp == "first" and label in {"all", "top800", "top300"}:
                feat_imp = save_dedicated_model_artifact(
                    out_root / f"{grp}_{label}_quality_buy",
                    model,
                    ds,
                    train_meta,
                    eval_out,
                    test_mask,
                    test_probs,
                    pool_label=label,
                    pool_top_n=pool_n,
                    lookback_days=args.lookback_days,
                )
                first_feat_imp_by_model[label] = feat_imp[:15]
            elif grp in {"second", "third"} and label in {"top800", "top300"}:
                save_dedicated_model_artifact(
                    out_root / f"{grp}_{label}_quality_buy",
                    model,
                    ds,
                    train_meta,
                    eval_out,
                    test_mask,
                    test_probs,
                    pool_label=label,
                    pool_top_n=pool_n,
                    lookback_days=args.lookback_days,
                )

        # Add zero-cost 50/50 probability blends
        for blend_name, other_key in (("blend_all_top800", "top800"), ("blend_all_top300", "top300")):
            b_probs = 0.5 * probs_store["all"] + 0.5 * probs_store[other_key]
            probs_store[blend_name] = b_probs
            eval_out = {}
            for ev_name, (ev_df, ev_mask, min_d) in eval_slices.items():
                eval_out[ev_name] = evaluate_predictions(ev_df, b_probs[ev_mask], min_daily_samples=min_d)
            grp_results["models"][blend_name] = {"train_meta": {"type": "50/50_blend"}, "eval": eval_out}
            t300 = eval_out["eval_top300"]
            t800 = eval_out["eval_top800"]
            tall = eval_out["eval_all"]
            print(
                f"[{grp.upper()} | {blend_name:13s}] 50/50 blend                                          | "
                f"Top300: AUC={t300['auc']:.4f} CS={t300['cs_auc']} T5%={t300['buckets']['top5']['hit_rate']:.1%}({t300['buckets']['top5']['avg_ret']:+.2%}) | "
                f"Top800: AUC={t800['auc']:.4f} CS={t800['cs_auc']} T5%={t800['buckets']['top5']['hit_rate']:.1%}({t800['buckets']['top5']['avg_ret']:+.2%}) | "
                f"All: AUC={tall['auc']:.4f}",
                flush=True,
            )

        model_ablation_summary[grp] = grp_results
        if grp == "first":
            first_oos_probs_by_model = probs_store
            first_oos_test_mask = test_mask

    # === Step 4: Q2 Bull Walk-Forward (strictly < 2026/03/26 train -> 2026/04/01~06/30 OOS) for first ===
    q2_wf_summary: Dict[str, Any] = {}
    q2_probs_by_model: Dict[str, np.ndarray] = {}
    q2_eval_mask: Optional[np.ndarray] = None

    if "first" in datasets:
        print("\n=== Step 4: Q2 牛市严格 Walk-Forward (< 2026/03/26 重训 -> 2026/04/01~06/30 OOS) ===", flush=True)
        ds1 = datasets["first"]
        q2_train_cutoff = "2026/03/26 00:00"
        q2_start = "2026/04/01 00:00"
        q2_end = "2026/06/30 15:00"
        # Include 2026/03/01 ~ 06/30 for rolling percentile warm-up, evaluate strictly on 04/01 ~ 06/30
        times = ds1.df["norm_open_time"].to_numpy()
        q2_train_mask = times < q2_train_cutoff
        q2_score_mask = (times >= q2_train_cutoff) & (times <= q2_end)
        q2_eval_mask = (times >= q2_start) & (times <= q2_end)

        df_q2_eval = ds1.df.iloc[np.flatnonzero(q2_eval_mask)]
        X_q2_score = ds1.X[q2_score_mask].astype(np.float64, copy=False)
        X_q2_eval = ds1.X[q2_eval_mask].astype(np.float64, copy=False)

        top300_q2 = df_q2_eval["liq_rank_t1"].to_numpy() <= 300.0
        top800_q2 = df_q2_eval["liq_rank_t1"].to_numpy() <= 800.0
        q2_slices = {
            "eval_top300": (df_q2_eval.iloc[np.flatnonzero(top300_q2)], top300_q2, 5),
            "eval_top800": (df_q2_eval.iloc[np.flatnonzero(top800_q2)], top800_q2, 8),
            "eval_all": (df_q2_eval, np.ones(len(df_q2_eval), dtype=bool), 10),
        }

        q2_score_probs: Dict[str, np.ndarray] = {}
        q2_eval_probs: Dict[str, np.ndarray] = {}
        for label, pool_n, leaf_ov in pool_variants:
            model, train_meta = train_pool_model(
                ds1,
                train_mask=q2_train_mask,
                test_start_time=q2_start,
                pool_top_n=pool_n,
                weight_mode="pnl_mag",
                random_state=42,
                min_samples_leaf_override=leaf_ov,
            )
            p_score = model.predict_proba(X_q2_score)[:, 1]
            p_eval = model.predict_proba(X_q2_eval)[:, 1]
            q2_score_probs[label] = p_score
            q2_eval_probs[label] = p_eval

            eval_out = {}
            for ev_name, (ev_df, ev_mask, min_d) in q2_slices.items():
                eval_out[ev_name] = evaluate_predictions(ev_df, p_eval[ev_mask], min_daily_samples=min_d)
            q2_wf_summary[label] = {"train_meta": train_meta, "eval": eval_out}
            t300 = eval_out["eval_top300"]
            t800 = eval_out["eval_top800"]
            print(
                f"[Q2-WF | {label:13s}] train={train_meta['train_samples']:6d} (leaf={train_meta['min_samples_leaf']:2d}, iter={train_meta['n_iter']:3d}) | "
                f"Top300: AUC={t300['auc']:.4f} CS={t300['cs_auc']} T5%={t300['buckets']['top5']['hit_rate']:.1%}({t300['buckets']['top5']['avg_ret']:+.2%}) | "
                f"Top800: AUC={t800['auc']:.4f} CS={t800['cs_auc']} T5%={t800['buckets']['top5']['hit_rate']:.1%}({t800['buckets']['top5']['avg_ret']:+.2%})",
                flush=True,
            )

        for blend_name, other_key in (("blend_all_top800", "top800"), ("blend_all_top300", "top300")):
            p_score = 0.5 * q2_score_probs["all"] + 0.5 * q2_score_probs[other_key]
            p_eval = 0.5 * q2_eval_probs["all"] + 0.5 * q2_eval_probs[other_key]
            q2_score_probs[blend_name] = p_score
            q2_eval_probs[blend_name] = p_eval
            eval_out = {}
            for ev_name, (ev_df, ev_mask, min_d) in q2_slices.items():
                eval_out[ev_name] = evaluate_predictions(ev_df, p_eval[ev_mask], min_daily_samples=min_d)
            q2_wf_summary[blend_name] = {"train_meta": {"type": "50/50_blend"}, "eval": eval_out}
            t300 = eval_out["eval_top300"]
            t800 = eval_out["eval_top800"]
            print(
                f"[Q2-WF | {blend_name:13s}] 50/50 blend                         | "
                f"Top300: AUC={t300['auc']:.4f} CS={t300['cs_auc']} T5%={t300['buckets']['top5']['hit_rate']:.1%}({t300['buckets']['top5']['avg_ret']:+.2%}) | "
                f"Top800: AUC={t800['auc']:.4f} CS={t800['cs_auc']} T5%={t800['buckets']['top5']['hit_rate']:.1%}({t800['buckets']['top5']['avg_ret']:+.2%})",
                flush=True,
            )
        q2_probs_by_model = q2_score_probs

    # === Step 5: Full A-Share T+1 Portfolio Backtest across ALL 3 Regimes ===
    portfolio_rows: List[Dict[str, Any]] = []
    if not args.skip_portfolio and "first" in datasets and first_oos_test_mask is not None:
        print("\n=== Step 5: A股 T+1 组合级实盘回测全周期消融（熊市 / 11月反弹 / Q2牛市） ===", flush=True)
        ds1 = datasets["first"]
        stab_csv = MODEL_ROOT / MODEL_DIRECTORIES[EQUITY_UNIVERSE][("first", "buy")] / "samples.csv"
        stab_df = pd.read_csv(stab_csv, dtype={"code": str}) if stab_csv.exists() else None
        if stab_df is not None:
            stab_df = stab_df[stab_df["score"].notna()].copy()

        # 5A: Main OOS windows (Bear 09/22~12/09 & Nov Rebound 11/02~11/30)
        df_oos_all = ds1.df.iloc[np.flatnonzero(first_oos_test_mask)]
        models_for_bt = ["all", "top800", "top300", "top300_leaf40", "blend_all_top800", "blend_all_top300"]
        oos_cands_by_model = {
            m_name: build_candidates_for_backtest(
                df_oos_all,
                first_oos_probs_by_model[m_name],
                group="first",
                stability_df=stab_df,
            )
            for m_name in models_for_bt
        }
        all_codes = sorted(ds1.df["code"].unique().tolist())

        t_bar = time.time()
        print("  加载 OOS 回测期 30M 行情 (2026-08-10 ~ 2026-12-12)...", flush=True)
        oos_bars = load_bars_from_db(all_codes, start_date="2026-08-10", end_date="2026-12-12", kl_type="30M")
        oos_bench = load_bars_from_db([DEFAULT_BENCHMARK_CODE], start_date="2026-08-01", end_date="2026-12-12", kl_type="30M").get(
            DEFAULT_BENCHMARK_CODE, []
        )
        print(f"  加载完成: codes={len(oos_bars)}, bench_bars={len(oos_bench)} ({time.time() - t_bar:.1f}s)", flush=True)

        pool_bt_cfgs = [
            ("Top300_Roll5%_Trail12", 300, "none"),
            ("Top300_Roll5%_Trail12_MA40", 300, "csi300_ma"),
            ("Top800_Roll5%_Trail12", 800, "none"),
            ("Top800_Roll5%_Trail12_MA40", 800, "csi300_ma"),
        ]
        oos_windows = [
            ("Bear_0922_1209", "2026/09/22 10:00", "2026/12/09 15:00"),
            ("Nov_Rebound_1102_1130", "2026/11/02 10:00", "2026/11/30 15:00"),
        ]
        oos_bt_rows = run_portfolio_ablation_windows(
            oos_cands_by_model,
            windows=oos_windows,
            pool_configs=pool_bt_cfgs,
            bars_by_code=oos_bars,
            benchmark_bars=oos_bench,
        )
        portfolio_rows.extend(oos_bt_rows)
        del oos_bars  # free RAM before loading Q2 bars

        # 5B: Q2 Bull WF windows (04/07~06/22 & 04/01~06/30)
        q2_train_cutoff = "2026/03/26 00:00"
        q2_end = "2026/06/30 15:00"
        times = ds1.df["norm_open_time"].to_numpy()
        q2_score_mask = (times >= q2_train_cutoff) & (times <= q2_end)
        df_q2_score = ds1.df.iloc[np.flatnonzero(q2_score_mask)]
        q2_cands_by_model = {
            m_name: build_candidates_for_backtest(
                df_q2_score,
                q2_probs_by_model[m_name],
                group="first",
                stability_df=None,
            )
            for m_name in models_for_bt
        }

        t_bar2 = time.time()
        print("  加载 Q2 WF 回测期 30M 行情 (2026-02-15 ~ 2026-07-10)...", flush=True)
        q2_bars = load_bars_from_db(all_codes, start_date="2026-02-15", end_date="2026-07-10", kl_type="30M")
        q2_bench = load_bars_from_db([DEFAULT_BENCHMARK_CODE], start_date="2026-02-15", end_date="2026-07-10", kl_type="30M").get(
            DEFAULT_BENCHMARK_CODE, []
        )
        print(f"  加载完成: codes={len(q2_bars)}, bench_bars={len(q2_bench)} ({time.time() - t_bar2:.1f}s)", flush=True)

        q2_windows = [
            ("Q2_Bull_0407_0622", "2026/04/07 10:00", "2026/06/22 15:00"),
            ("Q2_Full_0401_0630", "2026/04/01 10:00", "2026/06/30 15:00"),
        ]
        q2_bt_rows = run_portfolio_ablation_windows(
            q2_cands_by_model,
            windows=q2_windows,
            pool_configs=pool_bt_cfgs,
            bars_by_code=q2_bars,
            benchmark_bars=q2_bench,
        )
        portfolio_rows.extend(q2_bt_rows)

        print("\n=== 组合级回测汇总（Top300 / Top800 × 无门控 / MA40） ===", flush=True)
        for r in portfolio_rows:
            print(
                f"{r['window']:21s} | {r['portfolio_cfg']:26s} | {r['model']:16s} | "
                f"Ret={r['total_return']:+7.2%} Exc={r['excess_return']:+7.2%} "
                f"DD={r['max_drawdown']:+7.2%} Shp={r['sharpe_ratio']:5.2f} "
                f"Trd={r['trade_count']:3d} WR={r['win_rate']:5.1%} PF={str(r['profit_factor']):>5s} Exp={r['avg_exposure']:5.1%}",
                flush=True,
            )

    final_payload = {
        "lookback_days": args.lookback_days,
        "model_ablation": model_ablation_summary,
        "q2_wf_ablation": q2_wf_summary,
        "first_top15_features": first_feat_imp_by_model,
        "portfolio_ablation": portfolio_rows,
    }
    (out_root / "ablation_summary.json").write_text(
        json.dumps(final_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if portfolio_rows:
        pd.DataFrame(portfolio_rows).to_csv(out_root / "portfolio_ablation.csv", index=False)

    print(f"\n消融实验完成，结果已保存至: {out_root}", flush=True)


if __name__ == "__main__":
    main()
