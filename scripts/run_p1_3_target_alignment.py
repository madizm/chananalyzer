"""P1.3 Verification: Training Target vs Execution Rule Alignment & Timing/Selection Decoupling.

Answers Section 7.3(3) of `docs/bsp_ml_research_report.md` over the strictly non-overlapping
8-fold expanding monthly Walk-Forward (`2026-04-01 ~ 2026-12-09`, 170 trading days) using
the P0-fixed portfolio engine and 20-seed within-timestamp fixed-count rank permutation:

  1. Single-trade forward replay on 30M bars under BOTH rules (exact P0 T+1 Open->Intraday->Close):
     - `R_fix53`:   TP +5% / SL -3% / horizon 24 bars (no trailing stop)
     - `R_trail12`: TP +12% / SL -4% / trailing 3% (activate +3%) / horizon 40 bars
  2. Five controlled HGB variants (same hyperparameters, exact `exit_time < fold_start` purge):
     - `M1_orig_cls_tp53`:             Existing binary classifier on `R_fix53` win (`pnl_mag` weights)
     - `M2_aligned_cls_trail12`:       Aligned binary classifier on `R_trail12` net profit (`net_ret > 0`)
     - `M3_aligned_reg_netret_trail12`:Aligned regressor on clipped `R_trail12` net return
     - `M4_cs_excess_reg_trail12`:     Pure cross-sectional regressor on day-demeaned `R_trail12` net return
                                       (drops market-wide timing features `mkt_price_ice_ratio`, `mkt_price_hot_ratio`)
     - `M5_cs_excess_reg_fix53`:       Pure cross-sectional regressor on day-demeaned `R_fix53` net return
                                       (drops `mkt_price_ice_ratio`, `mkt_price_hot_ratio`)
  3. Evaluates:
     - Top300 OOS daily Spearman Rank IC, rolling 20D Top5% single-trade net return lift vs same-timestamp baseline
     - Portfolio backtests + 20-seed within-timestamp rank permutation under BOTH `next_open` and `eod_next_open`
       for BOTH `R_fix53` and `R_trail12` execution rules (`ind2_atr12` and `ind3_ma40`).
"""
from __future__ import annotations

import json
import math
import sys
import time
from bisect import bisect_right
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Common.ModelUniverse import EQUITY_UNIVERSE, QUALITY_MODEL_DIRECTORIES
from Debug.bsp_liquidity_pool import CausalLiquidityUniverse
from Debug.bsp_model_core import HGB_MODEL_PARAMS, compute_quality_sample_weights
from Debug.bsp_portfolio_backtest import (
    DEFAULT_BENCHMARK_CODE,
    DEFAULT_DB_PATH,
    BacktestConfig,
    Bar,
    SignalCandidate,
    _filter_candidates_by_rolling_percentile,
    _is_flat_limit_down,
    _is_flat_limit_up,
    _norm_bar_time,
    _norm_date,
    load_bars_from_db,
    load_industry_map_from_db,
    run_portfolio_backtest,
)
from scripts.run_liquidity_pool_ablation import _build_lightweight_samples, load_libsvm_matrix
from scripts.run_p1_verification import _block_bootstrap_single_nav, _run_within_timestamp_permutation

MODEL_ROOT = ROOT_DIR / "Debug" / "model_output"
OUT_DIR = MODEL_ROOT / "p1_3_target_alignment"
MARKET_TIMING_FEATURES = {"mkt_price_ice_ratio", "mkt_price_hot_ratio"}


def _simulate_single_trade_p0(
    bars: Sequence[Bar],
    entry_idx: int,
    *,
    take_profit: float,
    stop_loss: float,
    horizon_bars: int,
    trailing_stop: Optional[float] = None,
    trailing_activate: float = 0.03,
    slippage_bps: float = 5.0,
    fee_roundtrip: float = 0.00082,  # buy 0.016% + sell 0.066% (commission+stamp+transfer)
    limit_move_pct: float = 0.095,
) -> Tuple[float, str, bool]:
    """Simulate a single T+1 next-open trade with exact P0 Open->Intraday->Close phasing.

    Returns `(net_return, exit_time, valid)`.
    """
    if entry_idx >= len(bars):
        return float("nan"), "", False
    entry_bar = bars[entry_idx]
    if entry_bar.open <= 0 or _is_flat_limit_up(entry_bar, limit_move_pct):
        return float("nan"), "", False

    slip = slippage_bps / 10_000.0
    entry_price = float(entry_bar.open) * (1.0 + slip)
    entry_date = entry_bar.date
    tp_price = entry_price * (1.0 + take_profit)
    sl_price = entry_price * (1.0 - stop_loss)
    hwm = float(entry_bar.high)

    bars_held = 0
    for j in range(entry_idx + 1, len(bars)):
        b = bars[j]
        bars_held += 1
        t1_ok = b.date > entry_date
        limit_down = _is_flat_limit_down(b, limit_move_pct)
        exit_raw: Optional[float] = None

        if t1_ok and not limit_down:
            # Phase 1: Open gap exits
            if b.open <= sl_price:
                exit_raw = float(b.open)
            elif (
                trailing_stop is not None
                and hwm >= entry_price * (1.0 + trailing_activate)
                and b.open <= hwm * (1.0 - trailing_stop)
            ):
                exit_raw = float(b.open)
            elif b.open >= tp_price:
                exit_raw = float(b.open)
            else:
                # Phase 2: Intraday exits (SL strictly before TP)
                if b.low <= sl_price:
                    exit_raw = float(sl_price)
                elif (
                    trailing_stop is not None
                    and hwm >= entry_price * (1.0 + trailing_activate)
                    and b.low <= hwm * (1.0 - trailing_stop)
                ):
                    exit_raw = float(hwm * (1.0 - trailing_stop))
                elif b.high >= tp_price:
                    exit_raw = float(tp_price)
                else:
                    # Phase 3: Close timeout exit
                    if horizon_bars > 0 and bars_held >= horizon_bars:
                        exit_raw = float(b.close)

        if exit_raw is not None:
            fill_exit = max(exit_raw * (1.0 - slip), 1e-4)
            net_ret = (fill_exit / entry_price) - 1.0 - fee_roundtrip
            return float(net_ret), b.time, True

        if b.high > hwm:
            hwm = float(b.high)

    # Still open at end of DB -> mark at last bar close
    last_b = bars[-1]
    fill_exit = max(float(last_b.close) * (1.0 - slip), 1e-4)
    net_ret = (fill_exit / entry_price) - 1.0 - fee_roundtrip
    return float(net_ret), last_b.time, False


def _simulate_both_rules_for_dataset(
    df: pd.DataFrame,
    bars_by_code: Dict[str, List[Bar]],
) -> pd.DataFrame:
    """Attach exact P0 forward single-trade net returns & exit times for R_fix53 and R_trail12."""
    t0 = time.time()
    n = len(df)
    ret_fix53 = np.full(n, np.nan, dtype=np.float64)
    exit_fix53 = [""] * n
    ret_trail12 = np.full(n, np.nan, dtype=np.float64)
    exit_trail12 = [""] * n

    bar_times_by_code = {c: [b.time for b in blist] for c, blist in bars_by_code.items()}
    codes_arr = df["code"].tolist()
    dec_arr = df["norm_decision_time"].tolist()

    valid_fix = 0
    valid_tr = 0
    for i in range(n):
        code = codes_arr[i]
        bars = bars_by_code.get(code)
        if not bars:
            continue
        times = bar_times_by_code[code]
        # Next bar strictly AFTER decision_time
        entry_idx = bisect_right(times, dec_arr[i])
        if entry_idx >= len(bars):
            continue

        r1, et1, ok1 = _simulate_single_trade_p0(
            bars,
            entry_idx,
            take_profit=0.05,
            stop_loss=0.03,
            horizon_bars=24,
            trailing_stop=None,
        )
        if ok1 and math.isfinite(r1):
            ret_fix53[i] = r1
            exit_fix53[i] = et1
            valid_fix += 1

        r2, et2, ok2 = _simulate_single_trade_p0(
            bars,
            entry_idx,
            take_profit=0.12,
            stop_loss=0.04,
            horizon_bars=40,
            trailing_stop=0.03,
            trailing_activate=0.03,
        )
        if ok2 and math.isfinite(r2):
            ret_trail12[i] = r2
            exit_trail12[i] = et2
            valid_tr += 1

    df["ret_fix53"] = ret_fix53
    df["exit_fix53"] = exit_fix53
    df["ret_trail12"] = ret_trail12
    df["exit_trail12"] = exit_trail12

    # Cross-sectional excess net returns (demeaned per trading date across all A-share 1st-BSP signals)
    df["cs_excess_fix53"] = df["ret_fix53"] - df.groupby("decision_date")["ret_fix53"].transform("mean")
    df["cs_excess_trail12"] = df["ret_trail12"] - df.groupby("decision_date")["ret_trail12"].transform("mean")

    print(
        f"单笔交易前向仿真完成: valid_fix53={valid_fix}/{n} (mean={np.nanmean(ret_fix53):+.3%}), "
        f"valid_trail12={valid_tr}/{n} (mean={np.nanmean(ret_trail12):+.3%}) ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return df


def _make_hgb_classifier() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=int(HGB_MODEL_PARAMS["max_iter"]),
        learning_rate=float(HGB_MODEL_PARAMS["learning_rate"]),
        max_leaf_nodes=int(HGB_MODEL_PARAMS["max_leaf_nodes"]),
        min_samples_leaf=int(HGB_MODEL_PARAMS["min_samples_leaf"]),
        l2_regularization=float(HGB_MODEL_PARAMS["l2_regularization"]),
        max_features=float(HGB_MODEL_PARAMS["max_features"]),
        early_stopping=bool(HGB_MODEL_PARAMS["early_stopping"]),
        validation_fraction=float(HGB_MODEL_PARAMS["validation_fraction"]),
        n_iter_no_change=int(HGB_MODEL_PARAMS["n_iter_no_change"]),
        random_state=42,
    )


def _make_hgb_regressor() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=int(HGB_MODEL_PARAMS["max_iter"]),
        learning_rate=float(HGB_MODEL_PARAMS["learning_rate"]),
        max_leaf_nodes=int(HGB_MODEL_PARAMS["max_leaf_nodes"]),
        min_samples_leaf=int(HGB_MODEL_PARAMS["min_samples_leaf"]),
        l2_regularization=float(HGB_MODEL_PARAMS["l2_regularization"]),
        max_features=float(HGB_MODEL_PARAMS["max_features"]),
        early_stopping=bool(HGB_MODEL_PARAMS["early_stopping"]),
        validation_fraction=float(HGB_MODEL_PARAMS["validation_fraction"]),
        n_iter_no_change=int(HGB_MODEL_PARAMS["n_iter_no_change"]),
        random_state=42,
    )


def _evaluate_top300_single_trade_lift(
    df_top300: pd.DataFrame,
    score_col: str,
    ret_col: str,
    *,
    top_pct: float = 0.05,
) -> Dict[str, Any]:
    """Compute daily Spearman Rank IC and rolling 20D Top5% net-return lift vs same-timestamp baseline."""
    work = df_top300[df_top300[score_col].notna() & df_top300[ret_col].notna()].copy()
    if work.empty:
        return {}
    work["ts_base_ret"] = work.groupby("norm_decision_time")[ret_col].transform("mean")
    work["ts_base_win"] = work.groupby("norm_decision_time")[ret_col].transform(lambda s: (s > 0).mean())

    # Daily cross-sectional Spearman rank IC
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
    sel = work[[(str(c), str(t)) in kept_keys for c, t in zip(work["code"], work["norm_decision_time"])]]

    sel_ret = float(sel[ret_col].mean()) if len(sel) > 0 else float("nan")
    base_ret = float(sel["ts_base_ret"].mean()) if len(sel) > 0 else float("nan")
    sel_win = float((sel[ret_col] > 0).mean()) if len(sel) > 0 else float("nan")
    base_win = float(sel["ts_base_win"].mean()) if len(sel) > 0 else float("nan")

    return {
        "n_pool": int(len(work)),
        "daily_ic_mean": round(float(np.mean(ics)), 4) if ics else None,
        "daily_ic_ir": round(float(np.mean(ics) / max(np.std(ics, ddof=1), 1e-9)), 3) if len(ics) > 1 else None,
        "roll_top5_n": int(len(sel)),
        "roll_top5_days": int(sel["decision_date"].nunique()) if len(sel) > 0 else 0,
        "top5_net_ret_bps": round(sel_ret * 10_000.0, 1) if math.isfinite(sel_ret) else None,
        "same_ts_base_ret_bps": round(base_ret * 10_000.0, 1) if math.isfinite(base_ret) else None,
        "ret_lift_bps": round((sel_ret - base_ret) * 10_000.0, 1) if (math.isfinite(sel_ret) and math.isfinite(base_ret)) else None,
        "top5_win_rate": round(sel_win, 4) if math.isfinite(sel_win) else None,
        "same_ts_base_win": round(base_win, 4) if math.isfinite(base_win) else None,
        "win_lift_pp": round((sel_win - base_win) * 100.0, 2) if (math.isfinite(sel_win) and math.isfinite(base_win)) else None,
    }


def _build_rule_cfg(
    *,
    rule: str,  # "fix53" | "trail12"
    risk_style: str,  # "ind2_atr12" | "ind3_ma40"
    exec_mode: str,
    start_time: str,
    end_time: str,
) -> BacktestConfig:
    if rule == "fix53":
        exit_kw = dict(take_profit=0.05, stop_loss=0.03, trailing_stop=None, trailing_activate=0.02, horizon_bars=24)
    else:
        exit_kw = dict(take_profit=0.12, stop_loss=0.04, trailing_stop=0.03, trailing_activate=0.03, horizon_bars=40)

    if risk_style == "ind2_atr12":
        risk_kw = dict(
            regime_mode="none",
            max_positions_per_industry=2,
            max_industry_weight=0.20,
            position_sizing_mode="atr_inverse",
            atr_period=14,
            atr_ref_pct=0.018,
            atr_min_position_pct=0.04,
            atr_max_position_pct=0.12,
        )
    else:
        risk_kw = dict(
            regime_mode="csi300_ma",
            regime_ma_bars=40,
            max_positions_per_industry=3,
            position_sizing_mode="equal",
        )

    return BacktestConfig(
        initial_capital=1_000_000.0,
        exec_mode=exec_mode,
        max_positions=10,
        allowed_groups=("first",),
        quality_top_pct=0.05,
        percentile_lookback_days=20,
        percentile_min_history=30,
        liquidity_top_n=300,
        liquidity_lookback_days=20,
        enforce_t1=True,
        rank_by="quality",
        start_time=start_time,
        end_time=end_time,
        **exit_kw,
        **risk_kw,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    dir_name = QUALITY_MODEL_DIRECTORIES[EQUITY_UNIVERSE][("first", "buy")]
    model_dir = MODEL_ROOT / dir_name
    meta: Dict[str, int] = json.loads((model_dir / "feature.meta.json").read_text(encoding="utf-8"))
    prod_metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    run_config = prod_metrics.get("run_config", {})

    df = pd.read_csv(model_dir / "samples.csv", dtype={"code": str})
    df["norm_open_time"] = df["open_time"].map(_norm_bar_time)
    df["norm_decision_time"] = df["decision_time"].map(_norm_bar_time)
    df["decision_date"] = df["norm_decision_time"].map(_norm_date)

    print(f"[P1.3] 加载特征矩阵: rows={len(df)}, features={len(meta)}...", flush=True)
    X_full = load_libsvm_matrix(model_dir / "samples.libsvm", len(df), len(meta))
    cs_cols = [idx for name, idx in sorted(meta.items(), key=lambda kv: kv[1]) if name not in MARKET_TIMING_FEATURES]
    X_cs = X_full[:, cs_cols]
    print(f"  全量特征={X_full.shape[1]}, 去大盘择时纯截面特征={X_cs.shape[1]} (剔除 {sorted(MARKET_TIMING_FEATURES)})", flush=True)

    all_codes = sorted(df["code"].unique().tolist())
    print(f"[P1.3] 加载全A 30M 行情 (codes={len(all_codes)}, 2026-01-01 ~ 2026-12-12)...", flush=True)
    bars_by_code = load_bars_from_db(all_codes, start_date="2026-01-01", end_date="2026-12-12", kl_type="30M")
    bench_bars = load_bars_from_db([DEFAULT_BENCHMARK_CODE], start_date="2026-01-01", end_date="2026-12-12", kl_type="30M").get(
        DEFAULT_BENCHMARK_CODE, []
    )
    industry_map = load_industry_map_from_db(DEFAULT_DB_PATH)

    # Simulate exact P0 single-trade net returns & exit times for BOTH rules
    df = _simulate_both_rules_for_dataset(df, bars_by_code)

    # Causal T-1 20D liquidity rank
    distinct_dates = sorted(df["decision_date"].unique().tolist())
    liq_uni = CausalLiquidityUniverse.from_db(distinct_dates, db_path=DEFAULT_DB_PATH, lookback_days=20)
    liq_ranks = np.array(
        [liq_uni.rank_of(c, d) or 999_999 for c, d in zip(df["code"].tolist(), df["decision_date"].tolist())],
        dtype=np.int32,
    )
    df["liq_rank_t1"] = liq_ranks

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

    model_names = (
        "M1_orig_cls_tp53",
        "M2_aligned_cls_trail12",
        "M3_aligned_reg_netret_trail12",
        "M4_cs_excess_reg_trail12",
        "M5_cs_excess_reg_fix53",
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

    print("\n" + "=" * 72, flush=True)
    print("P1.3 8折不重叠月度 Walk-Forward 训练 (5种目标对照, 严格按实际出场时间清除)", flush=True)
    print("=" * 72, flush=True)

    for fold_name, f_start, f_end in monthly_folds:
        tf = time.time()
        test_mask = (dec_t >= f_start) & (dec_t <= f_end)
        wf_fold_label[test_mask] = fold_name

        # Exact label-end-time purge per rule!
        tr_fix_mask = (exit_fix != "") & (exit_fix < f_start) & np.isfinite(r_fix)
        tr_tr_mask = (exit_tr != "") & (exit_tr < f_start) & np.isfinite(r_tr)

        # M1: Original binary classifier on TP5/SL3/24bar (using pnl_mag weights)
        df_m1 = df[tr_fix_mask].copy()
        df_m1["realized_return"] = r_fix[tr_fix_mask]
        df_m1["r_multiple"] = r_fix[tr_fix_mask] / 0.03
        w_m1 = compute_quality_sample_weights(_build_lightweight_samples(df_m1, stop_loss=0.03), mode="pnl_mag")
        m1 = _make_hgb_classifier()
        m1.fit(X_full[tr_fix_mask], y_orig[tr_fix_mask], sample_weight=w_m1)
        preds["M1_orig_cls_tp53"][test_mask] = m1.predict_proba(X_full[test_mask])[:, 1]

        # M2: Aligned binary classifier on R_trail12 (net_return > 0)
        y_m2 = (r_tr[tr_tr_mask] > 0.0).astype(np.int32)
        m2 = _make_hgb_classifier()
        m2.fit(X_full[tr_tr_mask], y_m2)
        preds["M2_aligned_cls_trail12"][test_mask] = m2.predict_proba(X_full[test_mask])[:, 1]

        # M3: Aligned regressor on clipped net_return_trail12
        y_m3 = np.clip(r_tr[tr_tr_mask], -0.10, 0.15)
        m3 = _make_hgb_regressor()
        m3.fit(X_full[tr_tr_mask], y_m3)
        preds["M3_aligned_reg_netret_trail12"][test_mask] = m3.predict(X_full[test_mask])

        # M4: Pure cross-sectional regressor on day-demeaned R_trail12 net return (NO mkt_price_* features)
        tr_cs_tr = tr_tr_mask & np.isfinite(cs_tr)
        y_m4 = np.clip(cs_tr[tr_cs_tr], -0.10, 0.15)
        m4 = _make_hgb_regressor()
        m4.fit(X_cs[tr_cs_tr], y_m4)
        preds["M4_cs_excess_reg_trail12"][test_mask] = m4.predict(X_cs[test_mask])

        # M5: Pure cross-sectional regressor on day-demeaned R_fix53 net return (NO mkt_price_* features)
        tr_cs_fix = tr_fix_mask & np.isfinite(cs_fix)
        y_m5 = np.clip(cs_fix[tr_cs_fix], -0.08, 0.08)
        m5 = _make_hgb_regressor()
        m5.fit(X_cs[tr_cs_fix], y_m5)
        preds["M5_cs_excess_reg_fix53"][test_mask] = m5.predict(X_cs[test_mask])

        print(
            f"  [Fold {fold_name:<10}] tr_fix={int(tr_fix_mask.sum()):6d} tr_tr={int(tr_tr_mask.sum()):6d} "
            f"test={int(test_mask.sum()):5d} ({time.time() - tf:.1f}s)",
            flush=True,
        )

    # =========================================================================
    # Diagnostics 1: Top300 OOS Single-Trade Daily Rank IC & Net-Return Lift
    # =========================================================================
    wf_top300 = df[(wf_fold_label != "") & (liq_ranks <= 300)].copy()
    for m in model_names:
        wf_top300[m] = preds[m][(wf_fold_label != "") & (liq_ranks <= 300)]

    print("\n" + "=" * 72, flush=True)
    print("Diagnostics 1: 8个月拼接 Top300 OOS 单笔净收益 Rank IC 与同时刻 Top5% 增量", flush=True)
    print("=" * 72, flush=True)

    diag_rows: List[Dict[str, Any]] = []
    for m in model_names:
        for rule_tag, ret_col in (("R_fix53", "ret_fix53"), ("R_trail12", "ret_trail12")):
            d = _evaluate_top300_single_trade_lift(wf_top300, m, ret_col)
            row = {"model": m, "eval_rule": rule_tag, **d}
            diag_rows.append(row)
            print(
                f"  [{m:<29} | {rule_tag:<9}] IC={d.get('daily_ic_mean'):+.4f} (IR={d.get('daily_ic_ir'):+.2f}) | "
                f"Top5% net={d.get('top5_net_ret_bps'):+.1f}bp vs base={d.get('same_ts_base_ret_bps'):+.1f}bp "
                f"(lift={d.get('ret_lift_bps'):+.1f}bp, win_lift={d.get('win_lift_pp'):+.2f}pp, n={d.get('roll_top5_n')})",
                flush=True,
            )
    pd.DataFrame(diag_rows).to_csv(OUT_DIR / "p1_3_single_trade_diagnostics.csv", index=False)

    # =========================================================================
    # Diagnostics 2: Portfolio Backtest + 20-Seed Within-Timestamp Permutation
    # =========================================================================
    wf_mask = (wf_fold_label != "") & (liq_ranks <= 300)
    wf_sub = df[wf_mask].copy()
    for m in model_names:
        wf_sub[m] = preds[m][wf_mask]

    # Build SignalCandidates per model (already restricted to Top300+pool; pass all bars for liquidity filter)
    cands_by_model: Dict[str, List[SignalCandidate]] = {m: [] for m in model_names}
    for r in wf_sub.itertuples(index=False):
        t_n = str(r.norm_decision_time)
        d_n = str(r.decision_date)
        ep = float(r.entry_price)
        code = str(r.code)
        for m in model_names:
            sc = float(getattr(r, m))
            if not math.isfinite(sc):
                continue
            cands_by_model[m].append(
                SignalCandidate(
                    code=code,
                    group="first",
                    signal_side="buy",
                    signal_time=t_n,
                    signal_date=d_n,
                    entry_price=ep,
                    stability_prob=1.0,
                    quality_prob=sc,
                    composite_score=sc,
                )
            )

    # Subset bars_by_code to Top300 codes (wf_sub is already causally filtered to T-1 Top300!)
    # Passing liquidity_top_n=None in cfg avoids redundant re-ranking of 5,300 stocks (exact causal Top300 already applied).
    top300_codes = set(wf_sub["code"].unique().tolist())
    bars_top300 = {c: blist for c, blist in bars_by_code.items() if c in top300_codes}

    wf_start = "2026/04/01 10:00"
    wf_end = "2026/12/09 15:00"

    # Focused experiment matrix: matched & cross-matched combinations
    experiments: List[Tuple[str, str, str, str]] = [
        # (rule, risk_style, exec_mode, model)
        # Rule A: R_fix53 (TP5/SL3/24bar) — test original M1 vs pure cross-sectional M5
        ("fix53", "ind2_atr12", "next_open", "M1_orig_cls_tp53"),
        ("fix53", "ind2_atr12", "next_open", "M5_cs_excess_reg_fix53"),
        ("fix53", "ind3_ma40", "next_open", "M1_orig_cls_tp53"),
        ("fix53", "ind3_ma40", "next_open", "M5_cs_excess_reg_fix53"),
        ("fix53", "ind3_ma40", "eod_next_open", "M1_orig_cls_tp53"),
        ("fix53", "ind3_ma40", "eod_next_open", "M5_cs_excess_reg_fix53"),
        # Rule B: R_trail12 (TP12/SL4/trail3/40bar) — compare M1 vs M2 vs M3 vs M4
        ("trail12", "ind2_atr12", "next_open", "M1_orig_cls_tp53"),
        ("trail12", "ind2_atr12", "next_open", "M2_aligned_cls_trail12"),
        ("trail12", "ind2_atr12", "next_open", "M3_aligned_reg_netret_trail12"),
        ("trail12", "ind2_atr12", "next_open", "M4_cs_excess_reg_trail12"),
        ("trail12", "ind3_ma40", "next_open", "M1_orig_cls_tp53"),
        ("trail12", "ind3_ma40", "next_open", "M2_aligned_cls_trail12"),
        ("trail12", "ind3_ma40", "next_open", "M3_aligned_reg_netret_trail12"),
        ("trail12", "ind3_ma40", "next_open", "M4_cs_excess_reg_trail12"),
        ("trail12", "ind2_atr12", "eod_next_open", "M1_orig_cls_tp53"),
        ("trail12", "ind2_atr12", "eod_next_open", "M3_aligned_reg_netret_trail12"),
        ("trail12", "ind2_atr12", "eod_next_open", "M4_cs_excess_reg_trail12"),
        ("trail12", "ind3_ma40", "eod_next_open", "M1_orig_cls_tp53"),
        ("trail12", "ind3_ma40", "eod_next_open", "M2_aligned_cls_trail12"),
        ("trail12", "ind3_ma40", "eod_next_open", "M3_aligned_reg_netret_trail12"),
        ("trail12", "ind3_ma40", "eod_next_open", "M4_cs_excess_reg_trail12"),
    ]

    print("\n" + "=" * 72, flush=True)
    print("Diagnostics 2: 8个月拼接 WF 组合回测 + 20种子同时刻随机置换消融 (Top300)", flush=True)
    print("=" * 72, flush=True)

    bt_perm_rows: List[Dict[str, Any]] = []
    for rule, risk_style, exec_mode, m_name in experiments:
        cfg = _build_rule_cfg(
            rule=rule,
            risk_style=risk_style,
            exec_mode=exec_mode,
            start_time=wf_start,
            end_time=wf_end,
        )
        # Candidates in `cands_by_model` are ALREADY strictly filtered to causal T-1 20D Top300
        cfg.liquidity_top_n = None

        ml_res = run_portfolio_backtest(
            cands_by_model[m_name],
            bars_top300,
            cfg,
            benchmark_bars=bench_bars,
            industry_by_code=industry_map,
        )
        boot = _block_bootstrap_single_nav(ml_res.daily_nav)
        perm = _run_within_timestamp_permutation(
            candidates=cands_by_model[m_name],
            cfg=cfg,
            bars_by_code=bars_top300,
            bench_bars=bench_bars,
            industry_map=industry_map,
            n_seeds=20,
        )
        row = {
            "rule": rule,
            "risk_style": risk_style,
            "exec_mode": exec_mode,
            "model": m_name,
            "ml_return": perm["ml_return"],
            "ml_mdd": perm["ml_mdd"],
            "ml_sharpe": perm["ml_sharpe"],
            "ml_win_rate": ml_res.metrics["win_rate"],
            "ml_pf": ml_res.metrics["profit_factor"],
            "ml_trades": perm["ml_trades"],
            "ml_exposure": perm["ml_exposure"],
            "ret_ci95_low": boot.get("ret_ci95_low"),
            "ret_ci95_high": boot.get("ret_ci95_high"),
            "perm_mean_return": perm["perm_mean_return"],
            "perm_std_return": perm["perm_std_return"],
            "perm_mean_exposure": perm["perm_mean_exposure"],
            "alpha_net_return": perm["alpha_net_return"],
            "perm_p_value": perm["perm_p_value"],
        }
        bt_perm_rows.append(row)
        print(
            f"  [{rule:<7} | {risk_style:<10} | {exec_mode:<13} | {m_name:<29}] "
            f"ML={row['ml_return']:+.2%} (mdd={row['ml_mdd']:+.1%}, exp={row['ml_exposure']:.1%}) vs "
            f"Perm={row['perm_mean_return']:+.2%}±{row['perm_std_return']:.2%} | "
            f"Alpha={row['alpha_net_return']:+.2%} p={row['perm_p_value']:.3f}",
            flush=True,
        )

    pd.DataFrame(bt_perm_rows).to_csv(OUT_DIR / "p1_3_portfolio_permutation.csv", index=False)
    (OUT_DIR / "p1_3_summary.json").write_text(
        json.dumps(
            {
                "wf_window": [wf_start, wf_end],
                "elapsed_sec": round(time.time() - t0, 1),
                "single_trade_diagnostics": diag_rows,
                "portfolio_permutation": bt_perm_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nP1.3 目标对齐验证全部完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
