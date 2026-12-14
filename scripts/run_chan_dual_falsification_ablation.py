"""9-Year (`WEEK × DAY`) + 2026 (`DAY × 60M`) Buy-Point Falsification Hard-Stop Ablation.

Tests the user's exact completed Chan Theory loop:
  - Buy 1 (B1): Big level UP (`wk_bi_dir > 0`) + Sub level Bottom Divergence (`>= 0.35`)
  - Buy 2 (B2): Big level Bottom Divergence (`>= 0.30`) + Sub level Bottom Divergence (`>= 0.35`)
  - Take Profit: Top Divergence (`ExitDayTop` / `ExitWkTop` / `ExitStaged50`)
  - Hard Stop (Buy-Point Falsification / 买点被证伪强制止损):
      * S0: No stop (baseline)
      * S1: Exact break of entry structural bottom low (`close < entry_struct_low`)
      * S2: Buffered break of entry structural bottom low (`close < entry_struct_low * 0.97`)
      * S3: Buffered structural low OR B1 weekly bi flips down (`wk_bi_dir < 0`)
      * S4: 2.0x ATR20 volatility stop
      * S5: 60-day time stop (kills sideways dead money)
      * S6: Structural low (-3%) + 60-day time stop combined
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from Debug.chan_dual_level_div import (
    DualBar,
    DualDivConfig,
    aggregate_30m_to_60m_bars,
    run_dual_level_portfolio_rotation,
    run_dual_level_single_asset_backtest,
)
from Debug.chan_macro_structure import compute_causal_weekly_and_dayseg_signals
from Debug.chan_risk_control import (
    paired_block_bootstrap_risk_test,
    run_5tranche_chan_risk_backtest,
)
from Debug.chan_t0_intraday import (
    compute_causal_intraday_chan_signals,
    load_intraday_bars_by_codes,
)
from Debug.cross_asset_allocation import load_etf_daily_bars_by_codes
from Debug.etf_rotation import (
    CURATED_SECTOR_POOL,
    DailyBar,
    build_score_matrix,
    compute_sma,
    load_tracked_index_daily_bars,
)

OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "chan_dual_level_div"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MACRO_ETFS: Tuple[Tuple[str, str, bool], ...] = (
    ("518880.SH", "Gold", False),
    ("513500.SH", "US_SP500", False),
    ("513100.SH", "US_Nasdaq", False),
    ("159920.SZ", "HK_HSI", False),
    ("510300.SH", "CN_CSI300", True),
)
SAFE_CODE = "511260.SH"


def _compute_causal_atr20(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, win: int = 20) -> np.ndarray:
    n = len(closes)
    tr = np.zeros(n, dtype=np.float64)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
    atr = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - win + 1)
        atr[i] = float(np.mean(tr[lo : i + 1]))
    return atr


def _build_week_day_bars_with_stops(
    bl: Sequence[DailyBar],
    sigs: Dict[str, Dict[str, float]],
    start_date: str = "2018-03-15",
    low_lookback: int = 10,
) -> List[DualBar]:
    hi = np.array([b.high for b in bl], dtype=np.float64)
    lo = np.array([b.low for b in bl], dtype=np.float64)
    cl = np.array([b.close for b in bl], dtype=np.float64)
    ma60 = compute_sma(cl, 60)
    atr20 = _compute_causal_atr20(hi, lo, cl, 20)

    out: List[DualBar] = []
    for i, b in enumerate(bl):
        if b.date < start_date:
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
            )
        )
    return out


def _build_day_60m_bars_with_stops(
    bars_60m: Sequence[Any],
    sigs_60m: Dict[str, Dict[str, float]],
    day_bars: Sequence[DailyBar],
    day_sigs: Dict[str, Dict[str, float]],
    low_lookback: int = 10,
) -> List[DualBar]:
    cl_d = np.array([b.close for b in day_bars], dtype=np.float64)
    ma60_d = compute_sma(cl_d, 60)
    day_ma_ok = {day_bars[i].date: bool(math.isfinite(ma60_d[i]) and day_bars[i].close > ma60_d[i]) for i in range(len(day_bars))}
    all_d = sorted(b.date for b in day_bars)
    prev_day = {all_d[i]: all_d[i - 1] for i in range(1, len(all_d))}

    hi = np.array([b.high for b in bars_60m], dtype=np.float64)
    lo = np.array([b.low for b in bars_60m], dtype=np.float64)
    cl = np.array([b.close for b in bars_60m], dtype=np.float64)
    atr20 = _compute_causal_atr20(hi, lo, cl, 20)

    out: List[DualBar] = []
    for i, b in enumerate(bars_60m):
        pd_ = prev_day.get(b.date)
        ds = day_sigs.get(pd_, {}) if pd_ else {}
        isig = sigs_60m.get(b.ts, {})
        s_low = float(np.min(lo[max(0, i - low_lookback + 1) : i + 1]))
        out.append(
            DualBar(
                ts=b.ts,
                date=b.date,
                open=float(b.open),
                high=float(b.high),
                low=float(b.low),
                close=float(b.close),
                big_bi_dir=float(ds.get("day_bi_dir", 0.0)),
                big_above_ma=bool(day_ma_ok.get(pd_, False)) if pd_ else False,
                big_bot_div=float(ds.get("day_bot_div_deg", 0.0)),
                big_top_div=float(ds.get("day_top_div_deg", 0.0)),
                sub_bot_div=float(isig.get("intra_bot_div_deg", 0.0)),
                sub_top_div=float(isig.get("intra_top_div_deg", 0.0)),
                struct_low=s_low,
                atr20=float(atr20[i]),
            )
        )
    return out


def _eval_ew_fast(
    sector_bars: Dict[str, List[DualBar]],
    specs: Sequence[Tuple[str, DualDivConfig]],
    safe_map: Optional[Dict[str, float]],
    safe_lbl: str,
    start_idx: int,
    bars_per_day: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for name, cfg in specs:
        res_list = [
            run_dual_level_single_asset_backtest(
                bl, cfg, safe_close_by_ts=safe_map, start_idx=start_idx, bars_per_day=bars_per_day, compute_bootstrap=False
            )
            for bl in sector_bars.values()
        ]
        res_list = [r for r in res_list if "error" not in r]
        common_d = sorted(set.intersection(*(set(r["dates"]) for r in res_list)))
        nav_maps = [dict(zip(r["dates"], r["daily_nav"])) for r in res_list]
        ew_nav = np.array([np.mean([m[d] / m[common_d[0]] for m in nav_maps]) for d in common_d], dtype=np.float64)
        ew_rets = np.diff(ew_nav) / ew_nav[:-1]

        st_list = []
        for r in res_list:
            dm = {d: i for i, d in enumerate(r["dates"])}
            sn = np.concatenate([[1.0], np.cumprod(1.0 + r["static_daily_returns"])])
            st_list.append(np.array([sn[dm[d]] / sn[dm[common_d[0]]] for d in common_d], dtype=np.float64))
        st_nav = np.mean(st_list, axis=0)
        st_rets = np.diff(st_nav) / st_nav[:-1]

        yrs = len(common_d) / 252.0
        ann = float(ew_nav[-1] ** (1.0 / yrs) - 1.0)
        mdd = float(np.min(ew_nav / np.maximum.accumulate(ew_nav) - 1.0))
        sh = float((np.mean(ew_rets) / max(np.std(ew_rets, ddof=1), 1e-12)) * math.sqrt(252.0))
        st_ann = float(st_nav[-1] ** (1.0 / yrs) - 1.0)
        st_sh = float((np.mean(st_rets) / max(np.std(st_rets, ddof=1), 1e-12)) * math.sqrt(252.0))
        bt = paired_block_bootstrap_risk_test(ew_rets, st_rets, block_size=5, n_boot=1000)

        mid = len(ew_rets) // 2
        h1_sh = float((np.mean(ew_rets[:mid]) / max(np.std(ew_rets[:mid], ddof=1), 1e-12)) * math.sqrt(252.0))
        h2_sh = float((np.mean(ew_rets[mid:]) / max(np.std(ew_rets[mid:], ddof=1), 1e-12)) * math.sqrt(252.0))

        all_tr = [t for r in res_list for t in r["trades"]]
        wins = [t["net_return"] for t in all_tr if t["net_return"] > 0]
        losses = [abs(t["net_return"]) for t in all_tr if t["net_return"] <= 0]
        wr = len(wins) / float(len(all_tr)) if all_tr else 0.0
        pf = (float(np.mean(wins)) / max(float(np.mean(losses)), 1e-8)) if (wins and losses) else 0.0
        avg_hold = float(np.mean([t["hold_days"] for t in all_tr])) if all_tr else 0.0
        stop_cnt = sum(r["n_stops"] for r in res_list)
        avg_exp = float(np.mean([r["avg_exposure"] for r in res_list]))

        row = {
            "idle_mode": safe_lbl,
            "strategy": name,
            "ann_return": round(ann, 5),
            "max_drawdown": round(mdd, 5),
            "sharpe": round(sh, 3),
            "calmar": round(ann / max(abs(mdd), 1e-6), 3),
            "avg_exposure": round(avg_exp, 4),
            "total_trades": len(all_tr),
            "n_stops": stop_cnt,
            "win_rate": round(wr, 4),
            "payoff_ratio": round(pf, 2),
            "avg_hold_days": round(avg_hold, 1),
            "h1_sharpe": round(h1_sh, 3),
            "h2_sharpe": round(h2_sh, 3),
            "static_ann": round(st_ann, 5),
            "static_sharpe": round(st_sh, 3),
            "diff_ann_vs_static": round(ann - st_ann, 5),
            "diff_sh_vs_static": round(sh - st_sh, 3),
            "p_sh_gt_static": bt.get("prob_beat_sharpe"),
        }
        rows.append(row)
        print(
            f"  [{name:<33}] ann={ann:+6.2%} mdd={mdd:+6.2%} sh={sh:+.3f} exp={avg_exp:4.0%} "
            f"tr={len(all_tr):3d}(st={stop_cnt:3d}) WR={wr:4.0%} PF={pf:4.2f}x hold={avg_hold:5.1f}d "
            f"H1/H2={h1_sh:+.2f}/{h2_sh:+.2f} | vsStatic(ΔAnn={ann-st_ann:+5.2%}, ΔSh={sh-st_sh:+.3f}, P={bt['prob_beat_sharpe']:.1%})",
            flush=True,
        )
    return rows


def main() -> None:
    t0 = time.time()
    print("=" * 112, flush=True)
    print("买点被证伪强制止损消融实证 (周×日 9年全周期 + 日×60M 2026) — 单品种等权 & Top3轮动 & 与MultiMom双擎融合", flush=True)
    print("=" * 112, flush=True)

    all_idx, _ = load_tracked_index_daily_bars(codes=None, db_path=DEFAULT_DB_PATH)
    cur_sec_day = {c: all_idx[c] for c in CURATED_SECTOR_POOL if c in all_idx}
    bench = all_idx["000300.SH"]
    macro_codes = [c for c, _, _ in MACRO_ETFS] + [SAFE_CODE]
    macro_day = load_etf_daily_bars_by_codes(macro_codes, db_path=DEFAULT_DB_PATH)
    bond_day_map = {b.date: float(b.close) for b in macro_day[SAFE_CODE]}

    sec_day_sigs = {c: compute_causal_weekly_and_dayseg_signals(bl) for c, bl in cur_sec_day.items()}
    macro_day_sigs = {c: compute_causal_weekly_and_dayseg_signals(macro_day[c]) for c, _, _ in MACRO_ETFS}
    sec_wd = {c: _build_week_day_bars_with_stops(bl, sec_day_sigs[c]) for c, bl in cur_sec_day.items()}
    macro_wd = {c: _build_week_day_bars_with_stops(macro_day[c], macro_day_sigs[c]) for c, _, _ in MACRO_ETFS}
    print(f"完成 31 标的 9年因果缠论 + 结构止损位预计算 ({time.time() - t0:.1f}s)", flush=True)

    stop_variants = [
        ("S0_NoStop", "none", 0.0, 2.0, 60),
        ("S1_StructLow0", "struct_low", 0.0, 2.0, 60),
        ("S2_StructLow3", "struct_low", 0.03, 2.0, 60),
        ("S3_Low3_Or_WkFlip", "struct_low_or_big_flip", 0.03, 2.0, 60),
        ("S4_ATR_2x", "atr", 0.0, 2.0, 60),
        ("S5_Time_60d", "time", 0.0, 2.0, 60),
        ("S6_Low3_And_Time60d", "struct_low_and_time", 0.03, 2.0, 60),
    ]

    # ==================== PART 1A: 9Y WEEKxDAY 26-Sector Single-Asset EW ====================
    print("\n--- PART 1A: 周线×日线 (9年, 26行业等权, 空仓=0%现金) — 买点证伪止损消融 ---", flush=True)
    specs_1a: List[Tuple[str, DualDivConfig]] = []
    for base_lbl, emode, exmode in (
        ("B2_ExDayTop", "B2_only", "sub_top"),
        ("B2_ExWkTop", "B2_only", "big_top"),
        ("B12_ExDayTop", "B1_and_B2", "sub_top"),
        ("B12_ExWkTop", "B1_and_B2", "big_top"),
        ("B12_ExStaged", "B1_and_B2", "staged_50_100"),
    ):
        for slbl, sm, sbuf, am, mh in stop_variants:
            specs_1a.append(
                (
                    f"{base_lbl}_{slbl}",
                    DualDivConfig(
                        entry_mode=emode,
                        big_trend_def="bi_up",
                        exit_mode=exmode,
                        stop_mode=sm,
                        stop_buffer=sbuf,
                        atr_stop_mult=am,
                        max_hold_days=mh,
                    ),
                )
            )
    rows_1a = _eval_ew_fast(sec_wd, specs_1a, None, "Cash0", start_idx=0, bars_per_day=1)
    pd.DataFrame(rows_1a).to_csv(OUT_DIR / "C1_falsification_stop_ew26_9y.csv", index=False)

    # ==================== PART 1B: 9Y WEEKxDAY 26-Sector Top-3 Dynamic Rotation ====================
    print("\n--- PART 1B: 周线×日线 (9年, 26行业 Top3 动态轮动池, 空仓=0%现金) — 买点证伪止损消融 ---", flush=True)
    rows_1b: List[Dict[str, Any]] = []
    top3_navs: Dict[str, Tuple[List[str], np.ndarray]] = {}
    for base_lbl, emode, exmode in (
        ("B2_ExWkTop", "B2_only", "big_top"),
        ("B12_ExWkTop", "B1_and_B2", "big_top"),
        ("B12_ExStaged", "B1_and_B2", "staged_50_100"),
        ("B12_ExDayTop", "B1_and_B2", "sub_top"),
    ):
        for slbl, sm, sbuf, am, mh in stop_variants:
            name = f"Top3_{base_lbl}_{slbl}"
            cfg = DualDivConfig(
                entry_mode=emode,
                big_trend_def="bi_up",
                exit_mode=exmode,
                stop_mode=sm,
                stop_buffer=sbuf,
                atr_stop_mult=am,
                max_hold_days=mh,
            )
            pr = run_dual_level_portfolio_rotation(sec_wd, cfg, max_positions=3, safe_close_by_ts=None, bars_per_day=1)
            top3_navs[name] = (pr["dates"], pr["daily_nav"])
            rows_1b.append({"strategy": name, **{k: v for k, v in pr.items() if k not in ("dates", "daily_nav", "daily_returns")}})
            print(
                f"  [{name:<36}] ann={pr['ann_return']:+6.2%} mdd={pr['max_drawdown']:+6.2%} sh={pr['sharpe']:+.3f} "
                f"cal={pr['calmar']:.3f} exp={pr['avg_exposure']:4.0%} tr={pr['n_trades']:3d}(st={pr['n_stops']:3d}) "
                f"H1/H2={pr['h1_sharpe']:+.2f}/{pr['h2_sharpe']:+.2f} | vsStatic(ΔAnn={pr['diff_ann_vs_static']:+5.2%}, ΔSh={pr['diff_sh_vs_static']:+.3f}, P={pr['p_sh_gt_static']:.1%})",
                flush=True,
            )
    pd.DataFrame(rows_1b).to_csv(OUT_DIR / "C2_falsification_stop_top3_9y.csv", index=False)

    # ==================== PART 1C: Synergy with MultiMom (75% MultiMom + 25% Best B12 Stop Sleeve) ====================
    print("\n--- PART 1C: 最佳买点证伪止损子仓 × MultiMom 双擎融合检验 (vs 纯MultiMom & 等暴露静态现金) ---", flush=True)
    eval_dates = sorted(b.date for b in bench if "2018-03-15" <= b.date <= "2026-12-11")
    _, sc_mm, ab_mm, v_mm = build_score_matrix(cur_sec_day, strategy_type="multi_mom", abs_ma_days=20)
    mm_5t = run_5tranche_chan_risk_backtest(
        bars_by_code=cur_sec_day, scores_by_date=sc_mm, abs_ok_by_date=ab_mm, vols_by_date=v_mm,
        benchmark_bars=bench, eval_dates=eval_dates,
    )
    mm_map = dict(zip(mm_5t["common_dates"], np.concatenate([[1.0], np.cumprod(1.0 + mm_5t["daily_returns"])])))

    best_top3 = sorted(rows_1b, key=lambda r: r["sharpe"], reverse=True)[:4]
    syn_rows: List[Dict[str, Any]] = []
    for r_cand in best_top3:
        sk = r_cand["strategy"]
        sd, sn = top3_navs[sk]
        s_map = dict(zip(sd, sn))
        cd = sorted(set(mm_map.keys()) & set(s_map.keys()))
        mr = np.diff([mm_map[d] for d in cd]) / np.array([mm_map[d] for d in cd[:-1]])
        sr = np.diff([s_map[d] for d in cd]) / np.array([s_map[d] for d in cd[:-1]])
        corr = float(np.corrcoef(mr, sr)[0, 1]) if (np.std(mr) > 1e-12 and np.std(sr) > 1e-12) else 0.0
        bl_r = 0.75 * mr + 0.25 * sr
        bl_n = np.concatenate([[1.0], np.cumprod(1.0 + bl_r)])
        yrs = len(cd) / 252.0
        ann = float(bl_n[-1] ** (1.0 / yrs) - 1.0)
        mdd = float(np.min(bl_n / np.maximum.accumulate(bl_n) - 1.0))
        sh = float((np.mean(bl_r) / max(np.std(bl_r, ddof=1), 1e-12)) * math.sqrt(252.0))
        eff_exp = 0.75 * mm_5t["avg_exposure"] + 0.25 * r_cand["avg_exposure"]
        k_exp = eff_exp / max(mm_5t["avg_exposure"], 1e-8)
        sc_n = np.concatenate([[1.0], np.cumprod(1.0 + k_exp * mr)])
        sc_ann = float(sc_n[-1] ** (1.0 / yrs) - 1.0)
        sc_mdd = float(np.min(sc_n / np.maximum.accumulate(sc_n) - 1.0))
        bt = paired_block_bootstrap_risk_test(bl_r, mr, block_size=5, n_boot=1000)
        syn_rows.append(
            {
                "sleeve": sk,
                "corr_with_mm": round(corr, 3),
                "blend_ann": round(ann, 5),
                "blend_mdd": round(mdd, 5),
                "blend_sharpe": round(sh, 3),
                "diff_ann_vs_static_cash": round(ann - sc_ann, 5),
                "diff_mdd_vs_static_cash": round(mdd - sc_mdd, 5),
                "p_sh_gt_mm": bt.get("prob_beat_sharpe"),
            }
        )
        print(
            f"  [75MM + 25 {sk:<28}] corr={corr:+.3f} ann={ann:+6.2%} mdd={mdd:+6.2%} sh={sh:+.3f} | "
            f"vsStaticCash(ΔAnn={ann-sc_ann:+5.2%}, ΔMDD={mdd-sc_mdd:+5.2%}) | P(Sh>MM)={bt['prob_beat_sharpe']:.1%}",
            flush=True,
        )
    pd.DataFrame(syn_rows).to_csv(OUT_DIR / "C3_falsification_stop_synergy_9y.csv", index=False)

    # ==================== PART 2: 5 Macro ETFs (9Y WEEKxDAY) with Falsification Stop ====================
    print("\n--- PART 2: 5 只宏观 ETF 9年 (周×日) — 无止损 vs 买点证伪止损 (空仓=10年国债) ---", flush=True)
    rows_p2: List[Dict[str, Any]] = []
    for code, label, _t1 in MACRO_ETFS:
        for slbl, sm, sbuf in (("S0_NoStop", "none", 0.0), ("S1_Low0", "struct_low", 0.0), ("S2_Low3", "struct_low", 0.03), ("S6_Low3_T60", "struct_low_and_time", 0.03)):
            cfg = DualDivConfig(
                entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="big_top",
                stop_mode=sm, stop_buffer=sbuf, max_hold_days=60,
            )
            r = run_dual_level_single_asset_backtest(macro_wd[code], cfg, safe_close_by_ts=bond_day_map, start_idx=0, bars_per_day=1)
            rows_p2.append({"asset": label, "stop": slbl, **{k: v for k, v in r.items() if k not in ("dates", "daily_nav", "daily_returns", "static_daily_returns", "trades")}})
            print(
                f"  {label:<10} [{slbl:<11}] ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
                f"exp={r['avg_exposure']:4.0%} tr={r['n_trades']:2d}(st={r['n_stops']:2d}) WR={r['win_rate']:4.0%} PF={r['payoff_ratio']:4.2f}x | "
                f"vsStaticBond(ΔAnn={r['diff_ann_vs_static']:+5.2%}, ΔSh={r['diff_sh_vs_static']:+.3f}, P={r['p_sh_gt_static']:.1%})",
                flush=True,
            )
    pd.DataFrame(rows_p2).to_csv(OUT_DIR / "C4_falsification_stop_macro_9y.csv", index=False)

    # ==================== PART 3: Quick Check on 2026 DAYx60M with Falsification Stop ====================
    print("\n--- PART 3: 日线×60M (2026, 26行业等权, T+1锁仓) — 买点证伪止损能否挽救 60M？ ---", flush=True)
    bars_30m = load_intraday_bars_by_codes(list(CURATED_SECTOR_POOL), kl_type="30M", db_path=DEFAULT_DB_PATH)
    bars_60m = {c: aggregate_30m_to_60m_bars(bars_30m[c]) for c in CURATED_SECTOR_POOL if c in bars_30m}
    sigs_60m = {c: compute_causal_intraday_chan_signals(bars_60m[c], kl_type="60M", recent_bsp_bars=6) for c in bars_60m}
    sec_d60 = {c: _build_day_60m_bars_with_stops(bars_60m[c], sigs_60m[c], cur_sec_day[c], sec_day_sigs[c]) for c in bars_60m}

    specs_p3 = [
        ("D60_B12_ExDayTop_NoStop", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="big_top", stop_mode="none", big_bot_thr=0.25, big_top_thr=0.35)),
        ("D60_B12_ExDayTop_Low0", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, big_bot_thr=0.25, big_top_thr=0.35)),
        ("D60_B12_ExDayTop_Low2", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.02, big_bot_thr=0.25, big_top_thr=0.35)),
        ("D60_B12_ExDayTop_Low2_T20d", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="big_top", stop_mode="struct_low_and_time", stop_buffer=0.02, max_hold_days=20, big_bot_thr=0.25, big_top_thr=0.35)),
        ("D60_B2_Ex60mTop_NoStop", DualDivConfig(entry_mode="B2_only", big_trend_def="bi_up", exit_mode="sub_top", stop_mode="none", big_bot_thr=0.25, big_top_thr=0.35)),
        ("D60_B2_Ex60mTop_Low2", DualDivConfig(entry_mode="B2_only", big_trend_def="bi_up", exit_mode="sub_top", stop_mode="struct_low", stop_buffer=0.02, big_bot_thr=0.25, big_top_thr=0.35)),
    ]
    rows_p3 = _eval_ew_fast(sec_d60, specs_p3, None, "Cash0", start_idx=60, bars_per_day=4)
    pd.DataFrame(rows_p3).to_csv(OUT_DIR / "C5_falsification_stop_day60m_2026.csv", index=False)

    print(f"\n买点证伪止损全量消融完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
