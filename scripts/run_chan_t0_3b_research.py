"""Direction 4 (`T+0` Macro ETFs) + Direction 3B (`K_DAY × K_60M / K_30M` Intraday Nesting / 区间套) Research.

Part 1: 9-Year Multi-Cycle `DAY` / `WEEK` Anchor (`2018-03 ~ 2026-12`) across all 4 offensive `T+0` macro ETFs
        (`518880.SH` Gold, `513500.SH` SP500, `513100.SH` Nasdaq, `159920.SZ` HSI) vs `511260.SH` (`Bond_10Y`).
Part 2: Forward Predictive Power Audit of `60M` & `30M` Intraday Chan Signals & `K_DAY × K_60M/30M` 3B Nesting
        over all available intraday bars (`2025-12-25 ~ 2026-12-11`, 233 trading days).
Part 3: Head-to-Head `T+0` Intraday Strategy Matrix (`60M` & `30M`) vs `BuyHold`, `Daily_MA60_Bond`, and
        exact `Same-Exposure Static Bond Blend Acid Test` + Friction Sensitivity (`0 / 1.5 / 4.5 / 10 bps`) + H1/H2.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from Debug.chan_macro_structure import compute_causal_weekly_and_dayseg_signals
from Debug.chan_risk_control import paired_block_bootstrap_risk_test
from Debug.chan_t0_intraday import (
    IntradayBar,
    align_intraday_asset_and_safe,
    compute_causal_intraday_chan_signals,
    load_intraday_bars_by_codes,
    simulate_t0_intraday_strategy,
)
from Debug.cross_asset_allocation import load_etf_daily_bars_by_codes
from Debug.etf_rotation import DailyBar, compute_sma

OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "chan_t0_3b_research"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OFFENSIVE_T0_ETFS: Tuple[Tuple[str, str], ...] = (
    ("518880.SH", "Gold"),
    ("513500.SH", "US_SP500"),
    ("513100.SH", "US_Nasdaq"),
    ("159920.SZ", "HK_HSI"),
)
SAFE_ETF = "511260.SH"


def _sim_daily_pair(
    asset_bars: Sequence[DailyBar],
    safe_bars: Sequence[DailyBar],
    weight_by_date: Dict[str, float],
    start_date: str,
    one_way_cost: float = 0.00045,
) -> Dict[str, Any]:
    """Strictly causal daily close(T) -> next-day open/close execution vs exact Same-Exposure Static Bond Blend."""
    amap = {b.date: b for b in asset_bars}
    smap = {b.date: b for b in safe_bars}
    dates = sorted(d for d in (set(amap.keys()) & set(smap.keys())) if d >= start_date)
    nav = 1.0
    cur_w = float(weight_by_date.get(dates[0], 1.0))
    pending_w = None
    navs = [1.0]
    ws = [cur_w]
    n_trades = 0

    for i in range(1, len(dates)):
        d0, d1 = dates[i - 1], dates[i]
        a0, a1 = amap[d0], amap[d1]
        s0, s1 = smap[d0], smap[d1]

        ra_gap = a1.open / max(a0.close, 1e-12) - 1.0
        rs_gap = s1.open / max(s0.close, 1e-12) - 1.0
        r_gap = cur_w * ra_gap + (1.0 - cur_w) * rs_gap
        nav_o = nav * (1.0 + r_gap)
        if abs(1.0 + r_gap) > 1e-12:
            cur_w = float(np.clip(cur_w * (1.0 + ra_gap) / (1.0 + r_gap), 0.0, 1.0))

        if pending_w is not None:
            dw = abs(pending_w - cur_w)
            if dw >= 0.05:
                nav_o *= max(0.0, 1.0 - 2.0 * dw * one_way_cost)
                cur_w = pending_w
                n_trades += 1
            pending_w = None

        ra_i = a1.close / max(a1.open, 1e-12) - 1.0
        rs_i = s1.close / max(s1.open, 1e-12) - 1.0
        r_i = cur_w * ra_i + (1.0 - cur_w) * rs_i
        nav = nav_o * (1.0 + r_i)
        if abs(1.0 + r_i) > 1e-12:
            cur_w = float(np.clip(cur_w * (1.0 + ra_i) / (1.0 + r_i), 0.0, 1.0))

        navs.append(nav)
        ws.append(cur_w)
        if i < len(dates) - 1:
            pending_w = float(np.clip(weight_by_date.get(d1, cur_w), 0.0, 1.0))

    nav_arr = np.asarray(navs, dtype=np.float64)
    rets = np.diff(nav_arr) / nav_arr[:-1]
    yrs = len(dates) / 252.0
    tot = float(nav_arr[-1] - 1.0)
    ann = float((1.0 + tot) ** (1.0 / yrs) - 1.0)
    pk = np.maximum.accumulate(nav_arr)
    mdd = float(np.min((nav_arr - pk) / pk))
    sd = float(np.std(rets, ddof=1))
    sh = float((np.mean(rets) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    avg_w = float(np.mean(ws))

    a_cl = np.array([amap[d].close for d in dates], dtype=np.float64)
    s_cl = np.array([smap[d].close for d in dates], dtype=np.float64)
    st_r = avg_w * (np.diff(a_cl) / a_cl[:-1]) + (1.0 - avg_w) * (np.diff(s_cl) / s_cl[:-1])
    st_nav = np.concatenate([[1.0], np.cumprod(1.0 + st_r)])
    st_ann = float(st_nav[-1] ** (1.0 / yrs) - 1.0)
    st_mdd = float(np.min(st_nav / np.maximum.accumulate(st_nav) - 1.0))
    st_sh = float((np.mean(st_r) / max(np.std(st_r, ddof=1), 1e-12)) * math.sqrt(252.0))
    bt = paired_block_bootstrap_risk_test(rets, st_r, block_size=5, n_boot=1000)

    return {
        "dates": dates,
        "daily_returns": rets,
        "static_daily_returns": st_r,
        "ann_return": round(ann, 5),
        "max_drawdown": round(mdd, 5),
        "sharpe": round(sh, 3),
        "avg_exposure": round(avg_w, 4),
        "n_trades": n_trades,
        "static_ann": round(st_ann, 5),
        "static_mdd": round(st_mdd, 5),
        "static_sharpe": round(st_sh, 3),
        "diff_ann_vs_static": round(ann - st_ann, 5),
        "diff_mdd_vs_static": round(mdd - st_mdd, 5),
        "diff_sh_vs_static": round(sh - st_sh, 3),
        "p_sh_gt_static": bt.get("prob_beat_sharpe"),
    }


def _forward_audit(
    kl_type: str,
    bars_by_code: Dict[str, List[IntradayBar]],
    intra_sigs: Dict[str, Dict[str, Dict[str, float]]],
    day_sigs: Dict[str, Dict[str, Dict[str, float]]],
    day_ma60_ok: Dict[str, Dict[str, bool]],
    horizons: Sequence[int],
) -> List[Dict[str, Any]]:
    """Pooled forward-return predictive audit across all 4 T+0 macro ETFs (strictly causal T-1 daily context!)."""
    buckets: Dict[str, Dict[int, List[float]]] = {}
    for code, label in OFFENSIVE_T0_ETFS:
        blist = bars_by_code.get(code, [])
        isigs = intra_sigs.get(code, {})
        dsigs = day_sigs.get(code, {})
        dma = day_ma60_ok.get(code, {})
        # Build strictly causal T-1 date lookup so intraday bars on date D NEVER peek at D's daily close!
        all_d = sorted(dsigs.keys())
        prev_day_map = {all_d[i]: all_d[i - 1] for i in range(1, len(all_d))}

        # Skip initial 60 warm-up bars
        for i in range(60, len(blist) - max(horizons)):
            b = blist[i]
            s = isigs.get(b.ts, {})
            prev_d = prev_day_map.get(b.date)
            ds = dsigs.get(prev_d, {}) if prev_d else {}
            up_ma60 = bool(dma.get(prev_d, True)) if prev_d else True

            b_div = float(s.get("intra_bot_div_deg", 0.0))
            t_div = float(s.get("intra_top_div_deg", 0.0))
            d_bdiv = float(ds.get("day_bot_div_deg", 0.0))
            d_tdiv = float(ds.get("day_top_div_deg", 0.0))
            w_tdiv = float(ds.get("wk_top_div_deg", 0.0))

            tags = ["ALL_BARS"]
            if b_div == 0.0:
                tags.append("intra_bot_div == 0")
            elif b_div < 0.35:
                tags.append("intra_bot_div (0, 0.35)")
            else:
                tags.append("intra_bot_div >= 0.35")

            if t_div == 0.0:
                tags.append("intra_top_div == 0")
            elif t_div < 0.35:
                tags.append("intra_top_div (0, 0.35)")
            else:
                tags.append("intra_top_div >= 0.35")

            if s.get("intra_buy12", 0.0) >= 0.5:
                tags.append("intra_buy12")
            if s.get("intra_sell12", 0.0) >= 0.5:
                tags.append("intra_sell12")
            if s.get("below_zs_low", 0.0) >= 0.5:
                tags.append("intra_below_zs_low")
            if s.get("above_zs_high", 0.0) >= 0.5:
                tags.append("intra_above_zs_high")

            # True 3B Multi-Level Nesting tags (strictly T-1 daily context × live intraday signal!)
            if up_ma60 and b_div >= 0.35:
                tags.append("3B: Day>MA60 & IntraBotDiv>=0.35")
            if up_ma60 and t_div >= 0.35:
                tags.append("3B: Day>MA60 & IntraTopDiv>=0.35")
            if d_bdiv >= 0.25 and b_div >= 0.35:
                tags.append("3B: DayBotDiv>=0.25 & IntraBotDiv>=0.35")
            if d_tdiv >= 0.25 and t_div >= 0.35:
                tags.append("3B: DayTopDiv>=0.25 & IntraTopDiv>=0.35")
            if w_tdiv >= 0.40 and t_div >= 0.35:
                tags.append("3B: WkTopDiv>=0.40 & IntraTopDiv>=0.35")

            # Measure forward return from NEXT bar's OPEN (executable T+0 entry!) to `i + h` close
            entry_px = blist[i + 1].open
            if entry_px <= 0:
                continue
            for h in horizons:
                fwd = blist[i + h].close / entry_px - 1.0
                for tg in tags:
                    buckets.setdefault(tg, {hh: [] for hh in horizons})[h].append(fwd)

    rows: List[Dict[str, Any]] = []
    for tg, hmap in buckets.items():
        n = len(hmap[horizons[0]])
        row: Dict[str, Any] = {"kl_type": kl_type, "signal_bucket": tg, "n_bars": n}
        for h in horizons:
            arr = np.asarray(hmap[h], dtype=np.float64)
            row[f"fwd_{h}b_mean"] = round(float(np.mean(arr)), 5) if len(arr) else 0.0
            row[f"fwd_{h}b_win"] = round(float(np.mean(arr > 0)), 4) if len(arr) else 0.0
        rows.append(row)
    return rows


def main() -> None:
    t0 = time.time()
    print("=" * 100, flush=True)
    print("方向 4（T+0 宏观 ETF）+ 方向 3B（日线 × 60M/30M 日内区间套）全周期严谨实证", flush=True)
    print("=" * 100, flush=True)

    all_codes = [c for c, _ in OFFENSIVE_T0_ETFS] + [SAFE_ETF]
    day_bars = load_etf_daily_bars_by_codes(all_codes, db_path=DEFAULT_DB_PATH)
    bars_60m = load_intraday_bars_by_codes(all_codes, kl_type="60M", db_path=DEFAULT_DB_PATH)
    bars_30m = load_intraday_bars_by_codes(all_codes, kl_type="30M", db_path=DEFAULT_DB_PATH)

    # Compute 9-year causal daily + weekly Chan signals & MA60 for all 4 offensive T+0 ETFs
    day_sigs: Dict[str, Dict[str, Dict[str, float]]] = {}
    day_ma60_ok: Dict[str, Dict[str, bool]] = {}
    for code, label in OFFENSIVE_T0_ETFS:
        bl = day_bars[code]
        day_sigs[code] = compute_causal_weekly_and_dayseg_signals(bl)
        cl = np.array([b.close for b in bl], dtype=np.float64)
        ma60 = compute_sma(cl, 60)
        day_ma60_ok[code] = {bl[i].date: bool(math.isfinite(ma60[i]) and bl[i].close > ma60[i]) for i in range(len(bl))}
    print(f"完成 4 只 T+0 宏观 ETF 9年日/周线因果缠论回放 ({time.time() - t0:.1f}s)", flush=True)

    # ==================== PART 1: 9-Year Multi-Cycle Daily Anchor ====================
    print("\n" + "=" * 100, flush=True)
    print("PART 1: 9年多牛熊基准锚定 (2018-04 ~ 2026-12) — 4只 T+0 宏观 ETF 日/周缠论 vs MA60 vs 等暴露静态国债酸测", flush=True)
    print("=" * 100, flush=True)

    p1_rows: List[Dict[str, Any]] = []
    strat_names_p1 = ("D0_BuyHold", "D1_MA60_Bond", "D2_DayDiv_Switch", "D3_WkTop55_Trim40", "D4_MA60_WkTop55")
    basket_rets_p1: Dict[str, List[np.ndarray]] = {s: [] for s in strat_names_p1}
    basket_static_p1: Dict[str, List[np.ndarray]] = {s: [] for s in strat_names_p1}

    for code, label in OFFENSIVE_T0_ETFS:
        bl = day_bars[code]
        s_bl = day_bars[SAFE_ETF]
        ds = day_sigs[code]
        dma = day_ma60_ok[code]
        dates_c = [b.date for b in bl]

        w_bh = {d: 1.0 for d in dates_c}
        w_ma60 = {d: (1.0 if dma.get(d, True) else 0.0) for d in dates_c}
        w_wktop = {d: (0.60 if float((ds.get(d) or {}).get("wk_top_div_deg", 0.0)) >= 0.55 else 1.0) for d in dates_c}
        w_ma_wk = {
            d: (0.0 if not dma.get(d, True) else (0.60 if float((ds.get(d) or {}).get("wk_top_div_deg", 0.0)) >= 0.55 else 1.0))
            for d in dates_c
        }
        # Stateful daily continuous divergence switch
        w_ddiv: Dict[str, float] = {}
        st_w = 1.0
        for d in dates_c:
            sig = ds.get(d) or {}
            if float(sig.get("day_top_div_deg", 0.0)) >= 0.45:
                st_w = 0.50
            elif float(sig.get("day_bot_div_deg", 0.0)) >= 0.35 or float(sig.get("day_buy12", 0.0)) >= 0.5:
                st_w = 1.0
            w_ddiv[d] = st_w

        for sname, wmap in (
            ("D0_BuyHold", w_bh),
            ("D1_MA60_Bond", w_ma60),
            ("D2_DayDiv_Switch", w_ddiv),
            ("D3_WkTop55_Trim40", w_wktop),
            ("D4_MA60_WkTop55", w_ma_wk),
        ):
            r = _sim_daily_pair(bl, s_bl, wmap, start_date="2018-04-02")
            basket_rets_p1[sname].append(r["daily_returns"])
            basket_static_p1[sname].append(r["static_daily_returns"])
            p1_rows.append({"asset": label, "code": code, "strategy": sname, **{k: v for k, v in r.items() if k not in ("dates", "daily_returns", "static_daily_returns")}})

    # Equal-Weight 4-ETF Macro Basket summary over 9 years
    print("  --- 4只 T+0 宏观 ETF 等权组合 (Gold + SP500 + Nasdaq + HSI, 9年 2018-04 ~ 2026-12) ---", flush=True)
    for sname in strat_names_p1:
        min_l = min(len(a) for a in basket_rets_p1[sname])
        br = np.mean([a[-min_l:] for a in basket_rets_p1[sname]], axis=0)
        sr = np.mean([a[-min_l:] for a in basket_static_p1[sname]], axis=0)
        nav = np.concatenate([[1.0], np.cumprod(1.0 + br)])
        snav = np.concatenate([[1.0], np.cumprod(1.0 + sr)])
        yrs = min_l / 252.0
        ann = float(nav[-1] ** (1.0 / yrs) - 1.0)
        mdd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0))
        sh = float((np.mean(br) / max(np.std(br, ddof=1), 1e-12)) * math.sqrt(252.0))
        st_ann = float(snav[-1] ** (1.0 / yrs) - 1.0)
        st_mdd = float(np.min(snav / np.maximum.accumulate(snav) - 1.0))
        st_sh = float((np.mean(sr) / max(np.std(sr, ddof=1), 1e-12)) * math.sqrt(252.0))
        bt = paired_block_bootstrap_risk_test(br, sr, block_size=5, n_boot=1000)
        avg_e = float(np.mean([r["avg_exposure"] for r in p1_rows if r["strategy"] == sname]))
        p1_rows.append(
            {
                "asset": "EW4_Basket",
                "code": "4_T0_ETFS",
                "strategy": sname,
                "ann_return": round(ann, 5),
                "max_drawdown": round(mdd, 5),
                "sharpe": round(sh, 3),
                "avg_exposure": round(avg_e, 4),
                "n_trades": int(sum(r["n_trades"] for r in p1_rows if r["strategy"] == sname)),
                "static_ann": round(st_ann, 5),
                "static_mdd": round(st_mdd, 5),
                "static_sharpe": round(st_sh, 3),
                "diff_ann_vs_static": round(ann - st_ann, 5),
                "diff_mdd_vs_static": round(mdd - st_mdd, 5),
                "diff_sh_vs_static": round(sh - st_sh, 3),
                "p_sh_gt_static": bt.get("prob_beat_sharpe"),
            }
        )
        print(
            f"  [{sname:<18}] ann={ann:+6.2%} mdd={mdd:+6.2%} sh={sh:+.3f} exp={avg_e:4.0%} | "
            f"vsStaticBond(ΔAnn={ann-st_ann:+5.2%}, ΔMDD={mdd-st_mdd:+5.2%}, ΔSh={sh-st_sh:+.3f}, P={bt['prob_beat_sharpe']:.1%})",
            flush=True,
        )
    pd.DataFrame(p1_rows).to_csv(OUT_DIR / "part1_9y_daily_macro_anchor.csv", index=False)

    # ==================== PART 2: Intraday 60M & 30M Causal Playback + Forward Audit ====================
    print("\n" + "=" * 100, flush=True)
    print("PART 2: 2026 日内 60M / 30M 缠论信号与 3B 区间套前瞻收益分布审计 (严格 T-1 日线上下文 + T+0 次根开盘入场)", flush=True)
    print("=" * 100, flush=True)

    t_int = time.time()
    sigs_60m = {c: compute_causal_intraday_chan_signals(bars_60m[c], kl_type="60M", recent_bsp_bars=6) for c, _ in OFFENSIVE_T0_ETFS}
    sigs_30m = {c: compute_causal_intraday_chan_signals(bars_30m[c], kl_type="30M", recent_bsp_bars=10) for c, _ in OFFENSIVE_T0_ETFS}
    print(f"完成 4 只 T+0 宏观 ETF 的 60M(932根/只) 与 30M(1864根/只) 因果缠论回放 ({time.time() - t_int:.1f}s)", flush=True)

    fwd_rows_60 = _forward_audit("60M", bars_60m, sigs_60m, day_sigs, day_ma60_ok, horizons=(4, 8, 20))
    fwd_rows_30 = _forward_audit("30M", bars_30m, sigs_30m, day_sigs, day_ma60_ok, horizons=(8, 16, 40))

    print("\n--- 60M 合并前瞻收益 (+4根=1日 / +8根=2日 / +20根=5日) ---", flush=True)
    for r in fwd_rows_60:
        print(
            f"  {r['signal_bucket']:<40} n={r['n_bars']:4d} | "
            f"+1D={r['fwd_4b_mean']:+6.2%}({r['fwd_4b_win']:4.0%}) "
            f"+2D={r['fwd_8b_mean']:+6.2%}({r['fwd_8b_win']:4.0%}) "
            f"+5D={r['fwd_20b_mean']:+6.2%}({r['fwd_20b_win']:4.0%})",
            flush=True,
        )
    print("\n--- 30M 合并前瞻收益 (+8根=1日 / +16根=2日 / +40根=5日) ---", flush=True)
    for r in fwd_rows_30:
        print(
            f"  {r['signal_bucket']:<40} n={r['n_bars']:4d} | "
            f"+1D={r['fwd_8b_mean']:+6.2%}({r['fwd_8b_win']:4.0%}) "
            f"+2D={r['fwd_16b_mean']:+6.2%}({r['fwd_16b_win']:4.0%}) "
            f"+5D={r['fwd_40b_mean']:+6.2%}({r['fwd_40b_win']:4.0%})",
            flush=True,
        )
    pd.DataFrame(fwd_rows_60).to_csv(OUT_DIR / "part2_60m_forward_audit.csv", index=False)
    pd.DataFrame(fwd_rows_30).to_csv(OUT_DIR / "part2_30m_forward_audit.csv", index=False)

    # ==================== PART 3: T+0 Intraday 3B Strategy Matrix (60M & 30M) ====================
    print("\n" + "=" * 100, flush=True)
    print("PART 3: T+0 日内 60M / 30M 缠论区间套实战矩阵 vs BuyHold / Daily_MA60 / 等暴露静态国债酸测", flush=True)
    print("=" * 100, flush=True)

    p3_rows: List[Dict[str, Any]] = []
    friction_rows: List[Dict[str, Any]] = []

    for kl_type, bar_dict, sig_dict, warm_bars, bpd in (
        ("60M", bars_60m, sigs_60m, 64, 4),
        ("30M", bars_30m, sigs_30m, 128, 8),
    ):
        print(f"\n==================== 周期: {kl_type} (4.5bps 单边真实 ETF T+0 成本) ====================", flush=True)
        strat_keys = (
            "S0_BuyHold",
            "S1_Daily_MA60_Bond",
            "S2_Intra_PureDiv",
            "S3_T0_ZeroBeta_Overlay",
            "S4_3B_MA60_x_IntraTopTrim",
            "S5_3B_MA60_x_FullNest",
            "S6_3B_MA60_x_IntraBuyPullback",
            "S7_3B_MA60_x_IntraZS",
        )
        ew_rets: Dict[str, List[np.ndarray]] = {k: [] for k in strat_keys}
        ew_static: Dict[str, List[np.ndarray]] = {k: [] for k in strat_keys}
        ew_exps: Dict[str, List[float]] = {k: [] for k in strat_keys}
        ew_trades: Dict[str, List[int]] = {k: [] for k in strat_keys}

        # Friction sweep containers (for EW4 basket)
        ew_cost_sweep: Dict[Tuple[str, float], List[np.ndarray]] = {}

        for code, label in OFFENSIVE_T0_ETFS:
            ab, sb = align_intraday_asset_and_safe(bar_dict[code], bar_dict[SAFE_ETF])
            isigs = sig_dict[code]
            dsigs = day_sigs[code]
            dma = day_ma60_ok[code]
            all_d = sorted(dsigs.keys())
            prev_day = {all_d[i]: all_d[i - 1] for i in range(1, len(all_d))}

            def _make_fns():
                def s0_bh(i, bars, w):
                    return 1.0

                def s1_ma60(i, bars, w):
                    pd_ = prev_day.get(bars[i].date)
                    return 1.0 if (pd_ and dma.get(pd_, True)) else 0.0

                def s2_pure_div(i, bars, w):
                    s = isigs.get(bars[i].ts, {})
                    if s.get("intra_bot_div_deg", 0.0) >= 0.35 or s.get("intra_buy12", 0.0) >= 0.5:
                        return 1.0
                    if s.get("intra_top_div_deg", 0.0) >= 0.45 or s.get("intra_sell12", 0.0) >= 0.5:
                        return 0.30
                    return w if w > 0 else 0.70

                def s3_overlay(i, bars, w):
                    s = isigs.get(bars[i].ts, {})
                    if s.get("intra_bot_div_deg", 0.0) >= 0.35 or s.get("intra_buy12", 0.0) >= 0.5:
                        return 1.00
                    if s.get("intra_top_div_deg", 0.0) >= 0.45 or s.get("intra_sell12", 0.0) >= 0.5:
                        return 0.50
                    return 0.75

                def s4_ma60_toptrim(i, bars, w):
                    pd_ = prev_day.get(bars[i].date)
                    if not (pd_ and dma.get(pd_, True)):
                        return 0.0
                    s = isigs.get(bars[i].ts, {})
                    if s.get("intra_top_div_deg", 0.0) >= 0.45:
                        return 0.50
                    if s.get("intra_bot_div_deg", 0.0) >= 0.30 or (s.get("intra_top_div_deg", 0.0) == 0.0 and s.get("intra_bi_dir", 0.0) > 0):
                        return 1.00
                    return max(w, 0.50)

                def s5_full_nest(i, bars, w):
                    pd_ = prev_day.get(bars[i].date)
                    ds = dsigs.get(pd_, {}) if pd_ else {}
                    s = isigs.get(bars[i].ts, {})
                    up = bool(pd_ and dma.get(pd_, True))
                    if up:
                        if s.get("intra_top_div_deg", 0.0) >= 0.45:
                            return 0.50
                        if s.get("intra_bot_div_deg", 0.0) >= 0.30 or (s.get("intra_top_div_deg", 0.0) == 0.0 and s.get("intra_bi_dir", 0.0) > 0):
                            return 1.00
                        return max(w, 0.50)
                    # Below daily MA60 -> normally 100% Bond_10Y, EXCEPT true Day×Intraday Bottom 区间套!
                    if ds.get("day_bot_div_deg", 0.0) >= 0.25 and s.get("intra_bot_div_deg", 0.0) >= 0.35:
                        return 0.50
                    if w > 0.25 and s.get("intra_top_div_deg", 0.0) < 0.35 and s.get("intra_sell12", 0.0) < 0.5 and ds.get("day_bot_div_deg", 0.0) >= 0.15:
                        return 0.50
                    return 0.0

                def s6_ma60_buy_pullback(i, bars, w):
                    pd_ = prev_day.get(bars[i].date)
                    if not (pd_ and dma.get(pd_, True)):
                        return 0.0
                    s = isigs.get(bars[i].ts, {})
                    if s.get("intra_bot_div_deg", 0.0) >= 0.30 or s.get("intra_buy12", 0.0) >= 0.5:
                        return 1.00
                    if s.get("intra_top_div_deg", 0.0) >= 0.45 or s.get("intra_sell12", 0.0) >= 0.5:
                        return 0.60
                    return max(w, 0.60)

                def s7_ma60_zs(i, bars, w):
                    pd_ = prev_day.get(bars[i].date)
                    if not (pd_ and dma.get(pd_, True)):
                        return 0.0
                    s = isigs.get(bars[i].ts, {})
                    if s.get("above_zs_high", 0.0) >= 0.5:
                        return 1.00
                    if s.get("below_zs_low", 0.0) >= 0.5:
                        return 0.30
                    return 0.70

                return {
                    "S0_BuyHold": s0_bh,
                    "S1_Daily_MA60_Bond": s1_ma60,
                    "S2_Intra_PureDiv": s2_pure_div,
                    "S3_T0_ZeroBeta_Overlay": s3_overlay,
                    "S4_3B_MA60_x_IntraTopTrim": s4_ma60_toptrim,
                    "S5_3B_MA60_x_FullNest": s5_full_nest,
                    "S6_3B_MA60_x_IntraBuyPullback": s6_ma60_buy_pullback,
                    "S7_3B_MA60_x_IntraZS": s7_ma60_zs,
                }

            fn_map = _make_fns()
            for sk in strat_keys:
                res = simulate_t0_intraday_strategy(
                    asset_bars=ab,
                    safe_bars=sb,
                    target_weight_fn=fn_map[sk],
                    start_idx=warm_bars,
                    one_way_cost=0.00045,
                    bars_per_day=bpd,
                )
                ew_rets[sk].append(res["daily_returns"])
                ew_static[sk].append(res["static_daily_returns"])
                ew_exps[sk].append(res["avg_exposure"])
                ew_trades[sk].append(res["n_trades"])
                p3_rows.append(
                    {
                        "kl_type": kl_type,
                        "asset": label,
                        "strategy": sk,
                        **{k: v for k, v in res.items() if k not in ("dates", "daily_nav", "daily_returns", "static_daily_returns")},
                    }
                )
                # Friction sensitivity sweep (0, 1.5, 4.5, 10 bps)
                for bps in (0.0, 1.5, 4.5, 10.0):
                    rc = simulate_t0_intraday_strategy(
                        asset_bars=ab,
                        safe_bars=sb,
                        target_weight_fn=fn_map[sk],
                        start_idx=warm_bars,
                        one_way_cost=bps / 10_000.0,
                        bars_per_day=bpd,
                    )
                    ew_cost_sweep.setdefault((sk, bps), []).append(rc["daily_returns"])

        # Print EW4 Macro Basket summary for this intraday timeframe
        s1_ew = np.mean([a[-min(len(x) for x in ew_rets["S1_Daily_MA60_Bond"]):] for a in ew_rets["S1_Daily_MA60_Bond"]], axis=0)
        for sk in strat_keys:
            ml = min(len(a) for a in ew_rets[sk])
            br = np.mean([a[-ml:] for a in ew_rets[sk]], axis=0)
            sr = np.mean([a[-ml:] for a in ew_static[sk]], axis=0)
            nav = np.concatenate([[1.0], np.cumprod(1.0 + br)])
            snav = np.concatenate([[1.0], np.cumprod(1.0 + sr)])
            yrs = ml / 252.0
            tot = float(nav[-1] - 1.0)
            ann = float((1.0 + tot) ** (1.0 / yrs) - 1.0)
            mdd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0))
            sh = float((np.mean(br) / max(np.std(br, ddof=1), 1e-12)) * math.sqrt(252.0))
            st_ann = float(snav[-1] ** (1.0 / yrs) - 1.0)
            st_mdd = float(np.min(snav / np.maximum.accumulate(snav) - 1.0))
            st_sh = float((np.mean(sr) / max(np.std(sr, ddof=1), 1e-12)) * math.sqrt(252.0))
            bt_st = paired_block_bootstrap_risk_test(br, sr, block_size=5, n_boot=1000)
            bt_ma = paired_block_bootstrap_risk_test(br, s1_ew[-ml:], block_size=5, n_boot=1000)
            mid = ml // 2
            h1_sh = float((np.mean(br[:mid]) / max(np.std(br[:mid], ddof=1), 1e-12)) * math.sqrt(252.0))
            h2_sh = float((np.mean(br[mid:]) / max(np.std(br[mid:], ddof=1), 1e-12)) * math.sqrt(252.0))
            avg_e = float(np.mean(ew_exps[sk]))
            tot_tr = int(sum(ew_trades[sk]))

            # Record friction sensitivity
            c_anns = {}
            for bps in (0.0, 1.5, 4.5, 10.0):
                cr = np.mean([a[-ml:] for a in ew_cost_sweep[(sk, bps)]], axis=0)
                cn = np.concatenate([[1.0], np.cumprod(1.0 + cr)])
                c_anns[bps] = float(cn[-1] ** (1.0 / yrs) - 1.0)
            friction_rows.append(
                {
                    "kl_type": kl_type,
                    "strategy": sk,
                    "n_trades_4etf": tot_tr,
                    "ann_0bps": round(c_anns[0.0], 5),
                    "ann_1.5bps": round(c_anns[1.5], 5),
                    "ann_4.5bps": round(c_anns[4.5], 5),
                    "ann_10bps": round(c_anns[10.0], 5),
                }
            )
            p3_rows.append(
                {
                    "kl_type": kl_type,
                    "asset": "EW4_Basket",
                    "strategy": sk,
                    "total_return": round(tot, 5),
                    "ann_return": round(ann, 5),
                    "max_drawdown": round(mdd, 5),
                    "sharpe": round(sh, 3),
                    "calmar": round(ann / max(abs(mdd), 1e-6), 3),
                    "avg_exposure": round(avg_e, 4),
                    "n_trades": tot_tr,
                    "total_turnover": 0.0,
                    "h1_sharpe": round(h1_sh, 3),
                    "h2_sharpe": round(h2_sh, 3),
                    "static_ann": round(st_ann, 5),
                    "static_mdd": round(st_mdd, 5),
                    "static_sharpe": round(st_sh, 3),
                    "diff_ann_vs_static": round(ann - st_ann, 5),
                    "diff_mdd_vs_static": round(mdd - st_mdd, 5),
                    "diff_sharpe_vs_static": round(sh - st_sh, 3),
                    "p_sh_gt_static": bt_st.get("prob_beat_sharpe"),
                    "p_mdd_gt_static": bt_st.get("prob_shallower_mdd"),
                    "p_sh_gt_ma60": bt_ma.get("prob_beat_sharpe"),
                }
            )
            print(
                f"  [{sk:<29}] ann={ann:+6.2%} mdd={mdd:+6.2%} sh={sh:+.3f} exp={avg_e:4.0%} tr={tot_tr:3d} H1/H2={h1_sh:+.2f}/{h2_sh:+.2f} | "
                f"vsStatic(ΔAnn={ann-st_ann:+5.2%}, ΔSh={sh-st_sh:+.3f}, P={bt_st['prob_beat_sharpe']:.1%}) | "
                f"0/4.5/10bps={c_anns[0.0]:+.1%}/{c_anns[4.5]:+.1%}/{c_anns[10.0]:+.1%}",
                flush=True,
            )

    pd.DataFrame(p3_rows).to_csv(OUT_DIR / "part3_t0_3b_strategy_matrix.csv", index=False)
    pd.DataFrame(friction_rows).to_csv(OUT_DIR / "part3_t0_3b_friction_sensitivity.csv", index=False)
    print(f"\n方向 4 + 3B 全周期实证全部完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
