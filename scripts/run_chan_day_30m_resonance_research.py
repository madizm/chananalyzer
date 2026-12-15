"""Empirical Research: Strictly Causal `K_DAY × K_30M` Dual-Bottom Resonance (`B2`) Strategy.

Applies our exact perfected Chan Theory architecture (`B2` dual-level bottom resonance + `struct_low`
falsification stop + `div_reset` / `new_bi` anti-whipsaw + `sub_top_ratchet` trailing lock + `big_top`
exit + `Bond_10Y` idle parking) to native `30M` bars across:
  - Universe A: 26 Orthogonal A-Share Sector Indices (`~1,752` 30M bars each, 2026-01 ~ 2026-12, `T+1` lock)
  - Universe B: 4 `T+0` Cross-Asset Macro ETFs (`Gold 518880.SH`, `SP500 513500.SH`, `Nasdaq 513100.SH`,
                `HSI 159920.SZ`, `1,880` 30M bars each, 2025-12 ~ 2026-12, `T+0` zero lock!)

Strict zero look-ahead guarantees:
  - Every `30M` bar on trading day `D` (`10:00..15:00`) sees ONLY the completed `T-1` daily Chan state!
  - Decisions at bar `i` close -> execution strictly at bar `i+1` open, ETF cost `4.5bps` one-way.
  - Strict zero leverage (`sum(weights) <= 1.0`) and Same-Exposure Static Benchmark Acid Test.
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
from Debug.chan_dual_level_div import (
    DualBar,
    DualDivConfig,
    compute_causal_atr,
    run_dual_level_portfolio_rotation,
    run_dual_level_single_asset_backtest,
)
from Debug.chan_macro_structure import compute_causal_weekly_and_dayseg_signals
from Debug.chan_t0_intraday import (
    IntradayBar,
    compute_causal_intraday_chan_signals,
    load_intraday_bars_by_codes,
)
from Debug.cross_asset_allocation import load_etf_daily_bars_by_codes
from Debug.etf_rotation import (
    CURATED_SECTOR_POOL,
    DailyBar,
    compute_sma,
    load_tracked_index_daily_bars,
)

OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "chan_day_30m_resonance"
OUT_DIR.mkdir(parents=True, exist_ok=True)

T0_MACRO_ETFS: Tuple[Tuple[str, str], ...] = (
    ("518880.SH", "Gold"),
    ("513500.SH", "US_SP500"),
    ("513100.SH", "US_Nasdaq"),
    ("159920.SZ", "HK_HSI"),
)
SAFE_CODE = "511260.SH"


def _build_day_30m_dual_bars(
    bars_30m: Sequence[IntradayBar],
    sigs_30m: Dict[str, Dict[str, float]],
    day_bars: Sequence[DailyBar],
    day_sigs: Dict[str, Dict[str, float]],
    *,
    low_lookback_bars: int = 16,
) -> List[DualBar]:
    """Strictly causal `K_DAY (T-1 close) × K_30M` DualBar series."""
    if not bars_30m or not day_bars:
        return []

    cl_d = np.array([b.close for b in day_bars], dtype=np.float64)
    ma60_d = compute_sma(cl_d, 60)
    d_dates = [b.date for b in day_bars]
    d_above_ma60 = {d_dates[i]: bool(math.isfinite(ma60_d[i]) and cl_d[i] > ma60_d[i]) for i in range(len(d_dates))}

    hi30 = np.array([b.high for b in bars_30m], dtype=np.float64)
    lo30 = np.array([b.low for b in bars_30m], dtype=np.float64)
    cl30 = np.array([b.close for b in bars_30m], dtype=np.float64)
    ma5_30 = compute_sma(cl30, 5)
    ma20_30 = compute_sma(cl30, 20)
    atr20_30 = compute_causal_atr(hi30, lo30, cl30, 20)

    # Strictly causal T-1 completed daily state pointer
    prev_d_map: Dict[str, str] = {}
    ptr = -1
    u_dates = sorted({b.date for b in bars_30m})
    for d in u_dates:
        while ptr + 1 < len(d_dates) and d_dates[ptr + 1] < d:
            ptr += 1
        if ptr >= 0:
            prev_d_map[d] = d_dates[ptr]

    out: List[DualBar] = []
    for i, b in enumerate(bars_30m):
        pd_str = prev_d_map.get(b.date)
        ds = day_sigs.get(pd_str, {}) if pd_str else {}
        s30 = sigs_30m.get(b.ts, {})
        s_low = float(np.min(lo30[max(0, i - low_lookback_bars + 1) : i + 1]))
        out.append(
            DualBar(
                ts=b.ts,
                date=b.date,
                open=float(b.open),
                high=float(b.high),
                low=float(b.low),
                close=float(b.close),
                big_bi_dir=float(ds.get("day_bi_dir", 0.0)),
                big_above_ma=bool(d_above_ma60.get(pd_str, False)) if pd_str else False,
                big_bot_div=float(ds.get("day_bot_div_deg", 0.0)),
                big_top_div=float(ds.get("day_top_div_deg", 0.0)),
                sub_bot_div=float(s30.get("intra_bot_div_deg", 0.0)),
                sub_top_div=float(s30.get("intra_top_div_deg", 0.0)),
                struct_low=s_low,
                atr20=float(atr20_30[i]),
                ma20=float(ma20_30[i]) if math.isfinite(ma20_30[i]) else 0.0,
                ma5=float(ma5_30[i]) if math.isfinite(ma5_30[i]) else 0.0,
                prev_close=float(cl30[i - 1]) if i > 0 else 0.0,
                prev_high=float(hi30[i - 1]) if i > 0 else 0.0,
                prev_low=float(lo30[i - 1]) if i > 0 else 0.0,
                sub_bi_dir=float(s30.get("intra_bi_dir", 0.0)),
                sub_down_bi_id=int(round(float(s30.get("intra_down_bi_start_idx", -1.0)))),
            )
        )
    return out


def _forward_signal_audit(
    dual_by_code: Dict[str, List[DualBar]],
    *,
    warmup: int = 80,
    horizons: Sequence[Tuple[str, int]] = (("+0.5D(4b)", 4), ("+1D(8b)", 8), ("+3D(24b)", 24), ("+5D(40b)", 40), ("+10D(80b)", 80)),
) -> pd.DataFrame:
    """Strictly causal forward return audit: bar i close signal -> bar i+1 open entry -> bar i+1+h close."""
    buckets: Dict[str, Dict[str, List[float]]] = {}
    sig_names = (
        "ALL_BARS",
        "Sub_30mBotDiv(>=0.35)",
        "Big_DayBotDiv(>=0.30)",
        "B1_DayUp_30mBot",
        "B2_Resonance(0.30/0.35)",
        "B2_Strong(0.50/0.50)",
        "Exit_30mTop(>=0.35)",
        "Exit_DayTop(>=0.45)",
        "Exit_BothTop(0.30/0.35)",
    )
    for sn in sig_names:
        buckets[sn] = {h_lbl: [] for h_lbl, _ in horizons}

    max_h = max(h for _, h in horizons)
    for bl in dual_by_code.values():
        n = len(bl)
        for i in range(warmup, n - max_h - 1):
            b = bl[i]
            ep = bl[i + 1].open
            if ep <= 1e-12:
                continue
            flags = {
                "ALL_BARS": True,
                "Sub_30mBotDiv(>=0.35)": b.sub_bot_div >= 0.35,
                "Big_DayBotDiv(>=0.30)": b.big_bot_div >= 0.30,
                "B1_DayUp_30mBot": (b.big_bi_dir > 0.0) and (b.sub_bot_div >= 0.35),
                "B2_Resonance(0.30/0.35)": (b.big_bot_div >= 0.30) and (b.sub_bot_div >= 0.35),
                "B2_Strong(0.50/0.50)": (b.big_bot_div >= 0.50) and (b.sub_bot_div >= 0.50),
                "Exit_30mTop(>=0.35)": b.sub_top_div >= 0.35,
                "Exit_DayTop(>=0.45)": b.big_top_div >= 0.45,
                "Exit_BothTop(0.30/0.35)": (b.big_top_div >= 0.30) and (b.sub_top_div >= 0.35),
            }
            for sn, hit in flags.items():
                if not hit:
                    continue
                for h_lbl, h_bars in horizons:
                    ret = (bl[i + 1 + h_bars].close / ep) - 1.0
                    buckets[sn][h_lbl].append(ret)

    rows = []
    for sn in sig_names:
        h0 = horizons[0][0]
        row: Dict[str, Any] = {"signal": sn, "n": len(buckets[sn][h0])}
        for h_lbl, _ in horizons:
            arr = np.array(buckets[sn][h_lbl], dtype=np.float64)
            row[f"{h_lbl}_mean"] = round(float(np.mean(arr)), 5) if len(arr) else 0.0
            row[f"{h_lbl}_wr"] = round(float(np.mean(arr > 0.0)), 4) if len(arr) else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    print("=" * 116, flush=True)
    print("日线 × 30M 双底共振 (B2 + 买点证伪止损 + 背离脉冲重置 + 30M顶背离锁底) 全量实证 (26行业T+1 & 4跨资产T+0)", flush=True)
    print("=" * 116, flush=True)

    # Load daily bars (recent ~500 trading days for converged daily Chan bi/MACD)
    all_idx, _ = load_tracked_index_daily_bars(codes=None, db_path=DEFAULT_DB_PATH)
    cur_sec_day = {c: all_idx[c][-500:] for c in CURATED_SECTOR_POOL if c in all_idx}
    macro_codes = [c for c, _ in T0_MACRO_ETFS] + [SAFE_CODE]
    macro_day_all = load_etf_daily_bars_by_codes(macro_codes, db_path=DEFAULT_DB_PATH)
    macro_day = {c: bl[-500:] for c, bl in macro_day_all.items()}

    # Load native 30M bars
    sec_30m = load_intraday_bars_by_codes(list(cur_sec_day.keys()), kl_type="30M", db_path=DEFAULT_DB_PATH)
    macro_30m = load_intraday_bars_by_codes(macro_codes, kl_type="30M", db_path=DEFAULT_DB_PATH)
    bond_30m_map = {b.ts: float(b.close) for b in macro_30m.get(SAFE_CODE, [])}
    bond_day_map = {b.date: float(b.close) for b in macro_day.get(SAFE_CODE, [])}
    bond_safe_map = {**bond_day_map, **bond_30m_map}

    # Precompute strictly causal Daily + 30M Chan signals
    sec_day_sigs = {c: compute_causal_weekly_and_dayseg_signals(bl) for c, bl in cur_sec_day.items()}
    sec_30m_sigs = {c: compute_causal_intraday_chan_signals(bl, kl_type="30M", recent_bsp_bars=6) for c, bl in sec_30m.items()}
    sec_dual_16 = {c: _build_day_30m_dual_bars(sec_30m[c], sec_30m_sigs[c], cur_sec_day[c], sec_day_sigs[c], low_lookback_bars=16) for c in sec_30m}
    sec_dual_24 = {c: _build_day_30m_dual_bars(sec_30m[c], sec_30m_sigs[c], cur_sec_day[c], sec_day_sigs[c], low_lookback_bars=24) for c in sec_30m}

    mac_day_sigs = {c: compute_causal_weekly_and_dayseg_signals(macro_day[c]) for c, _ in T0_MACRO_ETFS if c in macro_day}
    mac_30m_sigs = {c: compute_causal_intraday_chan_signals(macro_30m[c], kl_type="30M", recent_bsp_bars=6) for c, _ in T0_MACRO_ETFS if c in macro_30m}
    mac_dual_16 = {c: _build_day_30m_dual_bars(macro_30m[c], mac_30m_sigs[c], macro_day[c], mac_day_sigs[c], low_lookback_bars=16) for c, _ in T0_MACRO_ETFS if c in macro_30m}
    mac_dual_24 = {c: _build_day_30m_dual_bars(macro_30m[c], mac_30m_sigs[c], macro_day[c], mac_day_sigs[c], low_lookback_bars=24) for c, _ in T0_MACRO_ETFS if c in macro_30m}
    print(f"完成 26 行业 + 4 T+0 宏观 ETF 原生 30M & T-1 日线因果缠论预计算 ({time.time() - t0:.1f}s)", flush=True)

    # ==================== PART 1: Forward Signal Audit ====================
    print("\n--- PART 1A: 26 行业 ETF 日线×30M 信号前瞻收益审计 (2026, T-1日线 + 30M次根开盘成交) ---", flush=True)
    df_f_sec = _forward_signal_audit(sec_dual_16, warmup=80)
    df_f_sec.to_csv(OUT_DIR / "M1_sec26_day30m_forward_audit.csv", index=False)
    for _, r in df_f_sec.iterrows():
        print(
            f"  [{r['signal']:<24}] n={int(r['n']):5d} | +0.5D={r['+0.5D(4b)_mean']:+6.2%}({r['+0.5D(4b)_wr']:2.0%}) "
            f"+1D={r['+1D(8b)_mean']:+6.2%}({r['+1D(8b)_wr']:2.0%}) +3D={r['+3D(24b)_mean']:+6.2%}({r['+3D(24b)_wr']:2.0%}) "
            f"+5D={r['+5D(40b)_mean']:+6.2%}({r['+5D(40b)_wr']:2.0%}) +10D={r['+10D(80b)_mean']:+6.2%}({r['+10D(80b)_wr']:2.0%})",
            flush=True,
        )

    print("\n--- PART 1B: 4 只 T+0 宏观跨资产 ETF (黄金/标普/纳指/恒生) 日线×30M 前瞻收益审计 ---", flush=True)
    df_f_mac = _forward_signal_audit(mac_dual_16, warmup=80)
    df_f_mac.to_csv(OUT_DIR / "M1b_macro4_day30m_forward_audit.csv", index=False)
    for _, r in df_f_mac.iterrows():
        print(
            f"  [{r['signal']:<24}] n={int(r['n']):5d} | +0.5D={r['+0.5D(4b)_mean']:+6.2%}({r['+0.5D(4b)_wr']:2.0%}) "
            f"+1D={r['+1D(8b)_mean']:+6.2%}({r['+1D(8b)_wr']:2.0%}) +3D={r['+3D(24b)_mean']:+6.2%}({r['+3D(24b)_wr']:2.0%}) "
            f"+5D={r['+5D(40b)_mean']:+6.2%}({r['+5D(40b)_wr']:2.0%}) +10D={r['+10D(80b)_mean']:+6.2%}({r['+10D(80b)_wr']:2.0%})",
            flush=True,
        )

    # ==================== PART 2: 26 A-Share Sectors Top-3 Portfolio (T+1 Lock) ====================
    print("\n--- PART 2: 26 行业 Top-3 组合实战 (日线×30M, 严格T+1锁仓, 4.5bps, 闲置=10年国债) ---", flush=True)
    all_ts_sec = sorted({b.ts for bl in sec_dual_16.values() for b in bl})
    start_ts_sec = all_ts_sec[min(80, len(all_ts_sec) - 10)]

    sec_specs: List[Tuple[str, Dict[str, List[DualBar]], DualDivConfig, bool]] = [
        ("D30_B2_DayTop_NoStop", sec_dual_16, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="none", enforce_t1=True), True),
        ("D30_B2_DayTop_Low0", sec_dual_16, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, enforce_t1=True), True),
        ("D30_B2_DayTop_Ratchet", sec_dual_16, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, trail_mode="sub_top_ratchet", enforce_t1=True), True),
        ("D30_B2_Ratchet_DivReset", sec_dual_16, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="div_reset", trail_mode="sub_top_ratchet", enforce_t1=True), True),
        ("D30_B2_Ratchet_DivReset_Cash0", sec_dual_16, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="div_reset", trail_mode="sub_top_ratchet", enforce_t1=True), False),
        ("D30_B2_Ratchet_NewBi", sec_dual_16, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="new_bi", trail_mode="sub_top_ratchet", enforce_t1=True), True),
        ("D30_B2_Ratchet_DivReset_L24", sec_dual_24, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="div_reset", trail_mode="sub_top_ratchet", enforce_t1=True), True),
        ("D30_B2_Ratchet_DivReset_Buf2", sec_dual_16, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.02, reentry_mode="div_reset", trail_mode="sub_top_ratchet", trail_buffer=0.02, enforce_t1=True), True),
        ("D30_B2_Strong50_DivReset", sec_dual_16, DualDivConfig(entry_mode="B2_only", big_bot_thr=0.50, sub_bot_thr=0.50, exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="div_reset", trail_mode="sub_top_ratchet", enforce_t1=True), True),
        ("D30_B12_Staged_S6_15d_DivRes", sec_dual_16, DualDivConfig(entry_mode="B1_and_B2", exit_mode="staged_50_100", stop_mode="struct_low_and_time", stop_buffer=0.02, max_hold_days=15, reentry_mode="div_reset", enforce_t1=True), True),
    ]
    p2_rows: List[Dict[str, Any]] = []
    for name, dmap, cfg, use_bond in sec_specs:
        r = run_dual_level_portfolio_rotation(
            dmap, cfg, max_positions=3, start_ts=start_ts_sec,
            safe_close_by_ts=bond_safe_map if use_bond else None, bars_per_day=8,
        )
        p2_rows.append({
            "strategy": name,
            "idle": "Bond10Y" if use_bond else "Cash0",
            "ann_return": r["ann_return"],
            "max_drawdown": r["max_drawdown"],
            "sharpe": r["sharpe"],
            "calmar": r["calmar"],
            "avg_exposure": r["avg_exposure"],
            "n_trades": r["n_trades"],
            "n_stops": r["n_stops"],
            "n_trails": r.get("n_trails", 0),
            "h1_sharpe": r["h1_sharpe"],
            "h2_sharpe": r["h2_sharpe"],
            "static_ann": r["static_ann"],
            "diff_ann_vs_static": r["diff_ann_vs_static"],
            "diff_sh_vs_static": r["diff_sh_vs_static"],
            "p_sh_gt_static": r["p_sh_gt_static"],
        })
        print(
            f"  [{name:<30}] ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
            f"exp={r['avg_exposure']:4.0%} tr={r['n_trades']:3d}(st={r['n_stops']:3d}/tl={r.get('n_trails',0):2d}) "
            f"H1/H2={r['h1_sharpe']:+.2f}/{r['h2_sharpe']:+.2f} | vsStatic(ΔAnn={r['diff_ann_vs_static']:+6.2%}, ΔSh={r['diff_sh_vs_static']:+.3f}, P={r['p_sh_gt_static']:.1%})",
            flush=True,
        )
    pd.DataFrame(p2_rows).to_csv(OUT_DIR / "M2_sec26_day30m_top3_portfolio.csv", index=False)

    # ==================== PART 3: 4 T+0 Cross-Asset Macro ETFs (ZERO T+1 Lock!) ====================
    print("\n--- PART 3: 4 只 T+0 跨资产宏观 ETF (黄金/标普/纳指/恒生, 零T+1锁仓, 闲置=10年国债) ---", flush=True)
    all_ts_mac = sorted({b.ts for bl in mac_dual_16.values() for b in bl})
    start_ts_mac = all_ts_mac[min(80, len(all_ts_mac) - 10)]

    p3_rows: List[Dict[str, Any]] = []
    # 3A. 4-Asset T+0 Top-2 Portfolio
    for name, dmap, cfg in (
        ("T0_Mac4_Top2_B2_NoStop", mac_dual_16, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="none", enforce_t1=False)),
        ("T0_Mac4_Top2_B2_Ratchet_DivRes", mac_dual_16, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="div_reset", trail_mode="sub_top_ratchet", enforce_t1=False)),
        ("T0_Mac4_Top2_B2_Ratchet_NewBi", mac_dual_16, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="new_bi", trail_mode="sub_top_ratchet", enforce_t1=False)),
        ("T0_Mac4_Top2_B2_DivRes_Buf2", mac_dual_24, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.02, reentry_mode="div_reset", trail_mode="sub_top_ratchet", trail_buffer=0.02, enforce_t1=False)),
        ("T0_Mac4_Top2_B12_Staged_DivRes", mac_dual_16, DualDivConfig(entry_mode="B1_and_B2", exit_mode="staged_50_100", stop_mode="struct_low_and_time", stop_buffer=0.02, max_hold_days=15, reentry_mode="div_reset", enforce_t1=False)),
    ):
        r = run_dual_level_portfolio_rotation(
            dmap, cfg, max_positions=2, start_ts=start_ts_mac, safe_close_by_ts=bond_safe_map, bars_per_day=8
        )
        p3_rows.append({
            "scope": "Portfolio_Top2",
            "asset": "ALL_4_T0",
            "strategy": name,
            "ann_return": r["ann_return"],
            "max_drawdown": r["max_drawdown"],
            "sharpe": r["sharpe"],
            "avg_exposure": r["avg_exposure"],
            "n_trades": r["n_trades"],
            "n_stops": r["n_stops"],
            "diff_ann_vs_static": r["diff_ann_vs_static"],
            "diff_sh_vs_static": r["diff_sh_vs_static"],
            "p_sh_gt_static": r["p_sh_gt_static"],
        })
        print(
            f"  [{name:<32}] ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
            f"exp={r['avg_exposure']:4.0%} tr={r['n_trades']:3d}(st={r['n_stops']:3d}) | vsStaticBond(ΔAnn={r['diff_ann_vs_static']:+6.2%}, ΔSh={r['diff_sh_vs_static']:+.3f}, P={r['p_sh_gt_static']:.1%})",
            flush=True,
        )

    # 3B. Individual T+0 Macro ETFs (Single-Asset via 1-slot portfolio rotation so div_reset + sub_top_ratchet apply!)
    print("\n--- PART 3B: 4 只 T+0 宏观 ETF 单标的明细 (B2 + 证伪止损 + 脉冲重置 + 30M顶锁底, 闲置=国债) ---", flush=True)
    cfg_t0_champ = DualDivConfig(
        entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0,
        reentry_mode="div_reset", trail_mode="sub_top_ratchet", enforce_t1=False,
    )
    cfg_t0_b12 = DualDivConfig(
        entry_mode="B1_and_B2", exit_mode="staged_50_100", stop_mode="struct_low_and_time", stop_buffer=0.02,
        max_hold_days=15, reentry_mode="div_reset", enforce_t1=False,
    )
    for code, lbl in T0_MACRO_ETFS:
        if code not in mac_dual_16:
            continue
        for sname, cfg in (("B2_Ratchet_DivReset", cfg_t0_champ), ("B12_Staged_DivReset", cfg_t0_b12)):
            r = run_dual_level_portfolio_rotation(
                {code: mac_dual_16[code]}, cfg, max_positions=1, start_ts=start_ts_mac,
                safe_close_by_ts=bond_safe_map, bars_per_day=8,
            )
            p3_rows.append({
                "scope": "Single_T0",
                "asset": f"{lbl}({code})",
                "strategy": sname,
                "ann_return": r["ann_return"],
                "max_drawdown": r["max_drawdown"],
                "sharpe": r["sharpe"],
                "avg_exposure": r["avg_exposure"],
                "n_trades": r["n_trades"],
                "n_stops": r["n_stops"],
                "diff_ann_vs_static": r["diff_ann_vs_static"],
                "diff_sh_vs_static": r["diff_sh_vs_static"],
                "p_sh_gt_static": r["p_sh_gt_static"],
            })
            print(
                f"  {lbl:<10} [{sname:<20}] ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
                f"exp={r['avg_exposure']:4.0%} tr={r['n_trades']:3d}(st={r['n_stops']:3d}) | vsStaticBond(ΔAnn={r['diff_ann_vs_static']:+6.2%}, ΔSh={r['diff_sh_vs_static']:+.3f}, P={r['p_sh_gt_static']:.1%})",
                flush=True,
            )
    pd.DataFrame(p3_rows).to_csv(OUT_DIR / "M3_macro4_t0_day30m.csv", index=False)
    print(f"\n日线 × 30M 双底共振全量实证完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
