"""Empirical Research: Strictly Causal `K_30M × K_5M` Dual-Bottom Resonance (`B2`) on Pure `T+0` ETFs.

Tests the user's exact fractal-scaling hypothesis:
  `K_WEEK : K_DAY = 5:1`  --->  `K_30M : K_5M = 6:1` (ONLY on `T+0` ETFs, zero T+1 lock!)

Evaluates 7 high-liquidity offensive `T+0` ETFs (`11,280` native `5M` bars & `1,880` native `30M` bars each,
`2025-12-25 ~ 2026-12-15`, `235` trading days = `78,960` asset·bars!) + `511260.SH` (`Bond_10Y` idle parking):
  - Group 1 — HK Synchronous `T+0` Cluster (live trading overlaps A-share hours!):
      `159920.SZ` (恒生ETF), `513180.SH` (恒生科技ETF), `513330.SH` (恒生互联ETF), `513120.SH` (港股创新药ETF)
  - Group 2 — Gold `T+0`: `518880.SH` (黄金ETF)
  - Group 3 — US QDII Control (US cash market closed during A-share daytime):
      `513500.SH` (标普500ETF), `513100.SH` (纳指ETF)

Strict Zero Look-Ahead Guarantees:
  - Every `5M` bar `ts` sees ONLY the latest COMPLETED `30M` bar with `ts_30m <= ts_5m`!
  - Decision at `5M` bar `i` close -> execution strictly at `5M` bar `i+1` open (`enforce_t1=False`).
  - Tests BOTH:
      * Full-Hold `T+0` (`flat_eod_hhmm=""`) — rides multi-day 30M waves
      * Zero-Overnight-Gap Intraday `T+0` (`flat_eod_hhmm="14:55"`) — strictly zero overnight gaps!
  - Tests BOTH realistic low-fee ETF friction (`2.0bps` one-way) AND conservative friction (`4.5bps` one-way)
    + `0bps` gross alpha diagnostic to separate signal alpha from execution drag!
"""
from __future__ import annotations

import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
)
from Debug.chan_t0_intraday import (
    IntradayBar,
    compute_causal_intraday_chan_signals,
    load_intraday_bars_by_codes,
)
from Debug.etf_rotation import compute_sma

OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "chan_30m_5m_t0"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HK_ETFS: Tuple[Tuple[str, str], ...] = (
    ("159920.SZ", "HK_HSI"),
    ("513180.SH", "HK_Tech"),
    ("513330.SH", "HK_Internet"),
    ("513120.SH", "HK_Pharma"),
)
GOLD_ETFS: Tuple[Tuple[str, str], ...] = (("518880.SH", "Gold"),)
US_ETFS: Tuple[Tuple[str, str], ...] = (
    ("513500.SH", "US_SP500"),
    ("513100.SH", "US_Nasdaq"),
)
ALL_OFFENSIVE: Tuple[Tuple[str, str], ...] = HK_ETFS + GOLD_ETFS + US_ETFS
SAFE_CODE = "511260.SH"


def _compute_one_symbol_signals(args: Tuple[str, List[IntradayBar], List[IntradayBar]]) -> Tuple[str, Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    code, b30, b5 = args
    s30 = compute_causal_intraday_chan_signals(b30, kl_type="30M", recent_bsp_bars=6)
    s5 = compute_causal_intraday_chan_signals(b5, kl_type="5M", recent_bsp_bars=6)
    return code, s30, s5


def _build_30m_5m_dual_bars(
    bars_5m: Sequence[IntradayBar],
    sigs_5m: Dict[str, Dict[str, float]],
    bars_30m: Sequence[IntradayBar],
    sigs_30m: Dict[str, Dict[str, float]],
    *,
    low_lookback_bars: int = 12,  # 12 × 5M = 1 hour structural bottom low
) -> List[DualBar]:
    """Strictly causal `K_30M (completed ts_30m <= ts_5m) × K_5M` DualBar series."""
    if not bars_5m or not bars_30m:
        return []

    cl30 = np.array([b.close for b in bars_30m], dtype=np.float64)
    ma60_30 = compute_sma(cl30, 60)
    ts30_list = [b.ts for b in bars_30m]
    above_ma60_30 = {ts30_list[i]: bool(math.isfinite(ma60_30[i]) and cl30[i] > ma60_30[i]) for i in range(len(ts30_list))}

    hi5 = np.array([b.high for b in bars_5m], dtype=np.float64)
    lo5 = np.array([b.low for b in bars_5m], dtype=np.float64)
    cl5 = np.array([b.close for b in bars_5m], dtype=np.float64)
    ma5_5 = compute_sma(cl5, 5)
    ma20_5 = compute_sma(cl5, 20)
    atr20_5 = compute_causal_atr(hi5, lo5, cl5, 20)

    out: List[DualBar] = []
    ptr = -1
    for i, b in enumerate(bars_5m):
        while ptr + 1 < len(ts30_list) and ts30_list[ptr + 1] <= b.ts:
            ptr += 1
        t30 = ts30_list[ptr] if ptr >= 0 else None
        s30 = sigs_30m.get(t30, {}) if t30 else {}
        s5 = sigs_5m.get(b.ts, {})
        s_low = float(np.min(lo5[max(0, i - low_lookback_bars + 1) : i + 1]))
        out.append(
            DualBar(
                ts=b.ts,
                date=b.date,
                open=float(b.open),
                high=float(b.high),
                low=float(b.low),
                close=float(b.close),
                big_bi_dir=float(s30.get("intra_bi_dir", 0.0)),
                big_above_ma=bool(above_ma60_30.get(t30, False)) if t30 else False,
                big_bot_div=float(s30.get("intra_bot_div_deg", 0.0)),
                big_top_div=float(s30.get("intra_top_div_deg", 0.0)),
                sub_bot_div=float(s5.get("intra_bot_div_deg", 0.0)),
                sub_top_div=float(s5.get("intra_top_div_deg", 0.0)),
                struct_low=s_low,
                atr20=float(atr20_5[i]),
                ma20=float(ma20_5[i]) if math.isfinite(ma20_5[i]) else 0.0,
                ma5=float(ma5_5[i]) if math.isfinite(ma5_5[i]) else 0.0,
                prev_close=float(cl5[i - 1]) if i > 0 else 0.0,
                prev_high=float(hi5[i - 1]) if i > 0 else 0.0,
                prev_low=float(lo5[i - 1]) if i > 0 else 0.0,
                sub_bi_dir=float(s5.get("intra_bi_dir", 0.0)),
                sub_down_bi_id=int(round(float(s5.get("intra_down_bi_start_idx", -1.0)))),
            )
        )
    return out


def _forward_audit(
    dual_by_code: Dict[str, List[DualBar]],
    *,
    warmup: int = 300,
    horizons: Sequence[Tuple[str, int]] = (("+30m(6b)", 6), ("+1H(12b)", 12), ("+2H(24b)", 24), ("+1D(48b)", 48), ("+3D(144b)", 144)),
) -> pd.DataFrame:
    sig_names = (
        "ALL_BARS",
        "Sub_5mBotDiv(>=0.35)",
        "Big_30mBotDiv(>=0.30)",
        "B1_30mUp_5mBot",
        "B2_Resonance(0.30/0.35)",
        "B2_Strong(0.50/0.50)",
        "Exit_5mTop(>=0.35)",
        "Exit_30mTop(>=0.45)",
        "Exit_BothTop(0.30/0.35)",
    )
    buckets = {sn: {hl: [] for hl, _ in horizons} for sn in sig_names}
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
                "Sub_5mBotDiv(>=0.35)": b.sub_bot_div >= 0.35,
                "Big_30mBotDiv(>=0.30)": b.big_bot_div >= 0.30,
                "B1_30mUp_5mBot": (b.big_bi_dir > 0.0) and (b.sub_bot_div >= 0.35),
                "B2_Resonance(0.30/0.35)": (b.big_bot_div >= 0.30) and (b.sub_bot_div >= 0.35),
                "B2_Strong(0.50/0.50)": (b.big_bot_div >= 0.50) and (b.sub_bot_div >= 0.50),
                "Exit_5mTop(>=0.35)": b.sub_top_div >= 0.35,
                "Exit_30mTop(>=0.45)": b.big_top_div >= 0.45,
                "Exit_BothTop(0.30/0.35)": (b.big_top_div >= 0.30) and (b.sub_top_div >= 0.35),
            }
            for sn, hit in flags.items():
                if not hit:
                    continue
                for hl, hb in horizons:
                    buckets[sn][hl].append((bl[i + 1 + hb].close / ep) - 1.0)

    rows = []
    h0 = horizons[0][0]
    for sn in sig_names:
        row: Dict[str, Any] = {"signal": sn, "n": len(buckets[sn][h0])}
        for hl, _ in horizons:
            arr = np.array(buckets[sn][hl], dtype=np.float64)
            row[f"{hl}_mean"] = round(float(np.mean(arr)), 5) if len(arr) else 0.0
            row[f"{hl}_wr"] = round(float(np.mean(arr > 0.0)), 4) if len(arr) else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    print("=" * 118, flush=True)
    print("纯 T+0 ETF 30M × 5M 双底共振 (6:1 分形对标周×日) 全量因果实证 — 港股同步系 / 黄金 / 美股QDII对照", flush=True)
    print("=" * 118, flush=True)

    all_codes = [c for c, _ in ALL_OFFENSIVE] + [SAFE_CODE]
    bars_30m = load_intraday_bars_by_codes(all_codes, kl_type="30M", db_path=DEFAULT_DB_PATH)
    bars_5m = load_intraday_bars_by_codes(all_codes, kl_type="5M", db_path=DEFAULT_DB_PATH)
    bond_safe_map = {b.ts: float(b.close) for b in bars_5m.get(SAFE_CODE, [])}
    bond_safe_map.update({b.date: float(b.close) for b in bars_5m.get(SAFE_CODE, [])})

    # Compute causal 30M & 5M Chan signals in parallel across all 7 offensive T+0 ETFs
    tasks = [(c, bars_30m[c], bars_5m[c]) for c, _ in ALL_OFFENSIVE if c in bars_30m and c in bars_5m]
    sigs_30m: Dict[str, Dict[str, Dict[str, float]]] = {}
    sigs_5m: Dict[str, Dict[str, Dict[str, float]]] = {}
    with ProcessPoolExecutor(max_workers=min(4, len(tasks))) as pool:
        for code, s30, s5 in pool.map(_compute_one_symbol_signals, tasks):
            sigs_30m[code] = s30
            sigs_5m[code] = s5

    dual_12 = {c: _build_30m_5m_dual_bars(bars_5m[c], sigs_5m[c], bars_30m[c], sigs_30m[c], low_lookback_bars=12) for c, _ in ALL_OFFENSIVE if c in sigs_5m}
    dual_24 = {c: _build_30m_5m_dual_bars(bars_5m[c], sigs_5m[c], bars_30m[c], sigs_30m[c], low_lookback_bars=24) for c, _ in ALL_OFFENSIVE if c in sigs_5m}
    print(f"完成 7 只 T+0 ETF (各 11,280 根 5M + 1,880 根 30M) 严格因果缠论预计算 ({time.time() - t0:.1f}s)", flush=True)

    # ==================== PART 1: Forward Return Audit by Market Microstructure Group ====================
    for grp_name, grp_etfs, fname in (
        ("港股同步 T+0 四剑客 (恒生/恒科/恒互/创新药, 白天正盘同步)", HK_ETFS, "T1a_hk4_30m5m_forward.csv"),
        ("黄金 T+0 (518880.SH)", GOLD_ETFS, "T1b_gold_30m5m_forward.csv"),
        ("美股 QDII 对照组 (标普500/纳指, 白天休市)", US_ETFS, "T1c_us2_30m5m_forward.csv"),
    ):
        print(f"\n--- PART 1: {grp_name} — 30M×5M 前瞻收益审计 (次根5M开盘入场) ---", flush=True)
        sub = {c: dual_12[c] for c, _ in grp_etfs if c in dual_12}
        df_f = _forward_audit(sub, warmup=300)
        df_f.to_csv(OUT_DIR / fname, index=False)
        for _, r in df_f.iterrows():
            print(
                f"  [{r['signal']:<24}] n={int(r['n']):5d} | +30m={r['+30m(6b)_mean']:+6.2%}({r['+30m(6b)_wr']:2.0%}) "
                f"+1H={r['+1H(12b)_mean']:+6.2%}({r['+1H(12b)_wr']:2.0%}) +2H={r['+2H(24b)_mean']:+6.2%}({r['+2H(24b)_wr']:2.0%}) "
                f"+1D={r['+1D(48b)_mean']:+6.2%}({r['+1D(48b)_wr']:2.0%}) +3D={r['+3D(144b)_mean']:+6.2%}({r['+3D(144b)_wr']:2.0%})",
                flush=True,
            )

    # ==================== PART 2: HK 4-ETF Synchronous T+0 Portfolio (Full-Hold vs Zero-Overnight 14:55, 0 / 2 / 4.5 bps) ====================
    print("\n--- PART 2: 港股同步 T+0 四剑客 Top-2 组合实战 (允许隔夜 vs 14:55强平零隔夜 × 0 / 2 / 4.5 bps 成本敏感性) ---", flush=True)
    hk_d12 = {c: dual_12[c] for c, _ in HK_ETFS}
    hk_d24 = {c: dual_24[c] for c, _ in HK_ETFS}
    all_ts_hk = sorted({b.ts for bl in hk_d12.values() for b in bl})
    start_ts_hk = all_ts_hk[300]

    p2_specs: List[Tuple[str, Dict[str, List[DualBar]], DualDivConfig, bool]] = [
        # Cost = 2.0 bps (realistic low-commission T+0 ETF)
        ("HK4_Full_B2_NoStop_2bp", hk_d12, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="none", enforce_t1=False, one_way_cost=0.0002), True),
        ("HK4_Full_B2_Ratchet_DivRes_2bp", hk_d12, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="div_reset", trail_mode="sub_top_ratchet", enforce_t1=False, one_way_cost=0.0002), True),
        ("HK4_Full_B2_Ratchet_DivRes_0bp", hk_d12, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="div_reset", trail_mode="sub_top_ratchet", enforce_t1=False, one_way_cost=0.0), True),
        ("HK4_Full_B2_Ratchet_DivRes_4.5bp", hk_d12, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="div_reset", trail_mode="sub_top_ratchet", enforce_t1=False, one_way_cost=0.00045), True),
        ("HK4_Full_B2_Ratchet_NewBi_2bp", hk_d12, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="new_bi", trail_mode="sub_top_ratchet", enforce_t1=False, one_way_cost=0.0002), True),
        ("HK4_Full_B2_L24_Buf1_DivRes_2bp", hk_d24, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.01, reentry_mode="div_reset", trail_mode="sub_top_ratchet", trail_buffer=0.01, enforce_t1=False, one_way_cost=0.0002), True),
        ("HK4_Full_B2_Strong50_DivRes_2bp", hk_d12, DualDivConfig(entry_mode="B2_only", big_bot_thr=0.50, sub_bot_thr=0.50, exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="div_reset", trail_mode="sub_top_ratchet", enforce_t1=False, one_way_cost=0.0002), True),
        ("HK4_Full_B12_Staged_DivRes_2bp", hk_d12, DualDivConfig(entry_mode="B1_and_B2", exit_mode="staged_50_100", stop_mode="struct_low_and_time", stop_buffer=0.01, max_hold_days=5, reentry_mode="div_reset", enforce_t1=False, one_way_cost=0.0002), True),
        # Strictly Intraday Zero-Overnight-Gap (`flat_eod_hhmm="14:55"`)
        ("HK4_Intraday1455_B2_DivRes_0bp", hk_d12, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="div_reset", trail_mode="sub_top_ratchet", enforce_t1=False, flat_eod_hhmm="14:55", one_way_cost=0.0), False),
        ("HK4_Intraday1455_B2_DivRes_2bp", hk_d12, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="div_reset", trail_mode="sub_top_ratchet", enforce_t1=False, flat_eod_hhmm="14:55", one_way_cost=0.0002), False),
        ("HK4_Intraday1455_B2_NoStop_2bp", hk_d12, DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="none", enforce_t1=False, flat_eod_hhmm="14:55", one_way_cost=0.0002), False),
        ("HK4_Intraday1455_B12_DivRes_2bp", hk_d12, DualDivConfig(entry_mode="B1_and_B2", exit_mode="staged_50_100", stop_mode="struct_low", stop_buffer=0.01, reentry_mode="div_reset", enforce_t1=False, flat_eod_hhmm="14:55", one_way_cost=0.0002), False),
    ]
    p2_rows: List[Dict[str, Any]] = []
    for name, dmap, cfg, use_bond in p2_specs:
        r = run_dual_level_portfolio_rotation(
            dmap, cfg, max_positions=2, start_ts=start_ts_hk,
            safe_close_by_ts=bond_safe_map if use_bond else None, bars_per_day=48,
        )
        p2_rows.append({
            "strategy": name,
            "idle": "Bond10Y" if use_bond else "Cash0",
            "ann_return": r["ann_return"],
            "max_drawdown": r["max_drawdown"],
            "sharpe": r["sharpe"],
            "avg_exposure": r["avg_exposure"],
            "n_trades": r["n_trades"],
            "n_stops": r["n_stops"],
            "n_trails": r.get("n_trails", 0),
            "h1_sharpe": r["h1_sharpe"],
            "h2_sharpe": r["h2_sharpe"],
            "diff_ann_vs_static": r["diff_ann_vs_static"],
            "diff_sh_vs_static": r["diff_sh_vs_static"],
            "p_sh_gt_static": r["p_sh_gt_static"],
        })
        print(
            f"  [{name:<33}] ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
            f"exp={r['avg_exposure']:4.0%} tr={r['n_trades']:3d}(st={r['n_stops']:3d}/tl={r.get('n_trails',0):2d}) "
            f"H1/H2={r['h1_sharpe']:+.2f}/{r['h2_sharpe']:+.2f} | vsStatic(ΔAnn={r['diff_ann_vs_static']:+6.2%}, ΔSh={r['diff_sh_vs_static']:+.3f}, P={r['p_sh_gt_static']:.1%})",
            flush=True,
        )
    pd.DataFrame(p2_rows).to_csv(OUT_DIR / "T2_hk4_30m5m_portfolio.csv", index=False)

    # ==================== PART 3: Per-Asset Breakdown (All 7 T+0 ETFs, Full-Hold vs Intraday 14:55, 0bp & 2bp) ====================
    print("\n--- PART 3: 7 只 T+0 ETF 单品种 30M×5M 明细 (B2_Ratchet_DivReset: 允许隔夜2bp vs 0bp毛收益 vs 14:55日内强平2bp) ---", flush=True)
    p3_rows: List[Dict[str, Any]] = []
    for code, lbl in ALL_OFFENSIVE:
        if code not in dual_12:
            continue
        for sname, cfg, use_bond in (
            ("Full_0bp_Gross", DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="div_reset", trail_mode="sub_top_ratchet", enforce_t1=False, one_way_cost=0.0), False),
            ("Full_2bp_Bond", DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="div_reset", trail_mode="sub_top_ratchet", enforce_t1=False, one_way_cost=0.0002), True),
            ("Intra1455_0bp", DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="div_reset", trail_mode="sub_top_ratchet", enforce_t1=False, flat_eod_hhmm="14:55", one_way_cost=0.0), False),
            ("Intra1455_2bp", DualDivConfig(entry_mode="B2_only", exit_mode="big_top", stop_mode="struct_low", stop_buffer=0.0, reentry_mode="div_reset", trail_mode="sub_top_ratchet", enforce_t1=False, flat_eod_hhmm="14:55", one_way_cost=0.0002), False),
        ):
            r = run_dual_level_portfolio_rotation(
                {code: dual_12[code]}, cfg, max_positions=1, start_ts=start_ts_hk,
                safe_close_by_ts=bond_safe_map if use_bond else None, bars_per_day=48,
            )
            p3_rows.append({
                "asset": f"{lbl}({code})",
                "mode": sname,
                "ann_return": r["ann_return"],
                "max_drawdown": r["max_drawdown"],
                "sharpe": r["sharpe"],
                "avg_exposure": r["avg_exposure"],
                "n_trades": r["n_trades"],
                "n_stops": r["n_stops"],
                "n_trails": r.get("n_trails", 0),
                "diff_ann_vs_static": r["diff_ann_vs_static"],
                "p_sh_gt_static": r["p_sh_gt_static"],
            })
            print(
                f"  {lbl:<12} [{sname:<15}] ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
                f"exp={r['avg_exposure']:4.0%} tr={r['n_trades']:3d}(st={r['n_stops']:3d}/tl={r.get('n_trails',0):2d}) | vsStatic(ΔAnn={r['diff_ann_vs_static']:+6.2%}, P={r['p_sh_gt_static']:.1%})",
                flush=True,
            )
    pd.DataFrame(p3_rows).to_csv(OUT_DIR / "T3_all7_t0_single_30m5m.csv", index=False)
    print(f"\n纯 T+0 ETF 30M×5M 全量实证完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
