"""Full Empirical Validation of the Dual-Level Chan Divergence Strategy:
  - Buy 1 (B1): Big level UP + Sub level Bottom Divergence (大级别上涨，小级别底背离低吸)
  - Buy 2 (B2): Big level Bottom Divergence + Sub level Bottom Divergence (大小级别双底背离共振博拐点)
  - Sell:       Top Divergence (小级别顶背离 / 大级别顶背离 / 分级50%+100% / 大小双顶背离共振)

Tests BOTH timeframe pairs across 26 Curated Sector ETFs + 5 Macro Cross-Asset ETFs:
  - Pair A: `K_WEEK × K_DAY` (9 full years, 2018-03 ~ 2026-12)
  - Pair B: `K_DAY × K_60M` (2026 1 year, 233 trading days; strictly T-1 daily state + T+1 lock for A-share ETFs)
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
from Debug.chan_risk_control import paired_block_bootstrap_risk_test
from Debug.chan_t0_intraday import (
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

OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "chan_dual_level_div"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MACRO_ETFS: Tuple[Tuple[str, str, bool], ...] = (
    # (code, label, enforce_t1)
    ("518880.SH", "Gold", False),
    ("513500.SH", "US_SP500", False),
    ("513100.SH", "US_Nasdaq", False),
    ("159920.SZ", "HK_HSI", False),
    ("510300.SH", "CN_CSI300", True),
)
SAFE_CODE = "511260.SH"


def _build_week_day_dual_bars(
    bl: Sequence[DailyBar],
    sigs: Dict[str, Dict[str, float]],
    start_date: str = "2018-03-15",
) -> List[DualBar]:
    cl = np.array([b.close for b in bl], dtype=np.float64)
    ma60 = compute_sma(cl, 60)
    out: List[DualBar] = []
    for i, b in enumerate(bl):
        if b.date < start_date:
            continue
        s = sigs.get(b.date) or {}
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
            )
        )
    return out


def _build_day_60m_dual_bars(
    bars_60m: Sequence[Any],
    sigs_60m: Dict[str, Dict[str, float]],
    day_bars: Sequence[DailyBar],
    day_sigs: Dict[str, Dict[str, float]],
) -> List[DualBar]:
    cl = np.array([b.close for b in day_bars], dtype=np.float64)
    ma60 = compute_sma(cl, 60)
    day_ma_ok = {day_bars[i].date: bool(math.isfinite(ma60[i]) and day_bars[i].close > ma60[i]) for i in range(len(day_bars))}
    all_d = sorted(b.date for b in day_bars)
    prev_day = {all_d[i]: all_d[i - 1] for i in range(1, len(all_d))}

    out: List[DualBar] = []
    for b in bars_60m:
        pd_ = prev_day.get(b.date)
        ds = day_sigs.get(pd_, {}) if pd_ else {}
        isig = sigs_60m.get(b.ts, {})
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
            )
        )
    return out


def _forward_signal_audit(
    pair_name: str,
    dual_bars_by_code: Dict[str, List[DualBar]],
    horizons: Sequence[Tuple[str, int]],
    warm_bars: int = 40,
    sub_thr: float = 0.35,
    big_bot_thr: float = 0.30,
    big_top_thr: float = 0.45,
) -> List[Dict[str, Any]]:
    max_h = max(h for _, h in horizons)
    buckets: Dict[str, Dict[str, List[float]]] = {}
    for code, bl in dual_bars_by_code.items():
        for i in range(warm_bars, len(bl) - max_h):
            b = bl[i]
            entry_px = bl[i + 1].open
            if entry_px <= 0:
                continue
            tags = ["ALL_BARS"]
            if b.sub_bot_div >= sub_thr:
                tags.append(f"Sub_BotDiv>={sub_thr:.2f}")
            if b.big_bi_dir > 0 and b.sub_bot_div >= sub_thr:
                tags.append("B1_bi_up (BigBiUp & SubBotDiv)")
            if b.big_above_ma and b.sub_bot_div >= sub_thr:
                tags.append("B1_ma60 (Big>MA60 & SubBotDiv)")
            if b.big_bot_div >= big_bot_thr and b.sub_bot_div >= sub_thr:
                tags.append("B2_resonance (BigBotDiv & SubBotDiv)")
            if b.sub_top_div >= sub_thr:
                tags.append(f"Exit_SubTop>={sub_thr:.2f}")
            if b.big_top_div >= big_top_thr:
                tags.append(f"Exit_BigTop>={big_top_thr:.2f}")
            if b.big_top_div >= 0.30 and b.sub_top_div >= sub_thr:
                tags.append("Exit_BothTop (BigTop & SubTop)")

            for hlbl, h in horizons:
                ret = bl[i + h].close / entry_px - 1.0
                for tg in tags:
                    buckets.setdefault(tg, {k: [] for k, _ in horizons})[hlbl].append(ret)

    rows: List[Dict[str, Any]] = []
    for tg, hmap in buckets.items():
        n = len(hmap[horizons[0][0]])
        row: Dict[str, Any] = {"pair": pair_name, "signal": tg, "n": n}
        for hlbl, _ in horizons:
            arr = np.asarray(hmap[hlbl], dtype=np.float64)
            row[f"{hlbl}_mean"] = round(float(np.mean(arr)), 5) if len(arr) else 0.0
            row[f"{hlbl}_win"] = round(float(np.mean(arr > 0)), 4) if len(arr) else 0.0
        rows.append(row)
    return rows


def _eval_ew_sector_matrix(
    pair_name: str,
    sector_dual_bars: Dict[str, List[DualBar]],
    specs: Sequence[Tuple[str, DualDivConfig]],
    safe_close_by_ts: Optional[Dict[str, float]],
    safe_label: str,
    start_idx: int,
    bars_per_day: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for name, cfg in specs:
        res_list = []
        for c, bl in sector_dual_bars.items():
            r = run_dual_level_single_asset_backtest(
                bl, cfg, safe_close_by_ts=safe_close_by_ts, start_idx=start_idx, bars_per_day=bars_per_day
            )
            if "error" not in r:
                res_list.append(r)
        if not res_list:
            continue
        common_d = sorted(set.intersection(*(set(r["dates"]) for r in res_list)))
        if len(common_d) < 10:
            continue
        # Equal-weight portfolio across 26 independently traded sectors
        nav_maps = [dict(zip(r["dates"], r["daily_nav"])) for r in res_list]
        ew_nav = np.array([np.mean([m[d] / m[common_d[0]] for m in nav_maps]) for d in common_d], dtype=np.float64)
        ew_rets = np.diff(ew_nav) / ew_nav[:-1]

        # Exact same-exposure static benchmark across the exact same 26 sectors
        min_l = len(ew_rets)
        st_rets_list = []
        for r in res_list:
            dm = {d: i for i, d in enumerate(r["dates"])}
            st_nav_full = np.concatenate([[1.0], np.cumprod(1.0 + r["static_daily_returns"])])
            st_al = np.array([st_nav_full[dm[d]] / st_nav_full[dm[common_d[0]]] for d in common_d], dtype=np.float64)
            st_rets_list.append(st_al)
        st_ew_nav = np.mean(st_rets_list, axis=0)
        st_ew_rets = np.diff(st_ew_nav) / st_ew_nav[:-1]

        yrs = len(common_d) / 252.0
        ann = float(ew_nav[-1] ** (1.0 / yrs) - 1.0)
        mdd = float(np.min(ew_nav / np.maximum.accumulate(ew_nav) - 1.0))
        sh = float((np.mean(ew_rets) / max(np.std(ew_rets, ddof=1), 1e-12)) * math.sqrt(252.0))
        st_ann = float(st_ew_nav[-1] ** (1.0 / yrs) - 1.0)
        st_mdd = float(np.min(st_ew_nav / np.maximum.accumulate(st_ew_nav) - 1.0))
        st_sh = float((np.mean(st_ew_rets) / max(np.std(st_ew_rets, ddof=1), 1e-12)) * math.sqrt(252.0))
        bt = paired_block_bootstrap_risk_test(ew_rets, st_ew_rets, block_size=5, n_boot=1000)

        mid = min_l // 2
        h1_sh = float((np.mean(ew_rets[:mid]) / max(np.std(ew_rets[:mid], ddof=1), 1e-12)) * math.sqrt(252.0)) if mid >= 5 else 0.0
        h2_sh = float((np.mean(ew_rets[mid:]) / max(np.std(ew_rets[mid:], ddof=1), 1e-12)) * math.sqrt(252.0)) if (min_l - mid) >= 5 else 0.0

        all_trades = [t for r in res_list for t in r["trades"]]
        wins = [t["net_return"] for t in all_trades if t["net_return"] > 0]
        losses = [abs(t["net_return"]) for t in all_trades if t["net_return"] <= 0]
        wr = len(wins) / float(len(all_trades)) if all_trades else 0.0
        payoff = (float(np.mean(wins)) / max(float(np.mean(losses)), 1e-8)) if (wins and losses) else 0.0
        avg_hold = float(np.mean([t["hold_days"] for t in all_trades])) if all_trades else 0.0
        avg_tr_ret = float(np.mean([t["net_return"] for t in all_trades])) if all_trades else 0.0
        avg_exp = float(np.mean([r["avg_exposure"] for r in res_list]))

        row = {
            "pair": pair_name,
            "idle_mode": safe_label,
            "strategy": name,
            "ann_return": round(ann, 5),
            "max_drawdown": round(mdd, 5),
            "sharpe": round(sh, 3),
            "calmar": round(ann / max(abs(mdd), 1e-6), 3),
            "avg_exposure": round(avg_exp, 4),
            "total_trades": len(all_trades),
            "win_rate": round(wr, 4),
            "payoff_ratio": round(payoff, 2),
            "avg_hold_days": round(avg_hold, 1),
            "avg_trade_ret": round(avg_tr_ret, 5),
            "h1_sharpe": round(h1_sh, 3),
            "h2_sharpe": round(h2_sh, 3),
            "static_ann": round(st_ann, 5),
            "static_mdd": round(st_mdd, 5),
            "static_sharpe": round(st_sh, 3),
            "diff_ann_vs_static": round(ann - st_ann, 5),
            "diff_mdd_vs_static": round(mdd - st_mdd, 5),
            "diff_sh_vs_static": round(sh - st_sh, 3),
            "p_sh_gt_static": bt.get("prob_beat_sharpe"),
        }
        rows.append(row)
        print(
            f"  [{name:<28}] ann={ann:+6.2%} mdd={mdd:+6.2%} sh={sh:+.3f} exp={avg_exp:4.0%} tr={len(all_trades):4d} "
            f"WR={wr:4.0%} PF={payoff:4.2f}x hold={avg_hold:4.1f}d H1/H2={h1_sh:+.2f}/{h2_sh:+.2f} | "
            f"vsStatic({safe_label}: ΔAnn={ann-st_ann:+5.2%}, ΔSh={sh-st_sh:+.3f}, P={bt['prob_beat_sharpe']:.1%})",
            flush=True,
        )
    return rows


def main() -> None:
    t0 = time.time()
    print("=" * 108, flush=True)
    print("缠论双级别底背离买入(B1顺大逆小 + B2大底共振) × 顶背离卖出 — 9年(周×日) & 2026(日×60M) 全量实证", flush=True)
    print("=" * 108, flush=True)

    # 1. Load 9Y daily bars for 26 sectors + 5 macro ETFs + Bond_10Y
    all_idx, _ = load_tracked_index_daily_bars(codes=None, db_path=DEFAULT_DB_PATH)
    cur_sec_day = {c: all_idx[c] for c in CURATED_SECTOR_POOL if c in all_idx}
    macro_codes = [c for c, _, _ in MACRO_ETFS] + [SAFE_CODE]
    macro_day = load_etf_daily_bars_by_codes(macro_codes, db_path=DEFAULT_DB_PATH)
    bond_day_map = {b.date: float(b.close) for b in macro_day[SAFE_CODE]}

    # Compute 9Y causal weekly/daily Chan signals for all 31 assets
    sec_day_sigs = {c: compute_causal_weekly_and_dayseg_signals(bl) for c, bl in cur_sec_day.items()}
    macro_day_sigs = {c: compute_causal_weekly_and_dayseg_signals(macro_day[c]) for c, _, _ in MACRO_ETFS}
    print(f"完成 26 行业 + 5 宏观 ETF 9年日/周线因果缠论回放 ({time.time() - t0:.1f}s)", flush=True)

    sec_wd_dual = {c: _build_week_day_dual_bars(bl, sec_day_sigs[c]) for c, bl in cur_sec_day.items()}
    macro_wd_dual = {c: _build_week_day_dual_bars(macro_day[c], macro_day_sigs[c]) for c, _, _ in MACRO_ETFS}

    # ==================== SECTION A: PAIR A (`K_WEEK × K_DAY`, 9 FULL YEARS) ====================
    print("\n" + "=" * 108, flush=True)
    print("SECTION A: 周线 × 日线 (2018-03 ~ 2026-12 完整9年多牛熊)", flush=True)
    print("=" * 108, flush=True)

    fwd_wd = _forward_signal_audit("WEEKxDAY_26Sec", sec_wd_dual, horizons=[("5D", 5), ("10D", 10), ("20D", 20), ("60D", 60)], warm_bars=20)
    print("\n--- A1. 26行业 9年信号前瞻收益分布 (T收盘确认 -> T+1开盘入场) ---", flush=True)
    for r in fwd_wd:
        print(
            f"  {r['signal']:<36} n={r['n']:5d} | "
            f"+5D={r['5D_mean']:+6.2%}({r['5D_win']:4.0%}) "
            f"+10D={r['10D_mean']:+6.2%}({r['10D_win']:4.0%}) "
            f"+20D={r['20D_mean']:+6.2%}({r['20D_win']:4.0%}) "
            f"+60D={r['60D_mean']:+6.2%}({r['60D_win']:4.0%})",
            flush=True,
        )
    pd.DataFrame(fwd_wd).to_csv(OUT_DIR / "A1_week_day_forward_audit_9y.csv", index=False)

    wd_specs = [
        ("B1_biUp_ExitDayTop", DualDivConfig(entry_mode="B1_only", big_trend_def="bi_up", exit_mode="sub_top")),
        ("B1_MA60_ExitDayTop", DualDivConfig(entry_mode="B1_only", big_trend_def="ma60", exit_mode="sub_top")),
        ("B2_Resonance_ExitDayTop", DualDivConfig(entry_mode="B2_only", big_trend_def="bi_up", exit_mode="sub_top")),
        ("B2_Resonance_ExitWkTop", DualDivConfig(entry_mode="B2_only", big_trend_def="bi_up", exit_mode="big_top")),
        ("B12_biUp_ExitDayTop", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="sub_top")),
        ("B12_biUp_ExitWkTop", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="big_top")),
        ("B12_biUp_ExitStaged50", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="staged_50_100")),
        ("B12_biUp_ExitBothTop", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="both_top")),
        ("B12_MA60_ExitDayTop", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="ma60", exit_mode="sub_top")),
        ("B12_MA60_ExitWkTop", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="ma60", exit_mode="big_top")),
        ("B12_MA60_ExitStaged50", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="ma60", exit_mode="staged_50_100")),
    ]

    print("\n--- A2. 26行业独立交易等权汇总 (9年, 空仓=0%现金 vs 等仓位静态现金酸测) ---", flush=True)
    a2_rows_cash = _eval_ew_sector_matrix("WEEKxDAY_9Y", sec_wd_dual, wd_specs, None, "Cash0", start_idx=0, bars_per_day=1)
    print("\n--- A2b. 26行业独立交易等权汇总 (9年, 空仓=10年国债 vs 等仓位静态国债酸测) ---", flush=True)
    a2_rows_bond = _eval_ew_sector_matrix("WEEKxDAY_9Y", sec_wd_dual, wd_specs, bond_day_map, "Bond10Y", start_idx=0, bars_per_day=1)
    pd.DataFrame(a2_rows_cash + a2_rows_bond).to_csv(OUT_DIR / "A2_week_day_26sec_ew_9y.csv", index=False)

    print("\n--- A3. 26行业 Top3 横截面轮动池版 (9年: 触发B1/B2最强Top3入选, 顶背离退出补位) ---", flush=True)
    a3_rows: List[Dict[str, Any]] = []
    for name, cfg in wd_specs:
        for safe_lbl, smap in (("Cash0", None), ("Bond10Y", bond_day_map)):
            pr = run_dual_level_portfolio_rotation(sec_wd_dual, cfg, max_positions=3, safe_close_by_ts=smap, bars_per_day=1)
            a3_rows.append({"pair": "WEEKxDAY_9Y", "idle_mode": safe_lbl, "strategy": name, **{k: v for k, v in pr.items() if k not in ("dates", "daily_nav", "daily_returns")}})
            if safe_lbl == "Cash0":
                print(
                    f"  [Top3 {name:<23}] ann={pr['ann_return']:+6.2%} mdd={pr['max_drawdown']:+6.2%} sh={pr['sharpe']:+.3f} "
                    f"exp={pr['avg_exposure']:4.0%} tr={pr['n_trades']:3d} H1/H2={pr['h1_sharpe']:+.2f}/{pr['h2_sharpe']:+.2f} | "
                    f"vsStaticCash(ΔAnn={pr['diff_ann_vs_static']:+5.2%}, ΔSh={pr['diff_sh_vs_static']:+.3f}, P={pr['p_sh_gt_static']:.1%})",
                    flush=True,
                )
    pd.DataFrame(a3_rows).to_csv(OUT_DIR / "A3_week_day_top3_rotation_9y.csv", index=False)

    print("\n--- A4. 5 只宏观跨资产 ETF 9年独立实证 (周×日: 空仓=10年国债 vs 等仓位静态国债) ---", flush=True)
    a4_rows: List[Dict[str, Any]] = []
    for code, label, _t1 in MACRO_ETFS:
        for sname, cfg in (
            ("B12_MA60_ExitDayTop", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="ma60", exit_mode="sub_top")),
            ("B12_MA60_ExitWkTop", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="ma60", exit_mode="big_top")),
            ("B12_MA60_ExitStaged50", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="ma60", exit_mode="staged_50_100")),
            ("B2_Only_ExitWkTop", DualDivConfig(entry_mode="B2_only", big_trend_def="ma60", exit_mode="big_top")),
        ):
            r = run_dual_level_single_asset_backtest(macro_wd_dual[code], cfg, safe_close_by_ts=bond_day_map, start_idx=0, bars_per_day=1)
            a4_rows.append({"pair": "WEEKxDAY_9Y", "asset": label, "code": code, "strategy": sname, **{k: v for k, v in r.items() if k not in ("dates", "daily_nav", "daily_returns", "static_daily_returns", "trades")}})
            print(
                f"  {label:<10} [{sname:<22}] ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
                f"exp={r['avg_exposure']:4.0%} tr={r['n_trades']:2d} WR={r['win_rate']:4.0%} PF={r['payoff_ratio']:4.2f}x | "
                f"vsStaticBond(ΔAnn={r['diff_ann_vs_static']:+5.2%}, ΔSh={r['diff_sh_vs_static']:+.3f}, P={r['p_sh_gt_static']:.1%})",
                flush=True,
            )
    pd.DataFrame(a4_rows).to_csv(OUT_DIR / "A4_week_day_macro_etfs_9y.csv", index=False)

    # ==================== SECTION B: PAIR B (`K_DAY × K_60M`, 2026 1 YEAR) ====================
    print("\n" + "=" * 108, flush=True)
    print("SECTION B: 日线 × 60M (2026-01 ~ 2026-12 近1年233交易日, 严格T-1日线状态 + A股T+1锁仓)", flush=True)
    print("=" * 108, flush=True)

    t_b = time.time()
    all_32_codes = list(CURATED_SECTOR_POOL) + macro_codes
    bars_30m_all = load_intraday_bars_by_codes(all_32_codes, kl_type="30M", db_path=DEFAULT_DB_PATH)
    bars_60m_all = {c: aggregate_30m_to_60m_bars(bars_30m_all[c]) for c in all_32_codes if c in bars_30m_all}
    bond_60m_map = {b.ts: float(b.close) for b in bars_60m_all[SAFE_CODE]}
    bond_60m_map.update(bond_day_map)

    sec_60m_sigs = {c: compute_causal_intraday_chan_signals(bars_60m_all[c], kl_type="60M", recent_bsp_bars=6) for c in CURATED_SECTOR_POOL if c in bars_60m_all}
    macro_60m_sigs = {c: compute_causal_intraday_chan_signals(bars_60m_all[c], kl_type="60M", recent_bsp_bars=6) for c, _, _ in MACRO_ETFS if c in bars_60m_all}
    print(f"完成 26 行业 + 5 宏观 ETF 60M 精确合成与因果缠论回放 ({time.time() - t_b:.1f}s)", flush=True)

    sec_d60_dual = {
        c: _build_day_60m_dual_bars(bars_60m_all[c], sec_60m_sigs[c], cur_sec_day[c], sec_day_sigs[c])
        for c in CURATED_SECTOR_POOL
        if c in bars_60m_all
    }
    macro_d60_dual = {
        c: _build_day_60m_dual_bars(bars_60m_all[c], macro_60m_sigs[c], macro_day[c], macro_day_sigs[c])
        for c, _, _ in MACRO_ETFS
        if c in bars_60m_all
    }

    fwd_d60 = _forward_signal_audit("DAYx60M_26Sec", sec_d60_dual, horizons=[("1D", 4), ("2D", 8), ("5D", 20), ("10D", 40)], warm_bars=60, big_bot_thr=0.25, big_top_thr=0.35)
    print("\n--- B1. 26行业 2026 日线×60M 前瞻收益分布 (严格T-1日线状态 -> 下根60M开盘入场) ---", flush=True)
    for r in fwd_d60:
        print(
            f"  {r['signal']:<36} n={r['n']:5d} | "
            f"+1D={r['1D_mean']:+6.2%}({r['1D_win']:4.0%}) "
            f"+2D={r['2D_mean']:+6.2%}({r['2D_win']:4.0%}) "
            f"+5D={r['5D_mean']:+6.2%}({r['5D_win']:4.0%}) "
            f"+10D={r['10D_mean']:+6.2%}({r['10D_win']:4.0%})",
            flush=True,
        )
    pd.DataFrame(fwd_d60).to_csv(OUT_DIR / "B1_day_60m_forward_audit_2026.csv", index=False)

    d60_specs = [
        ("B1_biUp_Exit60mTop", DualDivConfig(entry_mode="B1_only", big_trend_def="bi_up", exit_mode="sub_top", big_bot_thr=0.25, big_top_thr=0.35, enforce_t1=True)),
        ("B1_MA60_Exit60mTop", DualDivConfig(entry_mode="B1_only", big_trend_def="ma60", exit_mode="sub_top", big_bot_thr=0.25, big_top_thr=0.35, enforce_t1=True)),
        ("B2_Resonance_Exit60mTop", DualDivConfig(entry_mode="B2_only", big_trend_def="bi_up", exit_mode="sub_top", big_bot_thr=0.25, big_top_thr=0.35, enforce_t1=True)),
        ("B2_Resonance_ExitDayTop", DualDivConfig(entry_mode="B2_only", big_trend_def="bi_up", exit_mode="big_top", big_bot_thr=0.25, big_top_thr=0.35, enforce_t1=True)),
        ("B12_biUp_Exit60mTop", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="sub_top", big_bot_thr=0.25, big_top_thr=0.35, enforce_t1=True)),
        ("B12_biUp_ExitDayTop", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="big_top", big_bot_thr=0.25, big_top_thr=0.35, enforce_t1=True)),
        ("B12_biUp_ExitStaged50", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="staged_50_100", big_bot_thr=0.25, big_top_thr=0.35, enforce_t1=True)),
        ("B12_biUp_ExitBothTop", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="bi_up", exit_mode="both_top", big_bot_thr=0.25, big_top_thr=0.35, enforce_t1=True)),
        ("B12_MA60_Exit60mTop", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="ma60", exit_mode="sub_top", big_bot_thr=0.25, big_top_thr=0.35, enforce_t1=True)),
        ("B12_MA60_ExitDayTop", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="ma60", exit_mode="big_top", big_bot_thr=0.25, big_top_thr=0.35, enforce_t1=True)),
        ("B12_MA60_ExitStaged50", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="ma60", exit_mode="staged_50_100", big_bot_thr=0.25, big_top_thr=0.35, enforce_t1=True)),
    ]

    print("\n--- B2. 26行业 2026 日线×60M 独立交易等权汇总 (空仓=0%现金 vs 等仓位静态现金, T+1锁仓) ---", flush=True)
    b2_cash = _eval_ew_sector_matrix("DAYx60M_2026", sec_d60_dual, d60_specs, None, "Cash0", start_idx=60, bars_per_day=4)
    print("\n--- B2b. 26行业 2026 日线×60M Top3 动态轮动池版 (空仓=0%现金, T+1锁仓) ---", flush=True)
    start_ts_60 = sorted({b.ts for bl in sec_d60_dual.values() for b in bl})[60]
    b2_rot: List[Dict[str, Any]] = []
    for name, cfg in d60_specs:
        pr = run_dual_level_portfolio_rotation(sec_d60_dual, cfg, max_positions=3, safe_close_by_ts=None, start_ts=start_ts_60, bars_per_day=4)
        b2_rot.append({"pair": "DAYx60M_2026", "idle_mode": "Cash0", "strategy": name, **{k: v for k, v in pr.items() if k not in ("dates", "daily_nav", "daily_returns")}})
        print(
            f"  [Top3 {name:<23}] ann={pr['ann_return']:+6.2%} mdd={pr['max_drawdown']:+6.2%} sh={pr['sharpe']:+.3f} "
            f"exp={pr['avg_exposure']:4.0%} tr={pr['n_trades']:3d} | "
            f"vsStaticCash(ΔAnn={pr['diff_ann_vs_static']:+5.2%}, ΔSh={pr['diff_sh_vs_static']:+.3f}, P={pr['p_sh_gt_static']:.1%})",
            flush=True,
        )
    pd.DataFrame(b2_cash).to_csv(OUT_DIR / "B2_day_60m_26sec_ew_2026.csv", index=False)
    pd.DataFrame(b2_rot).to_csv(OUT_DIR / "B2b_day_60m_top3_rotation_2026.csv", index=False)

    print("\n--- B3. 5 只宏观跨资产 ETF 2026 日线×60M 独立实证 (空仓=10年国债, 黄金/美股/恒生允许T+0) ---", flush=True)
    b3_rows: List[Dict[str, Any]] = []
    for code, label, t1_flag in MACRO_ETFS:
        if code not in macro_d60_dual or len(macro_d60_dual[code]) <= 65:
            print(f"  {label:<10} [SKIP: insufficient 60M bars for {code}]", flush=True)
            continue
        for sname, cfg in (
            ("B12_MA60_Exit60mTop", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="ma60", exit_mode="sub_top", big_bot_thr=0.25, big_top_thr=0.35, enforce_t1=t1_flag)),
            ("B12_MA60_ExitDayTop", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="ma60", exit_mode="big_top", big_bot_thr=0.25, big_top_thr=0.35, enforce_t1=t1_flag)),
            ("B12_MA60_ExitStaged50", DualDivConfig(entry_mode="B1_and_B2", big_trend_def="ma60", exit_mode="staged_50_100", big_bot_thr=0.25, big_top_thr=0.35, enforce_t1=t1_flag)),
            ("B2_Only_Exit60mTop", DualDivConfig(entry_mode="B2_only", big_trend_def="ma60", exit_mode="sub_top", big_bot_thr=0.25, big_top_thr=0.35, enforce_t1=t1_flag)),
        ):
            r = run_dual_level_single_asset_backtest(macro_d60_dual[code], cfg, safe_close_by_ts=bond_60m_map, start_idx=60, bars_per_day=4)
            if "error" in r:
                continue
            b3_rows.append({"pair": "DAYx60M_2026", "asset": label, "code": code, "strategy": sname, **{k: v for k, v in r.items() if k not in ("dates", "daily_nav", "daily_returns", "static_daily_returns", "trades")}})
            print(
                f"  {label:<10} [{sname:<22}] ann={r['ann_return']:+6.2%} mdd={r['max_drawdown']:+6.2%} sh={r['sharpe']:+.3f} "
                f"exp={r['avg_exposure']:4.0%} tr={r['n_trades']:2d} WR={r['win_rate']:4.0%} PF={r['payoff_ratio']:4.2f}x | "
                f"vsStaticBond(ΔAnn={r['diff_ann_vs_static']:+5.2%}, ΔSh={r['diff_sh_vs_static']:+.3f}, P={r['p_sh_gt_static']:.1%})",
                flush=True,
            )
    pd.DataFrame(b3_rows).to_csv(OUT_DIR / "B3_day_60m_macro_etfs_2026.csv", index=False)

    print(f"\n双级别底背离买入 × 顶背离卖出全量实证完成 ({time.time() - t0:.1f}s)，输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
