"""Ablation study: Single-Industry Position Cap + Causal ATR Inverse-Volatility Sizing.

Evaluates portfolio risk-control combinations on Top300 + Rolling Top5% + Trailing-Stop 12/4/3
using the live `all + top800` 50/50 blended 1st-BSP quality model across:
- Bear market (`2026/09/22 ~ 2026/12/09`, CSI300 `-12.72%`)
- Nov rebound (`2026/11/02 ~ 2026/11/30`, CSI300 `+2.99%`)
- Full OOS window (`2026/09/10 ~ 2026/12/10`)
- Plus optional `all` baseline & `2nd` buy high-conviction check.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Common.ModelUniverse import EQUITY_UNIVERSE
from Debug.bsp_portfolio_backtest import (
    DEFAULT_BENCHMARK_CODE,
    DEFAULT_DB_PATH,
    BacktestConfig,
    load_bars_from_db,
    load_industry_map_from_db,
    load_oos_candidates_from_models,
    run_portfolio_backtest,
)

OUT_DIR = ROOT_DIR / "Debug" / "model_output" / "ablation_risk_sizing"


def build_risk_variants(
    *,
    start_time: str,
    end_time: str,
    regime_mode: str = "none",
    liquidity_top_n: int = 300,
) -> Dict[str, BacktestConfig]:
    base = dict(
        initial_capital=1_000_000.0,
        exec_mode="next_open",
        max_positions=10,
        allowed_groups=("first",),
        quality_top_pct=0.05,
        percentile_lookback_days=20,
        liquidity_top_n=liquidity_top_n,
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
        start_time=start_time,
        end_time=end_time,
    )
    return {
        "0_baseline_equal_nocap": BacktestConfig(**base),
        "1_ind_cap_1": BacktestConfig(**base, max_positions_per_industry=1),
        "2_ind_cap_2": BacktestConfig(**base, max_positions_per_industry=2),
        "3_ind_cap_3": BacktestConfig(**base, max_positions_per_industry=3),
        "4_atr_only": BacktestConfig(
            **base,
            position_sizing_mode="atr_inverse",
            atr_period=14,
            atr_ref_pct=0.018,
            atr_min_position_pct=0.03,
            atr_max_position_pct=0.15,
        ),
        "5_ind2_atr_15": BacktestConfig(
            **base,
            max_positions_per_industry=2,
            max_industry_weight=0.25,
            position_sizing_mode="atr_inverse",
            atr_period=14,
            atr_ref_pct=0.018,
            atr_min_position_pct=0.03,
            atr_max_position_pct=0.15,
        ),
        "6_ind2_atr_12": BacktestConfig(
            **base,
            max_positions_per_industry=2,
            max_industry_weight=0.20,
            position_sizing_mode="atr_inverse",
            atr_period=14,
            atr_ref_pct=0.018,
            atr_min_position_pct=0.04,
            atr_max_position_pct=0.12,
        ),
        "7_ind1_atr_15": BacktestConfig(
            **base,
            max_positions_per_industry=1,
            position_sizing_mode="atr_inverse",
            atr_period=14,
            atr_ref_pct=0.018,
            atr_min_position_pct=0.03,
            atr_max_position_pct=0.15,
        ),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("=== 加载线上 all+top800 融合 OOS 候选与行情 ===", flush=True)
    cands_blend, eff_start, eff_end = load_oos_candidates_from_models(
        universe=EQUITY_UNIVERSE,
        groups=("first",),
        sides=("buy",),
        use_quality_blend=True,
    )
    cands_single, _, _ = load_oos_candidates_from_models(
        universe=EQUITY_UNIVERSE,
        groups=("first",),
        sides=("buy",),
        use_quality_blend=False,
    )
    print(
        f"加载 OOS 候选: blend={len(cands_blend)}, single={len(cands_single)}, window={eff_start} ~ {eff_end}",
        flush=True,
    )

    all_codes = sorted({c.code for c in cands_blend})
    bars_by_code = load_bars_from_db(all_codes, start_date="2026-08-10", end_date="2026-12-12", kl_type="30M")
    bench_bars = load_bars_from_db([DEFAULT_BENCHMARK_CODE], start_date="2026-08-01", end_date="2026-12-12", kl_type="30M").get(
        DEFAULT_BENCHMARK_CODE, []
    )
    industry_map = load_industry_map_from_db(DEFAULT_DB_PATH)
    print(f"加载完成: codes={len(bars_by_code)}, industries={len(industry_map)} ({time.time() - t0:.1f}s)\n", flush=True)

    windows: List[Tuple[str, str, str]] = [
        ("Bear_0922_1209", "2026/09/22 10:00", "2026/12/09 15:00"),
        ("Nov_Rebound_1102_1130", "2026/11/02 10:00", "2026/11/30 15:00"),
        ("Full_OOS_0910_1210", eff_start or "2026/09/10 11:00", eff_end or "2026/12/10 15:00"),
    ]

    rows: List[Dict[str, Any]] = []
    for model_tag, cands in (("blend_all_top800", cands_blend), ("all_single", cands_single)):
        for win_name, w_start, w_end in windows:
            for regime_mode in ("none", "csi300_ma"):
                suite = build_risk_variants(start_time=w_start, end_time=w_end, regime_mode=regime_mode)
                print(f"--- [{model_tag}] {win_name} | regime={regime_mode} ---", flush=True)
                for v_name, cfg in suite.items():
                    res = run_portfolio_backtest(
                        cands,
                        bars_by_code,
                        cfg,
                        benchmark_bars=bench_bars,
                        db_path=DEFAULT_DB_PATH,
                        industry_by_code=industry_map,
                    )
                    m = res.metrics
                    row = {
                        "model": model_tag,
                        "window": win_name,
                        "regime": regime_mode,
                        "variant": v_name,
                        "total_return": m.get("total_return"),
                        "benchmark_return": m.get("benchmark_return"),
                        "excess_return": m.get("excess_return"),
                        "max_drawdown": m.get("max_drawdown"),
                        "sharpe_ratio": m.get("sharpe_ratio"),
                        "calmar_ratio": m.get("calmar_ratio"),
                        "trade_count": m.get("trade_count"),
                        "win_rate": m.get("win_rate"),
                        "profit_factor": m.get("profit_factor"),
                        "avg_exposure": m.get("avg_exposure"),
                        "blocked_by_industry": m.get("blocked_by_industry"),
                        "max_ind_pos": m.get("max_single_industry_positions"),
                        "max_ind_wt": m.get("max_single_industry_weight"),
                    }
                    rows.append(row)
                    print(
                        f"  {v_name:24s} | Ret={m['total_return']:+7.2%} Exc={m.get('excess_return') or 0:+7.2%} "
                        f"DD={m['max_drawdown']:+7.2%} Shp={m['sharpe_ratio']:5.2f} "
                        f"Trd={m['trade_count']:3d} WR={m['win_rate']:5.1%} PF={str(m.get('profit_factor')):>5s} "
                        f"Exp={m['avg_exposure']:5.1%} | BlkInd={m['blocked_by_industry']:3d} "
                        f"MaxInd={m['max_single_industry_positions']}({m['max_single_industry_weight']:.0%})",
                        flush=True,
                    )

    (OUT_DIR / "risk_sizing_ablation.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(rows).to_csv(OUT_DIR / "risk_sizing_ablation.csv", index=False)
    print(f"\n消融完成，结果已保存至: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
