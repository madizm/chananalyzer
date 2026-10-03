"""
个股三线红（RPS 相对强度）选股扫描

复刻通达信「个股三线红」选股公式（docs/行业均占/个股三线红.txt，陶博士体系）：
    长期强（RPS120|RPS250 > 85）+ 短期强（RPS50/20/5 至少 2 个 > 85）+ 接近一年新高（回撤<15%）

项目化增强：为每只入选股附上所在行业的「量价状态」（价格宽度×量能宽度四象限，
见 docs/行业均占/行业量能轮动设计.md），并单列「三体系共振」短名单
（个股三线红 ∩ 行业量价共振/底部放量）。

示例:
    # 最新交易日三线红选股（默认）
    .venv/Scripts/python.exe scripts/scan_rps.py

    # 指定交易日、保存 CSV
    .venv/Scripts/python.exe scripts/scan_rps.py --date 2026-09-24 --save-csv

    # 排除 ST/退市股，调整阈值
    .venv/Scripts/python.exe scripts/scan_rps.py --exclude-st --threshold 90
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from ChanAnalyzer.breadth import (
    DEFAULT_DB_PATH,
    VP_BOTTOM_VOLUME,
    VP_RESONANCE,
    IndustryBreadth,
)
from ChanAnalyzer.rps import (
    RPS_PERIODS,
    calc_rps_history,
    calc_rps_snapshot,
    save_rps_to_db,
    select_sanxianhong,
)

# 行业状态用于"共振"判定的前瞻集合
GOOD_STATES = (VP_RESONANCE, VP_BOTTOM_VOLUME)


def load_stock_info(db_path: str) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql("SELECT code, name, industry FROM stock_info", conn).set_index("code")


def load_etf_membership() -> dict:
    """code -> [ETF雷达板块名, ...]"""
    code2sectors: dict = {}
    for sector, codes in IndustryBreadth.load_etf_sectors().items():
        for c in codes:
            code2sectors.setdefault(c, []).append(sector)
    return code2sectors


def main():
    parser = argparse.ArgumentParser(description="个股三线红（RPS 相对强度）选股扫描")
    parser.add_argument("--date", default=None, help="评估交易日 YYYY-MM-DD（默认最新）")
    parser.add_argument("--threshold", type=float, default=85.0, help="RPS 达标阈值（默认 85）")
    parser.add_argument("--short-min", type=int, default=2, help="短期 RPS 达标个数下限（默认 2）")
    parser.add_argument("--near-high", type=float, default=0.85, help="距 250 日新高最小比例（默认 0.85）")
    parser.add_argument("--exclude-st", action="store_true", help="排除 ST/退市股")
    parser.add_argument("--top", type=int, default=80, help="主表最多显示 N 行（默认 80，0=全部）")
    parser.add_argument("--save-csv", action="store_true", help="保存完整结果 CSV")
    parser.add_argument("--outdir", default="output/rps", help="输出目录")
    parser.add_argument("--save-db", action="store_true", help="评估日结果写入 stock_rps_daily 表（按日期幂等替换）")
    parser.add_argument("--backfill", action="store_true", help="配合 --save-db：全历史回填（约 73 万行）")
    args = parser.parse_args()

    ib = IndustryBreadth()
    close = ib.load_field_matrix("close")
    high = ib.load_field_matrix("high")
    eval_date = pd.Timestamp(args.date) if args.date else close.index[-1]
    print(f"评估日: {eval_date.strftime('%Y-%m-%d')}，全市场 {close.shape[1]} 只股票，{close.shape[0]} 个交易日历史")

    snap = calc_rps_snapshot(close, high, date=eval_date)
    picks = select_sanxianhong(
        snap, threshold=args.threshold, short_min=args.short_min, near_high_min=args.near_high
    )
    picks = picks.dropna(subset=["near_high"])  # 当日无收盘（停牌）不参选
    # RPS250 历史不足时的提示（库内 < 251 个交易日）
    rps250_ok = picks["rps250"].notna().sum()
    if rps250_ok == 0:
        print("注意: 库内日线历史不足 251 个交易日，RPS250 全员不可用，长期条件实际由 RPS120 独担")

    # ---- 富化：名称/行业/ST ----
    info = load_stock_info(DEFAULT_DB_PATH)
    picks = picks.join(info, how="left")
    picks["name"] = picks["name"].fillna("-")
    picks["industry"] = picks["industry"].fillna("-")
    picks["is_st"] = picks["name"].str.contains("ST|退", regex=True)
    if args.exclude_st:
        picks = picks[~picks["is_st"]]

    # ---- 富化：行业量价状态（东财行业 + ETF 雷达两套）----
    date_str = eval_date.strftime("%Y-%m-%d")
    vp_ind = ib.sector_vp_states("industry", date_str)
    vp_etf = ib.sector_vp_states("etf", date_str)
    ind_state = vp_ind.set_index("sector")["vp_state"].to_dict() if len(vp_ind) else {}
    etf_state = vp_etf.set_index("sector")["vp_state"].to_dict() if len(vp_etf) else {}
    state_date = vp_ind["state_date"].iloc[0] if len(vp_ind) else "-"

    code2etf = load_etf_membership()
    picks["etf_sectors"] = [
        "、".join(f"{s}({etf_state.get(s, '-')})" for s in code2etf.get(code, []))
        for code in picks.index
    ]
    picks["ind_vp"] = picks["industry"].map(ind_state).fillna("-")

    # 三体系共振：东财行业 或 任一 ETF 雷达板块 处于 量价共振/底部放量
    def _resonant(row) -> bool:
        if row["ind_vp"] in GOOD_STATES:
            return True
        return any(etf_state.get(s) in GOOD_STATES for s in code2etf.get(row.name, []))

    picks["resonant"] = picks.apply(_resonant, axis=1)

    sel = picks[picks["selected"]].copy()
    # 排序：长期强度优先（RPS120 与 RPS250 取高者），并列看 RPS50
    sel["long_best"] = sel[["rps120", "rps250"]].max(axis=1, skipna=True)
    sel = sel.sort_values(["long_best", "rps50"], ascending=False)

    print(
        f"三线红入选 {len(sel)} / {len(picks)} 只"
        f"（行业量价状态取 {state_date}，口径 industry/etf）"
    )

    def _fmt_table(df: pd.DataFrame) -> str:
        tbl = pd.DataFrame(
            {
                "代码": df.index,
                "名称": df["name"],
                "东财行业": df["industry"],
                "行业量价": df["ind_vp"],
                "RPS5": df["rps5"].map(lambda v: "-" if pd.isna(v) else f"{v:.0f}"),
                "RPS20": df["rps20"].map(lambda v: "-" if pd.isna(v) else f"{v:.0f}"),
                "RPS50": df["rps50"].map(lambda v: "-" if pd.isna(v) else f"{v:.0f}"),
                "RPS120": df["rps120"].map(lambda v: "-" if pd.isna(v) else f"{v:.0f}"),
                "RPS250": df["rps250"].map(lambda v: "-" if pd.isna(v) else f"{v:.0f}"),
                "距新高": df["near_high"].map(lambda v: f"{(1 - v) * 100:.1f}%"),
                "ETF雷达": df["etf_sectors"],
            }
        )
        return tbl.to_string(index=False)

    show = sel if args.top == 0 else sel.head(args.top)
    print(f"\n=== 三线红选股（长期RPS{'|'.join(str(p) for p in (120, 250))}>{args.threshold:.0f} "
          f"+ 短期≥{args.short_min}个 + 距新高<{args.near_high:.0%}回撤）===")
    print(_fmt_table(show) if len(show) else "  无入选")
    if 0 < args.top < len(sel):
        print(f"  ... 其余 {len(sel) - args.top} 只见 CSV")

    res = sel[sel["resonant"]]
    print(f"\n=== 三体系共振（三线红 ∩ 行业量价共振/底部放量）：{len(res)} 只 ===")
    print(_fmt_table(res) if len(res) else "  无")

    if args.save_csv:
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        csv_path = outdir / f"sanxianhong_{date_str}.csv"
        sel.drop(columns=["long_best"]).to_csv(csv_path, index=True, encoding="utf-8-sig")
        print(f"\n完整结果已保存: {csv_path}")

    if args.save_db:
        hist = calc_rps_history(
            close, high,
            threshold=args.threshold, short_min=args.short_min, near_high_min=args.near_high,
        )
        if not args.backfill:
            hist = hist[hist["date"] == eval_date]
        n = save_rps_to_db(hist)
        scope = "全历史" if args.backfill else date_str
        print(f"已入库 {n} 行 -> stock_rps_daily（{scope}）")


if __name__ == "__main__":
    main()
