"""
行业均占 / 行业轮动扫描脚本

复刻通达信「行业轮动」主图指标（卢老师方案）：
把多个行业板块的三线均占画在一张 0~100 图上，观察行业轮动。

看图三要素（卢老师）：
    1. 方向：向上（实线）还是向下（虚线）——胜率
    2. 位置：底部（冰点买）还是顶部（过热卖）——胜率
    3. 斜率：快速上穿多个行业的为该周期领头行业——赔率

指标口径（--metric）：
    price  : 价格宽度，板块内站上均线的股票占比
    volume : 量能宽度，板块内放量的股票占比（amount vs MA）
默认额外计算另一口径快照并输出「量价四象限榜」（共振/顶背离/底部放量/量缩）。

示例:
    # 37 个 ETF 成分股板块，短线均占轮动图 + 量价四象限榜（默认）
    .venv/Scripts/python.exe scripts/scan_industry_breadth.py

    # 量能宽度口径：板块内放量股票占比
    .venv/Scripts/python.exe scripts/scan_industry_breadth.py --metric volume

    # 中线/长线轮动图
    .venv/Scripts/python.exe scripts/scan_industry_breadth.py --line mid
    .venv/Scripts/python.exe scripts/scan_industry_breadth.py --line long

    # 东财行业口径（128 个行业），只画短线值 Top 15
    .venv/Scripts/python.exe scripts/scan_industry_breadth.py --source industry --top 15

    # 只输出排行表，不画图
    .venv/Scripts/python.exe scripts/scan_industry_breadth.py --no-plot
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from ChanAnalyzer.breadth import (
    LINE_CHOICES,
    VP_BOTTOM_VOLUME,
    VP_RESONANCE,
    VP_SHRINK,
    VP_TOP_DIVERGENCE,
    VP_VOL_FALL,
    WARMUP_DAYS,
    IndustryBreadth,
    calc_volume_price_divergence,
    detect_crosses,
    detect_double_crosses,
    zone_of,
)

PAIR_LABEL = {"short-mid": "短×中", "short-long": "短×长", "mid-long": "中×长"}

# 线名按指标口径区分：均占=价格宽度，量宽=量能宽度
LINE_NAME = {
    "price": {"short": "短线均占(N=5)", "mid": "中线均占(N=13)", "long": "长线均占(N=55)"},
    "volume": {"short": "短线量宽(N=5)", "mid": "中线量宽(N=13)", "long": "长线量宽(N=55)"},
}
METRIC_NAME = {"price": "价格宽度", "volume": "量能宽度"}

# 参考线：与通达信公式一致
REF_LINES = [(75, "过热", "#d62728"), (50, "中枢", "#b89b00"), (25, "冰点", "#2ca02c"), (10, "极冰", "#6b8e23")]


def setup_chinese_font():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "WenQuanYi Micro Hei"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def spread_labels(values: np.ndarray, min_gap: float, lo: float, hi: float) -> np.ndarray:
    """把右端行业标签纵向摊开，避免重叠（保持相对顺序，限制在 [lo, hi] 内）"""
    order = np.argsort(values)
    ys = np.clip(values[order], lo, hi)
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < min_gap:
            ys[i] = ys[i - 1] + min_gap
    if ys[-1] > hi:  # 超出顶部则从顶部向下回压
        ys[-1] = hi
        for i in range(len(ys) - 2, -1, -1):
            if ys[i + 1] - ys[i] < min_gap:
                ys[i] = ys[i + 1] - min_gap
    out = np.empty_like(ys)
    out[order] = ys
    return out


def plot_rotation(df: pd.DataFrame, line: str, out_path: Path, days: int, top: int | None = None, metric: str = "price"):
    """绘制行业轮动图：每个行业一条均占线，上升段实线、下降段虚线"""
    plt = setup_chinese_font()

    dates = sorted(df["date"].unique())
    keep_dates = dates[-days:] if days and len(dates) > days else dates
    data = df[df["date"].isin(keep_dates)]

    sectors = data["sector"].unique().tolist()
    if top is not None and len(sectors) > top:
        last_vals = data[data["date"] == data["date"].max()].set_index("sector")[line]
        sectors = last_vals.sort_values(ascending=False).head(top).index.tolist()

    fig, ax = plt.subplots(figsize=(16, 9))
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(sectors))]
    # 37+ 行业时 tab20 不够用，追加 tab20b
    if len(sectors) > 20:
        cmap2 = plt.get_cmap("tab20b")
        colors = colors[:20] + [cmap2(i % 20) for i in range(len(sectors) - 20)]

    last_date = data["date"].max()
    end_values, end_colors, end_names = [], [], []

    for i, sector in enumerate(sectors):
        g = data[data["sector"] == sector].sort_values("date")
        x = np.arange(len(g))
        y = g[line].to_numpy(dtype=float)
        color = colors[i]
        # 底：虚线细线（全部）
        ax.plot(x, y, linestyle=":", linewidth=1.2, color=color, alpha=0.85)
        # 上升段：实线（把上升段的起点前一点也纳入，保证线段连续）
        up = np.zeros(len(y), dtype=bool)
        up[1:] = np.diff(y) >= 0
        seg = up.copy()
        seg[:-1] |= up[1:]
        ax.plot(x, np.where(seg, y, np.nan), linewidth=2.2, color=color, solid_capstyle="round")

        last = g.iloc[-1]
        end_values.append(float(last[line]))
        end_colors.append(color)
        end_names.append(f"{sector} {last[line]:.1f}{'↑' if last[f'{line}_up'] else '↓'}")

    # 右端标签（摊开避免重叠）
    ylim_lo = min(np.nanmin(data[line]) - 5, -5)
    ylim_hi = max(np.nanmax(data[line]) + 5, 105)
    ax.set_ylim(ylim_lo, ylim_hi)
    margin = (ylim_hi - ylim_lo) * 0.02
    label_ys = spread_labels(
        np.array(end_values), (ylim_hi - ylim_lo) * 0.028, ylim_lo + margin, ylim_hi - margin
    )
    n_x = len(keep_dates) - 1
    for name, yy, color in zip(end_names, label_ys, end_colors):
        ax.annotate(
            name,
            xy=(n_x, yy),
            xytext=(8, 0),
            textcoords="offset points",
            color=color,
            fontsize=10,
            fontweight="bold",
            va="center",
            annotation_clip=False,
        )

    # 参考线
    for y, label, color in REF_LINES:
        ax.axhline(y, linestyle="--", linewidth=0.8, color=color, alpha=0.6)
        ax.text(0, y + 0.8, label, color=color, fontsize=9)

    # x 轴日期刻度
    tick_step = max(1, len(keep_dates) // 10)
    tick_pos = list(range(0, len(keep_dates), tick_step))
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([pd.Timestamp(keep_dates[i]).strftime("%m-%d") for i in tick_pos])

    ax.set_title(
        f"行业轮动图 · {METRIC_NAME[metric]} · {LINE_NAME[metric][line]} · 截至 {pd.Timestamp(last_date).strftime('%Y-%m-%d')}（实线=向上，虚线=向下）",
        fontsize=14,
    )
    ax.grid(axis="y", alpha=0.2)
    ax.margins(x=0.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def _plot_line_segments(ax, x, y, up_color, down_color, width, label):
    """按方向分段绘制：向上段 up_color 实线，向下段 down_color 实线"""
    up = np.zeros(len(y), dtype=bool)
    up[1:] = np.diff(y) >= 0
    seg_up = up.copy()
    seg_up[:-1] |= up[1:]
    seg_down = ~up
    seg_down[:-1] |= ~up[1:]
    ax.plot(x, np.where(seg_down, y, np.nan), linewidth=width, color=down_color)
    ax.plot(x, np.where(seg_up, y, np.nan), linewidth=width, color=up_color, label=label)
# 三线配色：与通达信公式一致（向上/向下）
DETAIL_LINE_STYLE = {
    "short": {"up": "#FF8080", "down": "#4080FF", "width": 1.8, "name": "短线占比"},
    "mid": {"up": "#FF00FF", "down": "#B89B00", "width": 2.4, "name": "中线占比"},
    "long": {"up": "#D62728", "down": "#2CA02C", "width": 3.2, "name": "长线占比"},
}


def _draw_three_line_panel(ax, g: pd.DataFrame, title: str):
    """画一个三线面板（价格宽度/量能宽度通用）：三线 + 交叉/双交叉标记 + 参考线"""
    x = np.arange(len(g))
    for line in LINE_CHOICES:
        st = DETAIL_LINE_STYLE[line]
        _plot_line_segments(ax, x, g[line].to_numpy(dtype=float), st["up"], st["down"], st["width"], st["name"])

    # 金叉/死叉标记（短×中 为主要情绪反转信号，其余对的交叉用更大标记）
    crosses = detect_crosses(g)
    g_dates = g["date"].reset_index(drop=True)
    for _, ev in crosses.iterrows():
        xi = int(g_dates.searchsorted(ev["date"]))
        is_golden = ev["kind"] == "golden"
        big = ev["pair"] != "short-mid"
        ax.scatter(
            xi,
            ev["value"],
            marker="^" if is_golden else "v",
            s=90 if big else 45,
            c="#D62728" if is_golden else "#2CA02C",
            edgecolors="white",
            linewidths=0.5,
            zorder=5,
            alpha=1.0 if ev["zone"] != "中位" else 0.45,
        )
    seqs = detect_double_crosses(g)
    for _, ev in seqs.iterrows():
        xi = int(g_dates.searchsorted(ev["date"]))
        is_up = ev["kind"] == "double_golden"
        ax.scatter(
            xi,
            ev["value"],
            marker="*",
            s=260,
            c="#D62728" if is_up else "#2CA02C",
            edgecolors="white",
            linewidths=0.6,
            zorder=6,
        )

    for y, label, color in REF_LINES:
        ax.axhline(y, linestyle="--", linewidth=0.8, color=color, alpha=0.6)
        ax.text(len(g) - 1, y + 0.8, f" {label}", color=color, fontsize=9, va="bottom")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.2)
    ax.set_title(title, fontsize=13)


def plot_sector_detail(df: pd.DataFrame, sector: str, out_path: Path, days: int, df_volume: pd.DataFrame | None = None):
    """单行业详情图：价格三线面板（+可选量能三线城市面板）+ 板块仓位（对应通达信「行业均占」副图指标）

    df 为价格宽度长表；df_volume 传入时增加量能宽度对照面板（量价对照，设计文档 4.3 节）。
    """
    plt = setup_chinese_font()

    g = df[df["sector"] == sector].sort_values("date")
    if g.empty:
        raise ValueError(f"没有行业 {sector} 的数据")
    if days and len(g) > days:
        g = g.iloc[-days:]
    gv = None
    if df_volume is not None:
        gv = df_volume[df_volume["sector"] == sector].sort_values("date")
        if gv.empty:
            gv = None
        elif days and len(gv) > days:
            gv = gv.iloc[-days:]

    n_panels = 3 if gv is not None else 2
    fig, axes = plt.subplots(
        n_panels, 1, figsize=(14, 11 if gv is not None else 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 3, 1][:n_panels], "hspace": 0.06},
    )
    ax1 = axes[0]
    ax2 = axes[-1]

    date_txt = pd.Timestamp(g['date'].iloc[-1]).strftime('%Y-%m-%d')
    _draw_three_line_panel(ax1, g, f"{sector} · 价格宽度（股票数 {int(g['stock_cnt'].iloc[-1])}，截至 {date_txt}）")
    if gv is not None:
        _draw_three_line_panel(axes[1], gv, f"{sector} · 量能宽度（板块内放量股票占比）")

    # 仓位副图
    x = np.arange(len(g))
    pos = g["position"].to_numpy(dtype=float)
    colors = np.where(np.r_[False, np.diff(pos) >= 0], "#D62728", "#2CA02C")
    ax2.bar(x, pos, color=colors, width=0.8, alpha=0.85)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("仓位%", fontsize=9)
    ax2.grid(alpha=0.2)

    tick_step = max(1, len(g) // 12)
    tick_pos = list(range(0, len(g), tick_step))
    ax2.set_xticks(tick_pos)
    ax2.set_xticklabels([pd.Timestamp(g["date"].iloc[i]).strftime("%m-%d") for i in tick_pos])

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def print_snapshot(snap: pd.DataFrame, slope_window: int = 5, metric: str = "price"):
    """打印最新交易日行业排行表（含 N 日斜率与排名变化）"""
    cols = ["sector", "stock_cnt", "short", "short_dir", "mid", "mid_dir", "long", "long_dir", "position"]
    tbl = snap[cols].copy()
    tbl.columns = ["行业", "股票数", "短线", "向", "中线", "向", "长线", "向", "仓位"]
    for c in ("短线", "中线", "长线", "仓位"):
        tbl[c] = tbl[c].map(lambda v: f"{v:6.1f}")
    tbl.insert(6, "短区", snap["short"].map(zone_of))
    if "chg" in snap:
        tbl[f"{slope_window}日变动"] = snap["chg"].map(lambda v: "-" if pd.isna(v) else f"{v:+.1f}")
        tbl["排名变化"] = snap["rank_chg"].map(lambda v: "-" if pd.isna(v) else f"{int(v):+d}")
    print(f"\n=== 行业{METRIC_NAME[metric]}排行（{pd.Timestamp(snap['date'].iloc[0]).strftime('%Y-%m-%d')}，按短线排序）===")
    print(tbl.to_string(index=False))

    # 重点提示：低位金叉候选 / 高位死叉候选 / 领涨行业
    print("\n--- 关注提示 ---")
    hot = snap[(snap["short"] >= 75) & snap["short_up"]]
    if len(hot):
        print("过热上行（赔率好但胜率降）:", "、".join(hot["sector"]))
    cold_up = snap[(snap["short"] < 35) & snap["short_up"]]
    if len(cold_up):
        print("冰点回升（冰买候选）:", "、".join(cold_up["sector"]))
    top_dead = snap[(snap["short"] >= 60) & ~snap["short_up"]]
    if len(top_dead):
        print("高位拐头（热卖候选）:", "、".join(top_dead["sector"]))
    full_pos = snap[snap["position"] >= 80]
    if len(full_pos):
        print("三线共振满仓信号:", "、".join(full_pos["sector"]))

    # 斜率榜：近 N 日排名上升最快的行业（卢老师: 穿越多个行业向上 = 领头行业，代表赔率）
    if "rank_chg" in snap:
        climbers = snap[(snap["rank_chg"] > 0) & snap["short_up"]].nlargest(5, "rank_chg")
        if len(climbers):
            print(
                "🚀 排名快升（赔率信号，领头行业候选）:",
                "、".join(f"{r.sector}(+{int(r.rank_chg)}名,变动{r.chg:+.1f})" for r in climbers.itertuples()),
            )


def _fmt0(v: float) -> str:
    """整数格式化，避免 -0.4 显示成 '-0'"""
    s = f"{v:.0f}"
    return "0" if s == "-0" else s


VP_STATE_DESC = {
    VP_RESONANCE: "健康主升，重仓候选",
    VP_TOP_DIVERGENCE: "上涨缺量，高位警惕回落",
    VP_BOTTOM_VOLUME: "冰买+量能确认，赔率最佳",
    VP_VOL_FALL: "非低位放量下跌，出货嫌疑",
    VP_SHRINK: "无人问津，空仓等待",
}


def print_vp_board(snap_price: pd.DataFrame, snap_volume: pd.DataFrame):
    """打印量价四象限榜（短线价格宽度 × 短线量宽方向组合，设计文档 3.3 节）"""
    vp = calc_volume_price_divergence(snap_price, snap_volume)
    if vp.empty:
        return
    print("\n--- 量价四象限榜（价=价格短线宽度，量=量能短线宽度）---")
    for state, desc in VP_STATE_DESC.items():
        sub = vp[vp["vp_state"] == state].sort_values("price_short", ascending=False)
        if not len(sub):
            continue
        items = "、".join(
            f"{r.sector}(价{_fmt0(r.price_short)}{'↑' if r.price_up else '↓'}"
            f"/量{_fmt0(r.volume_short)}{'↑' if r.volume_up else '↓'})"
            for r in sub.itertuples()
        )
        print(f"  {state}（{desc}）: {items}")


def print_cross_signals(df: pd.DataFrame, days: int = 5, show_all: bool = False):
    """打印最近 N 个交易日的交叉信号（金叉/死叉/双交叉序列）

    默认只显示有效信号：低位金叉 ✅、高位死叉 🔻、双交叉序列；
    show_all=True 时显示全部交叉（中位交叉多为噪声）。
    """
    dates = sorted(df["date"].unique())[-days:]
    crosses = detect_crosses(df)
    seqs = detect_double_crosses(df)
    recent = crosses[crosses["date"].isin(dates)]
    if not show_all:
        recent = recent[
            ((recent["kind"] == "golden") & (recent["zone"] == "低位"))
            | ((recent["kind"] == "dead") & (recent["zone"] == "高位"))
        ]
    recent_seqs = seqs[seqs["date"].isin(dates)] if len(seqs) else seqs

    print(f"\n--- 交叉信号（近 {days} 个交易日{'，全部' if show_all else '，仅有效信号'}）---")
    if len(recent_seqs):
        for _, ev in recent_seqs.sort_values("date").iterrows():
            tag = "🌟 中期主升确认（双金叉+长线翻红）" if ev["kind"] == "double_golden" else "⚠️ 中期主跌确认（双死叉+长线翻绿）"
            print(f"  {pd.Timestamp(ev['date']).strftime('%m-%d')}  {ev['sector']:<14} {tag}  长线={ev['value']:.1f}({ev['zone']})")
    if len(recent):
        for _, ev in recent.sort_values("date").iterrows():
            kind = "金叉" if ev["kind"] == "golden" else "死叉"
            mark = "✅" if (ev["kind"] == "golden" and ev["zone"] == "低位") else ("🔻" if (ev["kind"] == "dead" and ev["zone"] == "高位") else "·")
            print(f"  {pd.Timestamp(ev['date']).strftime('%m-%d')}  {ev['sector']:<14} {PAIR_LABEL[ev['pair']]}{kind:<4} {ev['zone']:<3} 值={ev['value']:.1f} {mark}")
    if not len(recent) and not len(recent_seqs):
        print("  无")


def _cut_warmup(df: pd.DataFrame) -> pd.DataFrame:
    """裁掉平滑 warmup 区间的失真数据"""
    dates = sorted(df["date"].unique())
    return df[df["date"] >= dates[min(WARMUP_DAYS, len(dates) - 1)]]


def main():
    parser = argparse.ArgumentParser(description="行业均占 / 行业轮动扫描")
    parser.add_argument("--source", choices=["etf", "industry"], default="etf", help="板块口径：etf=37个ETF成分股板块，industry=东财行业")
    parser.add_argument("--metric", choices=["price", "volume"], default="price", help="指标口径：price=价格宽度，volume=量能宽度（板块内放量股票占比）")
    parser.add_argument("--no-divergence", action="store_true", help="不计算另一口径快照，跳过量价四象限榜")
    parser.add_argument("--line", choices=LINE_CHOICES, default="short", help="轮动图画哪条线：short/mid/long（对应通达信参数 N=5/13/55）")
    parser.add_argument("--days", type=int, default=120, help="轮动图显示最近 N 个交易日（默认 120，0=全部）")
    parser.add_argument("--top", type=int, default=None, help="只画所选线最新值 Top N 的行业")
    parser.add_argument("--outdir", default="output/breadth", help="输出目录")
    parser.add_argument("--no-plot", action="store_true", help="只输出排行表，不画图")
    parser.add_argument("--save-csv", action="store_true", help="保存完整三线长表 CSV")
    parser.add_argument("--save-db", action="store_true", help="结果写入 industry_breadth_daily 表（按口径全量替换）")
    parser.add_argument("--sector", nargs="+", default=None, help="输出指定行业的三线+仓位详情图（可多个）")
    parser.add_argument("--sector-days", type=int, default=250, help="详情图显示最近 N 个交易日（默认 250，0=全部）")
    parser.add_argument("--cross-days", type=int, default=5, help="交叉信号回看最近 N 个交易日（默认 5）")
    parser.add_argument("--cross-all", action="store_true", help="显示全部交叉（默认只显示低位金叉/高位死叉/双交叉序列）")
    parser.add_argument("--slope-window", type=int, default=5, help="斜率/排名变化的回看窗口 N 个交易日（默认 5）")
    args = parser.parse_args()

    ib = IndustryBreadth()
    sectors = ib.load_sectors(args.source)
    print(f"板块口径: {args.source}，共 {len(sectors)} 个板块；指标口径: {args.metric}（{METRIC_NAME[args.metric]}）")
    df = ib.calc(sectors, metric=args.metric)
    df = _cut_warmup(df)

    if args.save_db:
        n = ib.save_to_db(df, args.source, metric=args.metric)
        print(f"已入库 {n} 行 -> industry_breadth_daily (source={args.source}, metric={args.metric})")

    snap = IndustryBreadth.latest_snapshot(df, line=args.line, slope_window=args.slope_window)
    print_snapshot(snap, slope_window=args.slope_window, metric=args.metric)
    print_cross_signals(df, days=args.cross_days, show_all=args.cross_all)

    # 量价四象限榜：需要价格/量能两套快照，双算成本约 ×2（可接受，可用 --no-divergence 关闭）
    df_other = None
    if not args.no_divergence:
        other = "volume" if args.metric == "price" else "price"
        df_other = _cut_warmup(ib.calc(sectors, metric=other))
        snap_other = IndustryBreadth.latest_snapshot(df_other, line="short", slope_window=args.slope_window)
        snap_p = snap if args.metric == "price" else snap_other
        snap_v = snap_other if args.metric == "price" else snap
        print_vp_board(snap_p, snap_v)

    outdir = Path(args.outdir)
    if args.save_csv:
        outdir.mkdir(parents=True, exist_ok=True)
        csv_path = outdir / f"breadth_{args.source}_{args.metric}_lines.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"\n完整三线长表已保存: {csv_path}")
        snap_path = outdir / f"breadth_{args.source}_{args.metric}_snapshot.csv"
        snap.to_csv(snap_path, index=False, encoding="utf-8-sig")
        print(f"最新快照已保存: {snap_path}")

    if args.sector:
        # 详情图主面板固定用价格宽度；当前口径为 volume 时另一口径（df_other）才是价格
        if args.metric == "price":
            df_price, df_vol = df, df_other
        else:
            df_price, df_vol = df_other, df
        for name in args.sector:
            pool = df_price if df_price is not None else df
            matched = [s for s in pool["sector"].unique() if name in s]
            if not matched:
                print(f"警告: 找不到行业 {name}，可用行业见排行表")
                continue
            for s in matched:
                png = outdir / f"detail_{args.source}_{s}.png"
                if df_price is None:  # --metric volume --no-divergence：主面板即量能
                    plot_sector_detail(df, s, png, days=args.sector_days)
                else:
                    plot_sector_detail(df_price, s, png, days=args.sector_days, df_volume=df_vol)
                print(f"详情图已保存: {png}")

    if not args.no_plot and not args.sector:
        png = outdir / f"rotation_{args.source}_{args.metric}_{args.line}.png"
        plot_rotation(df, args.line, png, days=args.days, top=args.top, metric=args.metric)
        print(f"轮动图已保存: {png}")


if __name__ == "__main__":
    main()
