"""One-command Daily Post-Close Sync & Next-Open Order Sheet Generator for All-Weather + 5-Tranche ETF Rotation.

Designed to run once every trading day after 15:05:
  1. Incrementally fetches recent DAY bars via local TDX (`CTdxAPI`) for the 26 curated sector indices,
     CSI300 (`000300.SH`), and 9 flagship cross-asset ETFs (~1.5s total; skippable with `--skip-fetch`).
  2. Steps all 5-Tranche ETF rotation & Cross-Asset All-Weather (B4/A4/B7) shadow accounts idempotently.
  3. Prints & saves an actionable Tomorrow-Open Order Sheet scaled to `--capital` (default ¥1,000,000).
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Debug.allweather_paper_trading import step_all_aw_paper_accounts
from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from Debug.etf_paper_trading import step_all_etf_paper_accounts
from Debug.etf_rotation import CURATED_SECTOR_POOL
from scripts.backfill_cross_asset_etfs import CROSS_ASSET_ETFS, CROSS_ASSET_ETF_INDUSTRY
from web.allweather_paper_payload import build_aw_paper_dashboard
from web.etf_paper_payload import build_etf_paper_dashboard


def incremental_fetch_daily_bars(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    lookback_calendar_days: int = 30,
) -> Dict[str, Any]:
    """Incrementally fetch latest DAY bars via local TDX for 26 curated sector indices + CSI300 + 9 cross-asset ETFs."""
    from Common.CEnum import AUTYPE, DATA_FIELD, KL_TYPE
    from DataAPI.TdxAPI import CTdxAPI

    end_dt = datetime.now() + timedelta(days=1)
    begin_dt = datetime.now() - timedelta(days=max(10, int(lookback_calendar_days)))
    begin_str = begin_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

    codes = sorted(set(CURATED_SECTOR_POOL) | {"000300.SH"} | {c for c, _, _ in CROSS_ASSET_ETFS})
    CTdxAPI.do_init()
    ok = 0
    total_inserted = 0
    fails: List[str] = []
    try:
        with sqlite3.connect(db_path) as conn:
            for code, name, role in CROSS_ASSET_ETFS:
                conn.execute(
                    "INSERT OR IGNORE INTO stock_info (code, name, industry, area, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (code, name, CROSS_ASSET_ETF_INDUSTRY, role, now_str),
                )
            for code in codes:
                try:
                    api = CTdxAPI(
                        code,
                        k_type=KL_TYPE.K_DAY,
                        begin_date=begin_str,
                        end_date=end_str,
                        autype=AUTYPE.QFQ,
                    )
                    klus = list(api.get_kl_data())
                    if not klus:
                        fails.append(f"{code}(empty)")
                        continue
                    rows = []
                    for klu in klus:
                        d_slash = f"{klu.time.year:04d}/{klu.time.month:02d}/{klu.time.day:02d}"
                        ts_str = f"{klu.time.year:04d}-{klu.time.month:02d}-{klu.time.day:02d} 00:00:00"
                        metric = getattr(klu.trade_info, "metric", {}) or {}
                        rows.append(
                            (
                                code,
                                "DAY",
                                d_slash,
                                ts_str,
                                float(klu.open),
                                float(klu.high),
                                float(klu.low),
                                float(klu.close),
                                float(metric.get(DATA_FIELD.FIELD_VOLUME) or 0.0),
                                float(metric[DATA_FIELD.FIELD_TURNOVER]) if metric.get(DATA_FIELD.FIELD_TURNOVER) is not None else None,
                                float(metric[DATA_FIELD.FIELD_TURNRATE]) if metric.get(DATA_FIELD.FIELD_TURNRATE) is not None else None,
                                now_str,
                                now_str,
                            )
                        )
                    before = conn.total_changes
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO kline_data (
                            code, kl_type, date, timestamp,
                            open, high, low, close, volume, amount, turnover_rate,
                            created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        rows,
                    )
                    total_inserted += conn.total_changes - before
                    ok += 1
                except Exception as exc:
                    fails.append(f"{code}({exc})")
            conn.commit()
    finally:
        CTdxAPI.do_close()
    return {"fetched_ok": ok, "total_codes": len(codes), "new_rows": total_inserted, "failures": fails}


def build_daily_order_sheet_markdown(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    account_id: str = "aw_global_rp_b4",
    capital: float = 1_000_000.0,
) -> str:
    """Build a crisp, actionable Markdown next-open order sheet scaled to `capital`."""
    aw_dash = build_aw_paper_dashboard(account_id=account_id, db_path=db_path)
    etf_dash = build_etf_paper_dashboard(account_id="etf_multimom_invvol_5t", db_path=db_path, include_ranking=True)
    if not aw_dash.get("available"):
        raise RuntimeError(aw_dash.get("message") or "全天候模拟盘不可用")

    sel = aw_dash["selected_account"]
    k = sel["kpis"]
    plan = aw_dash.get("pending_plan") or {}
    as_of = sel.get("last_processed_date") or plan.get("signal_date") or datetime.now().date().isoformat()

    lines: List[str] = [
        f"# 跨资产全天候每日盘后调仓清单（截至 {as_of} 收盘）",
        "",
        f"- **主跟踪账户**：`{sel['id']}` — {sel['name']}",
        f"- **实盘测算资金规模**：`¥{capital:,.0f}`（影子模拟权益 `¥{k['equity']:,.0f}`，区间收益 `{k['total_return']:+.2%}`，最大回撤 `{k['max_drawdown']:+.2%}`）",
        f"- **大类再平衡状态**：L1 总偏离 `{k['l1_drift']:.1%}` · "
        + ("⚡ **次日开盘触发大类再平衡**" if k["will_execute_next_open"] else f"距下次定期再平衡 `{k['days_until_rebalance']}` 交易日"),
        "",
        "## 1. 穿透底层场内 ETF 目标持仓清单（按实盘资金缩放）",
        "",
        "| 资产类别 | 场内 ETF 代码 | ETF 名称 | 底层说明 | 目标权重 | 对应金额（元） |",
        "|---|---|---|---|---:|---:|",
    ]
    for r in aw_dash.get("lookthrough_etfs") or []:
        w = float(r["weight"])
        lines.append(
            f"| {r['category']} | `{r['etf_code']}` | {r['etf_name']} | {r['underlying_name']} | "
            f"**{w:.1%}** | `¥{capital * w:,.0f}` |"
        )

    lines.extend([
        "",
        "## 2. 宏观大类风险平价监控（60D 反波动率 + MA60 趋势 + 周线顶背离）",
        "",
        "| 大类子仓 | 对应 ETF | 当前漂移权重 | 目标权重 | 偏离 | 60D年化波动 | MA60 / 周顶背离 |",
        "|---|---|---:|---:|---:|---:|:---:|",
    ])
    for act in plan.get("actions") or []:
        vol_s = f"{act['vol60_ann']:.1%}" if act.get("vol60_ann") is not None else "-"
        ma_s = "✅ 站上MA60" if act.get("above_ma60") else "⚠️ 弱于MA60"
        if act.get("wk_top_triggered"):
            ma_s += f" · ⚡周顶背离切债({act.get('wk_top_div_deg', 0):.2f})"
        elif act.get("wk_top_div_deg") is not None and float(act.get("wk_top_div_deg")) > 0:
            ma_s += f" · 周顶背离({act['wk_top_div_deg']:.2f})"
        lines.append(
            f"| `{act['sleeve']}` | `{act['etf_code']}` {act['etf_name']} | {act['current_weight']:.1%} | "
            f"**{act['target_weight']:.1%}** | {act['delta_weight']:+.1%} | {vol_s} | {ma_s} |"
        )

    # 26-Sector Cross-Sectional Chan Breadth Thermometer (Direction 5 v2 accounts)
    sec_num = 3
    cb_snap = aw_dash.get("chan_breadth") or plan.get("chan_breadth")
    if cb_snap:
        top_st = "⚡ 触发A股切债40%" if cb_snap.get("top_breadth_triggered") else "✅ 正常"
        zs_st = "⚡ 触发A股切债35%" if cb_snap.get("zs_below_triggered") else "✅ 正常"
        lines.extend([
            "",
            f"## {sec_num}. 26 行业横截面缠论结构宽度温度计（截至 {cb_snap.get('date', as_of)}）",
            "",
            "| 温度计维度 | 当前读数 | 阈值 / 状态说明 |",
            "|---|---:|---|",
            f"| 周线底背离宽度 (`pct_wk_bot_div`) | **{cb_snap.get('pct_wk_bot_div', 0.0):.1%}** | 自适应左翼目标权重 **`{cb_snap.get('adaptive_left_weight', 0.0):.1%}`** (`clip(1.5×宽度, 0, 40%)`) |",
            f"| 周线顶背离宽度 (`pct_wk_top_div`) | **{cb_snap.get('pct_wk_top_div', 0.0):.1%}** | 阈值 `20%` · {top_st} |",
            f"| 破周中枢下沿宽度 (`pct_wk_below_zd`) | **{cb_snap.get('pct_wk_below_zd', 0.0):.1%}** | 阈值 `50%` · {zs_st} |",
            f"| 周线中枢净宽度 (`ZG - ZD`) | **{cb_snap.get('net_wk_zs_breadth', 0.0):+.1%}** | 站上 `ZG_W` `{cb_snap.get('pct_wk_above_zg', 0.0):.1%}` vs 跌破 `ZD_W` `{cb_snap.get('pct_wk_below_zd', 0.0):.1%}` |",
        ])
        sec_num += 1

    # Underlying A-share 5-Tranche tomorrow open action (supports `A_Sector_5T`, `A_Dual_5T`, `A_Adapt_5T`, `A_Hybrid_v3`)
    etf_plan = etf_dash.get("pending_plan") if etf_dash.get("available") else None
    tw_map = plan.get("target_weights") or {}
    is_hybrid = "A_Hybrid_v3" in tw_map
    is_adapt = is_hybrid or ("A_Adapt_5T" in tw_map)
    is_dual = is_adapt or ("A_Dual_5T" in tw_map)
    a_key = "A_Hybrid_v3" if is_hybrid else ("A_Adapt_5T" if "A_Adapt_5T" in tw_map else ("A_Dual_5T" if "A_Dual_5T" in tw_map else "A_Sector_5T"))
    b2_frac = float(plan.get("dual_b2_weight", 0.25)) if is_hybrid else 0.0
    left_frac = float(plan.get("dual_left_weight", 0.0 if is_adapt else 0.25)) if is_dual else 0.0
    a_total_w = float(tw_map.get(a_key, 0.0))
    adapt_total_w = a_total_w * (1.0 - b2_frac)
    a_wt = adapt_total_w * (1.0 - left_frac)
    if etf_plan and a_wt > 1e-4:
        tranche_budget = (capital * a_wt) / 5.0
        r_pct = int(round((1.0 - left_frac) * 100))
        leg_label = f"A 股自适应双擎·右侧 5-Tranche 行业轮动({r_pct}%)" if is_adapt else (f"A 股双擎·右侧 5-Tranche 行业轮动({r_pct}%)" if is_dual else "A 股 5-Tranche 行业轮动")
        lines.extend([
            "",
            f"## {sec_num}. {leg_label}次日开盘动作（活跃子仓 `Tranche #{etf_plan['tranche_id']}`，对应本子仓资金约 `¥{tranche_budget:,.0f}`）",
            "",
            "| 方向 | 行业指数 | 实盘对应 ETF | 子仓权重变动 | 预估调仓金额（元） | MultiMom |",
            "|---|---|---|---:|---:|---:|",
        ])
        for act in etf_plan.get("actions") or []:
            dw = float(act["delta_weight"])
            sc_s = f"{act['score']:+.3f}" if act.get("score") is not None else "-"
            lines.append(
                f"| **{act['side'].upper()}** | `{act['code']}` {act['name']} | `{act['etf_code']}` {act['etf_name']} | "
                f"{act['current_weight']:.1%} → {act['target_weight']:.1%} ({dw:+.1%}) | "
                f"`¥{tranche_budget * dw:+,.0f}` | {sc_s} |"
            )
        sec_num += 1

    if is_dual:
        left_budget = capital * adapt_total_w * left_frac
        l_pct = int(round(left_frac * 100))
        left_holdings = plan.get("dual_left_holdings") or []
        lines.extend([
            "",
            f"## {sec_num}. A 股双擎·左侧周线底背离逆向子仓（动态左翼 `{l_pct}%`，对应预算约 `¥{left_budget:,.0f}`）",
            "",
        ])
        if left_holdings:
            lines.extend([
                "| 行业指数 | 实盘对应 ETF | 左翼子仓权重 | 对应金额（元） | 周线底背离度 |",
                "|---|---|---:|---:|---:|",
            ])
            for lh in left_holdings:
                lhw = float(lh.get("weight") or 0.0)
                lines.append(
                    f"| `{lh['code']}` {lh['name']} | `{lh['etf_code']}` {lh['etf_name']} | "
                    f"**{lhw:.1%}** | `¥{left_budget * lhw:,.0f}` | `{lh.get('wk_bot_div_deg', 0.0):.3f}` |"
                )
        else:
            lines.append("- 当前无满足 `wk_bot_div_deg >= 0.35` 的周线底背离行业，本左翼预算暂存 `511880.SH` 银华日利（或现金）。")
        sec_num += 1

    ce = plan.get("chan_event")
    if ce:
        ce_budget = capital * (
            a_total_w * b2_frac
            if is_hybrid
            else float(tw_map.get("A_PureChan_B2R", tw_map.get("A_PureChan_S6", 1.0)))
        )
        lines.extend([
            "",
            f"## {sec_num}. 周×日双级别事件持仓 & 买点证伪精确止损位（预算约 `¥{ce_budget:,.0f}`，截至 {ce.get('latest_date', as_of)}）",
            "",
        ])
        ce_pos = ce.get("positions") or []
        if ce_pos:
            lines.extend([
                "| 买点 | 行业指数 | 实盘对应 ETF | 席位权重 | 成本 / 现价 | 精确结构止损价 | 持仓天数 / 次日动作 |",
                "|---|---|---|---:|---:|---:|---|",
            ])
            for p in ce_pos:
                lines.append(
                    f"| `{p.get('entry_tag', 'B1')}` | `{p['code']}` {p.get('name', '')} | `{p.get('etf_code', '')}` {p.get('etf_name', '')} | "
                    f"**{float(p.get('weight', 0.0)):.1%}** | {p.get('entry_price')} / {p.get('close')} | "
                    f"**{p.get('stop_price')}** | 持 {p.get('hold_days', 0)} 日 · `{p.get('next_action', 'HOLD')}` |"
                )
        else:
            lines.append("- 当前事件槽位空仓，闲置资金自动停泊 `511260.SH` 10 年国债 ETF。")
        for np_item in ce.get("new_entries") or []:
            lines.append(
                f"- 🆕 次日开盘新触发买点 `[{np_item.get('entry_tag')}]`：`{np_item.get('etf_code')}` {np_item.get('etf_name')} "
                f"(目标席位 `{float(np_item.get('target_weight', 0.0)):.1%}`，结构止损价 **`{np_item.get('stop_price')}`**)"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="盘后一键同步行情 + 推进全天候/ETF模拟盘 + 生成次日开盘调仓清单。")
    parser.add_argument("--skip-fetch", action="store_true", help="跳过本地 TDX 行情增量拉取（仅基于现有 chan.db 推进并出单）。")
    parser.add_argument("--account", default="aw_global_rp_b4", help="出单主账户（aw_global_chan_b7 / aw_domestic_chan_a6 / aw_global_rp_b4 / aw_global_trend_rp_b7 / aw_domestic_rp_a4）。")
    parser.add_argument("--capital", type=float, default=1_000_000.0, help="按你的实盘资金规模缩放每只 ETF 金额（默认 100 万）。")
    parser.add_argument("--lookback-days", type=int, default=30, help="TDX 增量回补自然日数（默认 30）。")
    parser.add_argument("--out-dir", default=str(ROOT_DIR / "output"))
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    args = parser.parse_args()

    t0 = time.time()
    db_path = Path(args.db_path)

    if not args.skip_fetch:
        f_res = incremental_fetch_daily_bars(db_path=db_path, lookback_calendar_days=args.lookback_days)
        print(
            f"[1/3] TDX 日线增量拉取完成: 成功 {f_res['fetched_ok']}/{f_res['total_codes']}, "
            f"新增 {f_res['new_rows']} 行, 失败={f_res['failures']}",
            flush=True,
        )
    else:
        print("[1/3] 已跳过行情拉取（--skip-fetch）", flush=True)

    etf_res = step_all_etf_paper_accounts(db_path=db_path)
    aw_res = step_all_aw_paper_accounts(db_path=db_path)
    print(
        f"[2/3] 模拟盘推进完成: ETF({', '.join(f'{r['account_id']}:+{r['days_processed']}d' for r in etf_res)}) | "
        f"AllWeather({', '.join(f'{r['account_id']}:+{r['days_processed']}d' for r in aw_res)})",
        flush=True,
    )

    md = build_daily_order_sheet_markdown(db_path=db_path, account_id=args.account, capital=args.capital)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    aw_dash = build_aw_paper_dashboard(account_id=args.account, db_path=db_path)
    as_of = aw_dash["selected_account"].get("last_processed_date") or datetime.now().date().isoformat()
    out_file = out_dir / f"daily_allweather_order_sheet_{args.account}_{as_of}.md"
    out_file.write_text(md, encoding="utf-8")

    print(f"[3/3] 次日开盘调仓清单已保存至: {out_file} ({time.time() - t0:.1f}s)\n", flush=True)
    print(md)


if __name__ == "__main__":
    main()
