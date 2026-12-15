"""Strictly Causal Cross-Asset All-Weather Shadow Paper Trading Engine.

Tracks the 5 validated 9-year multi-cycle Cross-Asset All-Weather strategies in daily shadow mode:
  1. `aw_global_rp_b4`:
     Global Risk Parity (No-Nasdaq, Bond Cap <= 40%):
     A-Share 5-Tranche Sector Rotation (`MultiMom+InvVol`) + S&P 500 (`513500.SH`) +
     Gold (`518880.SH`) + China 10Y Treasury (`511260.SH`), 60D causal InvVol, monthly (20D) rebalance.
     (9Y verified: +12.06%/yr, MDD -9.31%, Sharpe +1.560, Excess Sharpe +1.274, 9/9 positive years)
  2. `aw_domestic_rp_a4`:
     Domestic-Only Risk Parity (Zero QDII premium risk, Bond Cap <= 45%):
     A-Share 5-Tranche Sector Rotation + Gold (`518880.SH`) + China 10Y Treasury (`511260.SH`).
     (9Y verified: +11.63%/yr, MDD -10.76%, Sharpe +1.383, Excess Sharpe +1.123, 9/9 positive years)
  3. `aw_global_trend_rp_b7`:
     Global Trend-Protected Risk Parity (B4 + independent own-`MA60` trend shift to 10Y Treasury safe haven,
     biweekly 10D rebalance).
     (9Y verified: +11.13%/yr, MDD -6.11%, Sharpe +1.783, Excess Sharpe +1.429, 9/9 positive years)
  4. `aw_global_chan_b7`:
     Global Chan Grand Synthesis v2 (`B7+ v2 = Breadth-Adaptive DualA + WkTop55 + 26-Sector Breadth Shield`):
     Upgrades A-share sleeve to Breadth-Adaptive Dual-Engine (`w_left = clip(1.5 * pct_wk_bot_div, 0, 40%)`,
     zero idle cash drag) and wraps B7 with causal Weekly Top-Divergence (`wk_top_div_deg >= 0.55` -> trim 40%)
     + 26-Sector Cross-Sectional Breadth Shield (`pct_wk_top_div >= 20%` -> trim 40%, `pct_wk_below_zd >= 50%` -> trim 35%).
     (9Y verified: Ann +10.75%, Sharpe +1.870, Excess Sharpe +1.487, H1/H2 +1.61/+2.10, P(Sh>Orig)=99.3%)
  5. `aw_domestic_chan_a6`:
     Domestic Chan Grand Synthesis v2 (`A6+ v2 = AdaptDual + Gold + Bond_10Y + MA60 + WkTop55 + BrTopZS`, zero QDII):
     (9Y verified: Ann +10.82%, MDD -7.41%, Sharpe +1.666, Excess Sharpe +1.329, worstYr +6.4%, P(Sh>Orig)=98.7%)

Persists idempotently across 3 dedicated SQLite tables in `chan.db`:
  `aw_paper_accounts`, `aw_paper_rebalances`, `aw_paper_daily_nav`.
"""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH
from Debug.chan_breadth import (
    build_breadth_adaptive_dual_nav,
    compute_cross_sectional_chan_breadth,
    make_breadth_enhanced_allweather_fn,
)
from Debug.chan_dual_level_div import (
    DualDivConfig,
    build_weekly_daily_dual_bars,
    run_dual_level_portfolio_rotation,
)
from Debug.chan_macro_structure import compute_causal_weekly_and_dayseg_signals
from Debug.chan_nested_allweather import (
    build_nested_wk_bot_div_matrices,
    make_chan_top_div_allweather_fn,
    run_5tranche_contrarian_sleeve,
)
from Debug.chan_risk_control import run_5tranche_chan_risk_backtest
from Debug.cross_asset_allocation import (
    align_sleeve_nav_series,
    load_etf_daily_bars_by_codes,
    make_causal_risk_parity_fn,
    make_trend_protected_risk_parity_fn,
    precompute_sleeve_signals,
)
from Debug.etf_paper_trading import SECTOR_INDEX_TO_ETF
from Debug.etf_rotation import (
    CURATED_SECTOR_POOL,
    DailyBar,
    build_score_matrix,
    load_tracked_index_daily_bars,
)

SLEEVE_ETF_META: Dict[str, Tuple[str, str]] = {
    "A_Sector_5T": ("A股行业轮动", "5-Tranche MultiMom+InvVol (穿透底层26行业ETF)"),
    "A_Dual_5T": ("A股缠论双擎", "75%右侧MultiMom + 25%左侧周线底背离 (穿透底层ETF)"),
    "A_Adapt_5T": ("A股自适应双擎", "右侧MultiMom + 26行业周底背离宽度自适应左翼 (穿透底层ETF)"),
    "A_Hybrid_v3": ("A股缠论三擎v3", "75%宽度自适应双擎 + 25%周×日大底共振B2止损(背离脉冲重置) (穿透底层ETF)"),
    "A_PureChan_S6": ("纯缠论周×日事件", "100%纯缠论Top3 B1+B2底背离+买点证伪止损+分批顶背离+闲置国债"),
    "A_PureChan_B2R": ("纯缠论B2锁底·脉冲重置", "100%纯缠论Top3 B2大底共振+0%结构止损+背离脉冲重置+日顶锁底追踪+周顶清仓+闲置国债"),
    "US_SP500": ("513500.SH", "标普500ETF"),
    "Gold": ("518880.SH", "黄金ETF"),
    "Bond_10Y": ("511260.SH", "10年国债ETF"),
    "Cash_MMF": ("511880.SH", "银华日利ETF"),
    "CN_CSI300": ("510300.SH", "沪深300ETF"),
}

SLEEVE_DB_CODES: Dict[str, str] = {
    "US_SP500": "513500.SH",
    "Gold": "518880.SH",
    "Bond_10Y": "511260.SH",
    "Cash_MMF": "511880.SH",
    "CN_CSI300": "510300.SH",
}

DEFAULT_AW_PAPER_ACCOUNTS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "aw_global_rp_b4",
        "name": "全球全天候风险平价 B4 (A股轮动+标普500+黄金+10年国债)",
        "description": (
            "9年实证主推（2018-2026累计+160.4%/年化+12.06%/MDD-9.31%/夏普+1.56/超额夏普+1.27/9年全正）："
            "60D因果反波动率风险平价（国债上限40%，零纳指后视偏差，零择时参数），每20交易日月频再平衡（偏离>=2%触发），"
            "自动穿透A股5份行业轮动到底层场内ETF执行权重。"
        ),
        "initial_capital": 1_000_000.0,
        "config": {
            "mode": "risk_parity",
            "sleeves": ["A_Sector_5T", "US_SP500", "Gold", "Bond_10Y"],
            "safe_haven_sleeve": "Bond_10Y",
            "max_weight_by_sleeve": {"Bond_10Y": 0.40},
            "vol_window": 60,
            "trend_ma_days": 60,
            "rebalance_freq_days": 20,
            "min_rebalance_drift": 0.02,
            "one_way_cost": 0.00045,
        },
    },
    {
        "id": "aw_domestic_rp_a4",
        "name": "国内全天候风险平价 A4 (A股轮动+黄金+10年国债·零QDII)",
        "description": (
            "9年纯国内资产主推（2018-2026累计+152.2%/年化+11.63%/MDD-10.76%/夏普+1.38/超额夏普+1.12/9年全正）："
            "100%国内场内ETF（零美股、零QDII溢价风险），60D因果风险平价（国债上限45%），月频再平衡。"
        ),
        "initial_capital": 1_000_000.0,
        "config": {
            "mode": "risk_parity",
            "sleeves": ["A_Sector_5T", "Gold", "Bond_10Y"],
            "safe_haven_sleeve": "Bond_10Y",
            "max_weight_by_sleeve": {"Bond_10Y": 0.45},
            "vol_window": 60,
            "trend_ma_days": 60,
            "rebalance_freq_days": 20,
            "min_rebalance_drift": 0.02,
            "one_way_cost": 0.00045,
        },
    },
    {
        "id": "aw_global_trend_rp_b7",
        "name": "全球趋势避险全天候 B7 (B4 + 独立MA60切债防守)",
        "description": (
            "9年极低回撤防守版（2018-2026累计+142.9%/年化+11.13%/MDD-6.11%/夏普+1.78/超额夏普+1.43/9年全正）："
            "在B4风险平价基础上，每10交易日独立检查各进攻子仓自身MA60趋势，跌破MA60的子仓份额自动切入10年国债ETF避险。"
        ),
        "initial_capital": 1_000_000.0,
        "config": {
            "mode": "trend_risk_parity",
            "sleeves": ["A_Sector_5T", "US_SP500", "Gold", "Bond_10Y"],
            "offensive_sleeves": ["A_Sector_5T", "US_SP500", "Gold"],
            "safe_haven_sleeve": "Bond_10Y",
            "max_weight_by_sleeve": {"Bond_10Y": 0.40},
            "vol_window": 60,
            "trend_ma_days": 60,
            "rebalance_freq_days": 10,
            "min_rebalance_drift": 0.02,
            "one_way_cost": 0.00045,
        },
    },
    {
        "id": "aw_global_chan_b7",
        "name": "全球缠论终极全天候 B7+ v3 (三擎融合+B2脉冲重置止损+宽度切债)",
        "description": (
            "9年实证新王（年化+10.79%/MDD-7.74%/夏普+1.953/H1+1.71/H2+2.16/P(>v2)>95%）："
            "A股升级为三擎v3（75%宽度自适应双擎 + 25%零调优周×日大底共振B2+结构低点止损+背离脉冲重置防连环接飞刀+闲置国债），顶层叠加周顶背离>=0.55与26行业宽度双护盾切债。"
        ),
        "initial_capital": 1_000_000.0,
        "config": {
            "mode": "chan_breadth_trend_rp",
            "sleeves": ["A_Hybrid_v3", "US_SP500", "Gold", "Bond_10Y"],
            "offensive_sleeves": ["A_Hybrid_v3", "US_SP500", "Gold"],
            "safe_haven_sleeve": "Bond_10Y",
            "max_weight_by_sleeve": {"Bond_10Y": 0.40},
            "vol_window": 60,
            "trend_ma_days": 60,
            "rebalance_freq_days": 10,
            "min_rebalance_drift": 0.02,
            "one_way_cost": 0.00045,
            "dual_adaptive_scale": 1.5,
            "dual_adaptive_max_left": 0.40,
            "dual_b2_weight": 0.25,
            "wk_bot_div_thr": 0.35,
            "wk_top_div_thr": 0.55,
            "wk_top_trim_frac": 0.40,
            "breadth_top_thr": 0.20,
            "breadth_top_trim": 0.40,
            "breadth_zs_below_thr": 0.50,
            "breadth_zs_trim": 0.35,
        },
    },
    {
        "id": "aw_domestic_chan_a6",
        "name": "国内缠论终极全天候 A6+ v3 (三擎融合+黄金+宽度切债·零QDII)",
        "description": (
            "9年纯国内新王（零美股/零QDII溢价：年化+10.82%/MDD-6.68%/夏普+1.777/H2+2.01/P(>v2)>96%）："
            "100%国内场内ETF，融合三擎v3 A股（含25%周×日B2大底共振止损+背离脉冲重置防接飞刀）+ 黄金 + 10年国债MA60趋势防守 + 周顶背离与横截面宽度双护盾切债。"
        ),
        "initial_capital": 1_000_000.0,
        "config": {
            "mode": "chan_breadth_trend_rp",
            "sleeves": ["A_Hybrid_v3", "Gold", "Bond_10Y"],
            "offensive_sleeves": ["A_Hybrid_v3", "Gold"],
            "safe_haven_sleeve": "Bond_10Y",
            "max_weight_by_sleeve": {"Bond_10Y": 0.45},
            "vol_window": 60,
            "trend_ma_days": 60,
            "rebalance_freq_days": 10,
            "min_rebalance_drift": 0.02,
            "one_way_cost": 0.00045,
            "dual_adaptive_scale": 1.5,
            "dual_adaptive_max_left": 0.40,
            "dual_b2_weight": 0.25,
            "wk_bot_div_thr": 0.35,
            "wk_top_div_thr": 0.55,
            "wk_top_trim_frac": 0.40,
            "breadth_top_thr": 0.20,
            "breadth_top_trim": 0.40,
            "breadth_zs_below_thr": 0.50,
            "breadth_zs_trim": 0.35,
        },
    },
    {
        "id": "aw_pure_chan_b2_ratchet",
        "name": "纯缠论B2大底共振·日顶锁底 (9年+12.9%/MDD-14.5%/夏普+1.09)",
        "description": (
            "9年纯100%缠论独立夏普冠军（零MultiMom/零ML/零时间参数：年化+12.89%/MDD-14.50%/夏普+1.085/卡玛0.889/H1+1.25/H2+0.94/均止损距1.5%/P(MDD<原版)=97%）："
            "仅做26行业Top3周+日双底背离共振(B2)，跌破入场结构低点0%即刻止损，止损后强制背离脉冲归零重置(<0.20)再重入杜绝连环接飞刀，日线顶背离触发后向上锁死止损并追踪，周顶清仓，闲置停泊10年国债。"
        ),
        "initial_capital": 1_000_000.0,
        "config": {
            "mode": "pure_chan_dual_div",
            "sleeves": ["A_PureChan_B2R"],
            "safe_haven_sleeve": "Bond_10Y",
            "vol_window": 60,
            "trend_ma_days": 60,
            "rebalance_freq_days": 1,
            "min_rebalance_drift": 0.02,
            "one_way_cost": 0.00045,
        },
    },
    {
        "id": "aw_pure_chan_dual_div",
        "name": "纯缠论周×日事件驱动 (Top3 B1+B2底背离+证伪止损+闲置国债)",
        "description": (
            "9年纯100%缠论独立标杆（零MultiMom/零ML：年化+12.41%/MDD-25.70%/夏普+0.701/卡玛0.483/H1+0.81/H2+0.58/P(>静态)=98.8%）："
            "26行业Top3稀缺席位，B1顺大逆小+B2大底共振买入，日顶背离卖半仓+周顶背离清仓，跌破入场结构低点-3%或60日时间证伪强制止损，闲置资金自动停泊10年国债。"
        ),
        "initial_capital": 1_000_000.0,
        "config": {
            "mode": "pure_chan_dual_div",
            "sleeves": ["A_PureChan_S6"],
            "safe_haven_sleeve": "Bond_10Y",
            "vol_window": 60,
            "trend_ma_days": 60,
            "rebalance_freq_days": 1,
            "min_rebalance_drift": 0.02,
            "one_way_cost": 0.00045,
        },
    },
)


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def ensure_aw_paper_tables(conn: sqlite3.Connection) -> None:
    """Create the 3 All-Weather paper-trading tables idempotently."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS aw_paper_accounts (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT DEFAULT '',
            initial_capital REAL NOT NULL DEFAULT 1000000.0,
            equity REAL NOT NULL DEFAULT 1000000.0,
            weights_json TEXT NOT NULL DEFAULT '{}',
            config_json TEXT NOT NULL,
            start_date TEXT,
            last_processed_date TEXT,
            trading_day_counter INTEGER NOT NULL DEFAULT 0,
            pending_plan_json TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS aw_paper_rebalances (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            account_id TEXT NOT NULL,
            signal_date TEXT NOT NULL,
            exec_date TEXT NOT NULL,
            sleeve TEXT NOT NULL,
            etf_code TEXT DEFAULT '',
            etf_name TEXT DEFAULT '',
            side TEXT NOT NULL,
            prev_weight REAL NOT NULL,
            target_weight REAL NOT NULL,
            delta_weight REAL NOT NULL,
            notional REAL NOT NULL,
            fee REAL NOT NULL,
            reason TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            UNIQUE(account_id, exec_date, sleeve, side)
        );
        CREATE INDEX IF NOT EXISTS idx_aw_paper_reb_acc_date
            ON aw_paper_rebalances (account_id, exec_date DESC, id DESC);

        CREATE TABLE IF NOT EXISTS aw_paper_daily_nav (
            account_id TEXT NOT NULL,
            date TEXT NOT NULL,
            equity REAL NOT NULL,
            nav REAL NOT NULL,
            daily_return REAL NOT NULL,
            drawdown REAL NOT NULL,
            a_sector_nav REAL,
            csi300_nav REAL,
            mmf_nav REAL,
            weights_json TEXT DEFAULT '{}',
            PRIMARY KEY (account_id, date)
        );
        """
    )


def init_default_aw_paper_accounts(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    accounts: Sequence[Dict[str, Any]] = DEFAULT_AW_PAPER_ACCOUNTS,
) -> List[str]:
    """Idempotently initialize default All-Weather shadow accounts."""
    created: List[str] = []
    now = _now_iso()
    with sqlite3.connect(db_path) as conn:
        ensure_aw_paper_tables(conn)
        for spec in accounts:
            aid = str(spec["id"])
            if conn.execute("SELECT 1 FROM aw_paper_accounts WHERE id = ?", (aid,)).fetchone() is not None:
                continue
            init_cap = float(spec["initial_capital"])
            conn.execute(
                """
                INSERT INTO aw_paper_accounts (
                    id, name, description, initial_capital, equity, weights_json,
                    config_json, start_date, last_processed_date, trading_day_counter,
                    pending_plan_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, '{}', ?, NULL, NULL, 0, NULL, ?, ?)
                """,
                (
                    aid,
                    str(spec["name"]),
                    str(spec.get("description") or ""),
                    init_cap,
                    init_cap,
                    json.dumps(spec["config"], ensure_ascii=False),
                    now,
                    now,
                ),
            )
            created.append(aid)
        conn.commit()
    return created


def reset_aw_paper_account(account_id: str, *, db_path: Path = DEFAULT_DB_PATH) -> None:
    """Reset one All-Weather shadow account back to initial capital & empty history."""
    now = _now_iso()
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_aw_paper_tables(conn)
        acc = conn.execute("SELECT initial_capital FROM aw_paper_accounts WHERE id = ?", (account_id,)).fetchone()
        if acc is None:
            raise ValueError(f"全天候模拟盘账户不存在: {account_id}")
        init_cap = float(acc["initial_capital"])
        conn.execute("DELETE FROM aw_paper_rebalances WHERE account_id = ?", (account_id,))
        conn.execute("DELETE FROM aw_paper_daily_nav WHERE account_id = ?", (account_id,))
        conn.execute(
            """
            UPDATE aw_paper_accounts
            SET equity = ?, weights_json = '{}', start_date = NULL, last_processed_date = NULL,
                trading_day_counter = 0, pending_plan_json = NULL, updated_at = ?
            WHERE id = ?
            """,
            (init_cap, now, account_id),
        )
        conn.commit()


def migrate_aw_chan_accounts_to_v3(*, db_path: Path = DEFAULT_DB_PATH) -> List[str]:
    """Upgrade existing v1/v2 `aw_global_chan_b7` / `aw_domestic_chan_a6` accounts to v3 (`A_Hybrid_v3`) & reset cleanly."""
    init_default_aw_paper_accounts(db_path=db_path)
    spec_map = {str(s["id"]): s for s in DEFAULT_AW_PAPER_ACCOUNTS if str(s["id"]) in ("aw_global_chan_b7", "aw_domestic_chan_a6")}
    upgraded: List[str] = []
    now = _now_iso()
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_aw_paper_tables(conn)
        for aid, spec in spec_map.items():
            row = conn.execute("SELECT config_json FROM aw_paper_accounts WHERE id = ?", (aid,)).fetchone()
            if row is None:
                continue
            cur_cfg = json.loads(row["config_json"] or "{}")
            if cur_cfg.get("mode") == "chan_breadth_trend_rp" and "A_Hybrid_v3" in (cur_cfg.get("sleeves") or []):
                continue
            conn.execute(
                """
                UPDATE aw_paper_accounts
                SET name = ?, description = ?, config_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    str(spec["name"]),
                    str(spec["description"]),
                    json.dumps(spec["config"], ensure_ascii=False),
                    now,
                    aid,
                ),
            )
            upgraded.append(aid)
        conn.commit()
    for aid in upgraded:
        reset_aw_paper_account(aid, db_path=db_path)
    return upgraded


# Backward-compatible alias
migrate_aw_chan_accounts_to_v2 = migrate_aw_chan_accounts_to_v3


def _nav_map_to_bars(nav_map: Dict[str, float]) -> List[DailyBar]:
    dates = sorted(nav_map.keys())
    return [
        DailyBar(
            date=d,
            open=float(nav_map[d]),
            high=float(nav_map[d]),
            low=float(nav_map[d]),
            close=float(nav_map[d]),
        )
        for d in dates
    ]


def _build_weight_fn_for_config(
    cfg: Dict[str, Any],
    vol_maps: Dict[str, Dict[str, float]],
    trend_maps: Dict[str, Dict[str, bool]],
    macro_sigs_by_sleeve: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
    breadth_by_date: Optional[Dict[str, Dict[str, float]]] = None,
):
    mode = str(cfg.get("mode") or "risk_parity")
    sleeves = list(cfg.get("sleeves") or ["A_Sector_5T", "Gold", "Bond_10Y"])
    caps = dict(cfg.get("max_weight_by_sleeve") or {})
    if mode == "pure_chan_dual_div":
        sl_name = sleeves[0] if sleeves else "A_PureChan_S6"
        return lambda _t_idx, _dates, _sleeve_navs: {sl_name: 1.0}
    if mode in ("trend_risk_parity", "chan_trend_risk_parity", "chan_breadth_trend_rp"):
        safe = str(cfg.get("safe_haven_sleeve") or "Bond_10Y")
        offensive = list(cfg.get("offensive_sleeves") or [s for s in sleeves if s != safe])
        base_fn = make_trend_protected_risk_parity_fn(
            offensive_sleeves=offensive,
            safe_haven_sleeve=safe,
            full_vol_series=vol_maps,
            full_trend_ok=trend_maps,
            max_safe_base_weight=float(caps.get(safe, 0.40)),
        )
        if mode in ("chan_trend_risk_parity", "chan_breadth_trend_rp"):
            fn = make_chan_top_div_allweather_fn(
                base_weight_fn=base_fn,
                offensive_sleeves=offensive,
                safe_haven_sleeve=safe,
                macro_sigs_by_sleeve=macro_sigs_by_sleeve or {},
                wk_top_thr=float(cfg.get("wk_top_div_thr", 0.55)),
                trim_frac=float(cfg.get("wk_top_trim_frac", 0.40)),
                require_daily_confirm=False,
            )
            if mode == "chan_breadth_trend_rp":
                a_sl = next(
                    (s for s in offensive if s in ("A_Hybrid_v3", "A_Adapt_5T", "A_Dual_5T", "A_Sector_5T")),
                    offensive[0],
                )
                fn = make_breadth_enhanced_allweather_fn(
                    base_weight_fn=fn,
                    a_share_sleeve=a_sl,
                    safe_haven_sleeve=safe,
                    breadth_by_date=breadth_by_date or {},
                    top_breadth_thr=float(cfg.get("breadth_top_thr", 0.20)),
                    trim_frac=float(cfg.get("breadth_top_trim", 0.40)),
                    zs_below_thr=float(cfg.get("breadth_zs_below_thr", 0.50)),
                    zs_trim_frac=float(cfg.get("breadth_zs_trim", 0.35)),
                )
            return fn
        return base_fn
    return make_causal_risk_parity_fn(
        sleeves=sleeves,
        full_vol_series=vol_maps,
        max_weight_by_sleeve=caps,
    )


def _enrich_chan_event_snapshot(
    res: Dict[str, Any],
    names_map: Dict[str, str],
) -> Dict[str, Any]:
    """Attach tradable ETF metadata to `run_dual_level_portfolio_rotation` live positions, signals, and trade ledger."""
    pos_out: List[Dict[str, Any]] = []
    for p in res.get("latest_positions") or []:
        c = str(p["code"])
        etf_c, etf_n = SECTOR_INDEX_TO_ETF.get(c, (c, names_map.get(c, c)))
        pos_out.append({**p, "name": names_map.get(c, c), "etf_code": etf_c, "etf_name": etf_n})
    new_out: List[Dict[str, Any]] = []
    for p in res.get("latest_new_entries") or []:
        c = str(p["code"])
        etf_c, etf_n = SECTOR_INDEX_TO_ETF.get(c, (c, names_map.get(c, c)))
        new_out.append({**p, "name": names_map.get(c, c), "etf_code": etf_c, "etf_name": etf_n})
    ev_out: List[Dict[str, Any]] = []
    for ev in res.get("trade_events") or []:
        c = str(ev["code"])
        etf_c, etf_n = SECTOR_INDEX_TO_ETF.get(c, (c, names_map.get(c, c)))
        ev_out.append({**ev, "name": names_map.get(c, c), "etf_code": etf_c, "etf_name": etf_n})
    return {
        "latest_date": res.get("latest_date", ""),
        "positions": pos_out,
        "new_entries": new_out,
        "idle_weight": float(res.get("latest_idle_weight", 0.0)),
        "trade_events": ev_out,
    }


def _sync_pure_chan_trade_events(
    conn: sqlite3.Connection,
    *,
    account_id: str,
    pure_sleeve: str,
    trade_events: Sequence[Dict[str, Any]],
    init_cap: float,
    one_way_cost: float,
    now_iso: str,
) -> int:
    """Idempotently persist underlying ETF buy/sell/stop/take-profit events for pure-Chan event accounts."""
    if not trade_events:
        return 0
    # Remove single dummy macro entry row so the ledger shows genuine underlying ETF trades
    conn.execute(
        "DELETE FROM aw_paper_rebalances WHERE account_id = ? AND sleeve = ? AND reason = '初始建仓'",
        (account_id, pure_sleeve),
    )
    eq_rows = conn.execute(
        "SELECT date, equity FROM aw_paper_daily_nav WHERE account_id = ?",
        (account_id,),
    ).fetchall()
    eq_map = {str(r[0]): float(r[1]) for r in eq_rows}
    inserted = 0
    for ev in trade_events:
        exec_d = str(ev.get("exec_date") or "")
        sig_d = str(ev.get("signal_date") or exec_d)
        code = str(ev.get("code") or "")
        name = str(ev.get("name") or code)
        etf_c = str(ev.get("etf_code") or code)
        etf_n = str(ev.get("etf_name") or name)
        side = str(ev.get("side") or "buy")
        pw = float(ev.get("prev_weight") or 0.0)
        tw = float(ev.get("target_weight") or 0.0)
        dw = float(ev.get("delta_weight") or (tw - pw))
        eq_ref = eq_map.get(exec_d, init_cap)
        notional = abs(dw) * eq_ref
        fee = 2.0 * notional * one_way_cost  # includes swap leg with idle 10Y Treasury
        sleeve_lbl = f"{code} {name}"
        before = conn.total_changes
        conn.execute(
            """
            INSERT OR IGNORE INTO aw_paper_rebalances (
                account_id, signal_date, exec_date, sleeve, etf_code, etf_name,
                side, prev_weight, target_weight, delta_weight, notional, fee, reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                account_id,
                sig_d,
                exec_d,
                sleeve_lbl,
                etf_c,
                etf_n,
                side,
                round(pw, 4),
                round(tw, 4),
                round(dw, 4),
                round(notional, 2),
                round(fee, 2),
                str(ev.get("reason") or "双级别缠论信号"),
                now_iso,
            ),
        )
        if conn.total_changes > before:
            inserted += 1
    return inserted


def build_all_sleeve_context(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    up_to_date: Optional[str] = None,
    tail_days: int = 360,
    include_chan_dual: bool = True,
    dual_left_weight: float = 0.25,
    dual_adaptive_scale: float = 1.5,
    dual_adaptive_max_left: float = 0.40,
    dual_b2_weight: float = 0.25,
    wk_bot_div_thr: float = 0.35,
) -> Tuple[
    Dict[str, Dict[str, float]],
    Dict[str, Dict[str, Dict[str, float]]],
    List[Dict[str, Any]],
    Dict[str, Dict[str, float]],
    Dict[str, Dict[str, Any]],
]:
    """Build strictly causal NAV maps (`A_Sector_5T`, `A_Dual_5T`, `A_Adapt_5T`, `A_Hybrid_v3`, `A_PureChan_S6`, cross-asset ETFs), weekly Chan signals, contrarian holdings, 26-sector breadth, and dual-level event snapshots."""
    all_idx_bars, names_map = load_tracked_index_daily_bars(codes=None, db_path=db_path)
    cur_sec_bars = {c: all_idx_bars[c] for c in CURATED_SECTOR_POOL if c in all_idx_bars}
    bench_bars = all_idx_bars.get("000300.SH", [])
    if not cur_sec_bars or not bench_bars:
        return {}, {}, [], {}, {}

    raw_dates = sorted(b.date for b in bench_bars)
    if up_to_date:
        end_d = up_to_date.replace("/", "-")[:10]
        raw_dates = [d for d in raw_dates if d <= end_d]
        cur_sec_bars = {c: [b for b in bl if b.date <= end_d] for c, bl in cur_sec_bars.items()}
        bench_bars = [b for b in bench_bars if b.date <= end_d]
    if len(raw_dates) < 60:
        return {}, {}, [], {}, {}

    # When computing weekly Chan signals, keep ~550+ trading days (~2.2y) so weekly MACD & bi are fully converged
    min_hist = max(550, int(tail_days) + 180) if include_chan_dual else max(120, int(tail_days))
    sim_start_idx = max(45, len(raw_dates) - min_hist)
    eval_dates = raw_dates[sim_start_idx:]
    _, sc_mm, ab_mm, vol_mm = build_score_matrix(cur_sec_bars, strategy_type="multi_mom", abs_ma_days=20)
    a_5t = run_5tranche_chan_risk_backtest(
        bars_by_code=cur_sec_bars,
        scores_by_date=sc_mm,
        abs_ok_by_date=ab_mm,
        vols_by_date=vol_mm,
        benchmark_bars=bench_bars,
        eval_dates=eval_dates,
    )
    a_dates = a_5t["common_dates"]
    a_nav = np.concatenate([[1.0], np.cumprod(1.0 + a_5t["daily_returns"])])
    out: Dict[str, Dict[str, float]] = {
        "A_Sector_5T": {d: float(a_nav[i]) for i, d in enumerate(a_dates)}
    }

    cross_bars = load_etf_daily_bars_by_codes(list(SLEEVE_DB_CODES.values()), db_path=db_path)
    for sleeve, code in SLEEVE_DB_CODES.items():
        blist = cross_bars.get(code, [])
        if up_to_date:
            end_d = up_to_date.replace("/", "-")[:10]
            blist = [b for b in blist if b.date <= end_d]
        if blist:
            out[sleeve] = {b.date: float(b.close) for b in blist}

    macro_sigs: Dict[str, Dict[str, Dict[str, float]]] = {}
    dual_left_holdings: List[Dict[str, Any]] = []
    breadth_by_date: Dict[str, Dict[str, float]] = {}
    chan_event_details: Dict[str, Dict[str, Any]] = {}

    if include_chan_dual and len(eval_dates) >= 90:
        chan_bar_start = raw_dates[max(0, sim_start_idx - 200)]
        sec_sigs: Dict[str, Dict[str, Dict[str, float]]] = {}
        for c, bl in cur_sec_bars.items():
            sub_bl = [b for b in bl if b.date >= chan_bar_start]
            if len(sub_bl) >= 60:
                sec_sigs[c] = compute_causal_weekly_and_dayseg_signals(sub_bl)

        breadth_by_date = compute_cross_sectional_chan_breadth(
            sec_sigs, div_thr=wk_bot_div_thr, min_active_sectors=min(10, max(1, len(sec_sigs)))
        )

        sc_b, ab_b, v_b = build_nested_wk_bot_div_matrices(
            cur_sec_bars, sec_sigs, nest_mode="raw", wk_div_thr=wk_bot_div_thr
        )
        bot_5t = run_5tranche_contrarian_sleeve(
            bars_by_code=cur_sec_bars,
            scores_by_date=sc_b,
            abs_ok_by_date=ab_b,
            vols_by_date=v_b,
            benchmark_bars=bench_bars,
            eval_dates=eval_dates,
            rebalance_freq_days=10,
        )
        cd = sorted(set(a_dates) & set(bot_5t["common_dates"]))
        if len(cd) >= 2:
            m_map = out["A_Sector_5T"]
            r_map = dict(zip(bot_5t["common_dates"], bot_5t["nav"]))
            mm_seq = np.array([m_map[d] for d in cd], dtype=np.float64)
            bot_seq = np.array([r_map[d] for d in cd], dtype=np.float64)
            mr = np.diff(mm_seq) / mm_seq[:-1]
            rr = np.diff(bot_seq) / bot_seq[:-1]
            w_l = float(dual_left_weight)
            bl_rets = (1.0 - w_l) * mr + w_l * rr
            bl_nav = np.concatenate([[1.0], np.cumprod(1.0 + bl_rets)])
            out["A_Dual_5T"] = {d: float(bl_nav[i]) for i, d in enumerate(cd)}

            adapt_nav, _, _ = build_breadth_adaptive_dual_nav(
                common_dates=cd,
                mm_nav=mm_seq,
                bot_nav=bot_seq,
                breadth_by_date=breadth_by_date,
                scale_mult=float(dual_adaptive_scale),
                max_left_weight=float(dual_adaptive_max_left),
                min_left_weight=0.0,
                one_way_cost=0.00045,
            )
            out["A_Adapt_5T"] = {d: float(adapt_nav[i]) for i, d in enumerate(cd)}

            latest_d = cd[-1]
            for c, wt in (bot_5t.get("latest_holdings_weights") or {}).items():
                etf_c, etf_n = SECTOR_INDEX_TO_ETF.get(c, (c, names_map.get(c, c)))
                div_val = float((sec_sigs.get(c, {}).get(latest_d) or {}).get("wk_bot_div_deg", 0.0))
                dual_left_holdings.append(
                    {
                        "code": c,
                        "name": names_map.get(c, c),
                        "etf_code": etf_c,
                        "etf_name": etf_n,
                        "weight": round(float(wt), 4),
                        "wk_bot_div_deg": round(div_val, 3),
                    }
                )

            # Pure-Chan Dual-Level Event-Driven sleeves (`B2_S1` for v3 hybrid + `B12_S6` standalone)
            bond_map = out.get("Bond_10Y")
            sec_dual = {
                c: build_weekly_daily_dual_bars(
                    [b for b in bl if b.date >= chan_bar_start],
                    sec_sigs[c],
                    start_date=cd[0],
                    low_lookback=10,
                )
                for c, bl in cur_sec_bars.items()
                if c in sec_sigs
            }
            cfg_b2_s1 = DualDivConfig(
                entry_mode="B2_only",
                big_trend_def="bi_up",
                exit_mode="big_top",
                stop_mode="struct_low",
                stop_buffer=0.0,
                reentry_mode="div_reset",
                one_way_cost=0.00045,
                enforce_t1=True,
            )
            cfg_b12_s6 = DualDivConfig(
                entry_mode="B1_and_B2",
                big_trend_def="bi_up",
                exit_mode="staged_50_100",
                stop_mode="struct_low_and_time",
                stop_buffer=0.03,
                max_hold_days=60,
                one_way_cost=0.00045,
                enforce_t1=True,
            )
            cfg_b2_ratchet = DualDivConfig(
                entry_mode="B2_only",
                big_trend_def="bi_up",
                exit_mode="big_top",
                stop_mode="struct_low",
                stop_buffer=0.0,
                reentry_mode="div_reset",
                trail_mode="sub_top_ratchet",
                trail_buffer=0.0,
                one_way_cost=0.00045,
                enforce_t1=True,
            )
            res_b2_s1 = run_dual_level_portfolio_rotation(
                sec_dual, cfg_b2_s1, max_positions=3, start_ts=cd[0], safe_close_by_ts=bond_map, bars_per_day=1
            )
            res_b12_s6 = run_dual_level_portfolio_rotation(
                sec_dual, cfg_b12_s6, max_positions=3, start_ts=cd[0], safe_close_by_ts=bond_map, bars_per_day=1
            )
            res_b2_ratchet = run_dual_level_portfolio_rotation(
                sec_dual, cfg_b2_ratchet, max_positions=3, start_ts=cd[0], safe_close_by_ts=bond_map, bars_per_day=1
            )
            if "dates" in res_b12_s6:
                out["A_PureChan_S6"] = {
                    d: float(res_b12_s6["daily_nav"][i]) for i, d in enumerate(res_b12_s6["dates"])
                }
                chan_event_details["A_PureChan_S6"] = _enrich_chan_event_snapshot(res_b12_s6, names_map)
            if "dates" in res_b2_ratchet:
                out["A_PureChan_B2R"] = {
                    d: float(res_b2_ratchet["daily_nav"][i]) for i, d in enumerate(res_b2_ratchet["dates"])
                }
                chan_event_details["A_PureChan_B2R"] = _enrich_chan_event_snapshot(res_b2_ratchet, names_map)
            if "dates" in res_b2_s1:
                b2_map = {d: float(res_b2_s1["daily_nav"][i]) for i, d in enumerate(res_b2_s1["dates"])}
                cd_h = sorted(set(cd) & set(b2_map.keys()))
                if len(cd_h) >= 2:
                    ad_seq = np.array([out["A_Adapt_5T"][d] for d in cd_h], dtype=np.float64)
                    b2_seq = np.array([b2_map[d] for d in cd_h], dtype=np.float64)
                    ad_r = np.diff(ad_seq) / ad_seq[:-1]
                    b2_r = np.diff(b2_seq) / b2_seq[:-1]
                    wb2 = float(dual_b2_weight)
                    hyb_r = (1.0 - wb2) * ad_r + wb2 * b2_r
                    hyb_nav = np.concatenate([[1.0], np.cumprod(1.0 + hyb_r)])
                    out["A_Hybrid_v3"] = {d: float(hyb_nav[i]) for i, d in enumerate(cd_h)}
                    macro_sigs["A_Hybrid_v3"] = compute_causal_weekly_and_dayseg_signals(_nav_map_to_bars(out["A_Hybrid_v3"]))
                    chan_event_details["A_Hybrid_v3"] = _enrich_chan_event_snapshot(res_b2_s1, names_map)

            # Macro weekly top-divergence signals for A_Dual_5T, A_Adapt_5T, US_SP500, Gold
            macro_sigs["A_Dual_5T"] = compute_causal_weekly_and_dayseg_signals(_nav_map_to_bars(out["A_Dual_5T"]))
            macro_sigs["A_Adapt_5T"] = compute_causal_weekly_and_dayseg_signals(_nav_map_to_bars(out["A_Adapt_5T"]))
            for sleeve in ("US_SP500", "Gold"):
                code = SLEEVE_DB_CODES[sleeve]
                blist = cross_bars.get(code, [])
                if up_to_date:
                    end_d = up_to_date.replace("/", "-")[:10]
                    blist = [b for b in blist if b.date <= end_d]
                if len(blist) >= 60:
                    macro_sigs[sleeve] = compute_causal_weekly_and_dayseg_signals(blist[-max(700, len(cd) + 200):])

    return out, macro_sigs, dual_left_holdings, breadth_by_date, chan_event_details


def build_all_sleeve_nav_maps(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    up_to_date: Optional[str] = None,
    tail_days: int = 360,
    include_chan_dual: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Build strictly causal daily NAV maps for `A_Sector_5T` (+ `A_Dual_5T` / `A_Adapt_5T` / `A_Hybrid_v3` / `A_PureChan_S6`) + all cross-asset ETFs."""
    nav_maps, _, _, _, _ = build_all_sleeve_context(
        db_path=db_path,
        up_to_date=up_to_date,
        tail_days=tail_days,
        include_chan_dual=include_chan_dual,
    )
    return nav_maps


def _build_plan_payload(
    *,
    signal_date: str,
    equity: float,
    cur_weights: Dict[str, float],
    target_weights: Dict[str, float],
    vol_maps: Dict[str, Dict[str, float]],
    trend_maps: Dict[str, Dict[str, bool]],
    min_drift: float,
    will_execute_next_open: bool,
    days_until_rebalance: int,
    macro_sigs_by_sleeve: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
    wk_top_div_thr: Optional[float] = None,
    dual_left_holdings: Optional[List[Dict[str, Any]]] = None,
    dual_left_weight: Optional[float] = None,
    chan_breadth_snapshot: Optional[Dict[str, Any]] = None,
    chan_event_snapshot: Optional[Dict[str, Any]] = None,
    dual_b2_weight: Optional[float] = None,
) -> Dict[str, Any]:
    all_sleeves = sorted(set(cur_weights.keys()) | set(target_weights.keys()))
    l1_drift = sum(abs(target_weights.get(k, 0.0) - cur_weights.get(k, 0.0)) for k in all_sleeves)
    actions = []
    for k in all_sleeves:
        cw = float(cur_weights.get(k, 0.0))
        tw = float(target_weights.get(k, 0.0))
        dw = tw - cw
        side = "hold" if abs(dw) < 0.005 else ("buy" if dw > 0 else "sell")
        etf_c, etf_n = SLEEVE_ETF_META.get(k, ("", k))
        v = vol_maps.get(k, {}).get(signal_date, math.nan)
        tr_ok = trend_maps.get(k, {}).get(signal_date, True)
        wk_top_val: Optional[float] = None
        wk_top_hit = False
        if macro_sigs_by_sleeve is not None and k in macro_sigs_by_sleeve:
            s_sig = macro_sigs_by_sleeve[k].get(signal_date)
            if s_sig is not None:
                wk_top_val = round(float(s_sig.get("wk_top_div_deg", 0.0)), 3)
                wk_top_hit = bool(wk_top_div_thr is not None and wk_top_val >= wk_top_div_thr)
        actions.append(
            {
                "sleeve": k,
                "etf_code": etf_c,
                "etf_name": etf_n,
                "side": side,
                "current_weight": round(cw, 4),
                "target_weight": round(tw, 4),
                "delta_weight": round(dw, 4),
                "est_notional": round(dw * equity, 2),
                "vol60_ann": round(float(v), 4) if math.isfinite(v) else None,
                "above_ma60": bool(tr_ok),
                "wk_top_div_deg": wk_top_val,
                "wk_top_triggered": wk_top_hit,
            }
        )
    order_map = {"sell": 0, "buy": 1, "hold": 2}
    actions.sort(key=lambda x: (order_map.get(x["side"], 9), -abs(x["delta_weight"])))
    payload: Dict[str, Any] = {
        "signal_date": signal_date,
        "equity": round(equity, 2),
        "l1_drift": round(l1_drift, 4),
        "exceeds_drift_threshold": bool(l1_drift >= min_drift),
        "will_execute_next_open": bool(will_execute_next_open and l1_drift >= min_drift),
        "days_until_rebalance": int(days_until_rebalance),
        "target_weights": {k: round(float(v), 6) for k, v in target_weights.items()},
        "actions": actions,
    }
    if dual_left_holdings is not None:
        payload["dual_left_holdings"] = dual_left_holdings
        payload["dual_left_weight"] = round(float(dual_left_weight if dual_left_weight is not None else 0.25), 4)
    if chan_breadth_snapshot is not None:
        payload["chan_breadth"] = chan_breadth_snapshot
    if chan_event_snapshot is not None:
        # Keep pending_plan compact (full trade_events live in `aw_paper_rebalances` table)
        payload["chan_event"] = {k: v for k, v in chan_event_snapshot.items() if k != "trade_events"}
    if dual_b2_weight is not None:
        payload["dual_b2_weight"] = round(float(dual_b2_weight), 4)
    return payload


def step_aw_paper_account(
    account_id: str,
    *,
    db_path: Path = DEFAULT_DB_PATH,
    start_date: Optional[str] = None,
    up_to_date: Optional[str] = None,
    default_bootstrap_days: int = 60,
    preloaded_nav_maps: Optional[Dict[str, Dict[str, float]]] = None,
    preloaded_macro_sigs: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
    preloaded_dual_left_holdings: Optional[List[Dict[str, Any]]] = None,
    preloaded_breadth_by_date: Optional[Dict[str, Dict[str, float]]] = None,
    preloaded_chan_event_details: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Incrementally & idempotently step one Cross-Asset All-Weather shadow account to the latest DAY bar."""
    init_default_aw_paper_accounts(db_path=db_path)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_aw_paper_tables(conn)
        acc = conn.execute("SELECT * FROM aw_paper_accounts WHERE id = ?", (account_id,)).fetchone()
        if acc is None:
            raise ValueError(f"全天候模拟盘账户不存在: {account_id}")
        cfg = json.loads(acc["config_json"])

    req_sleeves = list(cfg.get("sleeves") or [])
    mode_str = str(cfg.get("mode") or "")
    need_chan = (
        (mode_str in ("chan_trend_risk_parity", "chan_breadth_trend_rp", "pure_chan_dual_div"))
        or any(s in req_sleeves for s in ("A_Dual_5T", "A_Adapt_5T", "A_Hybrid_v3", "A_PureChan_S6", "A_PureChan_B2R"))
    )
    ref_keys = sorted(set(req_sleeves) | {"A_Sector_5T", "CN_CSI300", "Cash_MMF"})
    nav_maps = preloaded_nav_maps
    macro_sigs = preloaded_macro_sigs
    dual_left_holdings = preloaded_dual_left_holdings
    breadth_by_date = preloaded_breadth_by_date
    chan_event_details = preloaded_chan_event_details
    if nav_maps is None:
        nav_maps, macro_sigs, dual_left_holdings, breadth_by_date, chan_event_details = build_all_sleeve_context(
            db_path=db_path,
            up_to_date=up_to_date,
            tail_days=max(260, int(default_bootstrap_days) + 140),
            include_chan_dual=need_chan,
            dual_left_weight=float(cfg.get("dual_left_weight", 0.25)),
            dual_adaptive_scale=float(cfg.get("dual_adaptive_scale", 1.5)),
            dual_adaptive_max_left=float(cfg.get("dual_adaptive_max_left", 0.40)),
            dual_b2_weight=float(cfg.get("dual_b2_weight", 0.25)),
            wk_bot_div_thr=float(cfg.get("wk_bot_div_thr", 0.35)),
        )
    missing = [k for k in req_sleeves if k not in nav_maps]
    if missing:
        return {
            "account_id": account_id,
            "days_processed": 0,
            "last_processed_date": acc["last_processed_date"],
            "rebalances_executed": 0,
            "message": f"缺少跨资产日线数据: {missing}，请先运行 scripts/backfill_cross_asset_etfs.py",
        }

    # Align across required sleeves + benchmarks
    avail_maps = {k: nav_maps[k] for k in ref_keys if k in nav_maps}
    common_dates = sorted(set.intersection(*(set(m.keys()) for m in avail_maps.values())))
    if up_to_date:
        end_d = up_to_date.replace("/", "-")[:10]
        common_dates = [d for d in common_dates if d <= end_d]
    if len(common_dates) < 2:
        return {"account_id": account_id, "days_processed": 0, "last_processed_date": acc["last_processed_date"], "rebalances_executed": 0}

    last_processed = acc["last_processed_date"]
    if last_processed is None:
        if start_date:
            eff_start = start_date.replace("/", "-")[:10]
        else:
            idx0 = max(65, len(common_dates) - max(1, int(default_bootstrap_days)))
            idx0 = min(idx0, len(common_dates) - 1)
            eff_start = common_dates[idx0]
        step_dates = [d for d in common_dates if d >= eff_start]
    else:
        eff_start = acc["start_date"] or last_processed
        step_dates = [d for d in common_dates if d > last_processed]

    if not step_dates:
        synced = 0
        if mode_str == "pure_chan_dual_div" and chan_event_details:
            pure_sl = req_sleeves[0] if req_sleeves else "A_PureChan_S6"
            evs = (chan_event_details.get(pure_sl) or {}).get("trade_events") or []
            if evs:
                with sqlite3.connect(db_path) as conn:
                    ensure_aw_paper_tables(conn)
                    synced = _sync_pure_chan_trade_events(
                        conn,
                        account_id=account_id,
                        pure_sleeve=pure_sl,
                        trade_events=evs,
                        init_cap=float(acc["initial_capital"]),
                        one_way_cost=float(cfg.get("one_way_cost", 0.00045)),
                        now_iso=_now_iso(),
                    )
                    conn.commit()
        return {
            "account_id": account_id,
            "days_processed": 0,
            "last_processed_date": last_processed,
            "rebalances_executed": synced,
        }

    vol_w = int(cfg.get("vol_window") or 60)
    ma_d = int(cfg.get("trend_ma_days") or 60)
    freq = max(1, int(cfg.get("rebalance_freq_days") or 20))
    min_drift = float(cfg.get("min_rebalance_drift", 0.02))
    one_way_cost = float(cfg.get("one_way_cost", 0.00045))
    init_cap = float(acc["initial_capital"])

    vol_maps, trend_maps, _ = precompute_sleeve_signals(avail_maps, vol_window=vol_w, trend_ma_days=ma_d)
    if need_chan and macro_sigs is None:
        off_sl = list(cfg.get("offensive_sleeves") or [s for s in req_sleeves if s != cfg.get("safe_haven_sleeve")])
        macro_sigs = {
            s: compute_causal_weekly_and_dayseg_signals(_nav_map_to_bars(avail_maps[s]))
            for s in off_sl
            if s in avail_maps
        }
    w_fn = _build_weight_fn_for_config(
        cfg, vol_maps, trend_maps, macro_sigs_by_sleeve=macro_sigs, breadth_by_date=breadth_by_date
    )
    wk_top_thr = float(cfg.get("wk_top_div_thr", 0.55)) if mode_str in ("chan_trend_risk_parity", "chan_breadth_trend_rp") else None
    date_to_cidx = {d: i for i, d in enumerate(common_dates)}

    now = _now_iso()
    rebalances_executed = 0

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_aw_paper_tables(conn)

        equity = float(acc["equity"])
        cur_w: Dict[str, float] = {k: float(v) for k, v in json.loads(acc["weights_json"] or "{}").items()}
        day_counter = int(acc["trading_day_counter"] or 0)
        pending_plan = json.loads(acc["pending_plan_json"]) if acc["pending_plan_json"] else None

        prev_rows = conn.execute(
            "SELECT date, nav, a_sector_nav, csi300_nav, mmf_nav FROM aw_paper_daily_nav WHERE account_id = ? ORDER BY date ASC",
            (account_id,),
        ).fetchall()
        peak_nav = max([float(r["nav"]) for r in prev_rows], default=1.0)
        prev_nav = float(prev_rows[-1]["nav"]) if prev_rows else 1.0

        # Baselines on eff_start for benchmark NAV normalization
        base_d = eff_start if eff_start in avail_maps["A_Sector_5T"] else step_dates[0]
        base_a = float(avail_maps["A_Sector_5T"].get(base_d, 1.0))
        base_csi = float(avail_maps["CN_CSI300"].get(base_d, 1.0)) if "CN_CSI300" in avail_maps else None
        base_mmf = float(avail_maps["Cash_MMF"].get(base_d, 1.0)) if "Cash_MMF" in avail_maps else None

        for d in step_dates:
            ci = date_to_cidx[d]
            if not cur_w:
                # Initial entry at eff_start using strictly causal weights as of `d`
                init_w = w_fn(ci, common_dates, {})
                cur_w = {k: float(init_w.get(k, 0.0)) for k in req_sleeves}
                # Charge initial one-way buy friction cleanly
                equity *= (1.0 - one_way_cost)
                for k, tw in cur_w.items():
                    if tw <= 1e-4:
                        continue
                    etf_c, etf_n = SLEEVE_ETF_META.get(k, ("", k))
                    notional = equity * tw
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO aw_paper_rebalances (
                            account_id, signal_date, exec_date, sleeve, etf_code, etf_name,
                            side, prev_weight, target_weight, delta_weight, notional, fee, reason, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, 'buy', 0.0, ?, ?, ?, ?, '初始建仓', ?)
                        """,
                        (account_id, d, d, k, etf_c, etf_n, round(tw, 4), round(tw, 4), round(notional, 2), round(notional * one_way_cost, 2), now),
                    )
                    rebalances_executed += 1
                d_ret = 0.0
            else:
                # Day `d` earns return from previous close -> today close under `cur_w`
                prev_d = common_dates[ci - 1]
                sleeve_r: Dict[str, float] = {}
                for k in req_sleeves:
                    p0 = float(avail_maps[k][prev_d])
                    p1 = float(avail_maps[k][d])
                    sleeve_r[k] = (p1 / max(p0, 1e-12) - 1.0)
                day_r = sum(cur_w.get(k, 0.0) * sleeve_r[k] for k in req_sleeves)
                equity *= (1.0 + day_r)
                if abs(1.0 + day_r) > 1e-12:
                    cur_w = {k: cur_w.get(k, 0.0) * (1.0 + sleeve_r[k]) / (1.0 + day_r) for k in req_sleeves}

                # Execute pending rebalance plan scheduled at previous day's close!
                if pending_plan is not None and pending_plan.get("will_execute_next_open"):
                    tgt_w = {k: float(v) for k, v in (pending_plan.get("target_weights") or {}).items()}
                    l1_diff = sum(abs(tgt_w.get(k, 0.0) - cur_w.get(k, 0.0)) for k in req_sleeves)
                    if l1_diff >= min_drift:
                        sig_d = str(pending_plan["signal_date"])
                        fee_tot = equity * l1_diff * one_way_cost
                        equity = max(0.0, equity - fee_tot)
                        for k in req_sleeves:
                            pw = cur_w.get(k, 0.0)
                            tw = tgt_w.get(k, 0.0)
                            dw = tw - pw
                            if abs(dw) < 0.005:
                                continue
                            side = "buy" if dw > 0 else "sell"
                            etf_c, etf_n = SLEEVE_ETF_META.get(k, ("", k))
                            notional = abs(dw) * equity
                            mode_str = str(cfg.get("mode") or "")
                            any_top_hit = any(
                                bool(a.get("wk_top_triggered")) for a in (pending_plan.get("actions") or [])
                            )
                            self_top_hit = any(
                                a.get("sleeve") == k and bool(a.get("wk_top_triggered"))
                                for a in (pending_plan.get("actions") or [])
                            )
                            cb_snap = pending_plan.get("chan_breadth") or {}
                            br_hit = bool(cb_snap.get("top_breadth_triggered") or cb_snap.get("zs_below_triggered"))
                            if mode_str in ("chan_trend_risk_parity", "chan_breadth_trend_rp") and self_top_hit and side == "sell":
                                reason = "周线顶背离降权切债"
                            elif mode_str == "chan_breadth_trend_rp" and br_hit and k in ("A_Hybrid_v3", "A_Adapt_5T", "A_Dual_5T") and side == "sell":
                                reason = "26行业缠论宽度护盾切债"
                            elif mode_str in ("chan_trend_risk_parity", "chan_breadth_trend_rp") and k == cfg.get("safe_haven_sleeve") and (any_top_hit or br_hit):
                                reason = "周线背离/宽度护盾切债"
                            elif mode_str in ("trend_risk_parity", "chan_trend_risk_parity", "chan_breadth_trend_rp") and k == cfg.get("safe_haven_sleeve"):
                                reason = "趋势避险切债"
                            else:
                                reason = "风险平价定期再平衡"
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO aw_paper_rebalances (
                                    account_id, signal_date, exec_date, sleeve, etf_code, etf_name,
                                    side, prev_weight, target_weight, delta_weight, notional, fee, reason, created_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    account_id, sig_d, d, k, etf_c, etf_n, side,
                                    round(pw, 4), round(tw, 4), round(dw, 4),
                                    round(notional, 2), round(notional * one_way_cost, 2), reason, now,
                                ),
                            )
                            rebalances_executed += 1
                        cur_w = {k: float(tgt_w.get(k, 0.0)) for k in req_sleeves}
                d_ret = (equity / init_cap) / max(prev_nav, 1e-12) - 1.0

            nav = equity / init_cap
            prev_nav = nav
            peak_nav = max(peak_nav, nav)
            dd = (nav - peak_nav) / max(peak_nav, 1e-12)

            a_n = float(avail_maps["A_Sector_5T"][d]) / max(base_a, 1e-12)
            csi_n = (float(avail_maps["CN_CSI300"][d]) / max(base_csi, 1e-12)) if (base_csi and "CN_CSI300" in avail_maps) else None
            mmf_n = (float(avail_maps["Cash_MMF"][d]) / max(base_mmf, 1e-12)) if (base_mmf and "Cash_MMF" in avail_maps) else None

            conn.execute(
                """
                INSERT OR REPLACE INTO aw_paper_daily_nav (
                    account_id, date, equity, nav, daily_return, drawdown,
                    a_sector_nav, csi300_nav, mmf_nav, weights_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    account_id,
                    d,
                    round(equity, 2),
                    round(nav, 6),
                    round(d_ret, 6),
                    round(dd, 6),
                    round(a_n, 6),
                    round(csi_n, 6) if csi_n is not None else None,
                    round(mmf_n, 6) if mmf_n is not None else None,
                    json.dumps({k: round(cur_w.get(k, 0.0), 4) for k in req_sleeves}),
                ),
            )

            # At close of day `d`, evaluate latest target weights & whether next open triggers rebalance
            day_counter += 1
            rem = freq - (day_counter % freq) if (day_counter % freq) != 0 else 0
            will_exec = (day_counter % freq == 0)
            tgt_now = w_fn(ci, common_dates, {})
            has_dual_sleeve = any(s in req_sleeves for s in ("A_Dual_5T", "A_Adapt_5T", "A_Hybrid_v3"))
            b_day = (breadth_by_date or {}).get(d)
            eff_left_w: Optional[float] = None
            eff_b2_w: Optional[float] = None
            cb_snapshot: Optional[Dict[str, Any]] = None
            ce_snapshot: Optional[Dict[str, Any]] = None
            if "A_Hybrid_v3" in req_sleeves or "A_Adapt_5T" in req_sleeves:
                sc = float(cfg.get("dual_adaptive_scale", 1.5))
                mx = float(cfg.get("dual_adaptive_max_left", 0.40))
                pct_bot = float((b_day or {}).get("pct_wk_bot_div", 0.0))
                eff_left_w = float(np.clip(sc * pct_bot, 0.0, mx))
                if "A_Hybrid_v3" in req_sleeves:
                    eff_b2_w = float(cfg.get("dual_b2_weight", 0.25))
                    ce_snapshot = (chan_event_details or {}).get("A_Hybrid_v3")
            elif "A_Dual_5T" in req_sleeves:
                eff_left_w = float(cfg.get("dual_left_weight", 0.25))
            elif "A_PureChan_S6" in req_sleeves:
                ce_snapshot = (chan_event_details or {}).get("A_PureChan_S6")
            elif "A_PureChan_B2R" in req_sleeves:
                ce_snapshot = (chan_event_details or {}).get("A_PureChan_B2R")

            if mode_str in ("chan_breadth_trend_rp", "pure_chan_dual_div") and b_day is not None:
                top_thr = float(cfg.get("breadth_top_thr", 0.20))
                zs_thr = float(cfg.get("breadth_zs_below_thr", 0.50))
                cb_snapshot = {
                    "date": d,
                    "n_sectors": int(b_day.get("n_sectors", 0)),
                    "pct_wk_bot_div": round(float(b_day.get("pct_wk_bot_div", 0.0)), 4),
                    "pct_wk_top_div": round(float(b_day.get("pct_wk_top_div", 0.0)), 4),
                    "pct_wk_above_zg": round(float(b_day.get("pct_wk_above_zg", 0.0)), 4),
                    "pct_wk_below_zd": round(float(b_day.get("pct_wk_below_zd", 0.0)), 4),
                    "net_wk_zs_breadth": round(float(b_day.get("net_wk_zs_breadth", 0.0)), 4),
                    "adaptive_left_weight": round(float(eff_left_w or 0.0), 4),
                    "top_breadth_triggered": bool(float(b_day.get("pct_wk_top_div", 0.0)) >= top_thr),
                    "zs_below_triggered": bool(float(b_day.get("pct_wk_below_zd", 0.0)) >= zs_thr),
                    "top_breadth_thr": top_thr,
                    "zs_below_thr": zs_thr,
                }

            pending_plan = _build_plan_payload(
                signal_date=d,
                equity=equity,
                cur_weights=cur_w,
                target_weights=tgt_now,
                vol_maps=vol_maps,
                trend_maps=trend_maps,
                min_drift=min_drift,
                will_execute_next_open=will_exec,
                days_until_rebalance=0 if will_exec else rem,
                macro_sigs_by_sleeve=macro_sigs if need_chan else None,
                wk_top_div_thr=wk_top_thr,
                dual_left_holdings=(dual_left_holdings or []) if has_dual_sleeve else None,
                dual_left_weight=eff_left_w,
                chan_breadth_snapshot=cb_snapshot,
                chan_event_snapshot=ce_snapshot,
                dual_b2_weight=eff_b2_w,
            )

        if mode_str == "pure_chan_dual_div" and chan_event_details:
            pure_sl = req_sleeves[0] if req_sleeves else "A_PureChan_S6"
            evs = (chan_event_details.get(pure_sl) or {}).get("trade_events") or []
            if evs:
                rebalances_executed += _sync_pure_chan_trade_events(
                    conn,
                    account_id=account_id,
                    pure_sleeve=pure_sl,
                    trade_events=evs,
                    init_cap=init_cap,
                    one_way_cost=one_way_cost,
                    now_iso=now,
                )

        conn.execute(
            """
            UPDATE aw_paper_accounts
            SET equity = ?,
                weights_json = ?,
                start_date = COALESCE(start_date, ?),
                last_processed_date = ?,
                trading_day_counter = ?,
                pending_plan_json = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                round(equity, 2),
                json.dumps({k: round(cur_w.get(k, 0.0), 6) for k in req_sleeves}),
                eff_start,
                step_dates[-1],
                day_counter,
                json.dumps(pending_plan, ensure_ascii=False) if pending_plan is not None else None,
                now,
                account_id,
            ),
        )
        conn.commit()

    return {
        "account_id": account_id,
        "days_processed": len(step_dates),
        "start_date": eff_start,
        "last_processed_date": step_dates[-1],
        "rebalances_executed": rebalances_executed,
        "equity": round(equity, 2),
    }


def step_all_aw_paper_accounts(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    account_id: Optional[str] = None,
    start_date: Optional[str] = None,
    up_to_date: Optional[str] = None,
    default_bootstrap_days: int = 60,
) -> List[Dict[str, Any]]:
    """Initialize defaults if missing and step all (or one) All-Weather shadow accounts."""
    init_default_aw_paper_accounts(db_path=db_path)
    with sqlite3.connect(db_path) as conn:
        if account_id:
            acc_ids = [account_id]
        else:
            acc_ids = [str(r[0]) for r in conn.execute("SELECT id FROM aw_paper_accounts ORDER BY id").fetchall()]

    nav_maps, macro_sigs, dual_left_holdings, breadth_by_date, chan_event_details = build_all_sleeve_context(
        db_path=db_path,
        up_to_date=up_to_date,
        tail_days=max(260, int(default_bootstrap_days) + 140),
        include_chan_dual=True,
    )
    return [
        step_aw_paper_account(
            aid,
            db_path=db_path,
            start_date=start_date,
            up_to_date=up_to_date,
            default_bootstrap_days=default_bootstrap_days,
            preloaded_nav_maps=nav_maps,
            preloaded_macro_sigs=macro_sigs,
            preloaded_dual_left_holdings=dual_left_holdings,
            preloaded_breadth_by_date=breadth_by_date,
            preloaded_chan_event_details=chan_event_details,
        )
        for aid in acc_ids
    ]
