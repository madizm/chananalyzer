"""Sector ETF Rotation + High-Liquidity Stock 2nd-BSP Alpha Enhancement Engine.

Implements the strictly causal multi-layer funnel:
  1. Sector ETF Momentum Ranking (`MultiMom 10/20/40D` + own `close > MA20`) as of `T-1` close -> Top 3 / Top 5 strong sectors.
  2. Transparent `SECTOR_TO_TDX_INDUSTRIES` mapping linking the 26 orthogonal sector indices to A-share constituents.
  3. Causal high-liquidity filter (`Top 300` / `Top 800` rolling 20D turnover strictly `< T`).
  4. Causal daily uptrend confirmation (`close > MA20`, optional rising `MA20` slope) strictly as of `T-1` close.
  5. 30M 2nd-BSP pullback confirmation (`decision_time` on day `T`).
  6. True friction-adjusted Sector-Relative Alpha label:
       Alpha_vs_ETF(H) = Stock_Net_Ret(T+1 open -> T+1+H close) - Sector_ETF_Net_Ret(T+1 open -> T+1+H close)
     where Stock pays A-share stamp duty (5bp sell) + 1.5bp comm/side + 5bp slip/side,
     and Sector ETF pays 0 stamp duty + 1.5bp comm/side + 3bp slip/side.
  7. Pure within-sector cross-sectional relative features (strictly `<= T-1` close, zero market timing features).
"""
from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH, _norm_date
from Debug.etf_rotation import (
    CURATED_SECTOR_POOL,
    DailyBar,
    build_score_matrix,
    compute_realized_vol,
    compute_sma,
    load_tracked_index_daily_bars,
)

# Explicit, transparent mapping from each of the 26 orthogonal sector indices (`CURATED_SECTOR_POOL`)
# to corresponding TDX industries stored in `chan.db::stock_info.industry`.
SECTOR_TO_TDX_INDUSTRIES: Dict[str, Tuple[str, ...]] = {
    "000685.SH": ("半导体",),
    "000993.SH": ("半导体", "消费电子", "光学光电", "元器件", "IT设备", "软件服务", "通信设备", "其他电子"),
    "399389.SZ": ("通信设备", "通信工程", "电信服务"),
    "399971.SZ": ("游戏", "影视院线", "广告营销", "出版业", "数字媒体", "广播电视"),
    "399264.SZ": ("软件服务", "云服务", "产业互联网"),
    "399994.SZ": ("软件服务", "云服务", "IT设备", "产业互联网"),
    "399808.SZ": ("光伏设备", "风电设备", "电池", "电网设备", "其他发电设备"),
    "399976.SZ": ("电池", "汽车零部件", "乘用车", "商用车", "能源金属"),
    "000693.SH": ("通用设备", "专用设备", "自动化设备", "工程机械", "轨交设备", "电机制造"),
    "399967.SZ": ("军工电子", "航空装备", "航天装备", "地面兵装", "航海装备"),
    "399438.SZ": ("电力", "水务", "燃气", "环境治理"),
    "000819.SH": ("工业金属", "稀有金属", "贵金属", "能源金属", "金属新材料"),
    "399998.SZ": ("煤炭开采", "焦炭加工"),
    "399439.SZ": ("油气开采", "油服工程", "石油化工"),
    "000987.SH": (
        "化学制品", "化学原料", "农用化工", "塑料", "化纤", "橡胶",
        "非金属材料", "玻璃玻纤", "普钢", "特钢", "冶钢原料",
    ),
    "399995.SZ": ("基础建设", "专业工程", "工程咨询服务", "房屋建设", "装饰建材", "水泥", "装修装饰"),
    "399986.SZ": ("全国性银行", "地方性银行"),
    "399975.SZ": ("证券", "多元金融", "保险"),
    "399965.SZ": ("房地产开发", "房产服务", "商业物业经营"),
    "000932.SH": (
        "食品加工", "饮料乳品", "休闲食品", "调味品", "酿酒",
        "白色家电", "小家电", "厨卫电器", "一般零售", "家居用品", "酒店餐饮", "旅游",
    ),
    "399987.SZ": ("酿酒",),
    "000991.SH": ("化学制药", "生物制品", "中药", "医药商业", "医疗器械", "医疗服务"),
    "399989.SZ": ("医疗器械", "医疗服务"),
    "399814.SZ": ("养殖业", "饲料", "种植业", "农产品加工", "动物保健", "渔业", "林业"),
    "399433.SZ": ("航运港口", "公路铁路", "航空机场", "物流"),
    "000015.SH": ("全国性银行", "地方性银行", "煤炭开采", "电力", "石油化工", "公路铁路", "航运港口"),
}


def build_industry_to_sectors_map(
    sector_to_industries: Dict[str, Tuple[str, ...]] = SECTOR_TO_TDX_INDUSTRIES,
) -> Dict[str, Tuple[str, ...]]:
    """Invert `SECTOR_TO_TDX_INDUSTRIES` to `industry -> tuple of candidate sector index codes`."""
    inv: Dict[str, List[str]] = {}
    for sec, inds in sector_to_industries.items():
        for ind in inds:
            inv.setdefault(ind, []).append(sec)
    return {ind: tuple(secs) for ind, secs in inv.items()}


def compute_causal_sector_rankings(
    sector_bars: Dict[str, List[DailyBar]],
    *,
    strategy_type: str = "multi_mom",
    abs_ma_days: int = 20,
) -> Tuple[List[str], Dict[str, List[Tuple[str, float, bool]]]]:
    """Compute strictly causal daily sector ranking `date -> [(sector_code, score, abs_ok), ...]`.

    At trading day `T`, downstream stock filtering MUST read rankings from `prev_date` (`T-1` close)
    so no intraday `T` close information leaks into day `T` decisions.
    """
    dates, sc_mat, ab_mat, _ = build_score_matrix(
        sector_bars,
        strategy_type=strategy_type,
        abs_ma_days=abs_ma_days,
    )
    ranked_by_date: Dict[str, List[Tuple[str, float, bool]]] = {}
    for d in dates:
        sc_d = sc_mat.get(d, {})
        ab_d = ab_mat.get(d, {})
        items = [
            (code, float(score), bool(ab_d.get(code, False)))
            for code, score in sc_d.items()
            if math.isfinite(score)
        ]
        items.sort(key=lambda x: x[1], reverse=True)
        ranked_by_date[d] = items
    return dates, ranked_by_date


def match_stock_to_active_strong_sector(
    industry: str,
    prev_day_ranking: Sequence[Tuple[str, float, bool]],
    *,
    top_k: int = 5,
    require_abs_ok: bool = True,
    ind_to_sectors: Optional[Dict[str, Tuple[str, ...]]] = None,
) -> Optional[Tuple[str, int, float]]:
    """Return `(sector_code, sector_rank_1based, sector_score)` if `industry` belongs to an active Top-K strong sector.

    If an industry maps to multiple active Top-K sectors (e.g., `半导体` maps to both `000685.SH 科创芯片`
    and `000993.SH 全指信息`), selects the highest-ranked qualifying sector index as the benchmark ETF.
    """
    if not industry or not prev_day_ranking:
        return None
    lookup = ind_to_sectors if ind_to_sectors is not None else build_industry_to_sectors_map()
    cand_sectors = set(lookup.get(industry, ()))
    if not cand_sectors:
        return None

    # Identify top-K eligible sectors on `T-1` close
    rank_idx = 0
    for sec_code, score, abs_ok in prev_day_ranking:
        if require_abs_ok and not abs_ok:
            continue
        rank_idx += 1
        if rank_idx > top_k:
            break
        if sec_code in cand_sectors:
            return sec_code, rank_idx, float(score)
    return None


def load_stock_daily_bars_map(
    codes: Sequence[str],
    *,
    db_path: Path = DEFAULT_DB_PATH,
    start_date: Optional[str] = None,
) -> Dict[str, Dict[str, Tuple[float, float, float, float, float]]]:
    """Load daily OHLC + amount for specified stock codes as `code -> {YYYY-MM-DD: (o, h, l, c, amount)}`."""
    uniq = sorted({str(c).strip() for c in codes if str(c).strip()})
    if not uniq:
        return {}
    out: Dict[str, Dict[str, Tuple[float, float, float, float, float]]] = {}
    with sqlite3.connect(db_path) as conn:
        batch_size = 500
        for i in range(0, len(uniq), batch_size):
            batch = uniq[i : i + batch_size]
            placeholders = ",".join("?" for _ in batch)
            sql = f"""
                SELECT code, date, open, high, low, close, COALESCE(amount, 0.0)
                FROM kline_data
                WHERE kl_type = 'DAY' AND code IN ({placeholders})
            """
            params: List[Any] = list(batch)
            if start_date:
                sql += " AND date >= ?"
                params.append(start_date.replace("-", "/"))
            sql += " ORDER BY code ASC, date ASC"
            for code, d_raw, o, h, l, c, amt in conn.execute(sql, params).fetchall():
                d = _norm_date(d_raw)
                if c is None or float(c) <= 0:
                    continue
                out.setdefault(str(code), {})[d] = (
                    float(o or c),
                    float(h or c),
                    float(l or c),
                    float(c),
                    float(amt or 0.0),
                )
    return out


def precompute_causal_daily_series(
    bars_by_date: Dict[str, Tuple[float, float, float, float, float]],
) -> Dict[str, Any]:
    """Precompute sorted dates + causal daily arrays (open, close, amount, ma20, ma60, vol20) for one stock."""
    dates = sorted(bars_by_date.keys())
    n = len(dates)
    date_to_idx = {d: i for i, d in enumerate(dates)}
    opens = np.array([bars_by_date[d][0] for d in dates], dtype=np.float64)
    highs = np.array([bars_by_date[d][1] for d in dates], dtype=np.float64)
    lows = np.array([bars_by_date[d][2] for d in dates], dtype=np.float64)
    closes = np.array([bars_by_date[d][3] for d in dates], dtype=np.float64)
    amounts = np.array([bars_by_date[d][4] for d in dates], dtype=np.float64)
    ma20 = compute_sma(closes, 20)
    ma60 = compute_sma(closes, 60)
    vol20 = compute_realized_vol(closes, 20)
    amt5 = compute_sma(amounts, 5)
    amt20 = compute_sma(amounts, 20)
    return {
        "dates": dates,
        "date_to_idx": date_to_idx,
        "opens": opens,
        "highs": highs,
        "lows": lows,
        "closes": closes,
        "amounts": amounts,
        "ma20": ma20,
        "ma60": ma60,
        "vol20": vol20,
        "amt5": amt5,
        "amt20": amt20,
    }


def compute_net_forward_return(
    entry_open: float,
    exit_close: float,
    *,
    is_etf: bool,
    stock_commission_rate: float = 0.00015,
    stock_stamp_duty: float = 0.0005,
    stock_slippage_bps: float = 5.0,
    etf_commission_rate: float = 0.00015,
    etf_slippage_bps: float = 3.0,
) -> float:
    """Compute exact net return from `T+1 open` to `T+1+H close` with realistic A-share stock vs ETF friction."""
    if entry_open <= 0 or exit_close <= 0:
        return math.nan
    if is_etf:
        slip = etf_slippage_bps / 10_000.0
        buy_px = entry_open * (1.0 + slip) * (1.0 + etf_commission_rate)
        sell_px = exit_close * (1.0 - slip) * (1.0 - etf_commission_rate)
    else:
        slip = stock_slippage_bps / 10_000.0
        buy_px = entry_open * (1.0 + slip) * (1.0 + stock_commission_rate)
        sell_px = exit_close * (1.0 - slip) * (1.0 - stock_commission_rate - stock_stamp_duty)
    return float(sell_px / buy_px - 1.0)


def build_causal_stock_sector_features_and_labels(
    *,
    stock_series: Dict[str, Any],
    sector_series: Dict[str, Any],
    signal_date: str,
    horizons: Sequence[int] = (5, 10, 20),
) -> Optional[Dict[str, Any]]:
    """Compute strictly causal (`<= T-1` close) relative features & forward `T+1 open -> T+1+H close` net returns.

    Strict Zero-Look-Ahead Rules:
      - ALL daily trend & sector-relative features use index `prev_idx` (strictly `< signal_date`, i.e., `T-1` close).
      - Entry executes at `entry_idx` (strictly `> signal_date`, i.e., `T+1` open) on BOTH the stock AND its matched Sector ETF.
      - Requires `entry_date` to match between stock and sector index so both legs are measured on the exact same holding period.
    """
    s_dates = stock_series["dates"]
    e_dates = sector_series["dates"]
    s_idx_map = stock_series["date_to_idx"]
    e_idx_map = sector_series["date_to_idx"]

    # Locate T-1 (strictly < signal_date) on both stock and sector
    # Binary search using bisect on sorted ISO date strings
    from bisect import bisect_left, bisect_right

    pos_s = bisect_left(s_dates, signal_date)
    pos_e = bisect_left(e_dates, signal_date)
    prev_s = pos_s - 1
    prev_e = pos_e - 1
    if prev_s < 20 or prev_e < 20:
        return None

    # Locate T+1 entry day (strictly > signal_date)
    ent_s = bisect_right(s_dates, signal_date)
    if ent_s >= len(s_dates):
        return None
    entry_date = s_dates[ent_s]
    ent_e = e_idx_map.get(entry_date)
    if ent_e is None:
        return None

    # Guard: cannot buy limit-up flat open (open == high == low and >= +9.5% vs prev close)
    if ent_s > 0:
        prev_c_ent = stock_series["closes"][ent_s - 1]
        o_ent = stock_series["opens"][ent_s]
        h_ent = stock_series["highs"][ent_s]
        l_ent = stock_series["lows"][ent_s]
        if prev_c_ent > 0 and abs(h_ent - l_ent) < 1e-6 and (o_ent / prev_c_ent - 1.0) >= 0.095:
            return None

    sc = stock_series["closes"]
    ec = sector_series["closes"]
    c_prev = sc[prev_s]
    e_prev = ec[prev_e]
    ma20_prev = stock_series["ma20"][prev_s]
    ma60_prev = stock_series["ma60"][prev_s]
    vol20_s = stock_series["vol20"][prev_s]
    vol20_e = sector_series["vol20"][prev_e]
    amt5_s = stock_series["amt5"][prev_s]
    amt20_s = stock_series["amt20"][prev_s]

    if not (math.isfinite(ma20_prev) and ma20_prev > 0 and c_prev > 0 and e_prev > 0):
        return None

    # Daily trend flags strictly at T-1 close
    daily_above_ma20 = bool(c_prev > ma20_prev)
    ma20_5ago = stock_series["ma20"][prev_s - 5] if prev_s >= 25 else math.nan
    daily_ma20_rising = bool(math.isfinite(ma20_5ago) and ma20_5ago > 0 and ma20_prev > ma20_5ago)
    daily_bull_align = bool(math.isfinite(ma60_prev) and ma60_prev > 0 and c_prev > ma20_prev > ma60_prev)

    # Pure stock vs sector relative features strictly at T-1 close
    def _ret(arr: np.ndarray, idx: int, lb: int) -> float:
        if idx < lb or arr[idx - lb] <= 0:
            return math.nan
        return float(arr[idx] / arr[idx - lb] - 1.0)

    s_ret5, e_ret5 = _ret(sc, prev_s, 5), _ret(ec, prev_e, 5)
    s_ret10, e_ret10 = _ret(sc, prev_s, 10), _ret(ec, prev_e, 10)
    s_ret20, e_ret20 = _ret(sc, prev_s, 20), _ret(ec, prev_e, 20)

    feat: Dict[str, Any] = {
        "prev_date": s_dates[prev_s],
        "entry_date": entry_date,
        "daily_above_ma20": daily_above_ma20,
        "daily_ma20_rising": daily_ma20_rising,
        "daily_bull_align": daily_bull_align,
        "sf_dist_ma20": float(c_prev / ma20_prev - 1.0),
        "sf_dist_ma60": float(c_prev / ma60_prev - 1.0) if (math.isfinite(ma60_prev) and ma60_prev > 0) else math.nan,
        "sf_ma20_slope5": float(ma20_prev / ma20_5ago - 1.0) if (math.isfinite(ma20_5ago) and ma20_5ago > 0) else math.nan,
        "sf_rel_ret_5d": float(s_ret5 - e_ret5) if (math.isfinite(s_ret5) and math.isfinite(e_ret5)) else math.nan,
        "sf_rel_ret_10d": float(s_ret10 - e_ret10) if (math.isfinite(s_ret10) and math.isfinite(e_ret10)) else math.nan,
        "sf_rel_ret_20d": float(s_ret20 - e_ret20) if (math.isfinite(s_ret20) and math.isfinite(e_ret20)) else math.nan,
        "sf_stock_ret_5d": s_ret5,
        "sf_stock_ret_20d": s_ret20,
        "sf_rel_vol_20d": float(vol20_s / max(vol20_e, 0.05)) if (math.isfinite(vol20_s) and math.isfinite(vol20_e)) else math.nan,
        "sf_vol20_stock": float(vol20_s) if math.isfinite(vol20_s) else math.nan,
        "sf_amt_ratio_5_20": float(amt5_s / max(amt20_s, 1.0)) if (math.isfinite(amt5_s) and math.isfinite(amt20_s) and amt20_s > 0) else math.nan,
        "sf_log_amt20": float(math.log1p(max(amt20_s, 0.0))) if math.isfinite(amt20_s) else math.nan,
    }

    # Forward aligned returns & true Sector-Relative Alpha for each horizon H (trading days)
    s_open = stock_series["opens"][ent_s]
    e_open = sector_series["opens"][ent_e]
    for h in horizons:
        exit_s = ent_s + int(h) - 1
        if exit_s >= len(s_dates):
            feat[f"stock_net_ret_{h}d"] = math.nan
            feat[f"etf_net_ret_{h}d"] = math.nan
            feat[f"alpha_vs_etf_{h}d"] = math.nan
            feat[f"exit_date_{h}d"] = ""
            continue
        exit_d = s_dates[exit_s]
        exit_e = e_idx_map.get(exit_d)
        if exit_e is None:
            # Fall back to nearest sector bar <= exit_d
            pe = bisect_right(e_dates, exit_d) - 1
            exit_e = pe if pe >= ent_e else None
        if exit_e is None:
            feat[f"stock_net_ret_{h}d"] = math.nan
            feat[f"etf_net_ret_{h}d"] = math.nan
            feat[f"alpha_vs_etf_{h}d"] = math.nan
            feat[f"exit_date_{h}d"] = ""
            continue

        s_ret = compute_net_forward_return(s_open, stock_series["closes"][exit_s], is_etf=False)
        e_ret = compute_net_forward_return(e_open, sector_series["closes"][exit_e], is_etf=True)
        feat[f"stock_net_ret_{h}d"] = s_ret
        feat[f"etf_net_ret_{h}d"] = e_ret
        feat[f"alpha_vs_etf_{h}d"] = float(s_ret - e_ret) if (math.isfinite(s_ret) and math.isfinite(e_ret)) else math.nan
        feat[f"exit_date_{h}d"] = exit_d

    return feat
