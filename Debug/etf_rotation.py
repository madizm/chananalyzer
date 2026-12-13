"""Strictly causal Index / Sector ETF Rotation Engine (T close decision -> T+1 open execution).

Designed for low-friction A-share ETF rotation (no stamp duty, ~1.5bp commission + 3bp slippage)
with zero look-ahead:
  - All momentum, volatility, trend, and daily Chan structure signals at day `T` use ONLY
    bars with `date <= T`.
  - Rebalances execute strictly at `T+1` `open` price.
  - Supports Dual Momentum (Relative Cross-Sectional Rank + Absolute Trend Cash Defense),
    rank hysteresis buffer (`hold_rank_buffer`) to curb unnecessary turnover, equal-weight or
    inverse-volatility sizing, and causal point-in-time daily Chan structure overlays.
  - Includes built-in fixed-slot random permutation testing and 5-day moving-block bootstrap CIs.
"""
from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ChanConfig import CChanConfig
from Common.CEnum import BSP_TYPE, DATA_FIELD, KL_TYPE, MACD_ALGO
from Common.CTime import CTime
from Common.ModelUniverse import TRACKED_INDEX_INDUSTRY
from Debug.bsp_portfolio_backtest import DEFAULT_DB_PATH, _norm_date
from KLine.KLine_List import CKLine_List
from KLine.KLine_Unit import CKLine_Unit

# 26 orthogonal, non-overlapping major A-share sector / industry / defensive ETF indices
# (curated from the 119 `ETF追踪的指数` in chan.db to avoid duplicate clones).
CURATED_SECTOR_POOL: Tuple[str, ...] = (
    # Tech / TMT
    "000685.SH",  # 科创芯片
    "000993.SH",  # 全指信息
    "399389.SZ",  # 国证通信
    "399971.SZ",  # 中证传媒
    "399264.SZ",  # 创业软件
    "399994.SZ",  # 信息安全
    # New Energy / Advanced Manufacturing
    "399808.SZ",  # 中证新能
    "399976.SZ",  # CS新能车
    "000693.SH",  # 科创机械
    "399967.SZ",  # 中证军工
    "399438.SZ",  # 绿色电力
    # Cyclicals / Resources / Infra
    "000819.SH",  # 有色金属
    "399998.SZ",  # 中证煤炭
    "399439.SZ",  # 国证油气
    "000987.SH",  # 全指材料
    "399995.SZ",  # 基建工程
    # Financials / Property
    "399986.SZ",  # 中证银行
    "399975.SZ",  # 证券公司
    "399965.SZ",  # 800地产
    # Consumer / Healthcare / Agri / Transport
    "000932.SH",  # 中证消费
    "399987.SZ",  # 中证酒
    "000991.SH",  # 全指医药
    "399989.SZ",  # 中证医疗
    "399814.SZ",  # 大农业
    "399433.SZ",  # 国证交运
    # Defensive Dividend
    "000015.SH",  # 红利指数
)

# 10 core broad-market & style ETF indices
BROAD_STYLE_POOL: Tuple[str, ...] = (
    "000016.SH",  # 上证50
    "000300.SH",  # 沪深300
    "000905.SH",  # 中证500
    "000852.SH",  # 中证1000
    "399303.SZ",  # 国证2000
    "399006.SZ",  # 创业板指
    "000688.SH",  # 科创50
    "000015.SH",  # 红利指数
    "399372.SZ",  # 大盘成长
    "399373.SZ",  # 大盘价值
)


@dataclass(frozen=True)
class DailyBar:
    date: str  # "YYYY-MM-DD"
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    amount: float = 0.0


@dataclass(frozen=True)
class RotationConfig:
    top_k: int = 3
    hold_rank_buffer: int = 5  # keep existing holding if still ranked <= hold_rank_buffer & passes filter
    rebalance_freq_days: int = 5  # rebalance every N trading days (5 = weekly)
    absolute_trend_filter: bool = True  # cash defense: require score > 0 and close > MA(abs_ma_days)
    abs_ma_days: int = 20
    sizing_mode: str = "equal"  # "equal" | "inv_vol"
    vol_lookback: int = 20
    commission_rate: float = 0.00015  # 1.5 bps per side (no stamp duty on A-share ETFs)
    slippage_bps: float = 3.0  # 3 bps per side
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    initial_capital: float = 1_000_000.0


@dataclass
class RotationNavPoint:
    date: str
    equity: float
    nav: float
    daily_return: float
    drawdown: float
    exposure: float
    n_holdings: int
    holdings: Tuple[str, ...]


@dataclass
class RotationResult:
    metrics: Dict[str, Any]
    daily_nav: List[RotationNavPoint]
    rebalance_log: List[Dict[str, Any]]


def load_tracked_index_daily_bars(
    codes: Optional[Sequence[str]] = None,
    *,
    db_path: Path = DEFAULT_DB_PATH,
) -> Tuple[Dict[str, List[DailyBar]], Dict[str, str]]:
    """Load daily OHLCV bars and names for tracked ETF indices from `chan.db`."""
    with sqlite3.connect(db_path) as conn:
        if codes is None:
            meta_rows = conn.execute(
                "SELECT code, name FROM stock_info WHERE industry = ? ORDER BY code",
                (TRACKED_INDEX_INDUSTRY,),
            ).fetchall()
        else:
            ph = ",".join("?" for _ in codes)
            meta_rows = conn.execute(
                f"SELECT code, name FROM stock_info WHERE code IN ({ph}) ORDER BY code",
                list(codes),
            ).fetchall()
        names = {str(c): str(n or c) for c, n in meta_rows}
        target_codes = sorted(names.keys())
        if not target_codes:
            return {}, {}

        ph = ",".join("?" for _ in target_codes)
        rows = conn.execute(
            f"""
            SELECT code, date, open, high, low, close, volume, amount
            FROM kline_data
            WHERE code IN ({ph}) AND kl_type = 'DAY'
            ORDER BY code ASC, date ASC
            """,
            target_codes,
        ).fetchall()

    bars_by_code: Dict[str, List[DailyBar]] = {}
    for code, d_raw, o, h, l, c, v, amt in rows:
        cs = str(code)
        bars_by_code.setdefault(cs, []).append(
            DailyBar(
                date=_norm_date(d_raw),
                open=float(o),
                high=float(h),
                low=float(l),
                close=float(c),
                volume=float(v or 0.0),
                amount=float(amt or 0.0),
            )
        )
    return bars_by_code, names


def compute_r2_slope_score(closes: np.ndarray, window: int = 20) -> np.ndarray:
    """Strictly causal R^2-weighted annualized log-price slope momentum (`slope_ann * R^2`)."""
    n = len(closes)
    out = np.full(n, np.nan, dtype=np.float64)
    w = max(5, int(window))
    x = np.arange(w, dtype=np.float64)
    x_mean = float(np.mean(x))
    x_var = float(np.sum((x - x_mean) ** 2))
    log_c = np.log(np.maximum(closes.astype(np.float64), 1e-8))

    for i in range(w - 1, n):
        y = log_c[i - w + 1 : i + 1]
        y_mean = float(np.mean(y))
        cov = float(np.sum((x - x_mean) * (y - y_mean)))
        slope = cov / x_var
        y_hat = y_mean + slope * (x - x_mean)
        ss_tot = float(np.sum((y - y_mean) ** 2))
        ss_res = float(np.sum((y - y_hat) ** 2))
        r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
        ann_ret = math.expm1(slope * 250.0)
        out[i] = ann_ret * r2
    return out


def compute_sharpe_momentum(closes: np.ndarray, window: int = 20) -> np.ndarray:
    """Strictly causal volatility-adjusted momentum (`ret_w / realized_vol_w`)."""
    n = len(closes)
    out = np.full(n, np.nan, dtype=np.float64)
    w = max(5, int(window))
    rets = np.zeros(n, dtype=np.float64)
    rets[1:] = closes[1:] / np.maximum(closes[:-1], 1e-8) - 1.0
    for i in range(w, n):
        cum_ret = float(closes[i] / max(closes[i - w], 1e-8) - 1.0)
        vol = float(np.std(rets[i - w + 1 : i + 1], ddof=1)) * math.sqrt(w)
        out[i] = cum_ret / max(vol, 0.015)
    return out


def compute_multi_horizon_momentum(closes: np.ndarray) -> np.ndarray:
    """Strictly causal blended 10D/20D/40D risk-adjusted momentum."""
    m10 = compute_sharpe_momentum(closes, 10)
    m20 = compute_sharpe_momentum(closes, 20)
    m40 = compute_sharpe_momentum(closes, 40)
    return 0.30 * m10 + 0.45 * m20 + 0.25 * m40


def compute_realized_vol(closes: np.ndarray, window: int = 20) -> np.ndarray:
    """Strictly causal trailing annualized volatility."""
    n = len(closes)
    out = np.full(n, np.nan, dtype=np.float64)
    w = max(5, int(window))
    rets = np.zeros(n, dtype=np.float64)
    rets[1:] = closes[1:] / np.maximum(closes[:-1], 1e-8) - 1.0
    for i in range(w, n):
        out[i] = float(np.std(rets[i - w + 1 : i + 1], ddof=1)) * math.sqrt(252.0)
    return out


def compute_sma(closes: np.ndarray, window: int = 20) -> np.ndarray:
    """Strictly causal Simple Moving Average."""
    n = len(closes)
    out = np.full(n, np.nan, dtype=np.float64)
    w = max(1, int(window))
    csum = np.cumsum(np.insert(closes.astype(np.float64), 0, 0.0))
    if n >= w:
        out[w - 1 :] = (csum[w:] - csum[:-w]) / float(w)
    return out


def compute_causal_daily_chan_signals(bars: Sequence[DailyBar]) -> Dict[str, Dict[str, float]]:
    """Replay `CKLine_List` bar-by-bar chronologically to extract strictly point-in-time Chan structure.

    At day `T`, ONLY bars `0..T` have been fed into `CKLine_List`, guaranteeing 100% zero look-ahead.
    Returns per-date features:
      - `bi_dir`: +1.0 if latest confirmed bi is up, -1.0 if down, 0.0 if none
      - `above_zs_high`: 1.0 if close > latest ZS high (3rd-buy breakout zone), else 0.0
      - `below_zs_low`: 1.0 if close < latest ZS low (breakdown zone), else 0.0
      - `recent_buy_bsp`: 1.0 if latest BSP (within 15 bars) is a buy BSP (1/1p/2/2s/3a/3b), else 0.0
      - `recent_sell_bsp`: 1.0 if latest BSP (within 15 bars) is a sell BSP, else 0.0
      - `chan_score`: composite structural regime in `[-2.0, +2.0]`
    """
    conf = CChanConfig(
        {
            "bi_strict": True,
            "trigger_step": False,
            "bs_type": "1,1p,2,2s,3a,3b",
            "divergence_rate": 0.9,
            "min_zs_cnt": 1,
        }
    )
    kl_list = CKLine_List(KL_TYPE.K_DAY, conf=conf)
    out: Dict[str, Dict[str, float]] = {}

    for idx, b in enumerate(bars):
        yr, mo, dy = (int(p) for p in b.date.split("-"))
        kl_dict = {
            DATA_FIELD.FIELD_TIME: CTime(yr, mo, dy, 0, 0),
            DATA_FIELD.FIELD_OPEN: b.open,
            DATA_FIELD.FIELD_HIGH: b.high,
            DATA_FIELD.FIELD_LOW: b.low,
            DATA_FIELD.FIELD_CLOSE: b.close,
            DATA_FIELD.FIELD_VOLUME: b.volume,
        }
        klu = CKLine_Unit(kl_dict)
        klu.set_idx(idx)
        kl_list.add_single_klu(klu)
        if idx >= 10:
            kl_list.cal_seg_and_zs()

        # Latest confirmed bi direction
        bi_dir = 0.0
        for bi in reversed(kl_list.bi_list):
            if bi.is_sure:
                bi_dir = 1.0 if bi.is_up() else -1.0
                break

        # Latest ZhongShu (ZS) breakout / breakdown check
        above_zs_high = 0.0
        below_zs_low = 0.0
        zs_lst = getattr(kl_list.zs_list, "zs_lst", [])
        if zs_lst:
            last_zs = zs_lst[-1]
            if b.close > float(last_zs.high):
                above_zs_high = 1.0
            elif b.close < float(last_zs.low):
                below_zs_low = 1.0

        # Latest BSP within 15 daily bars (granular BSP types for graded risk control)
        recent_buy_bsp = 0.0
        recent_sell_bsp = 0.0
        sell1_active = 0.0
        sell2_active = 0.0
        buy23_recovery = 0.0
        last_bsp_age = 999.0
        bsps = kl_list.bs_point_lst.getSortedBspList()
        if bsps:
            last_bsp = bsps[-1]
            age = idx - int(last_bsp.klu.idx)
            last_bsp_age = float(age)
            btypes = set(last_bsp.type or [])
            if 0 <= age <= 15:
                if last_bsp.is_buy:
                    recent_buy_bsp = 1.0
                    if btypes & {BSP_TYPE.T2, BSP_TYPE.T2S, BSP_TYPE.T3A, BSP_TYPE.T3B}:
                        buy23_recovery = 1.0
                else:
                    recent_sell_bsp = 1.0
                    if btypes & {BSP_TYPE.T2, BSP_TYPE.T2S, BSP_TYPE.T3A, BSP_TYPE.T3B}:
                        sell2_active = 1.0
                    if btypes & {BSP_TYPE.T1, BSP_TYPE.T1P}:
                        sell1_active = 1.0

        # Strictly causal daily Top Divergence (`日线顶背驰`):
        # Latest up-bi makes a new price high over the preceding up-bi while MACD area/peak weakens.
        top_divergence = 0.0
        if len(kl_list.bi_list) >= 3:
            up_bis = [bi for bi in kl_list.bi_list if bi.is_up()]
            if len(up_bis) >= 2:
                curr_up = up_bis[-1]
                prev_up = up_bis[-2]
                end_idx = int(curr_up.get_end_klu().idx)
                if 0 <= (idx - end_idx) <= 5 and curr_up._high() > prev_up._high():
                    try:
                        c_area = float(curr_up.cal_macd_metric(MACD_ALGO.AREA, is_reverse=False))
                        p_area = float(prev_up.cal_macd_metric(MACD_ALGO.AREA, is_reverse=False))
                        c_peak = float(curr_up.cal_macd_metric(MACD_ALGO.PEAK, is_reverse=False))
                        p_peak = float(prev_up.cal_macd_metric(MACD_ALGO.PEAK, is_reverse=False))
                        if (p_area > 1e-8 and c_area < p_area * 0.90) or (p_peak > 1e-8 and c_peak < p_peak * 0.90):
                            top_divergence = 1.0
                    except Exception:
                        pass

        chan_score = (
            0.5 * bi_dir
            + 0.75 * above_zs_high
            - 0.75 * below_zs_low
            + 0.75 * recent_buy_bsp
            - 0.75 * recent_sell_bsp
        )
        out[b.date] = {
            "bi_dir": bi_dir,
            "above_zs_high": above_zs_high,
            "below_zs_low": below_zs_low,
            "recent_buy_bsp": recent_buy_bsp,
            "recent_sell_bsp": recent_sell_bsp,
            "sell1_active": sell1_active,
            "sell2_active": sell2_active,
            "buy23_recovery": buy23_recovery,
            "top_divergence": top_divergence,
            "last_bsp_age": last_bsp_age,
            "chan_score": float(chan_score),
        }
    return out


def build_score_matrix(
    bars_by_code: Dict[str, List[DailyBar]],
    *,
    strategy_type: str,
    chan_signals_by_code: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
    momentum_window: int = 20,
    abs_ma_days: int = 20,
) -> Tuple[List[str], Dict[str, Dict[str, float]], Dict[str, Dict[str, bool]], Dict[str, Dict[str, float]]]:
    """Build aligned causal daily `(scores, abs_trend_ok, vols)` tables keyed by `[date][code]`.

    Supported `strategy_type`:
      - `r2_slope_20`:       20D R^2-weighted log-price slope
      - `r2_slope_15`:       15D R^2-weighted log-price slope
      - `r2_slope_30`:       30D R^2-weighted log-price slope
      - `sharpe_mom_20`:     20D risk-adjusted momentum
      - `multi_mom`:         Blended 10D/20D/40D risk-adjusted momentum
      - `chan_pure`:         Pure point-in-time daily Chan structural score
      - `r2_slope_chan_veto`:20D R^2-slope with Chan sell-BSP / below-ZS veto (`abs_trend_ok &= not sell_exhaustion`)
      - `r2_slope_chan_boost`:20D R^2-slope * (1 + 0.25 * chan_score) (boosts breakout/buy-BSP, penalizes sell-BSP)
      - `multi_mom_chan_veto`:Blended 10/20/40D momentum + Chan sell-BSP / below-ZS veto
    """
    date_set = set()
    for blist in bars_by_code.values():
        for b in blist:
            date_set.add(b.date)
    dates = sorted(date_set)

    scores: Dict[str, Dict[str, float]] = {d: {} for d in dates}
    abs_ok: Dict[str, Dict[str, bool]] = {d: {} for d in dates}
    vols: Dict[str, Dict[str, float]] = {d: {} for d in dates}

    for code, blist in bars_by_code.items():
        closes = np.array([b.close for b in blist], dtype=np.float64)
        ma = compute_sma(closes, abs_ma_days)
        vol = compute_realized_vol(closes, 20)

        if strategy_type.startswith("r2_slope_") and strategy_type.split("_")[-1].isdigit():
            sc_arr = compute_r2_slope_score(closes, int(strategy_type.split("_")[-1]))
        elif strategy_type in {"r2_slope_chan_veto", "r2_slope_chan_boost"}:
            sc_arr = compute_r2_slope_score(closes, momentum_window)
        elif strategy_type.startswith("sharpe_mom_") and strategy_type.split("_")[-1].isdigit():
            sc_arr = compute_sharpe_momentum(closes, int(strategy_type.split("_")[-1]))
        elif strategy_type in {"multi_mom", "multi_mom_chan_veto"}:
            sc_arr = compute_multi_horizon_momentum(closes)
        elif strategy_type == "chan_pure":
            sc_arr = np.full(len(blist), np.nan, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported strategy_type: {strategy_type}")

        c_chan = (chan_signals_by_code or {}).get(code, {})
        for i, b in enumerate(blist):
            ch = c_chan.get(b.date)
            if strategy_type == "chan_pure":
                val = float(ch["chan_score"]) if ch is not None else math.nan
            else:
                val = float(sc_arr[i])
                if strategy_type == "r2_slope_chan_boost" and ch is not None and math.isfinite(val):
                    mult = max(0.25, 1.0 + 0.25 * float(ch["chan_score"]))
                    val = val * mult if val > 0 else val / mult

            trend_pass = bool(
                math.isfinite(val)
                and val > 0.0
                and math.isfinite(ma[i])
                and b.close > ma[i]
            )
            if strategy_type in {"r2_slope_chan_veto", "multi_mom_chan_veto"} and ch is not None:
                # Veto entries on confirmed daily sell BSP or breakdown below ZhongShu low
                if ch["recent_sell_bsp"] > 0.5 or ch["below_zs_low"] > 0.5:
                    trend_pass = False
            elif strategy_type == "chan_pure" and ch is not None:
                trend_pass = bool(val > 0.25 and math.isfinite(ma[i]) and b.close > ma[i])

            if math.isfinite(val):
                scores[b.date][code] = val
            abs_ok[b.date][code] = trend_pass
            if math.isfinite(vol[i]) and vol[i] > 1e-6:
                vols[b.date][code] = float(vol[i])

    return dates, scores, abs_ok, vols


def run_etf_rotation_backtest(
    bars_by_code: Dict[str, List[DailyBar]],
    scores_by_date: Dict[str, Dict[str, float]],
    abs_ok_by_date: Dict[str, Dict[str, bool]],
    vols_by_date: Dict[str, Dict[str, float]],
    cfg: RotationConfig,
    *,
    benchmark_bars: Optional[Sequence[DailyBar]] = None,
    market_gate_by_date: Optional[Dict[str, bool]] = None,
    risk_multiplier_by_date: Optional[Dict[str, Dict[str, float]]] = None,
    risk_realloc_mode: str = "cash",  # "cash" | "realloc"
    daily_risk_trim: bool = False,
) -> RotationResult:
    """Simulate strictly causal ETF rotation: decide on day `T` close -> execute on day `T+1` open."""
    bar_map: Dict[str, Dict[str, DailyBar]] = {
        c: {b.date: b for b in blist} for c, blist in bars_by_code.items()
    }
    bench_map: Dict[str, DailyBar] = {b.date: b for b in (benchmark_bars or [])}

    all_dates = sorted({b.date for blist in bars_by_code.values() for b in blist})
    if cfg.start_date:
        all_dates = [d for d in all_dates if d >= _norm_date(cfg.start_date)]
    if cfg.end_date:
        all_dates = [d for d in all_dates if d <= _norm_date(cfg.end_date)]
    if len(all_dates) < 2:
        return RotationResult(metrics={"error": "insufficient_dates"}, daily_nav=[], rebalance_log=[])

    one_way_cost = float(cfg.commission_rate) + float(cfg.slippage_bps) / 10_000.0
    cash = float(cfg.initial_capital)
    holdings: Dict[str, float] = {}  # code -> shares
    base_target_weights: Dict[str, float] = {}  # last unscaled target weight per held code (for daily_risk_trim)
    applied_risk_mult: Dict[str, float] = {}  # last applied risk multiplier per held code
    last_close: Dict[str, float] = {}
    pending_target_weights: Optional[Dict[str, float]] = None

    daily_nav: List[RotationNavPoint] = []
    rebalance_log: List[Dict[str, Any]] = []
    peak_equity = float(cfg.initial_capital)
    prev_equity = float(cfg.initial_capital)
    total_turnover = 0.0
    total_fees = 0.0
    rebalance_count = 0

    freq = max(1, int(cfg.rebalance_freq_days))

    for idx, d in enumerate(all_dates):
        # =====================================================================
        # PHASE 1: DAY `d` OPEN — Execute target weights decided on day `d-1` close
        # =====================================================================
        if pending_target_weights is not None:
            # Mark portfolio at day `d` OPEN (fallback to prior close)
            open_prices: Dict[str, float] = {}
            for code in set(holdings.keys()) | set(pending_target_weights.keys()):
                b = bar_map.get(code, {}).get(d)
                px = float(b.open) if (b is not None and b.open > 0) else last_close.get(code, 0.0)
                if px > 0:
                    open_prices[code] = px

            cur_mv = sum(sh * open_prices.get(c, last_close.get(c, 0.0)) for c, sh in holdings.items())
            open_equity = cash + cur_mv

            # Sell positions not in target or overweight first, then buy underweight
            target_dollars = {
                c: open_equity * w for c, w in pending_target_weights.items() if c in open_prices and w > 0
            }
            new_holdings: Dict[str, float] = dict(holdings)

            # 1a. Sells
            for c in list(new_holdings.keys()):
                px = open_prices.get(c, 0.0)
                if px <= 0:
                    continue
                cur_val = new_holdings[c] * px
                tgt_val = target_dollars.get(c, 0.0)
                if cur_val > tgt_val + 1e-6:
                    sell_val = cur_val - tgt_val
                    sell_sh = sell_val / px
                    fee = sell_val * one_way_cost
                    cash += sell_val - fee
                    total_fees += fee
                    total_turnover += sell_val
                    rem_sh = new_holdings[c] - sell_sh
                    if rem_sh <= 1e-6 or tgt_val <= 1e-6:
                        del new_holdings[c]
                    else:
                        new_holdings[c] = rem_sh

            # 1b. Buys
            for c, tgt_val in target_dollars.items():
                px = open_prices.get(c, 0.0)
                if px <= 0:
                    continue
                cur_val = new_holdings.get(c, 0.0) * px
                if tgt_val > cur_val + 1e-6:
                    buy_budget = min(tgt_val - cur_val, cash / (1.0 + one_way_cost))
                    if buy_budget <= 1.0:
                        continue
                    fee = buy_budget * one_way_cost
                    cash -= buy_budget + fee
                    total_fees += fee
                    total_turnover += buy_budget
                    new_holdings[c] = new_holdings.get(c, 0.0) + (buy_budget / px)

            holdings = new_holdings
            rebalance_count += 1
            rebalance_log.append(
                {
                    "exec_date": d,
                    "target_weights": dict(pending_target_weights),
                    "n_holdings": len(holdings),
                }
            )
            pending_target_weights = None

        # =====================================================================
        # PHASE 2: DAY `d` CLOSE — Mark-to-market NAV & decide `d+1` rebalance
        # =====================================================================
        for c, bdict in bar_map.items():
            b = bdict.get(d)
            if b is not None and b.close > 0:
                last_close[c] = float(b.close)

        mv_close = sum(sh * last_close.get(c, 0.0) for c, sh in holdings.items())
        equity = cash + mv_close
        peak_equity = max(peak_equity, equity)
        dd = (equity - peak_equity) / peak_equity if peak_equity > 0 else 0.0
        d_ret = (equity - prev_equity) / prev_equity if prev_equity > 0 else 0.0
        prev_equity = equity
        exposure = mv_close / equity if equity > 0 else 0.0

        daily_nav.append(
            RotationNavPoint(
                date=d,
                equity=float(equity),
                nav=float(equity / cfg.initial_capital),
                daily_return=float(d_ret),
                drawdown=float(dd),
                exposure=float(exposure),
                n_holdings=len(holdings),
                holdings=tuple(sorted(holdings.keys())),
            )
        )

        # Schedule rebalance on day `d` close (for execution on `d+1` open)
        if idx < len(all_dates) - 1 and (idx % freq == 0):
            mkt_ok = True if market_gate_by_date is None else bool(market_gate_by_date.get(d, True))
            if not mkt_ok:
                pending_target_weights = {}
            else:
                day_scores = scores_by_date.get(d, {})
                day_abs = abs_ok_by_date.get(d, {})
                day_vols = vols_by_date.get(d, {})
                ranked = sorted(
                    ((c, sc) for c, sc in day_scores.items() if math.isfinite(sc)),
                    key=lambda kv: (kv[1], kv[0]),
                    reverse=True,
                )
                rank_pos = {c: r + 1 for r, (c, _) in enumerate(ranked)}

                chosen: List[str] = []
                # Keep existing holdings still within hysteresis buffer & passing absolute filter
                buf = max(int(cfg.top_k), int(cfg.hold_rank_buffer))
                for c in sorted(holdings.keys(), key=lambda x: rank_pos.get(x, 999999)):
                    if len(chosen) >= cfg.top_k:
                        break
                    r_p = rank_pos.get(c)
                    if r_p is None or r_p > buf:
                        continue
                    if cfg.absolute_trend_filter and not day_abs.get(c, False):
                        continue
                    chosen.append(c)

                # Fill remaining slots from top ranked candidates
                for c, _sc in ranked:
                    if len(chosen) >= cfg.top_k:
                        break
                    if c in chosen:
                        continue
                    if cfg.absolute_trend_filter and not day_abs.get(c, False):
                        continue
                    chosen.append(c)

                if not chosen:
                    pending_target_weights = {}
                    base_target_weights = {}
                    applied_risk_mult = {}
                else:
                    # Target exposure scales with filled slots / top_k (unfilled slots stay in cash!)
                    slot_scale = len(chosen) / float(max(1, cfg.top_k))
                    if cfg.sizing_mode == "inv_vol":
                        inv_v = {c: 1.0 / max(day_vols.get(c, 0.25), 0.08) for c in chosen}
                        sum_iv = sum(inv_v.values())
                        raw_w = {c: slot_scale * (v / sum_iv) for c, v in inv_v.items()}
                    else:
                        w_each = 1.0 / float(max(1, cfg.top_k))
                        raw_w = {c: w_each for c in chosen}

                    base_target_weights = dict(raw_w)
                    if risk_multiplier_by_date is not None:
                        day_rm = risk_multiplier_by_date.get(d, {})
                        applied_risk_mult = {c: max(0.0, min(1.0, float(day_rm.get(c, 1.0)))) for c in chosen}
                        scaled = {c: raw_w[c] * applied_risk_mult[c] for c in chosen if raw_w[c] * applied_risk_mult[c] > 1e-6}
                        if risk_realloc_mode == "realloc" and scaled:
                            sum_s = sum(scaled.values())
                            # Reallocate trimmed budget to healthier chosen ETFs up to `slot_scale`,
                            # while keeping individual cap <= min(0.55, slot_scale) so one ETF never absorbs 100%
                            if sum_s > 1e-8 and sum_s < slot_scale:
                                scale_up = min(slot_scale / sum_s, 1.5)
                                scaled = {c: min(0.55, w * scale_up) for c, w in scaled.items()}
                                tot_sc = sum(scaled.values())
                                if tot_sc > slot_scale:
                                    scaled = {c: w * (slot_scale / tot_sc) for c, w in scaled.items()}
                        pending_target_weights = scaled
                    else:
                        applied_risk_mult = {c: 1.0 for c in chosen}
                        pending_target_weights = raw_w
        elif (
            daily_risk_trim
            and risk_multiplier_by_date is not None
            and idx < len(all_dates) - 1
            and holdings
            and equity > 1e-6
        ):
            # Non-rebalance day protective risk check: if any held ETF's Chan risk multiplier
            # drops strictly below its previously applied multiplier, schedule T+1 open protective trim!
            day_rm = risk_multiplier_by_date.get(d, {})
            need_trim = False
            adj_w: Dict[str, float] = {}
            for c, sh in holdings.items():
                cur_w = (sh * last_close.get(c, 0.0)) / equity
                prev_m = applied_risk_mult.get(c, 1.0)
                new_m = max(0.0, min(1.0, float(day_rm.get(c, 1.0))))
                if new_m < prev_m - 1e-6:
                    need_trim = True
                    base_w = base_target_weights.get(c, cur_w / max(prev_m, 0.1))
                    tgt_c = min(cur_w, base_w * new_m)
                    applied_risk_mult[c] = new_m
                    if tgt_c > 1e-6:
                        adj_w[c] = tgt_c
                else:
                    adj_w[c] = cur_w
            if need_trim:
                pending_target_weights = adj_w

    metrics = _compute_rotation_metrics(
        daily_nav=daily_nav,
        bench_map=bench_map,
        total_turnover=total_turnover,
        total_fees=total_fees,
        rebalance_count=rebalance_count,
        initial_capital=cfg.initial_capital,
    )
    return RotationResult(metrics=metrics, daily_nav=daily_nav, rebalance_log=rebalance_log)


def _compute_rotation_metrics(
    *,
    daily_nav: Sequence[RotationNavPoint],
    bench_map: Dict[str, DailyBar],
    total_turnover: float,
    total_fees: float,
    rebalance_count: int,
    initial_capital: float,
) -> Dict[str, Any]:
    n_days = len(daily_nav)
    if n_days < 2:
        return {"trading_days": n_days, "total_return": 0.0}

    total_ret = daily_nav[-1].nav - 1.0
    ann_ret = (daily_nav[-1].nav ** (252.0 / max(n_days - 1, 1))) - 1.0
    max_dd = min(pt.drawdown for pt in daily_nav)
    rets = np.array([pt.daily_return for pt in daily_nav[1:]], dtype=np.float64)
    sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = float((np.mean(rets) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    down = rets[rets < 0.0]
    down_sd = float(np.std(down, ddof=1)) if len(down) > 1 else 0.0
    sortino = float((np.mean(rets) / down_sd) * math.sqrt(252.0)) if down_sd > 1e-12 else 0.0
    calmar = float(ann_ret / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0
    avg_exp = float(np.mean([pt.exposure for pt in daily_nav]))
    avg_eq = float(np.mean([pt.equity for pt in daily_nav]))
    ann_turnover = (total_turnover * 0.5 / max(avg_eq, 1.0)) * (252.0 / max(n_days, 1))

    bench_ret: Optional[float] = None
    b0 = bench_map.get(daily_nav[0].date)
    b1 = bench_map.get(daily_nav[-1].date)
    if b0 is not None and b1 is not None and b0.close > 0:
        bench_ret = float(b1.close / b0.close - 1.0)

    return {
        "start_date": daily_nav[0].date,
        "end_date": daily_nav[-1].date,
        "trading_days": n_days,
        "total_return": round(float(total_ret), 5),
        "annualized_return": round(float(ann_ret), 5),
        "benchmark_return": round(bench_ret, 5) if bench_ret is not None else None,
        "excess_return": round(float(total_ret - bench_ret), 5) if bench_ret is not None else None,
        "max_drawdown": round(float(max_dd), 5),
        "sharpe_ratio": round(float(sharpe), 3),
        "sortino_ratio": round(float(sortino), 3),
        "calmar_ratio": round(float(calmar), 3),
        "avg_exposure": round(float(avg_exp), 4),
        "ann_turnover": round(float(ann_turnover), 2),
        "rebalance_count": int(rebalance_count),
        "fee_drag_pct": round(float(total_fees / initial_capital), 5),
    }


def run_rotation_permutation_test(
    *,
    bars_by_code: Dict[str, List[DailyBar]],
    ml_result: RotationResult,
    cfg: RotationConfig,
    benchmark_bars: Optional[Sequence[DailyBar]] = None,
    n_seeds: int = 200,
    base_seed: int = 4001,
) -> Dict[str, Any]:
    """Fixed-slot cross-sectional permutation test isolating ETF selection Alpha from cash timing.

    At every rebalance execution date recorded in `ml_result.rebalance_log`, locks the EXACT
    number of active ETF slots `k(t)` and total invested weight `sum(weights)` decided by ML,
    then randomly draws `k(t)` ETFs without replacement from the same pool!
    """
    codes = sorted(bars_by_code.keys())
    bar_map = {c: {b.date: b for b in blist} for c, blist in bars_by_code.items()}
    all_dates = [pt.date for pt in ml_result.daily_nav]
    if len(all_dates) < 2:
        return {}

    one_way_cost = float(cfg.commission_rate) + float(cfg.slippage_bps) / 10_000.0
    rebal_slots_by_exec: Dict[str, Tuple[int, float]] = {}
    for item in ml_result.rebalance_log:
        tw = item["target_weights"]
        rebal_slots_by_exec[item["exec_date"]] = (len(tw), float(sum(tw.values())))

    perm_rets: List[float] = []
    perm_sharpes: List[float] = []
    perm_mdds: List[float] = []

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(base_seed + s_idx)
        cash = float(cfg.initial_capital)
        holdings: Dict[str, float] = {}
        last_close: Dict[str, float] = {}
        peak_eq = float(cfg.initial_capital)
        prev_eq = float(cfg.initial_capital)
        d_rets: List[float] = []
        min_dd = 0.0

        for idx, d in enumerate(all_dates):
            if d in rebal_slots_by_exec:
                k_slots, total_w = rebal_slots_by_exec[d]
                avail = [c for c in codes if d in bar_map[c] and bar_map[c][d].open > 0]
                if k_slots > 0 and avail and total_w > 0:
                    pick_n = min(k_slots, len(avail))
                    chosen = [avail[int(i)] for i in rng.choice(len(avail), size=pick_n, replace=False)]
                    w_each = total_w / float(pick_n)
                    tgt_w = {c: w_each for c in chosen}
                else:
                    tgt_w = {}

                open_px = {
                    c: float(bar_map[c][d].open)
                    for c in (set(holdings.keys()) | set(tgt_w.keys()))
                    if d in bar_map[c] and bar_map[c][d].open > 0
                }
                open_eq = cash + sum(sh * open_px.get(c, last_close.get(c, 0.0)) for c, sh in holdings.items())
                tgt_dol = {c: open_eq * w for c, w in tgt_w.items() if c in open_px}
                new_h = dict(holdings)
                for c in list(new_h.keys()):
                    px = open_px.get(c, 0.0)
                    if px <= 0:
                        continue
                    cur_v = new_h[c] * px
                    tv = tgt_dol.get(c, 0.0)
                    if cur_v > tv + 1e-6:
                        sv = cur_v - tv
                        cash += sv * (1.0 - one_way_cost)
                        rem = new_h[c] - sv / px
                        if rem <= 1e-6 or tv <= 1e-6:
                            del new_h[c]
                        else:
                            new_h[c] = rem
                for c, tv in tgt_dol.items():
                    px = open_px.get(c, 0.0)
                    if px <= 0:
                        continue
                    cv = new_h.get(c, 0.0) * px
                    if tv > cv + 1e-6:
                        bb = min(tv - cv, cash / (1.0 + one_way_cost))
                        if bb > 1.0:
                            cash -= bb * (1.0 + one_way_cost)
                            new_h[c] = new_h.get(c, 0.0) + bb / px
                holdings = new_h

            for c in codes:
                b = bar_map[c].get(d)
                if b is not None and b.close > 0:
                    last_close[c] = float(b.close)
            eq = cash + sum(sh * last_close.get(c, 0.0) for c, sh in holdings.items())
            peak_eq = max(peak_eq, eq)
            min_dd = min(min_dd, (eq - peak_eq) / peak_eq if peak_eq > 0 else 0.0)
            if idx > 0:
                d_rets.append((eq - prev_eq) / prev_eq if prev_eq > 0 else 0.0)
            prev_eq = eq

        tot_r = prev_eq / cfg.initial_capital - 1.0
        arr_r = np.array(d_rets, dtype=np.float64)
        sd = float(np.std(arr_r, ddof=1)) if len(arr_r) > 1 else 0.0
        sh = float((np.mean(arr_r) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
        perm_rets.append(tot_r)
        perm_sharpes.append(sh)
        perm_mdds.append(min_dd)

    ml_ret = float(ml_result.metrics["total_return"])
    arr = np.array(perm_rets, dtype=np.float64)
    p_val = float((1 + np.sum(arr >= ml_ret)) / (len(arr) + 1))
    return {
        "n_seeds": n_seeds,
        "perm_mean_return": round(float(np.mean(arr)), 5),
        "perm_std_return": round(float(np.std(arr, ddof=1)), 5),
        "perm_p95_return": round(float(np.quantile(arr, 0.95)), 5),
        "perm_mean_sharpe": round(float(np.mean(perm_sharpes)), 3),
        "perm_mean_mdd": round(float(np.mean(perm_mdds)), 5),
        "selection_alpha": round(ml_ret - float(np.mean(arr)), 5),
        "perm_p_value": round(p_val, 4),
    }


def block_bootstrap_rotation_nav(
    nav: Sequence[RotationNavPoint],
    ref_nav: Optional[Sequence[RotationNavPoint]] = None,
    *,
    block_size: int = 5,
    n_boot: int = 1000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """5-trading-day moving-block bootstrap 95% CIs for return, Sharpe, and excess vs `ref_nav`."""
    if len(nav) < 6:
        return {}
    r = np.array([pt.daily_return for pt in nav[1:]], dtype=np.float64)
    n = len(r)
    blk = max(1, min(int(block_size), n))
    n_blk = int(math.ceil(n / blk))
    rng = np.random.default_rng(seed)

    ref_r = None
    if ref_nav is not None and len(ref_nav) == len(nav):
        ref_r = np.array([pt.daily_return for pt in ref_nav[1:]], dtype=np.float64)

    cums = np.empty(n_boot, dtype=np.float64)
    sharpes = np.empty(n_boot, dtype=np.float64)
    excess = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        starts = rng.integers(0, n - blk + 1, size=n_blk)
        idx = np.concatenate([np.arange(s, s + blk) for s in starts])[:n]
        rs = r[idx]
        cums[i] = float(np.prod(1.0 + rs) - 1.0)
        sd = float(np.std(rs, ddof=1))
        sharpes[i] = float((np.mean(rs) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
        if ref_r is not None:
            excess[i] = cums[i] - float(np.prod(1.0 + ref_r[idx]) - 1.0)

    out: Dict[str, Any] = {
        "ret_ci95_low": round(float(np.quantile(cums, 0.025)), 5),
        "ret_ci95_high": round(float(np.quantile(cums, 0.975)), 5),
        "sharpe_ci95_low": round(float(np.quantile(sharpes, 0.025)), 3),
        "sharpe_ci95_high": round(float(np.quantile(sharpes, 0.975)), 3),
        "prob_positive": round(float(np.mean(cums > 0.0)), 4),
    }
    if ref_r is not None:
        out["excess_ci95_low"] = round(float(np.quantile(excess, 0.025)), 5)
        out["excess_ci95_high"] = round(float(np.quantile(excess, 0.975)), 5)
        out["prob_beat_ref"] = round(float(np.mean(excess > 0.0)), 4)
    return out
