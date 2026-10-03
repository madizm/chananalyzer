"""
个股 RPS（相对强度）与「三线红」选股

RPS_N = 个股 N 日涨幅在全市场的百分位 × 100（陶博士/通达信 EXTDATA 口径，RPS>85 = 全市场前 15%）

三线红选股条件（docs/行业均占/个股三线红.txt 的本地化复刻）：
    1. 长期强度：RPS120 > 85 或 RPS250 > 85（至少一个）——必须是过去 6~12 个月的持续领导股
    2. 短期强度：RPS50 / RPS20 / RPS5 中至少 2 个 > 85 ——当下仍处于加速状态
    3. 价格位置：收盘价距 250 日最高价回撤 < 15%（CLOSE/HHV(HIGH,250) > 0.85）

与通达信原版的差异（文档留存）：
    - 停牌股：TDX 扩展数据用各自最近有效 bar 计算；本实现对窗口端点缺数据的周期记 NaN
      （该周期条件不通过），更保守也更诚实
    - HHV(250)：库内历史不足 250 日时按已有数据计算（min_periods=120 保底），与 TDX 行为一致
    - 排名口径：全库股票（含沪深北），分母为该周期有有效涨幅的股票数

使用示例：
    >>> from ChanAnalyzer.breadth import IndustryBreadth
    >>> from ChanAnalyzer.rps import calc_rps_snapshot, select_sanxianhong
    >>> ib = IndustryBreadth()
    >>> close = ib.load_field_matrix("close")
    >>> high = ib.load_field_matrix("high")
    >>> snap = calc_rps_snapshot(close, high)
    >>> picks = select_sanxianhong(snap)
    >>> picks[picks["selected"]]
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

RPS_PERIODS: Tuple[int, ...] = (5, 20, 50, 120, 250)
RPS_LONG_PERIODS: Tuple[int, ...] = (120, 250)   # 长期强度：至少一个达标
RPS_SHORT_PERIODS: Tuple[int, ...] = (50, 20, 5)  # 短期强度：计数达标
NEAR_HIGH_WINDOW = 250
NEAR_HIGH_MIN_PERIODS = 120  # HHV 有效性的最低历史长度（不足则该列记 NaN）


def calc_rps_snapshot(
    close: pd.DataFrame,
    high: Optional[pd.DataFrame] = None,
    date: Optional[str] = None,
    periods: Iterable[int] = RPS_PERIODS,
    near_high_window: int = NEAR_HIGH_WINDOW,
) -> pd.DataFrame:
    """计算某交易日（默认最新）的全市场 RPS 快照

    参数:
        close: 收盘价宽表（index=交易日, columns=股票代码）
        high:  最高价宽表（可选，传入时输出 near_high = close/HHV(N)）
        date:  评估日（YYYY-MM-DD），默认矩阵最后一个交易日
        periods: RPS 周期集合
        near_high_window: 新高窗口（默认 250 交易日）

    返回:
        DataFrame(index=code)，列: rps5/rps20/...（0~100，NaN=该周期历史不足或当日停牌）、
        near_high（0~1，历史不足 NEAR_HIGH_MIN_PERIODS 或当日无收盘时为 NaN）
    """
    dates = close.index
    eval_date = dates[-1] if date is None else pd.Timestamp(date)
    if eval_date not in dates:
        raise ValueError(f"{eval_date.date()} 不是矩阵中的交易日")

    out = {}
    for p in periods:
        ret = close / close.shift(p) - 1  # 端点缺失 -> NaN（该周期不参选）
        row = ret.loc[eval_date].dropna()
        # 百分位：涨幅 <= 本股的股票占比 × 100（市场最强 = 100）
        out[f"rps{p}"] = row.rank(pct=True) * 100
    snap = pd.DataFrame(out)

    if high is not None:
        hhv = _rolling_hhv(high, near_high_window).loc[eval_date]
        snap["near_high"] = close.loc[eval_date] / hhv
    return snap


def _rolling_hhv(high: pd.DataFrame, window: int) -> pd.DataFrame:
    """HHV(window)：历史不足 window 时按已有数据计算（min_periods 保底），与通达信行为一致"""
    return high.rolling(window, min_periods=min(NEAR_HIGH_MIN_PERIODS, window)).max()


def calc_rps_history(
    close: pd.DataFrame,
    high: Optional[pd.DataFrame] = None,
    begin: Optional[str] = None,
    end: Optional[str] = None,
    periods: Iterable[int] = RPS_PERIODS,
    near_high_window: int = NEAR_HIGH_WINDOW,
    threshold: float = 85.0,
    short_min: int = 2,
    near_high_min: float = 0.85,
) -> pd.DataFrame:
    """计算全历史 RPS 长表（向量化，供入库/回填）

    对每个交易日做全市场横截面排名（与 calc_rps_snapshot 同口径），
    返回列: date, code, rps5..., rps250, near_high, long_ok, short_cnt, selected
    （long_ok/short_cnt/selected 为给定标准参数下的判定）。
    只输出当日有收盘价（near_high 有效）的股票行。
    """
    periods = list(periods)
    rps_mats = {}
    for p in periods:
        ret = close / close.shift(p) - 1
        rps_mats[f"rps{p}"] = ret.rank(axis=1, pct=True) * 100
    rps = pd.concat(rps_mats, axis=1)  # MultiIndex 列 (rpsN, code)
    out = rps.stack(level=1).rename_axis(index=["date", "code"])
    if high is not None:
        hhv = _rolling_hhv(high, near_high_window)
        nh = (close / hhv).stack()
        nh.index.names = ["date", "code"]
        out["near_high"] = nh
    else:
        out["near_high"] = np.nan
    out = out.dropna(subset=["near_high"]).reset_index()

    if begin:
        out = out[out["date"] >= pd.Timestamp(begin)]
    if end:
        out = out[out["date"] <= pd.Timestamp(end)]

    long_cols = [f"rps{p}" for p in RPS_LONG_PERIODS if f"rps{p}" in out.columns]
    short_cols = [f"rps{p}" for p in RPS_SHORT_PERIODS if f"rps{p}" in out.columns]
    out["long_ok"] = ((out[long_cols] > threshold).sum(axis=1) >= 1).astype(int)
    out["short_cnt"] = (out[short_cols] > threshold).sum(axis=1).astype(int)
    out["selected"] = (
        out["long_ok"].astype(bool)
        & (out["short_cnt"] >= short_min)
        & (out["near_high"] > near_high_min)
    ).astype(int)
    return out


def save_rps_to_db(df: pd.DataFrame, chunk_size: int = 20000) -> int:
    """把 calc_rps_history 结果写入 stock_rps_daily（按 df 内日期幂等替换）

    先删除 df 覆盖的所有交易日，再分批插入；返回写入行数。
    """
    from ChanAnalyzer.database import SessionLocal, StockRpsDaily, init_db

    init_db()
    dates = sorted(d.strftime("%Y-%m-%d") for d in df["date"].unique())
    rows = [
        {
            "date": r.date.strftime("%Y-%m-%d"),
            "code": r.code,
            "rps5": _f(r.rps5),
            "rps20": _f(r.rps20),
            "rps50": _f(r.rps50),
            "rps120": _f(r.rps120),
            "rps250": _f(r.rps250),
            "near_high": _f(r.near_high),
            "long_ok": int(r.long_ok),
            "short_cnt": int(r.short_cnt),
            "selected": int(r.selected),
        }
        for r in df.itertuples()
    ]
    with SessionLocal() as db:
        for i in range(0, len(dates), 500):
            db.query(StockRpsDaily).filter(
                StockRpsDaily.date.in_(dates[i : i + 500])
            ).delete(synchronize_session=False)
        for i in range(0, len(rows), chunk_size):
            db.bulk_insert_mappings(StockRpsDaily, rows[i : i + chunk_size])
        db.commit()
    return len(rows)


def _f(v) -> Optional[float]:
    """NaN -> None，其余转 float"""
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def select_sanxianhong(
    snap: pd.DataFrame,
    threshold: float = 85.0,
    short_min: int = 2,
    near_high_min: float = 0.85,
) -> pd.DataFrame:
    """三线红选股（个股三线红.txt 的判定逻辑）

    在快照上追加判定列：
        long_ok:   RPS120/RPS250 至少一个 > threshold
        short_cnt: RPS50/RPS20/RPS5 中 > threshold 的个数
        short_ok:  short_cnt >= short_min
        high_ok:   near_high > near_high_min
        selected:  三者同时满足
    """
    df = snap.copy()
    long_cols = [f"rps{p}" for p in RPS_LONG_PERIODS if f"rps{p}" in df.columns]
    short_cols = [f"rps{p}" for p in RPS_SHORT_PERIODS if f"rps{p}" in df.columns]
    df["long_ok"] = (df[long_cols] > threshold).sum(axis=1) >= 1
    df["short_cnt"] = (df[short_cols] > threshold).sum(axis=1)
    df["short_ok"] = df["short_cnt"] >= short_min
    if "near_high" in df.columns:
        df["high_ok"] = df["near_high"] > near_high_min
    else:
        df["high_ok"] = True
    df["selected"] = df["long_ok"] & df["short_ok"] & df["high_ok"]
    return df
