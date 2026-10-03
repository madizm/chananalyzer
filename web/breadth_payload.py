"""
行业均占 / 行业轮动看板数据

从 industry_breadth_daily 表读取；若表为空则即时计算并入库（懒初始化）。
payload 包含三线 + 仓位全量历史，前端切换线型/回放日期无需重新请求。

metric: price=价格宽度（站上均线占比），volume=量能宽度（放量占比）。
成交占比（行业成交额/全市场）走 build_amount_share_payload，现算不入库。
"""

from __future__ import annotations

import logging
import sqlite3
import time
from typing import Dict, List

import pandas as pd


logger = logging.getLogger(__name__)

METRICS = ("price", "volume")


def _ensure_data(source: str, metric: str = "price") -> None:
    """表里没有该口径+指标数据时，即时计算并入库"""
    from ChanAnalyzer.breadth import IndustryBreadth
    from ChanAnalyzer.database import IndustryBreadthDaily, SessionLocal, init_db

    init_db()
    with SessionLocal() as db:
        cnt = (
            db.query(IndustryBreadthDaily)
            .filter(
                IndustryBreadthDaily.source == source,
                IndustryBreadthDaily.metric == metric,
            )
            .count()
        )
    if cnt > 0:
        return
    logger.info(f"industry_breadth_daily 无 source={source} metric={metric} 数据，即时重算...")
    ib = IndustryBreadth()
    sectors = ib.load_sectors(source)
    df = ib.calc(sectors, metric=metric)
    ib.save_to_db(df, source, metric=metric)


def build_breadth_payload(source: str = "etf", metric: str = "price") -> Dict:
    """返回 {dates, sectors:[{name, stock_cnt, short[], mid[], long[], position[]}], crosses, sequences}"""
    from ChanAnalyzer.database import IndustryBreadthDaily, SessionLocal

    _ensure_data(source, metric)
    with SessionLocal() as db:
        rows = (
            db.query(IndustryBreadthDaily)
            .filter(
                IndustryBreadthDaily.source == source,
                IndustryBreadthDaily.metric == metric,
            )
            .order_by(IndustryBreadthDaily.date, IndustryBreadthDaily.sector)
            .all()
        )
    if not rows:
        return {"source": source, "metric": metric, "dates": [], "sectors": []}

    dates: List[str] = sorted({r.date for r in rows})
    date_idx = {d: i for i, d in enumerate(dates)}
    n = len(dates)

    sectors: Dict[str, Dict] = {}
    for r in rows:
        s = sectors.setdefault(
            r.sector,
            {
                "name": r.sector,
                "stock_cnt": r.stock_cnt,
                "short": [None] * n,
                "mid": [None] * n,
                "long": [None] * n,
                "position": [None] * n,
            },
        )
        i = date_idx[r.date]
        s["stock_cnt"] = r.stock_cnt
        s["short"][i] = r.short
        s["mid"][i] = r.mid
        s["long"][i] = r.long
        s["position"][i] = r.position

    payload = {"source": source, "metric": metric, "dates": dates, "sectors": list(sectors.values())}
    payload["crosses"], payload["sequences"] = _calc_signals(rows, date_idx)
    return payload


def _calc_signals(rows, date_idx: Dict[str, int]):
    """基于库内三线数据检测交叉事件与双交叉序列（派生数据，不入库）"""
    from ChanAnalyzer.breadth import detect_crosses, detect_double_crosses

    df = pd.DataFrame(
        [
            {"sector": r.sector, "date": r.date, "short": r.short, "mid": r.mid, "long": r.long}
            for r in rows
        ]
    )
    crosses = detect_crosses(df)
    seqs = detect_double_crosses(df)
    cross_list = [
        {
            "sector": ev.sector,
            "i": date_idx[ev.date],
            "pair": ev.pair,
            "kind": ev.kind,
            "zone": ev.zone,
            "value": round(float(ev.value), 2),
        }
        for ev in crosses.itertuples()
    ]
    seq_list = [
        {
            "sector": ev.sector,
            "i": date_idx[ev.date],
            "kind": ev.kind,
            "zone": ev.zone,
            "value": round(float(ev.value), 2),
        }
        for ev in seqs.itertuples()
    ]
    return cross_list, seq_list


# ----------------------------------------------------------------------
# 成交占比（行业成交额 / 全市场成交额）——现算不入库，进程内缓存
# ----------------------------------------------------------------------
_SHARE_CACHE: Dict[str, Dict] = {}
_KLINE_MAX_DATE_TTL = 60.0  # MAX(date) 查询本身也有开销，缓存 60s
_kline_max_date_cache: List = [0.0, None]  # [expires_at, value]


def _kline_max_date(db_path: str) -> str:
    """kline_data DAY 最新交易日（60s 内复用查询结果）"""
    now = time.time()
    if _kline_max_date_cache[1] is not None and now < _kline_max_date_cache[0]:
        return _kline_max_date_cache[1]
    with sqlite3.connect(db_path) as conn:
        val = conn.execute(
            "SELECT MAX(date) FROM kline_data WHERE kl_type='DAY'"
        ).fetchone()[0]
    _kline_max_date_cache[0] = now + _KLINE_MAX_DATE_TTL
    _kline_max_date_cache[1] = val
    return val


def build_amount_share_payload(source: str = "etf") -> Dict:
    """成交占比轮动 payload：{dates, sectors:[{name, share[], share_ma5[], share_ma20[], over_weight[]}]}

    share: 行业成交额占全市场比例(%)；share_ma5/ma20: 占比短/中期均线；
    over_weight: share / 近 60 日均值（>1 超配，<1 低配）。
    结果按 source 缓存，kline_data 最新交易日变化时自动失效重算。
    """
    from ChanAnalyzer.breadth import IndustryBreadth

    ib = IndustryBreadth()
    # 缓存校验用轻量查询，避免每次请求都加载全市场成交额矩阵
    kline_max_date = _kline_max_date(ib.db_path)
    cached = _SHARE_CACHE.get(source)
    if cached and cached.get("_kline_max_date") == kline_max_date:
        return cached

    sectors = ib.load_sectors(source)
    df = ib.calc_amount_share(sectors)
    dates = sorted(d.strftime("%Y-%m-%d") for d in df["date"].unique())
    date_idx = {d: i for i, d in enumerate(dates)}
    n = len(dates)

    out: Dict[str, Dict] = {}
    for r in df.itertuples():
        s = out.setdefault(
            r.sector,
            {
                "name": r.sector,
                "stock_cnt": int(r.stock_cnt),
                "share": [None] * n,
                "share_ma5": [None] * n,
                "share_ma20": [None] * n,
                "over_weight": [None] * n,
            },
        )
        i = date_idx[r.date.strftime("%Y-%m-%d")]
        s["share"][i] = None if pd.isna(r.share) else round(float(r.share), 4)
        s["share_ma5"][i] = None if pd.isna(r.share_ma5) else round(float(r.share_ma5), 4)
        s["share_ma20"][i] = None if pd.isna(r.share_ma20) else round(float(r.share_ma20), 4)
        s["over_weight"][i] = None if pd.isna(r.over_weight) else round(float(r.over_weight), 3)

    payload = {"source": source, "dates": dates, "sectors": list(out.values()), "_kline_max_date": kline_max_date}
    _SHARE_CACHE[source] = payload
    return payload
