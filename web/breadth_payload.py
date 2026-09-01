"""
行业均占 / 行业轮动看板数据

从 industry_breadth_daily 表读取；若表为空则即时计算并入库（懒初始化）。
payload 包含三线 + 仓位全量历史，前端切换线型/回放日期无需重新请求。
"""

from __future__ import annotations

import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


def _ensure_data(source: str) -> None:
    """表里没有该口径数据时，即时计算并入库"""
    from ChanAnalyzer.breadth import IndustryBreadth
    from ChanAnalyzer.database import IndustryBreadthDaily, SessionLocal, init_db

    init_db()
    with SessionLocal() as db:
        cnt = (
            db.query(IndustryBreadthDaily)
            .filter(IndustryBreadthDaily.source == source)
            .count()
        )
    if cnt > 0:
        return
    logger.info(f"industry_breadth_daily 无 source={source} 数据，即时重算...")
    ib = IndustryBreadth()
    sectors = ib.load_sectors(source)
    df = ib.calc(sectors)
    ib.save_to_db(df, source)


def build_breadth_payload(source: str = "etf") -> Dict:
    """返回 {dates, sectors:[{name, stock_cnt, short[], mid[], long[], position[]}]}"""
    from ChanAnalyzer.database import IndustryBreadthDaily, SessionLocal

    _ensure_data(source)
    with SessionLocal() as db:
        rows = (
            db.query(IndustryBreadthDaily)
            .filter(IndustryBreadthDaily.source == source)
            .order_by(IndustryBreadthDaily.date, IndustryBreadthDaily.sector)
            .all()
        )
    if not rows:
        return {"source": source, "dates": [], "sectors": []}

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

    return {"source": source, "dates": dates, "sectors": list(sectors.values())}
