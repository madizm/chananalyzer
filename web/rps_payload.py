"""
个股三线红（RPS 相对强度）看板数据

从 stock_rps_daily 表读取全市场原始 RPS（日更），前端按阈值动态重算选股；
行业量价状态（东财行业 + ETF 雷达）由 industry_breadth_daily 查询时派生。
表为空时即时回填全历史（懒初始化）。
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Dict, List, Optional


logger = logging.getLogger(__name__)


def _ensure_data() -> None:
    """stock_rps_daily 为空时全历史回填（懒初始化）"""
    from ChanAnalyzer.breadth import IndustryBreadth
    from ChanAnalyzer.database import SessionLocal, StockRpsDaily, init_db
    from ChanAnalyzer.rps import calc_rps_history, save_rps_to_db

    init_db()
    with SessionLocal() as db:
        cnt = db.query(StockRpsDaily).count()
    if cnt > 0:
        return
    logger.info("stock_rps_daily 为空，全历史回填...")
    ib = IndustryBreadth()
    close = ib.load_field_matrix("close")
    high = ib.load_field_matrix("high")
    n = save_rps_to_db(calc_rps_history(close, high))
    logger.info(f"stock_rps_daily 回填完成: {n} 行")


def _load_stock_info(db_path: str) -> Dict[str, Dict[str, str]]:
    with sqlite3.connect(db_path) as conn:
        return {
            code: {"name": name, "industry": industry}
            for code, name, industry in conn.execute(
                "SELECT code, name, industry FROM stock_info"
            ).fetchall()
        }


def build_rps_pool_payload(date: Optional[str] = None) -> Dict:
    """返回 {dates, date, stocks:[{code, name, industry, st, rps*, nh, etf, ind_vp, ...}]}

    stocks 为当日全市场原始值（未按阈值过滤），选股判定由前端按动态阈值重算。
    """
    from ChanAnalyzer.breadth import IndustryBreadth
    from ChanAnalyzer.database import SessionLocal, StockRpsDaily

    _ensure_data()
    with SessionLocal() as db:
        dates = [
            r[0]
            for r in db.query(StockRpsDaily.date)
            .distinct()
            .order_by(StockRpsDaily.date.desc())
            .all()
        ]
        if not dates:
            return {"dates": [], "date": None, "stocks": []}
        eval_date = date if date in dates else dates[0]
        rows = (
            db.query(StockRpsDaily)
            .filter(StockRpsDaily.date == eval_date)
            .all()
        )

    ib = IndustryBreadth()
    info = _load_stock_info(ib.db_path)
    vp_ind = ib.sector_vp_states("industry", eval_date)
    vp_etf = ib.sector_vp_states("etf", eval_date)
    ind_state = vp_ind.set_index("sector")["vp_state"].to_dict() if len(vp_ind) else {}
    etf_state = vp_etf.set_index("sector")["vp_state"].to_dict() if len(vp_etf) else {}
    state_date = vp_ind["state_date"].iloc[0] if len(vp_ind) else None

    code2etf: Dict[str, List[str]] = {}
    for sector, codes in IndustryBreadth.load_etf_sectors().items():
        for c in codes:
            code2etf.setdefault(c, []).append(sector)

    stocks = []
    for r in rows:
        meta = info.get(r.code, {})
        name = meta.get("name") or "-"
        industry = meta.get("industry") or "-"
        etf = "、".join(
            f"{s}({etf_state.get(s, '-')})" for s in code2etf.get(r.code, [])
        )
        stocks.append(
            {
                "code": r.code,
                "name": name,
                "industry": industry,
                "st": 1 if ("ST" in name or "退" in name) else 0,
                "rps5": _r(r.rps5),
                "rps20": _r(r.rps20),
                "rps50": _r(r.rps50),
                "rps120": _r(r.rps120),
                "rps250": _r(r.rps250),
                "nh": _r(r.near_high, 4),
                "ind_vp": ind_state.get(industry, "-"),
                "etf": etf,
            }
        )
    return {"dates": dates, "date": eval_date, "state_date": state_date, "stocks": stocks}


def _r(v: Optional[float], nd: int = 1) -> Optional[float]:
    return None if v is None else round(float(v), nd)
