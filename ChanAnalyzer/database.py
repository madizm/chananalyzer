"""
K线数据缓存 - 数据库模型

使用 SQLite 存储历史 K 线数据，实现增量更新和本地缓存。
"""

import os
import sqlite3
from datetime import datetime
from typing import Generator

from sqlalchemy import (
    create_engine,
    Column,
    String,
    Float,
    Integer,
    DateTime,
    Index,
    Text,
    ForeignKey,
    UniqueConstraint,
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from contextlib import contextmanager

from Common.CEnum import KL_TYPE, DATA_FIELD

# 数据库配置
DEFAULT_DB_URL = "sqlite:///./chan.db"
DB_URL = os.environ.get("DATABASE_URL", DEFAULT_DB_URL)

# 创建引擎
engine = create_engine(
    DB_URL,
    echo=False,  # 设置为 True 可查看 SQL 语句
    connect_args={"check_same_thread": False} if DB_URL.startswith("sqlite") else {},
)

# 创建基类
Base = declarative_base()

# 创建 Session 工厂
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


@contextmanager
def get_db() -> Generator[Session, None, None]:
    """获取数据库会话（上下文管理器）"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """初始化数据库（创建所有表）"""
    Base.metadata.create_all(bind=engine)

    if not DB_URL.startswith("sqlite"):
        return

    db_path = engine.url.database
    if not db_path:
        return

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        for sql in (
            "ALTER TABLE scan_runs ADD COLUMN ma_period INTEGER",
            "ALTER TABLE scan_runs ADD COLUMN sequence_json TEXT",
            "ALTER TABLE scan_runs ADD COLUMN max_gap_days INTEGER",
            "ALTER TABLE scan_runs ADD COLUMN bi_mode VARCHAR(20)",
            "ALTER TABLE scan_runs ADD COLUMN signal_level VARCHAR(20)",
            "ALTER TABLE scan_results ADD COLUMN signal_time VARCHAR(30)",
            "ALTER TABLE kline_data ADD COLUMN turnover_rate FLOAT",
        ):
            try:
                cursor.execute(sql)
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc).lower():
                    raise
        conn.commit()

        # industry_breadth_daily 旧表（无 metric 列）重建迁移，幂等：
        # 唯一键 (date,source,sector) 无法用 ALTER 升级为 (date,source,sector,metric)，
        # 走 rename -> 按新模型建表 -> 存量回填 metric='price' -> drop 的标准流程，
        # 并兼容上次迁移中断的残留状态（_old 表还在 / 只剩 _old 表）。
        # 注：IndustryBreadthDaily 在本文件下方定义，init_db() 运行时名称已就绪。
        cursor.execute("PRAGMA table_info(industry_breadth_daily)")
        ib_cols = [row[1] for row in cursor.fetchall()]
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='industry_breadth_daily_old'"
        )
        has_old = cursor.fetchone() is not None
        if not ib_cols and has_old:
            # 只剩 _old 表（rename 后建表失败的中断态）：改回原名走正常迁移
            cursor.execute(
                "ALTER TABLE industry_breadth_daily_old RENAME TO industry_breadth_daily"
            )
            conn.commit()
            cursor.execute("PRAGMA table_info(industry_breadth_daily)")
            ib_cols = [row[1] for row in cursor.fetchall()]
            has_old = False
        if ib_cols and "metric" not in ib_cols:
            cursor.execute(
                "ALTER TABLE industry_breadth_daily RENAME TO industry_breadth_daily_old"
            )
            # rename 后旧表上的显式索引仍占用原名，先丢弃再按新模型建表
            cursor.execute("DROP INDEX IF EXISTS idx_breadth_source_date")
            conn.commit()  # 提交 rename 释放写锁，下方 engine 用新连接建新表
            IndustryBreadthDaily.__table__.create(bind=engine)
            has_old = True
        if has_old:
            # 存量回填 metric='price'（INSERT OR REPLACE 保证中断重跑幂等）
            cursor.execute(
                """
                INSERT OR REPLACE INTO industry_breadth_daily (
                    id, date, source, sector, metric, stock_cnt,
                    jz5, jz13, jz21, jz34, jz55, short, mid, long,
                    short_up, mid_up, long_up, position, created_at
                )
                SELECT id, date, source, sector, 'price', stock_cnt,
                       jz5, jz13, jz21, jz34, jz55, short, mid, long,
                       short_up, mid_up, long_up, position, created_at
                FROM industry_breadth_daily_old
                """
            )
            cursor.execute("DROP TABLE industry_breadth_daily_old")
            conn.commit()
    finally:
        conn.close()


class KLineData(Base):
    """K线数据表"""

    __tablename__ = "kline_data"

    id = Column(Integer, primary_key=True, autoincrement=True)

    # 股票信息
    code = Column(String(10), nullable=False, index=True)  # 股票代码，如 000001
    kl_type = Column(
        String(10), nullable=False, index=True
    )  # 周期类型: DAY, WEEK, MON 等

    # 时间
    date = Column(String(20), nullable=False)  # 日期 YYYY-MM-DD HH:MM:SS
    timestamp = Column(DateTime, nullable=False)  # 时间戳（用于排序和比较）

    # OHLCV 数据
    open = Column(Float, nullable=False)
    high = Column(Float, nullable=False)
    low = Column(Float, nullable=False)
    close = Column(Float, nullable=False)
    volume = Column(Float, nullable=False)  # 成交量
    amount = Column(Float, nullable=True)  # 成交额
    turnover_rate = Column(Float, nullable=True)  # 换手率

    # 元数据
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    # 复合唯一索引和普通索引
    __table_args__ = (
        UniqueConstraint("code", "kl_type", "date", name="uix_code_kltype_date"),
        Index("idx_code_kltype_timestamp", "code", "kl_type", "timestamp"),
    )

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "code": self.code,
            "kl_type": self.kl_type,
            "date": self.date,
            "timestamp": self.timestamp,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "amount": self.amount or 0,
            "turnover_rate": self.turnover_rate,
        }

    @classmethod
    def from_klu(cls, klu, code: str, kl_type: KL_TYPE):
        """从 CKLine_Unit 创建实例"""
        kl_type_str = KL_TYPE_NAME.get(kl_type, str(kl_type))

        # 交易数据存储在 trade_info.metric 中
        volume = 0
        amount = None
        turnover_rate = None

        if hasattr(klu, "trade_info") and klu.trade_info:
            volume = klu.trade_info.metric.get(DATA_FIELD.FIELD_VOLUME, 0) or 0
            amount = klu.trade_info.metric.get(DATA_FIELD.FIELD_TURNOVER)
            turnover_rate = klu.trade_info.metric.get(DATA_FIELD.FIELD_TURNRATE)

        return cls(
            code=code,
            kl_type=kl_type_str,
            date=klu.time.to_str(),
            timestamp=datetime(
                klu.time.year,
                klu.time.month,
                klu.time.day,
                klu.time.hour,
                klu.time.minute,
            ),
            open=float(klu.open),
            high=float(klu.high),
            low=float(klu.low),
            close=float(klu.close),
            volume=float(volume) if volume is not None else 0,
            amount=float(amount) if amount is not None else None,
            turnover_rate=float(turnover_rate) if turnover_rate is not None else None,
        )


# 周期类型名称映射
KL_TYPE_NAME = {
    KL_TYPE.K_1M: "1M",
    KL_TYPE.K_5M: "5M",
    KL_TYPE.K_15M: "15M",
    KL_TYPE.K_30M: "30M",
    KL_TYPE.K_DAY: "DAY",
    KL_TYPE.K_WEEK: "WEEK",
    KL_TYPE.K_MON: "MON",
    KL_TYPE.K_YEAR: "YEAR",
}


def get_kl_type_str(kl_type: KL_TYPE) -> str:
    """获取周期类型字符串"""
    return KL_TYPE_NAME.get(kl_type, str(kl_type))


def parse_kl_type_str(kl_type_str: str) -> KL_TYPE:
    """从字符串解析周期类型"""
    for k, v in KL_TYPE_NAME.items():
        if v == kl_type_str:
            return k
    raise ValueError(f"Unknown kl_type: {kl_type_str}")


class ScanRun(Base):
    """扫描任务运行记录"""

    __tablename__ = "scan_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    source = Column(String(50), nullable=False, index=True)
    started_at = Column(DateTime, nullable=False)
    finished_at = Column(DateTime, nullable=False)
    scanned_count = Column(Integer, nullable=False, default=0)
    result_count = Column(Integer, nullable=False, default=0)

    buy_types = Column(Text, nullable=False, default="[]")
    sell_types = Column(Text, nullable=False, default="[]")
    begin_date = Column(String(20), nullable=True)
    end_date = Column(String(20), nullable=True)
    use_weekly = Column(Integer, nullable=False, default=0)
    bi_strict = Column(Integer, nullable=False, default=1)

    industry_filters = Column(Text, nullable=False, default="[]")
    area_filters = Column(Text, nullable=False, default="[]")
    exclude_st = Column(Integer, nullable=False, default=0)
    group_by = Column(String(20), nullable=False, default="none")

    min_amount = Column(Float, nullable=True)
    max_amount = Column(Float, nullable=True)
    min_turnover_rate = Column(Float, nullable=True)
    max_turnover_rate = Column(Float, nullable=True)

    show_money_flow = Column(Integer, nullable=False, default=0)
    sort_by_money_flow = Column(Integer, nullable=False, default=0)
    min_money_flow = Column(Float, nullable=False, default=0)
    ma_period = Column(Integer, nullable=True)
    sequence_json = Column(Text, nullable=True)
    max_gap_days = Column(Integer, nullable=True)
    bi_mode = Column(String(20), nullable=True)
    signal_level = Column(String(20), nullable=True)

    created_at = Column(DateTime, default=datetime.now, nullable=False)

    __table_args__ = (Index("idx_scan_runs_created_at", "created_at"),)


class ScanResult(Base):
    """扫描结果明细"""

    __tablename__ = "scan_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer, ForeignKey("scan_runs.id"), nullable=False, index=True)

    code = Column(String(10), nullable=False, index=True)
    name = Column(String(50), nullable=True)
    industry = Column(String(100), nullable=True)
    area = Column(String(100), nullable=True)

    latest_price = Column(Float, nullable=True)
    change_pct = Column(Float, nullable=True)
    money_flow_net_amount = Column(Float, nullable=True)
    money_flow_net_main_amount = Column(Float, nullable=True)
    money_flow_error = Column(Text, nullable=True)
    signal_time = Column(String(30), nullable=True)

    created_at = Column(DateTime, default=datetime.now, nullable=False)

    __table_args__ = (
        UniqueConstraint("run_id", "code", name="uix_scan_results_run_code"),
        Index("idx_scan_results_run_id", "run_id"),
        Index("idx_scan_results_code", "code"),
    )


class ScanSignal(Base):
    """扫描结果中的买卖点信号明细"""

    __tablename__ = "scan_signals"

    id = Column(Integer, primary_key=True, autoincrement=True)
    result_id = Column(
        Integer, ForeignKey("scan_results.id"), nullable=False, index=True
    )
    run_id = Column(Integer, ForeignKey("scan_runs.id"), nullable=False, index=True)
    code = Column(String(10), nullable=False, index=True)

    signal_type = Column(String(20), nullable=False)
    direction = Column(String(20), nullable=False)
    signal_date = Column(String(30), nullable=False)
    signal_price = Column(Float, nullable=False)
    period = Column(String(20), nullable=False)

    created_at = Column(DateTime, default=datetime.now, nullable=False)

    __table_args__ = (
        Index("idx_scan_signals_result_id", "result_id"),
        Index("idx_scan_signals_run_id", "run_id"),
        Index("idx_scan_signals_code", "code"),
    )


class IndustryBreadthDaily(Base):
    """行业均占（市场宽度）日线指标

    由 scripts/scan_industry_breadth.py --save-db 或 update_data.py --with-breadth 写入。
    复刻通达信「行业均占」公式：jz* 为原始均占(0~100)，short/mid/long 为三线（短/中线经放大），
    position 为板块仓位(0~100)。
    metric 区分指标口径: price=价格宽度（close vs EMA/MA55），volume=量能宽度（amount vs MA）。
    """

    __tablename__ = "industry_breadth_daily"

    id = Column(Integer, primary_key=True, autoincrement=True)

    date = Column(String(10), nullable=False)  # 交易日 YYYY-MM-DD
    source = Column(String(20), nullable=False)  # 板块口径: etf / industry
    sector = Column(String(50), nullable=False)  # 板块名称
    metric = Column(String(10), nullable=False, default="price", server_default="price")  # price / volume
    stock_cnt = Column(Integer, nullable=False, default=0)  # 成分股数量

    # 原始均占：板块内站上对应均线的股票比例(0~100)
    jz5 = Column(Float, nullable=True)
    jz13 = Column(Float, nullable=True)
    jz21 = Column(Float, nullable=True)
    jz34 = Column(Float, nullable=True)
    jz55 = Column(Float, nullable=True)

    # 三线（短线/中线经放大处理，可超出 0~100）
    short = Column(Float, nullable=True)
    mid = Column(Float, nullable=True)
    long = Column(Float, nullable=True)

    # 三线方向: 1=向上, 0=向下
    short_up = Column(Integer, nullable=False, default=0)
    mid_up = Column(Integer, nullable=False, default=0)
    long_up = Column(Integer, nullable=False, default=0)

    # 板块仓位(0~100)
    position = Column(Float, nullable=True)

    created_at = Column(DateTime, default=datetime.now, nullable=False)

    __table_args__ = (
        UniqueConstraint("date", "source", "sector", "metric", name="uix_breadth_date_source_sector"),
        Index("idx_breadth_source_date", "source", "date"),
    )

class StockRpsDaily(Base):
    """个股 RPS（相对强度）日线指标 + 三线红标准判定

    由 scripts/scan_rps.py --save-db 或 update_data.py --with-rps 写入。
    存全市场原始 RPS 值（不只入选股），页面/查询可据此按任意阈值重算选股。
    long_ok/short_cnt/selected 为标准参数（85/≥2/0.85）下的判定结果快照。
    """

    __tablename__ = "stock_rps_daily"

    id = Column(Integer, primary_key=True, autoincrement=True)

    date = Column(String(10), nullable=False)  # 交易日 YYYY-MM-DD
    code = Column(String(10), nullable=False)  # 股票代码

    # RPS 百分位（0~100，None=该周期历史不足或当日停牌）
    rps5 = Column(Float, nullable=True)
    rps20 = Column(Float, nullable=True)
    rps50 = Column(Float, nullable=True)
    rps120 = Column(Float, nullable=True)
    rps250 = Column(Float, nullable=True)

    near_high = Column(Float, nullable=True)  # close/HHV(250)，None=历史不足或当日无收盘

    # 标准参数（RPS>85、短期≥2个、near_high>0.85）下的判定
    long_ok = Column(Integer, nullable=False, default=0)
    short_cnt = Column(Integer, nullable=False, default=0)
    selected = Column(Integer, nullable=False, default=0)

    created_at = Column(DateTime, default=datetime.now, nullable=False)

    __table_args__ = (
        UniqueConstraint("date", "code", name="uix_rps_date_code"),
        Index("idx_rps_date_selected", "date", "selected"),
        Index("idx_rps_code_date", "code", "date"),
    )
