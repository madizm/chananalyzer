"""
行业均占（市场宽度）指标引擎

用 Python/pandas 复刻通达信「宽度基准 / 行业均占 / 行业轮动」公式（卢老师方案）：

- 宽度基准（个股级 0/1）：收盘价是否站上 EMA5 / EMA13 / EMA21 / EMA34 / MA55
- 行业均占（板块级 0~100）：板块成分股宽度比例的均值 × 100
- 三线合成：
    短线占比 = EMA(放大(0.618·均占5 + 0.382·均占13), 5)
    中线占比 = EMA(EMA(放大(0.4·均占5 + 0.3·均占13 + 0.2·均占21 + 0.1·均占34), 5), 5)
    长线占比 = EMA(EMA(均占55, 8), 8)
    其中 放大(x) = (x - 50) * 2 + 50
- 板块仓位 = BASE_POS × COEFF（方向加分，排列系数修正）

数据来源：本地 chan.db 的 kline_data（DAY 周期）+ stock_info（东财行业），
板块成分股默认使用 docs/行业均占/ETF成分股板块/*.EBK（通达信自定义板块导出）。

使用示例：
    >>> from ChanAnalyzer.breadth import IndustryBreadth
    >>> ib = IndustryBreadth()
    >>> sectors = ib.load_sectors("etf")
    >>> df = ib.calc(sectors)           # 长表: date, sector, jz5..jz55, short, mid, long, position...
    >>> snap = ib.latest_snapshot(df)   # 最新交易日各行业快照（排行用）
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "chan.db"
DEFAULT_EBK_DIR = PROJECT_ROOT / "docs" / "行业均占" / "ETF成分股板块"

# 通达信公式中的固定参数
EMA_PERIODS = (5, 13, 21, 34)
MA_PERIOD = 55

SHORT_WEIGHTS = {5: 0.618, 13: 0.382}
MID_WEIGHTS = {5: 0.4, 13: 0.3, 21: 0.2, 34: 0.1}
SHORT_SMOOTH = 5
MID_SMOOTH = 5
LONG_SMOOTH = 8

# 仓位公式参数
POS_W_SHORT, POS_W_MID, POS_W_LONG = 15.0, 30.0, 55.0
POS_OVERHEAT_PENALTY = 0.3  # 长线占比 > 55 后的惩罚斜率
COEFF_BOTTOM, COEFF_TOP, COEFF_MID = 1.0, 0.6, 0.8

# 位置分区（0~100）
ZONE_LABELS = [(75, "过热"), (50, "中枢上"), (25, "冰点"), (10, "极冰"), (0, "极冰")]

# 交叉信号分区：低位金叉 / 高位死叉 才是有效信号（卢老师: 长线 35 以下金叉效果更明显）
CROSS_LOW_ZONE = 35.0
CROSS_HIGH_ZONE = 65.0
CROSS_PAIRS = (("short", "mid"), ("short", "long"), ("mid", "long"))
# 双金叉/双死叉（中期主升/主跌）确认参数
DOUBLE_CROSS_WINDOW = 20  # 短×长 与 中×长 两次交叉的最大间隔（交易日）
LONG_TURN_CONFIRM = 5  # 长线在第二次交叉后 N 日内转向即确认

# 平滑 warmup：双线 EMA 平滑需要的前置交易日，该区间数值失真
WARMUP_DAYS = 20

# 斜率（赔率信号）默认窗口：N 日均占变动 + N 日排名变化（卢老师: 穿越多个行业向上=领头行业）
SLOPE_WINDOW = 5

# 行业轮动图的行业 -> 颜色 与卢老师公式保持一致（部分），颜色按 matplotlib 近似
LINE_CHOICES = ("short", "mid", "long")  # 对应通达信参数 N=5 / 13 / 55


def zone_of(value: float) -> str:
    """均占值所处的位置分区：极冰 / 冰点 / 中枢下 / 中枢上 / 过热"""
    if value >= 75:
        return "过热"
    if value >= 50:
        return "中枢上"
    if value >= 25:
        return "中枢下"
    if value >= 10:
        return "冰点"
    return "极冰"


def _ema(s: pd.DataFrame | pd.Series, span: int) -> pd.DataFrame | pd.Series:
    """与通达信 EMA 对齐（alpha = 2/(span+1)，非调整）"""
    return s.ewm(span=span, adjust=False).mean()


def parse_ebk_file(path: Path) -> List[str]:
    """解析通达信 EBK 自定义板块文件，返回 6 位股票代码列表

    EBK 每行 7 位：首位为市场标志（0=深市, 1=沪市），后 6 位为股票代码。
    """
    codes: List[str] = []
    for line in path.read_text(encoding="gbk", errors="ignore").splitlines():
        line = line.strip()
        if len(line) >= 6 and line[-6:].isdigit():
            codes.append(line[-6:])
    return codes


class IndustryBreadth:
    """行业均占计算器：从 chan.db 读日线，输出各行业三线均占长表"""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = str(db_path)
        self._close_wide: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # 板块定义
    # ------------------------------------------------------------------
    @staticmethod
    def load_etf_sectors(ebk_dir: str | Path = DEFAULT_EBK_DIR) -> Dict[str, List[str]]:
        """加载 ETF 成分股板块（卢老师行业雷达，37 个）"""
        ebk_dir = Path(ebk_dir)
        sectors: Dict[str, List[str]] = {}
        for f in sorted(ebk_dir.glob("*.EBK")):
            codes = parse_ebk_file(f)
            if codes:
                sectors[f.stem] = codes
        if not sectors:
            raise FileNotFoundError(f"未在 {ebk_dir} 找到任何 EBK 板块文件")
        return sectors

    def load_industry_sectors(self, min_size: int = 10) -> Dict[str, List[str]]:
        """按 stock_info 的东财行业分类分组（覆盖全市场，行业较多）"""
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql(
                "SELECT code, industry FROM stock_info WHERE industry IS NOT NULL",
                conn,
            )
        sectors = {
            name: grp["code"].tolist()
            for name, grp in df.groupby("industry")
            if len(grp) >= min_size
        }
        return sectors

    def load_sectors(self, source: str = "etf") -> Dict[str, List[str]]:
        if source == "etf":
            return self.load_etf_sectors()
        if source == "industry":
            return self.load_industry_sectors()
        raise ValueError(f"未知板块来源: {source}，可选 etf / industry")

    # ------------------------------------------------------------------
    # 行情加载
    # ------------------------------------------------------------------
    def load_close_matrix(
        self,
        codes: Optional[Iterable[str]] = None,
        begin: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """加载收盘价宽表（index=交易日, columns=股票代码）"""
        sql = "SELECT code, date, close FROM kline_data WHERE kl_type='DAY'"
        params: List[str] = []
        if codes is not None:
            codes = list(codes)
            placeholders = ",".join("?" * len(codes))
            sql += f" AND code IN ({placeholders})"
            params.extend(codes)
        if begin:
            sql += " AND date >= ?"
            params.append(begin.replace("-", "/"))
        if end:
            sql += " AND date <= ?"
            params.append(end.replace("-", "/"))
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql(sql, conn, params=params)
        if df.empty:
            raise ValueError("kline_data 中没有符合条件的日线数据")
        df["date"] = pd.to_datetime(df["date"], format="mixed")
        wide = df.pivot(index="date", columns="code", values="close").sort_index()
        return wide

    # ------------------------------------------------------------------
    # 核心计算
    # ------------------------------------------------------------------
    def calc(
        self,
        sectors: Dict[str, List[str]],
        begin: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """计算所有板块的三线均占，返回长表

        返回列：
            date, sector, stock_cnt,
            jz5, jz13, jz21, jz34, jz55   （原始均占 0~100）
            short, mid, long              （三线，短/中线经放大，可超出 0~100）
            short_up, mid_up, long_up     （三线方向）
            position                      （板块仓位 0~100）
        """
        all_codes = sorted({c for codes in sectors.values() for c in codes})
        close = self.load_close_matrix(all_codes, begin, end)

        valid = close.notna()
        ema_flags: Dict[int, pd.DataFrame] = {}
        for p in EMA_PERIODS:
            ema_flags[p] = (close >= _ema(close, p)).where(valid)
        ma55_flag = (close >= close.rolling(MA_PERIOD, min_periods=MA_PERIOD).mean()).where(valid)

        frames: List[pd.DataFrame] = []
        for name, codes in sectors.items():
            cols = [c for c in codes if c in close.columns]
            if len(cols) < 3:
                continue
            jz = {p: ema_flags[p][cols].mean(axis=1, skipna=True) * 100 for p in EMA_PERIODS}
            jz[MA_PERIOD] = ma55_flag[cols].mean(axis=1, skipna=True) * 100

            long_line = _ema(_ema(jz[MA_PERIOD], LONG_SMOOTH), LONG_SMOOTH)

            mid_w = sum(jz[p] * w for p, w in MID_WEIGHTS.items())
            mid_amp = (mid_w - 50) * 2 + 50
            mid_line = _ema(_ema(mid_amp, MID_SMOOTH), MID_SMOOTH)

            short_w = sum(jz[p] * w for p, w in SHORT_WEIGHTS.items())
            short_amp = (short_w - 50) * 2 + 50
            short_line = _ema(short_amp, SHORT_SMOOTH)

            frame = pd.DataFrame(
                {
                    "date": close.index,
                    "sector": name,
                    "stock_cnt": len(cols),
                    "jz5": jz[5].to_numpy(),
                    "jz13": jz[13].to_numpy(),
                    "jz21": jz[21].to_numpy(),
                    "jz34": jz[34].to_numpy(),
                    "jz55": jz[55].to_numpy(),
                    "short": short_line.to_numpy(),
                    "mid": mid_line.to_numpy(),
                    "long": long_line.to_numpy(),
                }
            )
            frames.append(frame)

        if not frames:
            raise ValueError("没有足够的板块成分股数据可计算")
        result = pd.concat(frames, ignore_index=True)

        # 方向与仓位（按板块分组计算，对应通达信公式逐行逻辑）
        def _add_direction_and_position(g: pd.DataFrame) -> pd.DataFrame:
            g = g.sort_values("date").copy()
            ma5, ma21, ma55 = g["short"], g["mid"], g["long"]
            up5 = ma5.diff() > 0
            up21 = ma21.diff() > 0
            up55 = ma55.diff() > 0
            base = (
                np.where(up5, POS_W_SHORT, 0.0)
                + np.where(up21, POS_W_MID, 0.0)
                + np.where(up55, POS_W_LONG, 0.0)
                + np.where(up55 & (ma55 > 55), -POS_OVERHEAT_PENALTY * (ma55 - 55), 0.0)
            )
            c_bottom = (ma5 > ma55) & (ma21 > ma55)
            c_top = (ma5 < ma55) & (ma21 < ma55)
            coeff = np.where(c_bottom, COEFF_BOTTOM, np.where(c_top, COEFF_TOP, COEFF_MID))
            g["short_up"], g["mid_up"], g["long_up"] = up5, up21, up55
            g["position"] = base * coeff
            return g

        result = pd.concat(
            [_add_direction_and_position(g) for _, g in result.groupby("sector")],
            ignore_index=True,
        )
        return result.reset_index(drop=True)

    # ------------------------------------------------------------------
    # 入库
    # ------------------------------------------------------------------
    def save_to_db(self, df: pd.DataFrame, source: str) -> int:
        """把 calc() 结果写入 industry_breadth_daily 表（按 source 全量替换，幂等）
        calc() 每次都是全历史重算，直接删旧插新即可，返回写入行数。
        """
        from ChanAnalyzer.database import IndustryBreadthDaily, SessionLocal, init_db
        init_db()
        rows = [
            {
                "date": r.date.strftime("%Y-%m-%d"),
                "source": source,
                "sector": r.sector,
                "stock_cnt": int(r.stock_cnt),
                "jz5": _f(r.jz5),
                "jz13": _f(r.jz13),
                "jz21": _f(r.jz21),
                "jz34": _f(r.jz34),
                "jz55": _f(r.jz55),
                "short": _f(r.short),
                "mid": _f(r.mid),
                "long": _f(r.long),
                "short_up": int(bool(r.short_up)),
                "mid_up": int(bool(r.mid_up)),
                "long_up": int(bool(r.long_up)),
                "position": _f(r.position),
            }
            for r in df.itertuples()
        ]
        with SessionLocal() as db:
            db.query(IndustryBreadthDaily).filter(
                IndustryBreadthDaily.source == source
            ).delete(synchronize_session=False)
            db.bulk_insert_mappings(IndustryBreadthDaily, rows)
            db.commit()
        return len(rows)

    # ------------------------------------------------------------------
    # 快照与排行
    # ------------------------------------------------------------------
    @staticmethod
    def latest_snapshot(
        df: pd.DataFrame,
        warmup_days: int = WARMUP_DAYS,
        line: str = "short",
        slope_window: int = SLOPE_WINDOW,
    ) -> pd.DataFrame:
        """最新交易日各行业快照：方向箭头、位置分区、N 日斜率与排名变化（赔率信号）
        新增列：
            chg:      line 线近 slope_window 个交易日的总变动（斜率的直观度量）
            rank_chg: 近 slope_window 个交易日排名上升的名次（>0 = 穿越了多少个行业）
        """
        last_date = df["date"].max()
        snap = df[df["date"] == last_date].copy()
        for ln in ("short", "mid", "long"):
            snap[f"{ln}_dir"] = np.where(snap[f"{ln}_up"], "↑", "↓")
            snap[f"{ln}_zone"] = snap[ln].map(zone_of)

        dates = sorted(df["date"].unique())
        if len(dates) > slope_window:
            prev = df[df["date"] == dates[-1 - slope_window]].set_index("sector")[line]
            snap["chg"] = snap[line] - snap["sector"].map(prev)
            rank_now = snap[line].rank(ascending=False)
            rank_prev = prev.rank(ascending=False)
            snap["rank_chg"] = snap["sector"].map(rank_prev) - rank_now
        else:
            snap["chg"] = np.nan
            snap["rank_chg"] = np.nan
        return snap.sort_values(line, ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------
# 交叉信号检测（金叉 / 死叉 / 双金叉主升 / 双死叉主跌）
# ----------------------------------------------------------------------


def _pair_cross(g: pd.DataFrame, a: str, b: str):
    """返回 a 上穿/下穿 b 的布尔数组（金叉: a 由下方穿越到上方）"""
    diff = (g[a] - g[b]).to_numpy(dtype=float)
    prev = np.r_[np.nan, diff[:-1]]
    golden = (prev <= 0) & (diff > 0)
    dead = (prev >= 0) & (diff < 0)
    return golden, dead


def _cross_zone(value: float) -> str:
    if value < CROSS_LOW_ZONE:
        return "低位"
    if value >= CROSS_HIGH_ZONE:
        return "高位"
    return "中位"


def detect_crosses(df: pd.DataFrame) -> pd.DataFrame:
    """检测短/中/长三线两两交叉事件
    返回列: date, sector, pair(short-mid/short-long/mid-long),
            kind(golden/dead), zone(低位/中位/高位), value(两线均值)
    """
    events = []
    for sector, g in df.groupby("sector"):
        g = g.sort_values("date").reset_index(drop=True)
        for a, b in CROSS_PAIRS:
            golden, dead = _pair_cross(g, a, b)
            zone_val = ((g[a] + g[b]) / 2).to_numpy()
            for kind, mask in (("golden", golden), ("dead", dead)):
                for i in np.where(mask)[0]:
                    events.append(
                        {
                            "date": g["date"].iloc[i],
                            "sector": sector,
                            "pair": f"{a}-{b}",
                            "kind": kind,
                            "zone": _cross_zone(zone_val[i]),
                            "value": zone_val[i],
                        }
                    )
    return pd.DataFrame(events)


def detect_double_crosses(
    df: pd.DataFrame,
    window: int = DOUBLE_CROSS_WINDOW,
    confirm: int = LONG_TURN_CONFIRM,
) -> pd.DataFrame:
    """检测双金叉（中期主升）/ 双死叉（中期主跌）确认信号
    主升确认: 短线上穿长线后 window 个交易日内中线也上穿长线，且长线在 confirm 日内转升。
    主跌确认: 镜像。zone 按第二次交叉时的长线值划分（低位<35 效果最佳）。

    返回列: date, sector, kind(double_golden/double_dead), zone, value(长线值)
    """
    events = []
    for sector, g in df.groupby("sector"):
        g = g.sort_values("date").reset_index(drop=True)
        sg, sd = _pair_cross(g, "short", "long")
        mg, md = _pair_cross(g, "mid", "long")
        long_arr = g["long"].to_numpy(dtype=float)
        long_diff = np.r_[np.nan, np.diff(long_arr)]
        for p2 in np.where(mg)[0]:
            prev = [p1 for p1 in np.where(sg)[0] if 0 < p2 - p1 <= window]
            if not prev:
                continue
            if not np.any(long_diff[p2 : p2 + confirm + 1] > 0):
                continue
            events.append(
                {
                    "date": g["date"].iloc[p2],
                    "sector": sector,
                    "kind": "double_golden",
                    "zone": _cross_zone(long_arr[p2]),
                    "value": long_arr[p2],
                }
            )
        for p2 in np.where(md)[0]:
            prev = [p1 for p1 in np.where(sd)[0] if 0 < p2 - p1 <= window]
            if not prev:
                continue
            if not np.any(long_diff[p2 : p2 + confirm + 1] < 0):
                continue
            events.append(
                {
                    "date": g["date"].iloc[p2],
                    "sector": sector,
                    "kind": "double_dead",
                    "zone": _cross_zone(long_arr[p2]),
                    "value": long_arr[p2],
                }
            )
    return pd.DataFrame(events)


def _f(v) -> Optional[float]:
    """NaN -> None，其余转 float"""
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
