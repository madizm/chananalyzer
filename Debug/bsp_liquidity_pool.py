"""Causal T-1 rolling liquidity universe helper for Chan BSP training & ablations.

Provides zero-lookahead per-date liquidity rankings computed from `kline_data`
(`kl_type='DAY'`) in `chan.db`. For any trading date `D`, each stock's liquidity
score is its average daily turnover (`amount`, in 10k RMB) over the trailing
`lookback_days` trading dates strictly earlier than `D` (`d < D`).
"""
from __future__ import annotations

import sqlite3
from collections import deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = ROOT_DIR / "chan.db"


def _norm_date(value: object) -> str:
    return str(value or "").strip().replace("/", "-")[:10]


def _is_a_share_stock_code(code: str) -> bool:
    clean = str(code or "").strip()
    return len(clean) == 6 and clean.isdigit()


class CausalLiquidityUniverse:
    """Strictly causal (T-1) trailing-turnover liquidity rank lookup.

    For each requested date `D`, stores the ordered ranking of stocks by trailing
    `lookback_days` average daily turnover strictly before `D` (`d < D`).
    Supports instant `is_in_top_n(code, date, top_n)` and `rank_of(code, date)`
    queries without any future leakage.
    """

    def __init__(
        self,
        ranked_codes_by_date: Dict[str, List[str]],
        rank_map_by_date: Dict[str, Dict[str, int]],
        avg_amt_by_date: Dict[str, Dict[str, float]],
        *,
        lookback_days: int = 20,
    ):
        self.ranked_codes_by_date = ranked_codes_by_date
        self.rank_map_by_date = rank_map_by_date
        self.avg_amt_by_date = avg_amt_by_date
        self.lookback_days = int(lookback_days)
        self._top_set_cache: Dict[Tuple[str, int], Set[str]] = {}

    @classmethod
    def from_daily_turnover(
        cls,
        daily_turnover: Dict[str, Dict[str, float]],
        target_dates: Iterable[str],
        *,
        lookback_days: int = 20,
        min_avg_daily_amount: float = 0.0,
    ) -> "CausalLiquidityUniverse":
        """Build causal T-1 rankings from `{date_str: {code: daily_turnover}}`."""
        all_bar_dates = sorted({_norm_date(d) for d in daily_turnover.keys() if d})
        norm_turnover: Dict[str, Dict[str, float]] = {}
        for d, code_map in daily_turnover.items():
            nd = _norm_date(d)
            if not nd:
                continue
            dst = norm_turnover.setdefault(nd, {})
            for code, amt in code_map.items():
                famt = float(amt or 0.0)
                if famt > 0.0:
                    dst[str(code).strip()] = dst.get(str(code).strip(), 0.0) + famt

        sorted_targets = sorted({_norm_date(d) for d in target_dates if d})
        win_days = max(1, int(lookback_days))
        window: deque[Tuple[str, Dict[str, float]]] = deque()
        sum_by_code: Dict[str, float] = {}
        cnt_by_code: Dict[str, int] = {}

        bar_ptr = 0
        n_bars = len(all_bar_dates)
        ranked_codes_by_date: Dict[str, List[str]] = {}
        rank_map_by_date: Dict[str, Dict[str, int]] = {}
        avg_amt_by_date: Dict[str, Dict[str, float]] = {}

        for cur_date in sorted_targets:
            # Strictly d < cur_date (T-1 causal boundary)
            while bar_ptr < n_bars and all_bar_dates[bar_ptr] < cur_date:
                d = all_bar_dates[bar_ptr]
                day_map = norm_turnover.get(d, {})
                window.append((d, day_map))
                for code, amt in day_map.items():
                    sum_by_code[code] = sum_by_code.get(code, 0.0) + amt
                    cnt_by_code[code] = cnt_by_code.get(code, 0) + 1
                while len(window) > win_days:
                    _, old_map = window.popleft()
                    for code, amt in old_map.items():
                        new_cnt = cnt_by_code.get(code, 0) - 1
                        if new_cnt <= 0:
                            cnt_by_code.pop(code, None)
                            sum_by_code.pop(code, None)
                        else:
                            cnt_by_code[code] = new_cnt
                            sum_by_code[code] = max(0.0, sum_by_code.get(code, 0.0) - amt)
                bar_ptr += 1

            if not window:
                ranked_codes_by_date[cur_date] = []
                rank_map_by_date[cur_date] = {}
                avg_amt_by_date[cur_date] = {}
                continue

            scored: List[Tuple[float, str]] = []
            avg_map: Dict[str, float] = {}
            for code, total_amt in sum_by_code.items():
                cnt = cnt_by_code.get(code, 0)
                if cnt <= 0:
                    continue
                avg_amt = total_amt / float(cnt)
                if avg_amt >= min_avg_daily_amount:
                    scored.append((avg_amt, code))
                    avg_map[code] = avg_amt

            scored.sort(key=lambda item: (-item[0], item[1]))
            ordered_codes = [code for _, code in scored]
            ranked_codes_by_date[cur_date] = ordered_codes
            rank_map_by_date[cur_date] = {code: idx + 1 for idx, code in enumerate(ordered_codes)}
            avg_amt_by_date[cur_date] = avg_map

        return cls(
            ranked_codes_by_date,
            rank_map_by_date,
            avg_amt_by_date,
            lookback_days=win_days,
        )

    @classmethod
    def from_db(
        cls,
        target_dates: Iterable[str],
        *,
        db_path: Path = DEFAULT_DB_PATH,
        lookback_days: int = 20,
        kl_type: str = "DAY",
        a_share_only: bool = True,
        min_avg_daily_amount_wan: float = 0.0,
        codes: Optional[Sequence[str]] = None,
    ) -> "CausalLiquidityUniverse":
        """Load daily turnover from `chan.db` using `(code, kl_type, timestamp)` index."""
        sorted_targets = sorted({_norm_date(d) for d in target_dates if d})
        if not sorted_targets or not Path(db_path).exists():
            return cls({}, {}, {}, lookback_days=lookback_days)

        min_target = sorted_targets[0]
        max_target = sorted_targets[-1]
        # Pad start date by ~2.5x lookback calendar days (minimum 45 days) for full T-1 warm-up
        from datetime import datetime, timedelta

        pad_days = max(45, int(lookback_days) * 3)
        start_dt = datetime.strptime(min_target, "%Y-%m-%d") - timedelta(days=pad_days)
        ts_start = start_dt.strftime("%Y-%m-%d 00:00:00")
        ts_end = f"{max_target} 23:59:59"

        daily_turnover: Dict[str, Dict[str, float]] = {}
        with sqlite3.connect(db_path) as conn:
            if codes is not None:
                query_codes = sorted({str(c).strip() for c in codes if str(c).strip()})
            else:
                has_stock_info = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='stock_info'"
                ).fetchone()
                if has_stock_info:
                    query_codes = [
                        str(r[0]).strip()
                        for r in conn.execute("SELECT code FROM stock_info").fetchall()
                    ]
                else:
                    query_codes = [
                        str(r[0]).strip()
                        for r in conn.execute(
                            "SELECT DISTINCT code FROM kline_data WHERE kl_type = ?",
                            (kl_type,),
                        ).fetchall()
                    ]
            if a_share_only:
                query_codes = [c for c in query_codes if _is_a_share_stock_code(c)]

            chunk_size = 600
            for offset in range(0, len(query_codes), chunk_size):
                batch = query_codes[offset : offset + chunk_size]
                placeholders = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"""
                    SELECT code, date, amount, volume, close
                    FROM kline_data
                    WHERE code IN ({placeholders})
                      AND kl_type = ?
                      AND timestamp >= ?
                      AND timestamp <= ?
                    """,
                    [*batch, kl_type, ts_start, ts_end],
                ).fetchall()
                for r_code, r_date, r_amt, r_vol, r_close in rows:
                    amt_wan = float(r_amt) if (r_amt is not None and float(r_amt) > 0.0) else 0.0
                    if amt_wan <= 0.0 and r_vol and r_close:
                        # Fallback: volume * close / 1e4 (10k RMB)
                        amt_wan = float(r_vol) * float(r_close) / 10_000.0
                    if amt_wan <= 0.0:
                        continue
                    d_str = _norm_date(r_date)
                    day_map = daily_turnover.setdefault(d_str, {})
                    c_str = str(r_code).strip()
                    day_map[c_str] = day_map.get(c_str, 0.0) + amt_wan

        return cls.from_daily_turnover(
            daily_turnover,
            sorted_targets,
            lookback_days=lookback_days,
            min_avg_daily_amount=min_avg_daily_amount_wan,
        )

    def rank_of(self, code: str, date_or_time: object) -> Optional[int]:
        """Return 1-based T-1 liquidity rank on `date_or_time`, or None if unavailable."""
        d_str = _norm_date(date_or_time)
        rmap = self.rank_map_by_date.get(d_str)
        if not rmap:
            return None
        return rmap.get(str(code).strip())

    def top_n_codes(self, date_or_time: object, top_n: int) -> Optional[Set[str]]:
        """Return set of Top-N codes on `date_or_time` (None if no history exists)."""
        d_str = _norm_date(date_or_time)
        ordered = self.ranked_codes_by_date.get(d_str)
        if not ordered:
            return None
        key = (d_str, int(top_n))
        cached = self._top_set_cache.get(key)
        if cached is None:
            cached = set(ordered[: int(top_n)])
            self._top_set_cache[key] = cached
        return cached

    def is_in_top_n(self, code: str, date_or_time: object, top_n: Optional[int]) -> bool:
        """Check whether `code` is inside causal T-1 Top-N on `date_or_time`."""
        if top_n is None or int(top_n) <= 0:
            return True
        rank = self.rank_of(code, date_or_time)
        if rank is None:
            # If the date itself has no prior trading history at all, fail-open;
            # otherwise stock had no valid turnover and is outside Top-N.
            d_str = _norm_date(date_or_time)
            return not bool(self.ranked_codes_by_date.get(d_str))
        return rank <= int(top_n)


def filter_samples_by_causal_liquidity(
    samples: Sequence[object],
    liquidity_universe: CausalLiquidityUniverse,
    top_n: Optional[int],
) -> List[object]:
    """Filter SignalSample objects to those strictly inside causal T-1 Top-N on their decision date."""
    if top_n is None or int(top_n) <= 0:
        return list(samples)
    kept: List[object] = []
    for sample in samples:
        code = str(getattr(sample, "code", "") or "")
        ts = getattr(sample, "decision_time", None) or getattr(sample, "open_time", None)
        if liquidity_universe.is_in_top_n(code, ts, int(top_n)):
            kept.append(sample)
    return kept
