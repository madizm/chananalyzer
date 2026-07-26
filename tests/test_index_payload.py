import sqlite3

from web.index_payload import build_index_dashboard


class FakeDescriptor:
    def __init__(self, label_group, signal_side):
        self.label_group = label_group
        self.signal_side = signal_side

    def as_payload(self):
        return {
            "labelGroup": self.label_group,
            "signalSide": self.signal_side,
            "qualityStatus": "usable",
        }


class FakeRegistry:
    def __init__(self):
        self.calls = []

    def describe_model(self, code, label_group, signal_side):
        self.calls.append((code, label_group, signal_side))
        return FakeDescriptor(label_group, signal_side)


def _create_index_database(path):
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE stock_info (code TEXT PRIMARY KEY, name TEXT, industry TEXT, area TEXT)"
        )
        conn.execute(
            """
            CREATE TABLE kline_data (
                code TEXT, kl_type TEXT, date TEXT, timestamp TEXT,
                open REAL, high REAL, low REAL, close REAL, volume REAL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE bsp_probability_scan_runs (
                id INTEGER PRIMARY KEY, universe TEXT, target_group TEXT,
                finished_at TEXT, min_prob REAL, candidate_count INTEGER,
                filtered_count INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE bsp_probability_scan_signals (
                run_id INTEGER, code TEXT, target_group TEXT, signal_side TEXT,
                probability REAL, signal_time TEXT, price REAL, hit_min_prob INTEGER
            )
            """
        )
        conn.executemany(
            "INSERT INTO stock_info VALUES (?, ?, ?, ?)",
            [
                ("000068.SH", "上证资源", "ETF追踪的指数", ""),
                ("000300.SH", "沪深300", "ETF追踪的指数", ""),
                ("000001", "平安银行", "全国性银行", "深圳板块"),
            ],
        )
        conn.executemany(
            "INSERT INTO bsp_probability_scan_runs VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (10, "tracked_index", "first", "2026-07-26T23:14:40", 0.7, 62, 0),
                (9, "tracked_index", "first", "2026-07-26T23:20:00", 0.7, 60, 0),
                (11, "tracked_index", "second", "2026-07-26T23:15:13", 0.7, 49, 28),
                (12, "equity", "second", "2026-07-26T23:16:00", 0.7, 1, 1),
            ],
        )
        conn.executemany(
            "INSERT INTO bsp_probability_scan_signals VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (10, "000068.SH", "first", "buy", 0.65, "2026/07/18 15:00", 10.2, 0),
                (9, "000068.SH", "first", "sell", 0.68, "2026/07/23 15:00", 10.9, 0),
                (10, "000068.SH", "first", "sell", 0.60, "2026/07/19 15:00", 10.8, 0),
                (11, "000068.SH", "second", "buy", 0.8423, "2026/07/20 14:30", 11.0, 1),
                (11, "000300.SH", "second", "sell", 0.75, "2026/07/22 15:00", 20.5, 1),
                (12, "000068.SH", "second", "sell", 0.99, "2026/07/24 15:00", 12.0, 1),
            ],
        )
        conn.executemany(
            "INSERT INTO kline_data VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("000068.SH", "DAY", "2026/07/24", "2026-07-24", 10, 12, 9, 11, 100),
                ("000068.SH", "30M", "2026/07/24 14:30", "2026-07-24 14:30", 10, 11, 10, 10.5, 20),
                ("000068.SH", "30M", "2026/07/24 15:00", "2026-07-24 15:00:00.000000", 10.5, 11.5, 10.5, 11, 30),
                ("000068.SH", "5M", "2026/07/24 15:05", "2026-07-24 15:05:00", 11, 99, 11, 99, 5),
                ("000300.SH", "DAY", "2026/07/23", "2026-07-23", 20, 21, 19, 20.5, 200),
            ],
        )


def test_index_dashboard_lists_only_tracked_indices_with_data_coverage(tmp_path):
    db_path = tmp_path / "chan.db"
    _create_index_database(db_path)

    registry = FakeRegistry()
    payload = build_index_dashboard(db_path=db_path, model_registry=registry)

    assert payload["count"] == 2
    assert payload["summary"] == {
        "dayCovered": 2,
        "minuteCovered": 1,
        "latestData": "2026-07-24 15:00:00",
    }
    assert payload["items"][0] == {
        "code": "000068.SH",
        "name": "上证资源",
        "dayBars": 1,
        "minuteBars": 2,
        "latestTime": "2026-07-24 15:00:00",
        "latestClose": 11.0,
        "chartUrl": "/chart?code=000068.SH&lv=30m&data_src=CACHE_DB",
        "scanSignals": {
            "first": {
                "runId": 9,
                "signalSide": "sell",
                "probability": 0.68,
                "signalTime": "2026/07/23 15:00",
                "price": 10.9,
                "hitMinProbability": False,
            },
            "second": {
                "runId": 11,
                "signalSide": "buy",
                "probability": 0.8423,
                "signalTime": "2026/07/20 14:30",
                "price": 11.0,
                "hitMinProbability": True,
            },
        },
    }
    assert [item["code"] for item in payload["items"]] == ["000068.SH", "000300.SH"]
    assert [(item["labelGroup"], item["signalSide"]) for item in payload["stabilityModels"]] == [
        ("first", "buy"),
        ("first", "sell"),
        ("second", "buy"),
        ("second", "sell"),
    ]
    assert registry.calls == [
        ("000068.SH", "first", "buy"),
        ("000068.SH", "first", "sell"),
        ("000068.SH", "second", "buy"),
        ("000068.SH", "second", "sell"),
    ]
    assert payload["scanRuns"] == {
        "first": {
            "runId": 9,
            "finishedAt": "2026-07-26T23:20:00",
            "minProbability": 0.7,
            "candidateCount": 60,
            "filteredCount": 0,
        },
        "second": {
            "runId": 11,
            "finishedAt": "2026-07-26T23:15:13",
            "minProbability": 0.7,
            "candidateCount": 49,
            "filteredCount": 28,
        },
    }
