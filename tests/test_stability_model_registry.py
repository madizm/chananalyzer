import json
import pickle
import sqlite3

import pytest

from web.stability_model_registry import (
    TRACKED_INDEX_UNIVERSE,
    StabilityModelRegistry,
)


class FakeProbabilityModel:
    def predict_proba(self, rows):
        return [[0.2, 0.8] for _ in rows]


def _create_stock_info_db(path):
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE stock_info (code TEXT PRIMARY KEY, name TEXT, industry TEXT, area TEXT)"
        )
        conn.executemany(
            "INSERT INTO stock_info (code, name, industry, area) VALUES (?, ?, ?, ?)",
            [
                ("000068.SH", "上证资源", "ETF追踪的指数", ""),
                ("000001", "平安银行", "全国性银行", "深圳板块"),
            ],
        )


def test_registry_resolves_market_qualified_index_before_bare_stock_code(tmp_path):
    db_path = tmp_path / "chan.db"
    _create_stock_info_db(db_path)
    registry = StabilityModelRegistry(root_dir=tmp_path, db_path=db_path)

    profile = registry.instrument_profile("000068.SH")

    assert profile.code == "000068.SH"
    assert profile.name == "上证资源"
    assert profile.industry == "ETF追踪的指数"
    assert profile.universe == TRACKED_INDEX_UNIVERSE


def test_registry_predicts_with_index_stability_model_and_exposes_quality(tmp_path):
    db_path = tmp_path / "chan.db"
    _create_stock_info_db(db_path)
    model_dir = (
        tmp_path
        / "Debug"
        / "model_output"
        / "strategy_demo9_index_stability_buy"
    )
    model_dir.mkdir(parents=True)
    with (model_dir / "model.pkl").open("wb") as fid:
        pickle.dump(FakeProbabilityModel(), fid)
    (model_dir / "feature.meta.json").write_text(
        json.dumps({"signal": 0}), encoding="utf-8"
    )
    (model_dir / "metrics.json").write_text(
        json.dumps(
            {
                "feature_count": 1,
                "test_auc": 0.816,
                "test_average_precision": 0.906,
                "test_positive_rate": 0.639,
                "run_config": {
                    "label_task": "stability",
                    "stability_bars": 16,
                    "industry": "ETF追踪的指数",
                    "code_count": 119,
                    "end_time": "2026-07-24",
                },
            }
        ),
        encoding="utf-8",
    )
    registry = StabilityModelRegistry(root_dir=tmp_path, db_path=db_path)

    result = registry.predict("000068.SH", "second", "buy", [{"signal": 2.0}])

    assert result.probabilities == [0.8]
    assert result.model.universe == TRACKED_INDEX_UNIVERSE
    assert result.model.quality_status == "usable"
    assert result.model.stability_bars == 16
    assert result.model.code_count == 119


def _write_bundle(tmp_path, directory_name, *, feature_meta, run_config, feature_count=1):
    model_dir = tmp_path / "Debug" / "model_output" / directory_name
    model_dir.mkdir(parents=True)
    with (model_dir / "model.pkl").open("wb") as fid:
        pickle.dump(FakeProbabilityModel(), fid)
    (model_dir / "feature.meta.json").write_text(
        json.dumps(feature_meta), encoding="utf-8"
    )
    (model_dir / "metrics.json").write_text(
        json.dumps(
            {
                "feature_count": feature_count,
                "test_auc": 0.75,
                "run_config": run_config,
            }
        ),
        encoding="utf-8",
    )


def test_registry_rejects_index_metadata_from_equity_model_directory(tmp_path):
    db_path = tmp_path / "chan.db"
    _create_stock_info_db(db_path)
    _write_bundle(
        tmp_path,
        "strategy_demo8_stability_buy",
        feature_meta={"signal": 0},
        run_config={
            "label_task": "stability",
            "stability_bars": 16,
            "industry": "ETF追踪的指数",
        },
    )
    registry = StabilityModelRegistry(root_dir=tmp_path, db_path=db_path)

    with pytest.raises(ValueError, match="股票模型训练集合不匹配"):
        registry.describe_model("000001", "first", "buy")


@pytest.mark.parametrize(
    ("feature_meta", "feature_count", "stability_bars", "message"),
    [
        ({"signal": 1}, 1, 16, "特征索引不连续"),
        ({"signal": 0}, 2, 16, "特征数量不匹配"),
        ({"signal": 0}, 1, 8, "稳定窗口不是16根"),
    ],
)
def test_registry_rejects_inconsistent_model_metadata(
    tmp_path, feature_meta, feature_count, stability_bars, message
):
    db_path = tmp_path / "chan.db"
    _create_stock_info_db(db_path)
    _write_bundle(
        tmp_path,
        "strategy_demo9_index_stability_buy",
        feature_meta=feature_meta,
        feature_count=feature_count,
        run_config={
            "label_task": "stability",
            "stability_bars": stability_bars,
            "industry": "ETF追踪的指数",
        },
    )
    registry = StabilityModelRegistry(root_dir=tmp_path, db_path=db_path)

    with pytest.raises(ValueError, match=message):
        registry.describe_model("000068.SH", "second", "buy")
