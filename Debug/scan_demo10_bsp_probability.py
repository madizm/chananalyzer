from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Debug.bsp_probability_scan_common import BspProbabilityScanConfig, ROOT_DIR, run_cli


BASE_KEY_FEATURES = (
    "candidate_divergence_rate",
    "candidate_break_prev_extreme",
    "entry_close_pos",
    "child_close_pos",
    "parent_range",
    "ma_dist_10",
    "prev_bsp_divergence_rate",
)
THIRD_KEY_FEATURES = (
    "third_ref_zs_exists",
    "third_is_3a_geometry",
    "third_ref_zs_bi_cnt",
    "third_clear_of_zs",
    "third_clear_of_zs_in_atr",
    "third_clear_of_zs_peak",
    "third_breakout_amp_vs_zs",
    "third_pullback_retrace_of_breakout",
    "third_breakout_macd_vs_zs_in",
    "third_pullback_vol_vs_breakout",
)


CONFIG = BspProbabilityScanConfig(
    model_name="demo10",
    target_group="third",
    target_bsp_types=("3a", "3b"),
    dependency_bsp_types=("1", "1p"),
    main_bs_type="1,1p,2,2s,3a,3b",
    default_buy_model_dir=ROOT_DIR / "Debug" / "model_output" / "strategy_demo10_buy",
    default_sell_model_dir=ROOT_DIR / "Debug" / "model_output" / "strategy_demo10_sell",
    default_output_dir=ROOT_DIR / "Debug" / "model_output" / "strategy_demo10_scan",
    feature_names=(*BASE_KEY_FEATURES, *THIRD_KEY_FEATURES),
    description="使用 demo10 训练模型扫描30M确认笔的三类买卖点(3a/3b)概率。",
)


if __name__ == "__main__":
    run_cli(CONFIG)
