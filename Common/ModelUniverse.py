EQUITY_UNIVERSE = "equity"
TRACKED_INDEX_UNIVERSE = "tracked_index"
TRACKED_INDEX_INDUSTRY = "ETF追踪的指数"

MODEL_DIRECTORIES = {
    EQUITY_UNIVERSE: {
        ("first", "buy"): "strategy_demo8_stability_buy",
        ("first", "sell"): "strategy_demo8_stability_sell",
        ("second", "buy"): "strategy_demo9_stability_buy",
        ("second", "sell"): "strategy_demo9_stability_sell",
        ("third", "buy"): "strategy_demo10_stability_buy",
        ("third", "sell"): "strategy_demo10_stability_sell",
    },
    TRACKED_INDEX_UNIVERSE: {
        ("first", "buy"): "strategy_demo8_index_stability_buy",
        ("first", "sell"): "strategy_demo8_index_stability_sell",
        ("second", "buy"): "strategy_demo9_index_stability_buy",
        ("second", "sell"): "strategy_demo9_index_stability_sell",
        ("third", "buy"): "strategy_demo10_index_stability_buy",
        ("third", "sell"): "strategy_demo10_index_stability_sell",
    },
}

QUALITY_MODEL_DIRECTORIES = {
    EQUITY_UNIVERSE: {
        ("first", "buy"): "strategy_demo8_quality_buy",
        ("first", "sell"): "strategy_demo8_quality_sell",
        ("second", "buy"): "strategy_demo9_quality_buy",
        ("second", "sell"): "strategy_demo9_quality_sell",
        ("third", "buy"): "strategy_demo10_quality_buy",
        ("third", "sell"): "strategy_demo10_quality_sell",
    },
    TRACKED_INDEX_UNIVERSE: {
        ("first", "buy"): "strategy_demo8_index_quality_buy",
        ("first", "sell"): "strategy_demo8_index_quality_sell",
        ("second", "buy"): "strategy_demo9_index_quality_buy",
        ("second", "sell"): "strategy_demo9_index_quality_sell",
        ("third", "buy"): "strategy_demo10_index_quality_buy",
        ("third", "sell"): "strategy_demo10_index_quality_sell",
    },
}
