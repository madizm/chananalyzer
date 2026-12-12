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

# Optional multi-model quality probability ensembles: `{(group, side): ((dir_name, weight), ...)}`.
# When all component model directories exist on disk, inference & OOS backtest automatically blend
# their predicted probabilities; if a companion directory is absent (e.g. in isolated unit tests),
# callers gracefully fall back to the primary directory in `QUALITY_MODEL_DIRECTORIES`.
QUALITY_BLEND_MODELS = {
    EQUITY_UNIVERSE: {
        ("first", "buy"): (
            ("strategy_demo8_quality_buy", 0.5),
            ("strategy_demo8_quality_buy_top800", 0.5),
        ),
    },
}


def resolve_quality_blend_specs(
    universe: str,
    label_group: str,
    signal_side: str,
) -> tuple[tuple[str, float], ...]:
    """Return ordered `(model_dir_name, weight)` specs for quality prediction."""
    blend_specs = QUALITY_BLEND_MODELS.get(universe, {}).get((label_group, signal_side))
    if blend_specs:
        return tuple((str(d), float(w)) for d, w in blend_specs)
    single_dir = QUALITY_MODEL_DIRECTORIES.get(universe, {}).get((label_group, signal_side))
    if single_dir:
        return ((str(single_dir), 1.0),)
    return ()

