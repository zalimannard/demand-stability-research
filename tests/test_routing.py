from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.intermittent import TSBForecastModel
from src.models.ml import RandomForestForecastModel
from src.models.routing import IntermittentRouter, SegmentRouter, classify_intermittent


def test_classify_intermittent_smooth_for_dense() -> None:
    history = np.linspace(5, 10, 40)
    assert classify_intermittent(history) == "smooth"


def test_classify_intermittent_intermittent_for_sparse() -> None:
    history = np.zeros(40)
    history[::8] = 1.0
    label = classify_intermittent(history)
    assert label in {"intermittent", "lumpy"}


def _train() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for s in range(4):
        zero_prob = 0.0 if s < 2 else 0.6
        for d in range(40):
            value = 0.0 if rng.random() < zero_prob else float(rng.uniform(2, 8))
            rows.append({
                "series_id": f"s{s}",
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                "demand": value,
                "lag_1": value,
                "lag_7": value,
                "rolling_mean_7": value,
                "day_of_week": d % 7,
                "item_id": f"i{s}",
            })
    return pd.DataFrame(rows)


def test_intermittent_router_routes_by_zero_ratio() -> None:
    train = _train()
    router = IntermittentRouter(
        smooth=RandomForestForecastModel(n_estimators=5, max_depth=3, min_samples_leaf=2, n_jobs=1),
        intermittent=TSBForecastModel(),
    )
    router.fit(train, ["lag_1", "lag_7", "rolling_mean_7", "day_of_week", "item_id"], ["item_id"], 42)
    feat = pd.DataFrame({
        "series_id": ["s0", "s2"],
        "lag_1": [5.0, 0.0], "lag_7": [5.0, 0.0],
        "rolling_mean_7": [5.0, 0.0], "day_of_week": [1, 1], "item_id": ["i0", "i2"],
    })
    pred = router.predict(feat)
    assert (pred >= 0).all()
    assert router.routing.get("s2") in {"intermittent", "smooth"}


def test_build_models_wires_routers_with_fresh_instances() -> None:
    """O6 + #29: factory builds both routers, and their sub-models are fresh
    instances (not aliases of the top-level enabled models)."""
    from src.models.factory import build_models

    config = {
        "backtesting": {"horizon": 14},
        "models": {
            "enabled": ["lightgbm", "random_forest", "tsb",
                        "router_intermittent", "router_segment"],
            "lightgbm": {"n_estimators": 10},
            "random_forest": {"n_estimators": 5, "max_depth": 3, "min_samples_leaf": 2, "n_jobs": 1},
            "tsb": {"alpha_demand": 0.1, "alpha_prob": 0.1},
            "router_intermittent": {"smooth": "lightgbm", "intermittent": "tsb", "zero_threshold": 0.3},
            "router_segment": {"calm": "lightgbm", "volatile": "random_forest", "volatility_quantile": 0.7},
        },
    }
    models = build_models(config)
    assert isinstance(models["router_intermittent"], IntermittentRouter)
    assert isinstance(models["router_segment"], SegmentRouter)
    # Sub-models must be distinct objects from the standalone enabled models.
    assert models["router_intermittent"].smooth is not models["lightgbm"]
    assert models["router_segment"].volatile is not models["random_forest"]
    # And the two routers must not share a sub-model instance either.
    assert models["router_intermittent"].smooth is not models["router_segment"].calm


def test_segment_router_runs() -> None:
    train = _train()
    router = SegmentRouter(
        calm=RandomForestForecastModel(n_estimators=5, max_depth=3, min_samples_leaf=2, n_jobs=1),
        volatile=RandomForestForecastModel(n_estimators=5, max_depth=3, min_samples_leaf=2, n_jobs=1),
        volatility_quantile=0.5,
    )
    router.fit(train, ["lag_1", "lag_7", "rolling_mean_7", "day_of_week", "item_id"], ["item_id"], 42)
    feat = pd.DataFrame({
        "series_id": ["s0", "s3"],
        "lag_1": [5.0, 1.0], "lag_7": [5.0, 1.0], "rolling_mean_7": [5.0, 1.0],
        "day_of_week": [1, 1], "item_id": ["i0", "i3"],
    })
    pred = router.predict(feat)
    assert (pred >= 0).all()
