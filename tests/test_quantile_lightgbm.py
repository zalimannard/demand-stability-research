from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.ml import LightGBMForecastModel, QuantileGradientBoostingForecastModel


FEATURE_COLUMNS = ["lag_1", "lag_7", "rolling_mean_7", "day_of_week", "item_id"]
CATEGORICAL_COLUMNS = ["item_id"]


def _make_train(n: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "lag_1": rng.uniform(0, 10, n),
        "lag_7": rng.uniform(0, 10, n),
        "rolling_mean_7": rng.uniform(0, 10, n),
        "day_of_week": rng.integers(0, 7, n),
        "item_id": rng.choice(["A", "B"], n),
        "demand": rng.uniform(0, 20, n),
    })


def _make_feat(n: int = 12, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "lag_1": rng.uniform(0, 10, n),
        "lag_7": rng.uniform(0, 10, n),
        "rolling_mean_7": rng.uniform(0, 10, n),
        "day_of_week": rng.integers(0, 7, n),
        "item_id": rng.choice(["A", "B"], n),
    })


def test_lightgbm_round_trip() -> None:
    model = LightGBMForecastModel(n_estimators=20, learning_rate=0.1, num_leaves=15)
    model.fit(_make_train(), FEATURE_COLUMNS, CATEGORICAL_COLUMNS, 42)
    pred = model.predict(_make_feat())
    importance = model.get_feature_importance(FEATURE_COLUMNS)
    assert len(pred) == 12
    assert (pred >= 0).all()
    assert not importance.empty


def test_quantile_gbm_predicts_all_quantiles() -> None:
    model = QuantileGradientBoostingForecastModel(quantiles=(0.1, 0.5, 0.9), n_estimators=20)
    model.fit(_make_train(), FEATURE_COLUMNS, CATEGORICAL_COLUMNS, 42)
    out = model.predict_all_quantiles(_make_feat())
    assert {"q_0.1", "q_0.5", "q_0.9"}.issubset(out.columns)


def test_quantile_gbm_quantile_ordering() -> None:
    model = QuantileGradientBoostingForecastModel(quantiles=(0.1, 0.5, 0.9), n_estimators=40)
    train = _make_train(n=200, seed=7)
    model.fit(train, FEATURE_COLUMNS, CATEGORICAL_COLUMNS, 42)
    out = model.predict_all_quantiles(_make_feat(n=50, seed=11))
    # GBM quantiles are not strictly monotone, but on average P10 < P90.
    assert out["q_0.1"].mean() <= out["q_0.9"].mean()
