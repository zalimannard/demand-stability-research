from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.ensemble import StackingEnsembleForecastModel
from src.models.ml import ElasticNetForecastModel, RandomForestForecastModel


FEATURE_COLUMNS = ["lag_1", "lag_7", "rolling_mean_7", "day_of_week", "item_id"]
CATEGORICAL_COLUMNS = ["item_id"]


def _train_frame(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    df = pd.DataFrame({
        "series_id": np.repeat(["s0", "s1"], n // 2),
        "date": pd.concat([
            pd.Series(pd.date_range("2024-01-01", periods=n // 2)),
            pd.Series(pd.date_range("2024-01-01", periods=n // 2)),
        ], ignore_index=True),
        "lag_1": rng.uniform(0, 10, n),
        "lag_7": rng.uniform(0, 10, n),
        "rolling_mean_7": rng.uniform(0, 10, n),
        "day_of_week": rng.integers(0, 7, n),
        "item_id": rng.choice(["A", "B"], n),
        "demand": rng.uniform(0, 20, n),
    })
    return df


def test_stacking_weights_sum_to_one_after_fit() -> None:
    members = {
        "elastic_net": ElasticNetForecastModel(alpha=0.01, l1_ratio=0.5, max_iter=200),
        "random_forest": RandomForestForecastModel(n_estimators=10, max_depth=4, min_samples_leaf=2, n_jobs=1),
    }
    ensemble = StackingEnsembleForecastModel(members=members, stack_holdout=0.3, normalise=True)
    ensemble.fit(_train_frame(), FEATURE_COLUMNS, CATEGORICAL_COLUMNS, 42)
    assert abs(sum(ensemble.weights.values()) - 1.0) < 1e-6
    assert all(w >= 0 for w in ensemble.weights.values())


def test_stacking_predict_non_negative() -> None:
    members = {
        "elastic_net": ElasticNetForecastModel(alpha=0.01, l1_ratio=0.5, max_iter=200),
        "random_forest": RandomForestForecastModel(n_estimators=10, max_depth=4, min_samples_leaf=2, n_jobs=1),
    }
    ensemble = StackingEnsembleForecastModel(members=members, stack_holdout=0.3, normalise=True)
    train = _train_frame()
    ensemble.fit(train, FEATURE_COLUMNS, CATEGORICAL_COLUMNS, 42)
    pred = ensemble.predict(train.head(10)[FEATURE_COLUMNS + ["series_id", "date"]])
    assert (pred >= 0).all()
