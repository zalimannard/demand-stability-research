from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.importance import permutation_importance_with_ci, power_analysis_friedman
from src.models.ml import RandomForestForecastModel


def test_power_analysis_critical_distance_decreases_with_n_series() -> None:
    pa_small = power_analysis_friedman(8, 5)
    pa_large = power_analysis_friedman(80, 5)
    assert pa_large["critical_distance"] < pa_small["critical_distance"]


def test_permutation_importance_returns_columns() -> None:
    rng = np.random.default_rng(0)
    n = 100
    df = pd.DataFrame({
        "lag_1": rng.uniform(0, 10, n),
        "lag_7": rng.uniform(0, 10, n),
        "rolling_mean_7": rng.uniform(0, 10, n),
        "day_of_week": rng.integers(0, 7, n),
        "item_id": rng.choice(["A", "B"], n),
        "demand": rng.uniform(0, 20, n),
    })
    model = RandomForestForecastModel(n_estimators=10, max_depth=3, min_samples_leaf=2, n_jobs=1)
    feature_columns = ["lag_1", "lag_7", "rolling_mean_7", "day_of_week", "item_id"]
    model.fit(df, feature_columns, ["item_id"], 42)
    importance = permutation_importance_with_ci(
        model, df[feature_columns], df["demand"].to_numpy(),
        feature_columns, n_repeats=3, random_seed=42,
    )
    assert {"feature", "importance_mean", "ci_lower", "ci_upper"}.issubset(importance.columns)
