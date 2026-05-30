from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.baselines import SeasonalNaiveModel
from src.models.ensemble import WeightedEnsembleForecastModel
from src.models.ml import ElasticNetForecastModel, GradientBoostingForecastModel, RandomForestForecastModel


FEATURE_COLUMNS = ["lag_1", "lag_7", "rolling_mean_7", "day_of_week", "item_id"]
CATEGORICAL_COLUMNS = ["item_id"]


def _make_train_frame(n: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "lag_1": rng.uniform(0, 10, n),
            "lag_7": rng.uniform(0, 10, n),
            "rolling_mean_7": rng.uniform(0, 10, n),
            "day_of_week": rng.integers(0, 7, n),
            "item_id": rng.choice(["A", "B", "C"], n),
            "demand": rng.uniform(0, 20, n),
        }
    )


def _make_feature_frame(n: int = 10, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "lag_1": rng.uniform(0, 10, n),
            "lag_7": rng.uniform(0, 10, n),
            "rolling_mean_7": rng.uniform(0, 10, n),
            "day_of_week": rng.integers(0, 7, n),
            "item_id": rng.choice(["A", "B", "C"], n),
        }
    )


@pytest.mark.parametrize(
    "model",
    [
        ElasticNetForecastModel(alpha=0.01, l1_ratio=0.5, max_iter=200),
        RandomForestForecastModel(n_estimators=10, max_depth=4, min_samples_leaf=2, n_jobs=1),
        GradientBoostingForecastModel(max_iter=50, max_depth=4, learning_rate=0.1, min_samples_leaf=5),
    ],
    ids=["elastic_net", "random_forest", "gradient_boosting"],
)
def test_ml_model_fit_predict(model) -> None:
    train = _make_train_frame()
    model.fit(
        train_frame=train,
        feature_columns=FEATURE_COLUMNS,
        categorical_columns=CATEGORICAL_COLUMNS,
        random_seed=42,
    )
    pred = model.predict(_make_feature_frame())
    assert len(pred) == 10
    assert (pred >= 0).all()


@pytest.mark.parametrize(
    "model,expects_importance",
    [
        (ElasticNetForecastModel(alpha=0.01, l1_ratio=0.5, max_iter=200), True),
        (RandomForestForecastModel(n_estimators=10, max_depth=4, min_samples_leaf=2, n_jobs=1), True),
        (GradientBoostingForecastModel(max_iter=50, max_depth=4, learning_rate=0.1, min_samples_leaf=5), False),
    ],
    ids=["elastic_net", "random_forest", "gradient_boosting"],
)
def test_ml_model_feature_importance(model, expects_importance) -> None:
    train = _make_train_frame()
    model.fit(
        train_frame=train,
        feature_columns=FEATURE_COLUMNS,
        categorical_columns=CATEGORICAL_COLUMNS,
        random_seed=42,
    )
    importance = model.get_feature_importance(FEATURE_COLUMNS)
    assert isinstance(importance, pd.DataFrame)
    if expects_importance:
        assert not importance.empty
        assert "feature" in importance.columns
        assert "importance" in importance.columns
        assert (importance["importance"] >= 0).all()


def test_seasonal_naive_uses_lag() -> None:
    model = SeasonalNaiveModel(seasonal_lag=7)
    feature_frame = pd.DataFrame({"lag_7": [3.0, 5.0], "lag_1": [1.0, 2.0]})
    model.fit(pd.DataFrame(), [], [], 0)
    pred = model.predict(feature_frame)
    assert list(pred) == [3.0, 5.0]


def test_weighted_ensemble_averages() -> None:
    en = ElasticNetForecastModel(alpha=0.01, l1_ratio=0.5, max_iter=100)
    rf = RandomForestForecastModel(n_estimators=5, max_depth=3, min_samples_leaf=2, n_jobs=1)
    train = _make_train_frame()
    en.fit(train, FEATURE_COLUMNS, CATEGORICAL_COLUMNS, 42)
    rf.fit(train, FEATURE_COLUMNS, CATEGORICAL_COLUMNS, 42)
    ensemble = WeightedEnsembleForecastModel(
        members={"elastic_net": en, "random_forest": rf},
        weights={"elastic_net": 0.5, "random_forest": 0.5},
    )
    feature_frame = _make_feature_frame()
    pred = ensemble.predict(feature_frame)
    en_pred = en.predict(feature_frame)
    rf_pred = rf.predict(feature_frame)
    expected = (en_pred * 0.5 + rf_pred * 0.5) / 1.0
    pd.testing.assert_series_equal(pred, expected.clip(lower=0.0), check_names=False)
