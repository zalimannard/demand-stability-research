from __future__ import annotations

import pandas as pd
import pytest

from src.data.synthetic import SyntheticDatasetConfig, generate_synthetic_dataset
from src.features.builder import FeatureBuilder


CONFIG = {
    "features": {
        "target_col": "demand",
        "date_col": "date",
        "series_id_col": "series_id",
        "static_cols": ["state_id", "store_id", "cat_id", "dept_id", "item_id"],
        "lag_days": [1, 7],
        "rolling_windows": [7],
        "calendar_features": ["day_of_week", "week_of_year", "month", "quarter", "is_weekend"],
        "use_price_features": True,
        "use_event_features": True,
        "use_volatility_features": True,
        "use_zero_demand_features": True,
    }
}


@pytest.fixture(scope="module")
def synthetic_frame() -> pd.DataFrame:
    return generate_synthetic_dataset(SyntheticDatasetConfig(n_series=4, n_days=80, seed=0))


def test_prepare_training_frame_columns(synthetic_frame) -> None:
    builder = FeatureBuilder(CONFIG)
    artifacts = builder.prepare_training_frame(synthetic_frame)
    assert "lag_1" in artifacts.feature_columns
    assert "lag_7" in artifacts.feature_columns
    assert "rolling_mean_7" in artifacts.feature_columns
    assert "day_of_week" in artifacts.feature_columns
    assert "demand" not in artifacts.feature_columns


def test_prepare_training_frame_no_nan_in_lag_max(synthetic_frame) -> None:
    builder = FeatureBuilder(CONFIG)
    artifacts = builder.prepare_training_frame(synthetic_frame)
    assert not artifacts.train_frame["lag_7"].isna().any()


def test_feature_groups_populated(synthetic_frame) -> None:
    builder = FeatureBuilder(CONFIG)
    artifacts = builder.prepare_training_frame(synthetic_frame)
    assert "lag" in artifacts.feature_groups
    assert "rolling" in artifacts.feature_groups
    assert "price" in artifacts.feature_groups
    assert "calendar" in artifacts.feature_groups
    assert len(artifacts.feature_groups["lag"]) == 2  # lag_1, lag_7


def test_make_future_feature_row(synthetic_frame) -> None:
    builder = FeatureBuilder(CONFIG)
    history = [5.0] * 30
    context = {
        "series_id": "test",
        "sell_price": 2.5,
        "event_name_1": "None",
        "event_type_1": "None",
        "snap_CA": 0,
        "snap_TX": 0,
        "snap_WI": 0,
        "item_id": "ITEM_000",
        "dept_id": "DEPT_0",
        "cat_id": "CAT_0",
        "store_id": "STORE_0",
        "state_id": "CA",
    }
    forecast_date = pd.Timestamp("2022-01-01")
    row = builder.make_future_feature_row(history, context, forecast_date)
    assert "lag_1" in row
    assert row["lag_1"] == 5.0
    assert "rolling_mean_7" in row
    assert row["day_of_week"] == forecast_date.dayofweek
