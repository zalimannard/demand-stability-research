from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.statistical import ArimaForecastModel, EtsForecastModel, ThetaForecastModel


def _train_frame(n_series: int = 2, n_days: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for s in range(n_series):
        amp = (s + 1) * 2.0
        for d in range(n_days):
            value = 10 + amp * np.sin(2 * np.pi * d / 7) + rng.normal(0, 0.5)
            rows.append({
                "series_id": f"s{s}",
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                "demand": float(max(0.0, value)),
            })
    return pd.DataFrame(rows)


def _feature_frame(train: pd.DataFrame, horizon: int = 14) -> pd.DataFrame:
    rows = []
    for series_id, group in train.groupby("series_id"):
        last_date = group["date"].max()
        for h in range(1, horizon + 1):
            rows.append({
                "series_id": series_id,
                "date": last_date + pd.Timedelta(days=h),
            })
    return pd.DataFrame(rows)


@pytest.mark.parametrize("model", [
    ArimaForecastModel(order=(1, 0, 0), seasonal_order=(0, 0, 0, 7), horizon=14),
    EtsForecastModel(trend="add", seasonal=None, seasonal_periods=7, horizon=14),
    ThetaForecastModel(seasonality=7, horizon=14),
])
def test_statistical_model_round_trip(model) -> None:
    train = _train_frame()
    model.fit(train, [], [], 0)
    feats = _feature_frame(train)
    pred = model.predict(feats)
    assert len(pred) == len(feats)
    assert (pred >= 0).all()
