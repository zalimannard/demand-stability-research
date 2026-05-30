from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.baselines import NaiveDriftModel


def test_naive_drift_extrapolates() -> None:
    train = pd.DataFrame({
        "series_id": ["s0"] * 30,
        "date": pd.date_range("2024-01-01", periods=30),
        "demand": np.linspace(10, 40, 30),
    })
    model = NaiveDriftModel(lookback=10)
    model.fit(train, [], [], 0)
    pred = model.predict(pd.DataFrame({"series_id": ["s0"]}))
    # last + slope > last → extrapolation goes further up.
    assert pred.iloc[0] >= train["demand"].iloc[-1]


def test_naive_drift_accumulates_over_horizon_via_lag1() -> None:
    """Regression: the drift must compound across the horizon through the
    recursively-updated lag_1, not repeat a flat one-step value."""
    train = pd.DataFrame({
        "series_id": ["s0"] * 30,
        "date": pd.date_range("2024-01-01", periods=30),
        "demand": np.linspace(10, 40, 30),
    })
    model = NaiveDriftModel(lookback=10)
    model.fit(train, [], [], 0)
    slope = model._drift_per_series["s0"][1]
    assert slope > 0
    p1 = model.predict(pd.DataFrame({"series_id": ["s0"], "lag_1": [40.0]})).iloc[0]
    p2 = model.predict(pd.DataFrame({"series_id": ["s0"], "lag_1": [p1]})).iloc[0]
    assert p1 == pytest.approx(40.0 + slope)
    assert p2 == pytest.approx(p1 + slope)
    assert p2 > p1  # genuine multi-step drift, not a flat repeat


def test_naive_drift_handles_short_series() -> None:
    train = pd.DataFrame({
        "series_id": ["s0"],
        "date": [pd.Timestamp("2024-01-01")],
        "demand": [5.0],
    })
    model = NaiveDriftModel()
    model.fit(train, [], [], 0)
    pred = model.predict(pd.DataFrame({"series_id": ["s0"]}))
    assert pred.iloc[0] >= 0
