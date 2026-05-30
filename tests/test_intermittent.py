from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.intermittent import (
    CrostonForecastModel,
    CrostonSBAForecastModel,
    TSBForecastModel,
)


def _intermittent_frame(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(3):
        for d in range(60):
            value = float(rng.choice([0.0, rng.uniform(1, 5)], p=[0.7, 0.3]))
            rows.append({"series_id": f"s{s}", "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                         "demand": value})
    return pd.DataFrame(rows)


def test_croston_predicts_non_negative() -> None:
    train = _intermittent_frame()
    model = CrostonForecastModel(alpha=0.1)
    model.fit(train, [], [], 0)
    feat = pd.DataFrame({"series_id": ["s0", "s1", "s2"]})
    pred = model.predict(feat)
    assert (pred >= 0).all()
    assert len(pred) == 3


def test_croston_sba_smaller_than_classic() -> None:
    train = _intermittent_frame()
    classic = CrostonForecastModel(alpha=0.1)
    sba = CrostonSBAForecastModel(alpha=0.1)
    classic.fit(train, [], [], 0)
    sba.fit(train, [], [], 0)
    feat = pd.DataFrame({"series_id": ["s0", "s1", "s2"]})
    # SBA = (1 - alpha/2) * classic — strictly smaller for non-zero rates.
    classic_pred = classic.predict(feat)
    sba_pred = sba.predict(feat)
    for c, s in zip(classic_pred, sba_pred):
        if c > 0:
            assert s < c


def test_tsb_handles_all_zero_series() -> None:
    train = pd.DataFrame({
        "series_id": ["s0"] * 30,
        "date": pd.date_range("2024-01-01", periods=30),
        "demand": [0.0] * 30,
    })
    model = TSBForecastModel(alpha_demand=0.1, alpha_prob=0.1)
    model.fit(train, [], [], 0)
    pred = model.predict(pd.DataFrame({"series_id": ["s0"]}))
    assert pred.iloc[0] == 0.0
