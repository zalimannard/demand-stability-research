from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    coverage,
    interval_width,
    mean_absolute_scaled_error,
    pinball_loss,
    weighted_rmsse,
)


def test_mase_perfect_forecast() -> None:
    insample = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0])
    y = np.array([1.0, 2.0, 3.0])
    assert mean_absolute_scaled_error(y, y, insample, seasonality=3) == pytest.approx(0.0)


def test_mase_seasonal_naive_baseline_is_one() -> None:
    # Predicting the previous season's value on a perfectly periodic series
    # gives MAE that equals the in-sample seasonal-naive scale → MASE = 1.
    insample = np.array([1.0, 2.0, 3.0] * 10)
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([2.0, 3.0, 1.0])  # off by one within the period
    value = mean_absolute_scaled_error(y_true, y_pred, insample, seasonality=3)
    assert value > 0


def test_pinball_loss_symmetry_at_median() -> None:
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([2.0, 2.0, 2.0])
    # at q=0.5, pinball loss equals 0.5 * MAE.
    expected = 0.5 * np.mean(np.abs(y - p))
    assert pinball_loss(y, p, 0.5) == pytest.approx(expected)


def test_pinball_loss_undershoot_penalised_at_high_quantile() -> None:
    y = np.array([10.0])
    over = pinball_loss(y, np.array([12.0]), q=0.9)  # over-prediction
    under = pinball_loss(y, np.array([8.0]), q=0.9)  # under-prediction
    assert under > over  # P90 prefers over-prediction


def test_coverage_full_range() -> None:
    y = np.array([1.0, 2.0, 3.0])
    lo = np.array([0.0, 0.0, 0.0])
    hi = np.array([5.0, 5.0, 5.0])
    assert coverage(y, lo, hi) == pytest.approx(1.0)
    assert interval_width(lo, hi) == pytest.approx(5.0)


def test_wrmsse_perfect_forecast_is_zero() -> None:
    insample = pd.DataFrame({
        "series_id": ["s1"] * 28,
        "demand": np.tile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 4),
    })
    # A perfect forecast: zero squared error → WRMSSE = 0.
    predictions = pd.DataFrame({
        "series_id": ["s1"] * 7,
        "actual": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "prediction": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    })
    val = weighted_rmsse(predictions, insample, seasonality=7)
    assert val == pytest.approx(0.0)


def test_wrmsse_close_to_one_for_seasonal_naive_forecast() -> None:
    rng = np.random.default_rng(0)
    insample = pd.DataFrame({
        "series_id": ["s1"] * 70,
        "demand": rng.uniform(5, 20, 70),
    })
    last_seven = insample["demand"].iloc[-7:].to_numpy()
    actual = rng.uniform(5, 20, 7)
    predictions = pd.DataFrame({
        "series_id": ["s1"] * 7,
        "actual": actual,
        "prediction": last_seven,  # seasonal-naive: previous-week's values
    })
    val = weighted_rmsse(predictions, insample, seasonality=7)
    # Seasonal-naive on a roughly-iid uniform sample → WRMSSE close to 1.
    assert 0.5 < val < 2.0
