from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    evaluate_predictions,
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
    symmetric_mean_absolute_percentage_error,
)


def test_mae_perfect_prediction() -> None:
    y = np.array([1.0, 2.0, 3.0])
    assert mean_absolute_error(y, y) == pytest.approx(0.0)


def test_rmse_perfect_prediction() -> None:
    y = np.array([1.0, 2.0, 3.0])
    assert root_mean_squared_error(y, y) == pytest.approx(0.0)


def test_mape_zero_actual() -> None:
    # Zero actuals must not raise; denominator is replaced with 1.0
    result = mean_absolute_percentage_error(np.array([0.0, 1.0]), np.array([1.0, 1.0]))
    assert np.isfinite(result)


def test_smape_symmetry() -> None:
    y_true = np.array([3.0])
    y_pred = np.array([1.0])
    assert symmetric_mean_absolute_percentage_error(y_true, y_pred) == pytest.approx(
        symmetric_mean_absolute_percentage_error(y_pred, y_true)
    )


def test_evaluate_predictions_all_metrics() -> None:
    frame = pd.DataFrame({"actual": [1.0, 2.0, 3.0], "prediction": [1.5, 2.5, 3.5]})
    result = evaluate_predictions(frame)
    assert set(result.keys()) == {"mae", "rmse", "mape", "smape"}
    assert result["mae"] == pytest.approx(0.5)
    assert result["rmse"] == pytest.approx(0.5)
