from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.volatility import (
    assign_time_volatility_regime,
    metrics_by_time_regime,
    series_volatility_correlation,
)


def _build_data(seed: int = 0):
    rng = np.random.default_rng(seed)
    rows_in = []
    rows_pred = []
    for s in range(8):
        cv_target = (s + 1) / 4.0
        for d in range(120):
            actual = max(0.0, 10.0 + cv_target * rng.normal(0, 5))
            rows_in.append({
                "series_id": f"s{s}",
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                "demand": actual,
            })
        for d in range(120, 148):
            actual = max(0.0, 10.0 + cv_target * rng.normal(0, 5))
            pred = actual + rng.normal(0, 1 + cv_target)
            rows_pred.append({
                "series_id": f"s{s}",
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                "actual": actual,
                "prediction": max(0.0, pred),
                "model_name": "model_a",
            })
    return pd.DataFrame(rows_in), pd.DataFrame(rows_pred)


def test_volatility_correlation_returns_one_row_per_model() -> None:
    insample, preds = _build_data()
    out = series_volatility_correlation(preds, insample)
    assert len(out) == 1
    assert out.iloc[0]["spearman_rho"] >= -1.0


def test_assign_time_regime_labels_present() -> None:
    insample, _ = _build_data()
    regime = assign_time_volatility_regime(insample, window=14, quantile=0.6)
    labels = set(regime["time_regime"].dropna().unique())
    assert labels.issubset({"calm_window", "volatile_window"})


def test_metrics_by_time_regime() -> None:
    insample, preds = _build_data()
    regime = assign_time_volatility_regime(insample, window=14, quantile=0.6)
    summary = metrics_by_time_regime(preds, regime)
    assert {"model_name", "time_regime", "rmse", "mae", "n_obs"}.issubset(summary.columns)
