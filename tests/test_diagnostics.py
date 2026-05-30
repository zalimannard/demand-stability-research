from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.diagnostics import compute_residual_stats


def _make_predictions(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(4):
        for d in range(40):
            actual = float(rng.uniform(5, 25))
            pred = actual + rng.normal(0, 2)
            rows.append({
                "series_id": f"s{s}",
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                "actual": actual,
                "prediction": pred,
                "model_name": "model_a",
            })
            pred2 = actual + rng.normal(0, 5)
            rows.append({
                "series_id": f"s{s}",
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                "actual": actual,
                "prediction": pred2,
                "model_name": "model_b",
            })
    return pd.DataFrame(rows)


def test_residual_stats_columns() -> None:
    df = _make_predictions()
    stats = compute_residual_stats(df, lags=10)
    assert {"model_name", "ljung_box_pvalue", "het_pvalue", "jarque_bera_pvalue", "skewness"}.issubset(stats.columns)
    assert len(stats) == 2  # two models


def test_residual_stats_means_close_to_zero_for_unbiased_predictions() -> None:
    df = _make_predictions(seed=42)
    stats = compute_residual_stats(df)
    assert (stats["mean_residual"].abs() < 2.0).all()
