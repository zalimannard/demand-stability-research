from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.significance import (
    bootstrap_metric_ci,
    diebold_mariano_pairwise,
    friedman_nemenyi,
    wilcoxon_pairwise,
)


def _make_predictions(seed: int = 0, n_series: int = 8, n_days: int = 28) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for series_idx in range(n_series):
        base_dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
        actuals = rng.uniform(5, 30, n_days)
        for model_name, noise in [("good", 1.5), ("medium", 3.0), ("bad", 6.0)]:
            preds = actuals + rng.normal(0, noise, n_days)
            for d, a, p in zip(base_dates, actuals, preds):
                rows.append({
                    "series_id": f"s{series_idx}",
                    "date": d,
                    "actual": float(a),
                    "prediction": float(p),
                    "model_name": model_name,
                })
    return pd.DataFrame(rows)


def test_dm_pairwise_returns_pairs() -> None:
    df = _make_predictions(seed=1)
    result = diebold_mariano_pairwise(df)
    # 3 models -> C(3,2) = 3 pairs
    assert len(result) == 3
    assert set(result.columns) >= {"model_a", "model_b", "dm_stat", "p_value", "winner"}


def test_dm_winner_matches_lower_loss() -> None:
    df = _make_predictions(seed=2)
    result = diebold_mariano_pairwise(df)
    # combinations() emits pairs in sorted order; "bad" < "good" alphabetically.
    pair = result[((result["model_a"] == "good") & (result["model_b"] == "bad"))
                  | ((result["model_a"] == "bad") & (result["model_b"] == "good"))]
    assert not pair.empty
    assert pair.iloc[0]["winner"] in {"good", "tie"}


def test_wilcoxon_returns_pairs() -> None:
    df = _make_predictions(seed=3)
    result = wilcoxon_pairwise(df)
    assert len(result) == 3
    assert (result["n_series"] >= 6).all()


def test_friedman_nemenyi_summary() -> None:
    df = _make_predictions(seed=4)
    out = friedman_nemenyi(df, metric="rmse")
    assert isinstance(out["mean_ranks"], pd.DataFrame)
    assert out["critical_distance"] > 0
    # Best model should have the smallest mean rank.
    best = out["mean_ranks"].iloc[0]["model_name"]
    assert best in {"good", "medium"}


def test_bootstrap_ci_shape_and_order() -> None:
    df = _make_predictions(seed=5)
    result = bootstrap_metric_ci(df, metric="rmse", n_boot=200, random_seed=42)
    assert len(result) == 3
    assert (result["ci_lower"] <= result["point_estimate"]).all()
    assert (result["point_estimate"] <= result["ci_upper"]).all()
