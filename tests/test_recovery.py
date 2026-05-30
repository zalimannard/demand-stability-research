from __future__ import annotations

import numpy as np
import pandas as pd

from src.stability.recovery import half_life_to_recovery, per_step_rmse


def _predictions(seed: int = 0, scale: float = 1.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(4):
        for d in range(28):
            actual = float(rng.uniform(5, 15))
            rows.append({
                "series_id": f"s{s}",
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                "actual": actual,
                "prediction": actual + rng.normal(0, scale),
                "model_name": "modelA",
            })
    return pd.DataFrame(rows)


def test_per_step_rmse_columns() -> None:
    df = per_step_rmse(_predictions())
    assert {"model_name", "step", "rmse", "n_obs"}.issubset(df.columns)


def test_half_life_finds_recovery_when_baseline_lower() -> None:
    base = per_step_rmse(_predictions(seed=0, scale=1.0))
    shocked = per_step_rmse(_predictions(seed=1, scale=2.0))
    out = half_life_to_recovery(shocked, base)
    assert {"model_name", "baseline_rmse", "recovered_step"}.issubset(out.columns)


def test_per_step_rmse_groups_by_split_id() -> None:
    """Regression: steps must reset per fold, so the max step equals the
    horizon length (27), not the chained 2*28-1 = 55."""
    rows = []
    for split in range(2):
        for d in range(28):
            rows.append({
                "series_id": "s0", "split_id": split,
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=split * 28 + d),
                "actual": 1.0, "prediction": 1.0, "model_name": "m",
            })
    df = per_step_rmse(pd.DataFrame(rows))
    assert int(df["step"].max()) == 27


def test_half_life_sustained_recovery() -> None:
    # Error elevated for the first 3 steps then back to baseline → recovered at 3.
    baseline = pd.DataFrame({"model_name": ["m"] * 6, "step": range(6), "rmse": [10.0] * 6})
    shocked = pd.DataFrame({"model_name": ["m"] * 6, "step": range(6),
                            "rmse": [20.0, 18.0, 15.0, 10.0, 10.0, 10.0]})
    out = half_life_to_recovery(shocked, baseline, tolerance=0.10)
    assert int(out.iloc[0]["recovered_step"]) == 3
    assert not bool(out.iloc[0]["still_recovering"])


def test_half_life_per_step_comparison_ignores_baseline_noise() -> None:
    """Regression: compare per-step (not vs the scalar mean baseline), so post-
    shock steps that match a noisy baseline are NOT counted as 'not recovered'."""
    steps = list(range(8))
    base_rmse = [10.0, 14.0, 9.0, 13.0, 8.0, 15.0, 7.0, 12.0]  # noisy baseline
    baseline = pd.DataFrame({"model_name": ["m"] * 8, "step": steps, "rmse": base_rmse})
    # Steps 0-2 elevated by the shock; from step 3 the shocked curve == baseline.
    shocked = pd.DataFrame({"model_name": ["m"] * 8, "step": steps,
                            "rmse": [30.0, 25.0, 18.0] + base_rmse[3:]})
    out = half_life_to_recovery(shocked, baseline, tolerance=0.10)
    # Per-step: only steps 0-2 exceed baseline*1.1 → recovered at 3 (a mean
    # threshold would wrongly flag the noisy steps 3 & 5 and report 6).
    assert int(out.iloc[0]["recovered_step"]) == 3
    assert not bool(out.iloc[0]["still_recovering"])


def test_half_life_nan_baseline_when_model_missing() -> None:
    """Regression: a model absent from the baseline curve must not be reported
    as 'recovered immediately' — recovered_step is NaN, still_recovering True."""
    import math
    baseline = pd.DataFrame({"model_name": ["other"] * 3, "step": [0, 1, 2], "rmse": [10.0, 10.0, 10.0]})
    shocked = pd.DataFrame({"model_name": ["m"] * 3, "step": [0, 1, 2], "rmse": [20.0, 15.0, 11.0]})
    out = half_life_to_recovery(shocked, baseline)
    row = out[out["model_name"] == "m"].iloc[0]
    assert math.isnan(row["recovered_step"])
    assert bool(row["still_recovering"])
