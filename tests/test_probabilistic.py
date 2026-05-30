from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.probabilistic import (
    crps_quantile,
    crps_sample,
    evaluate_conformal_intervals,
    pit_values,
    split_conformal_intervals,
)


def test_split_conformal_covers_target_rate() -> None:
    rng = np.random.default_rng(0)
    cal_residuals = rng.normal(0, 1, size=200)
    point = rng.normal(0, 1, size=300)
    actual = point + rng.normal(0, 1, size=300)
    lower, upper = split_conformal_intervals(cal_residuals, point, alpha=0.1)
    metrics = evaluate_conformal_intervals(actual, lower, upper, alpha=0.1)
    # Empirical coverage should be close to 0.9 — generous tolerance.
    assert metrics["empirical_coverage"] > 0.7
    assert metrics["mean_width"] > 0


def test_crps_quantile_smaller_for_better_forecast() -> None:
    rng = np.random.default_rng(0)
    actual = rng.normal(0, 1, size=200)
    levels = [0.1, 0.25, 0.5, 0.75, 0.9]
    good = {q: np.full_like(actual, np.quantile(actual, q)) for q in levels}
    bad = {q: np.full_like(actual, 5.0) for q in levels}
    assert crps_quantile(actual, good) < crps_quantile(actual, bad)


def test_crps_sample_zero_for_perfect_match() -> None:
    actual = np.array([1.0, 2.0, 3.0])
    samples = np.tile(actual, (50, 1))
    assert crps_sample(actual, samples) == pytest.approx(0.0, abs=1e-6)


def test_pit_uniform_for_well_calibrated() -> None:
    rng = np.random.default_rng(42)
    actual = rng.normal(0, 1, size=500)
    levels = np.linspace(0.05, 0.95, 19)
    quantiles = {float(q): np.full_like(actual, np.quantile(actual, q)) for q in levels}
    pit = pit_values(actual, quantiles)
    # Uniform mean ≈ 0.5
    assert 0.3 < float(pit.mean()) < 0.7
