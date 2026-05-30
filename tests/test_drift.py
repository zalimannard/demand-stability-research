from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.drift import drift_report, ks_drift, population_stability_index


def test_psi_zero_for_identical_distributions() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 1000)
    psi = population_stability_index(a, a)
    assert psi < 0.05


def test_psi_high_for_shifted_distribution() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 1000)
    b = rng.normal(2, 1, 1000)
    psi = population_stability_index(a, b)
    assert psi > 0.5


def test_ks_detects_shift() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 500)
    b = rng.normal(1.5, 1, 500)
    stat, p = ks_drift(a, b)
    assert p < 0.05


def test_drift_report_columns() -> None:
    rng = np.random.default_rng(2)
    train = pd.DataFrame({"feat_a": rng.normal(0, 1, 200), "feat_b": rng.uniform(0, 1, 200)})
    test = pd.DataFrame({"feat_a": rng.normal(2, 1, 200), "feat_b": rng.uniform(0, 1, 200)})
    out = drift_report(train, test)
    assert {"feature", "psi", "ks_stat", "severity"}.issubset(out.columns)
    # The shifted feature must be flagged at least "moderate".
    feat_a = out[out["feature"] == "feat_a"].iloc[0]
    assert feat_a["severity"] in {"moderate", "significant"}
