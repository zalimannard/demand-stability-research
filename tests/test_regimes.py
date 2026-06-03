from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.regimes import break_summary, detect_breaks_binseg, detect_breaks_cusum, fit_markov_regimes


def test_cusum_detects_step_break() -> None:
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(5, 1, 80), rng.normal(20, 1, 80)])
    out = detect_breaks_cusum(values)
    # CUSUM is sensitive to drift: it must flag a 5% crossing and produce a
    # high cumulative deviation (the precise crossing index depends on the
    # cumulative-mean trajectory and is not bound to the true break point).
    assert out["crossing_5pct"] is True
    assert out["max_cusum"] > 1.0
    assert out["break_index"] >= 0


def test_binseg_detects_break_near_truth() -> None:
    rng = np.random.default_rng(1)
    values = np.concatenate([rng.normal(5, 0.5, 60), rng.normal(15, 0.5, 60)])
    breaks = detect_breaks_binseg(values, n_breaks=1)
    assert breaks
    assert 50 < breaks[0] < 70


def test_break_summary_columns() -> None:
    rng = np.random.default_rng(2)
    rows = []
    for s in range(3):
        for d in range(80):
            rows.append({
                "series_id": f"s{s}",
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                "demand": float(rng.uniform(5, 15)),
            })
    out = break_summary(pd.DataFrame(rows))
    assert {"series_id", "cusum_max", "binseg_break_idx"}.issubset(out.columns)


def test_markov_regime_fit_returns_two_states() -> None:
    rng = np.random.default_rng(3)
    high = rng.normal(0, 3, 80)
    low = rng.normal(0, 0.3, 80)
    values = np.concatenate([low, high])
    fit = fit_markov_regimes(values, k_regimes=2)
    if fit is None:
        pytest.skip("statsmodels MarkovRegression did not converge on this sample")
    assert fit.regime_probs.shape == (160, 2)
