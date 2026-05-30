from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.hierarchy import (
    build_m5_hierarchy,
    hierarchical_reconciliation_report,
    reconcile_mint,
)


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    states = ["CA", "TX"]
    stores = ["s1", "s2"]
    for i, store in enumerate(stores):
        for date_ix in range(20):
            for sid_ix in range(2):
                series_id = f"{store}_item_{sid_ix}"
                rows.append({
                    "series_id": series_id,
                    "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=date_ix),
                    "demand": float(max(0.0, 5 + rng.normal(0, 1))),
                    "state_id": states[i % len(states)],
                    "store_id": store,
                })
    return pd.DataFrame(rows)


def test_hierarchy_summing_matrix_shape() -> None:
    h = build_m5_hierarchy(_frame())
    n_bottom = len(h.bottom_labels)
    # nodes = 1 (Total) + states + stores + bottom
    assert h.summing_matrix.shape[1] == n_bottom
    # Bottom rows sum to 1 each.
    bottom_block = h.summing_matrix[-n_bottom:]
    assert np.all(bottom_block.sum(axis=1) == 1)


def test_mint_reconciliation_preserves_bottom_sum() -> None:
    h = build_m5_hierarchy(_frame())
    n_bottom = len(h.bottom_labels)
    # Pretend base forecasts are uniformly 1.
    base = np.ones((h.summing_matrix.shape[0], 3))
    rec = reconcile_mint(base, h, weighting="ols")
    # The reconciled forecasts at the top level (Total row) should equal the
    # sum of reconciled bottom forecasts.
    bottom_sum = rec[-n_bottom:].sum(axis=0)
    np.testing.assert_allclose(rec[0], bottom_sum, rtol=1e-6)


def test_hierarchy_report_runs_end_to_end() -> None:
    frame = _frame()
    rng = np.random.default_rng(1)
    test_dates = pd.date_range("2024-01-15", periods=5)
    rows = []
    for sid in frame["series_id"].drop_duplicates():
        for d in test_dates:
            actual = float(rng.uniform(3, 7))
            rows.append({"series_id": sid, "date": d, "actual": actual,
                         "prediction": actual + rng.normal(0, 0.5),
                         "model_name": "modelA"})
    predictions = pd.DataFrame(rows)
    out = hierarchical_reconciliation_report(frame, predictions, weighting="ols")
    assert {"model_name", "rmse_unreconciled", "rmse_reconciled", "delta_rmse"}.issubset(out.columns)
