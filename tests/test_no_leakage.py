"""Anti-leakage audit: every feature for forecast date t depends only on data
strictly before t.

This is the single most consequential test — if it ever fails, the whole
backtest is invalid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.builder import FeatureBuilder


CONFIG = {
    "features": {
        "target_col": "demand",
        "date_col": "date",
        "series_id_col": "series_id",
        "static_cols": [],
        "lag_days": [1, 7, 14],
        "rolling_windows": [7, 14],
        "calendar_features": ["day_of_week", "month"],
        "fourier_periods": [],
        "fourier_orders": 0,
        "use_price_features": True,
        "use_event_features": True,
        "use_volatility_features": True,
        "use_zero_demand_features": True,
        "use_cross_series_features": False,
        "use_time_since_event": False,
    }
}


def _frame(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in ("a", "b"):
        for d in range(60):
            rows.append({
                "series_id": s,
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                "demand": float(max(0.0, 10 + rng.normal(0, 3))),
                "sell_price": 1.0 + 0.1 * d,
                "event_name_1": "None",
                "event_type_1": "None",
                "snap_CA": 0, "snap_TX": 0, "snap_WI": 0,
            })
    return pd.DataFrame(rows)


def test_recursive_feature_row_depends_only_on_history() -> None:
    """The realized demand at the forecast date must NOT leak into its features."""
    builder = FeatureBuilder(CONFIG)
    base = _frame(seed=0)
    history = base[base["series_id"] == "a"].sort_values("date")["demand"].tolist()
    context = {
        "series_id": "a", "sell_price": 2.0, "event_name_1": "None",
        "event_type_1": "None", "snap_CA": 0, "snap_TX": 0, "snap_WI": 0,
    }
    forecast_date = pd.Timestamp("2024-03-15")
    row_before = builder.make_future_feature_row(history, context, forecast_date)

    # The backtester spreads the *full* exog row — including the realized future
    # ``demand`` — into ``series_context``. A leaking implementation would fold
    # that future value into a feature. Poison it and assert every feature is
    # byte-for-byte unchanged (the raw ``demand`` passthrough is dropped before
    # ``predict`` by the backtester's reindex on feature_columns).
    leaky_context = dict(context, demand=1e6)
    row_with_future_demand = builder.make_future_feature_row(history, leaky_context, forecast_date)
    for key in (k for k in row_before if k != "demand"):
        assert row_before[key] == row_with_future_demand[key], f"feature {key} leaked future demand"

    # Sanity: poisoning the LAST OBSERVED value must change lag_1 — proves the
    # lag wiring actually references history (would catch a future-referencing bug).
    history_poisoned = list(history)
    history_poisoned[-1] = 1e6
    row_poisoned = builder.make_future_feature_row(history_poisoned, context, forecast_date)
    assert row_poisoned["lag_1"] != row_before["lag_1"]


def test_lag_columns_have_no_future_leak_in_training_frame() -> None:
    """For every (series, date) row, the lag-k feature must equal demand at
    (series, date - k) — never date + k or date itself."""
    builder = FeatureBuilder(CONFIG)
    base = _frame(seed=42)
    artifacts = builder.prepare_training_frame(base)
    df = artifacts.train_frame
    # Pick a single series and verify lag_1, lag_7.
    sub = df[df["series_id"] == "a"].sort_values("date").reset_index(drop=True)
    for idx in range(7, len(sub)):
        # lag_1 must equal demand 1 step earlier in the source frame, not the post-shift df.
        source = base[base["series_id"] == "a"].sort_values("date").reset_index(drop=True)
        # Find the source row for sub.iloc[idx]
        target_date = sub["date"].iloc[idx]
        source_idx = source.index[source["date"] == target_date].tolist()[0]
        if source_idx >= 1:
            assert abs(sub["lag_1"].iloc[idx] - source["demand"].iloc[source_idx - 1]) < 1e-6
        if source_idx >= 7:
            assert abs(sub["lag_7"].iloc[idx] - source["demand"].iloc[source_idx - 7]) < 1e-6
