from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.stability.shocks import (
    ShockSpec,
    apply_level_shift,
    apply_promo_spike,
    apply_shock,
    apply_supply_shock,
    apply_trend_break,
    apply_variance_shift,
)


def _frame(n_series: int = 3, n_days: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for s in range(n_series):
        for d in range(n_days):
            rows.append({
                "series_id": f"s{s}",
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                "demand": 10.0 + rng.normal(0, 1),
            })
    return pd.DataFrame(rows)


def test_level_shift_increases_mean_in_window() -> None:
    df = _frame()
    out = apply_level_shift(df, ShockSpec(kind="level_shift", magnitude=0.5,
                                          start_fraction=0.5, duration_fraction=0.3))
    sub = out[out["series_id"] == "s0"].reset_index(drop=True)
    pre = sub.iloc[:30]["demand"].mean()
    shocked = sub.iloc[30:48]["demand"].mean()
    assert shocked > pre


def test_supply_shock_zeros_window() -> None:
    df = _frame()
    out = apply_supply_shock(df, ShockSpec(kind="supply_shock", magnitude=0.5,
                                           start_fraction=0.4, duration_fraction=0.2))
    sub = out[out["series_id"] == "s0"].reset_index(drop=True)
    # Some part of the window should be zero.
    assert (sub.iloc[24:30]["demand"] == 0.0).any()


def test_variance_shift_widens_window() -> None:
    df = _frame(n_days=120)
    out = apply_variance_shift(df, ShockSpec(kind="variance_shift", magnitude=2.0,
                                              start_fraction=0.5, duration_fraction=0.3,
                                              seed=1))
    sub = out[out["series_id"] == "s0"].reset_index(drop=True)
    pre = sub.iloc[:60]["demand"].std()
    shocked = sub.iloc[60:96]["demand"].std()
    assert shocked > pre


def test_promo_spike_creates_spike() -> None:
    df = _frame()
    out = apply_promo_spike(df, ShockSpec(kind="promo_spike", magnitude=1.0,
                                           start_fraction=0.5, duration_fraction=0.3, seed=2))
    sub = out[out["series_id"] == "s0"]
    assert sub["demand"].max() > df[df["series_id"] == "s0"]["demand"].max()


def test_trend_break_changes_slope() -> None:
    df = _frame()
    out = apply_trend_break(df, ShockSpec(kind="trend_break", magnitude=0.3, start_fraction=0.5))
    sub = out[out["series_id"] == "s0"].reset_index(drop=True)
    # second half should drift upwards on average
    assert sub.iloc[30:]["demand"].mean() > sub.iloc[:30]["demand"].mean()


def test_apply_shock_dispatch() -> None:
    df = _frame()
    out = apply_shock(df, ShockSpec(kind="level_shift", magnitude=0.2))
    assert len(out) == len(df)


def test_apply_shock_unknown_kind() -> None:
    df = _frame()
    with pytest.raises(ValueError):
        apply_shock(df, ShockSpec(kind="not_a_shock"))


def test_level_shift_window_is_exclusive_of_end() -> None:
    """Regression: the shock window must be [start, end) — the day at ``end``
    is outside the window and must stay untouched (off-by-one guard)."""
    df = _frame(n_days=60)
    spec = ShockSpec(kind="level_shift", magnitude=0.5, start_fraction=0.5, duration_fraction=0.2)
    out = apply_level_shift(df, spec)
    orig = df[df["series_id"] == "s0"].sort_values("date").reset_index(drop=True)
    sh = out[out["series_id"] == "s0"].sort_values("date").reset_index(drop=True)
    # n=60 → start=30, end=min(60, 30+ceil(12))=42; window = indices 30..41.
    assert sh.loc[41, "demand"] != pytest.approx(orig.loc[41, "demand"])  # last in-window day shocked
    assert sh.loc[42, "demand"] == pytest.approx(orig.loc[42, "demand"])  # end day untouched


def test_shocks_handle_integer_demand() -> None:
    """Regression: aggregated M5 demand is int64; fractional shocks must not
    raise a pandas LossySetitemError and must yield float demand."""
    df = _frame(n_days=60)
    df["demand"] = df["demand"].round().astype("int64")
    for kind in ("level_shift", "variance_shift", "promo_spike", "supply_shock", "trend_break"):
        out = apply_shock(df, ShockSpec(kind=kind, magnitude=0.4, start_fraction=0.5,
                                        duration_fraction=0.3, seed=1))
        assert len(out) == len(df)
        assert out["demand"].dtype.kind == "f"


def test_apply_shock_to_window_only_touches_window() -> None:
    from src.stability.shocks import apply_shock_to_window
    df = _frame(n_days=60)
    window_dates = sorted(df["date"].unique())[-10:]
    spec = ShockSpec(kind="level_shift", magnitude=0.5, duration_fraction=0.5)
    out = apply_shock_to_window(df, spec, window_dates)
    outside = out[~out["date"].isin(window_dates)].sort_values(["series_id", "date"]).reset_index(drop=True)
    base_outside = df[~df["date"].isin(window_dates)].sort_values(["series_id", "date"]).reset_index(drop=True)
    assert np.allclose(outside["demand"].to_numpy(), base_outside["demand"].to_numpy())
    # Shocked first half of the window lifts total window demand.
    assert out[out["date"].isin(window_dates)]["demand"].sum() > df[df["date"].isin(window_dates)]["demand"].sum()
