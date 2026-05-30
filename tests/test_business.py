from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.business import (
    InventoryCostParams,
    asymmetric_cost,
    cost_summary,
    price_elasticity,
    promo_uplift,
    residual_anomalies,
    cold_start_priors,
)


def test_asymmetric_cost_distinguishes_overstock_understock() -> None:
    actual = np.array([10.0, 10.0])
    over = asymmetric_cost(actual, np.array([15.0, 15.0]),
                           InventoryCostParams(overstock=1.0, understock=4.0))
    under = asymmetric_cost(actual, np.array([5.0, 5.0]),
                            InventoryCostParams(overstock=1.0, understock=4.0))
    # 5 units under-prediction at cost 4 → 20; 5 units over-prediction at cost 1 → 5
    assert under["mean_total_cost"] > over["mean_total_cost"]


def test_cost_summary_orders_by_total_cost() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for model_name, scale in [("good", 1.0), ("bad", 5.0)]:
        for s in range(4):
            for d in range(20):
                actual = float(rng.uniform(5, 15))
                rows.append({
                    "series_id": f"s{s}",
                    "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                    "actual": actual,
                    "prediction": actual + rng.normal(0, scale),
                    "model_name": model_name,
                })
    df = pd.DataFrame(rows)
    out = cost_summary(df)
    assert out.iloc[0]["model_name"] == "good"


def test_promo_uplift_basic() -> None:
    rows = []
    for d in range(60):
        is_promo = d % 10 == 0
        rows.append({
            "series_id": "a",
            "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
            "demand": 20.0 if is_promo else 10.0,
            "event_type_1": "Promotion" if is_promo else "None",
        })
    df = pd.DataFrame(rows)
    uplift = promo_uplift(df)
    assert not uplift.empty
    assert uplift.iloc[0]["uplift_ratio"] > 1.5


def test_price_elasticity_negative_slope() -> None:
    rng = np.random.default_rng(0)
    n = 60
    price = np.linspace(1.0, 10.0, n)
    demand = 100 / price + rng.normal(0, 0.5, n)
    df = pd.DataFrame({
        "series_id": ["a"] * n,
        "date": pd.date_range("2024-01-01", periods=n),
        "sell_price": price,
        "demand": np.clip(demand, 0.1, None),
    })
    out = price_elasticity(df)
    assert not out.empty
    assert out.iloc[0]["elasticity"] < 0


def test_residual_anomalies_returns_subset() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for s in range(2):
        for d in range(60):
            actual = float(rng.uniform(5, 15))
            pred = actual + rng.normal(0, 1.0)
            rows.append({
                "series_id": f"s{s}",
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                "actual": actual,
                "prediction": pred,
                "model_name": "modelA",
            })
    df = pd.DataFrame(rows)
    out = residual_anomalies(df, contamination=0.1)
    assert len(out) <= len(df)


def test_cold_start_priors() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for s in range(6):
        for d in range(20):
            rows.append({
                "series_id": f"s{s}",
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                "demand": float(rng.uniform(5, 15)),
                "dept_id": f"d{s % 2}",
                "store_id": f"st{s % 3}",
            })
    df = pd.DataFrame(rows)
    out = cold_start_priors(df, levels=("dept_id", "store_id"))
    assert {"level", "value", "prior_mean"}.issubset(out.columns)
