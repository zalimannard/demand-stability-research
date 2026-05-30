from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(slots=True)
class SyntheticDatasetConfig:
    n_series: int
    n_days: int
    seed: int


def generate_synthetic_dataset(config: SyntheticDatasetConfig) -> pd.DataFrame:
    """Generate a compact volatile demand dataset for smoke tests and fallback runs."""
    rng = np.random.default_rng(config.seed)
    dates = pd.date_range("2021-01-01", periods=config.n_days, freq="D")
    rows: list[dict[str, object]] = []
    states = ["CA", "TX", "WI"]
    categories = ["FOODS", "HOBBIES", "HOUSEHOLD"]

    for idx in range(config.n_series):
        state_id = states[idx % len(states)]
        store_id = f"{state_id}_{idx % 3}"
        cat_id = categories[idx % len(categories)]
        dept_id = f"{cat_id}_{idx % 4}"
        item_id = f"ITEM_{idx:03d}"
        series_id = f"{store_id}_{item_id}"
        base_level = rng.uniform(8.0, 35.0)
        weekly_amp = rng.uniform(1.5, 6.0)
        trend = rng.uniform(-0.02, 0.05)
        volatility = rng.uniform(0.5, 4.0)
        intermittent_prob = rng.uniform(0.02, 0.25)
        price_base = rng.uniform(1.0, 15.0)

        for step, date in enumerate(dates):
            is_promo = int(rng.random() < 0.08)
            event_name = "Promo" if is_promo else "None"
            day_of_week = date.dayofweek
            seasonal = weekly_amp * (1.0 + np.sin(2 * np.pi * day_of_week / 7))
            market_shock = rng.normal(0.0, volatility)
            noisy_trend = base_level + trend * step + seasonal + market_shock
            demand = max(noisy_trend + is_promo * rng.uniform(2.0, 8.0), 0.0)
            if rng.random() < intermittent_prob:
                demand = 0.0
            sell_price = max(price_base + rng.normal(0.0, 0.4) - is_promo * 0.3, 0.5)
            rows.append(
                {
                    "series_id": series_id,
                    "date": date,
                    "demand": float(np.round(demand, 3)),
                    "item_id": item_id,
                    "dept_id": dept_id,
                    "cat_id": cat_id,
                    "store_id": store_id,
                    "state_id": state_id,
                    "sell_price": float(np.round(sell_price, 3)),
                    "event_name_1": event_name,
                    "event_type_1": "Promotion" if is_promo else "None",
                    "snap_CA": int(state_id == "CA" and day_of_week in (4, 5)),
                    "snap_TX": int(state_id == "TX" and day_of_week in (2, 3)),
                    "snap_WI": int(state_id == "WI" and day_of_week in (1, 6)),
                }
            )

    return pd.DataFrame(rows).sort_values(["series_id", "date"]).reset_index(drop=True)

