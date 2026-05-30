from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base import ForecastModel


class SeasonalNaiveModel(ForecastModel):
    """Seasonal naive baseline that reuses the seasonal lag feature."""

    def __init__(self, seasonal_lag: int):
        self.model_name = "seasonal_naive"
        self.seasonal_lag = seasonal_lag

    def fit(
        self,
        train_frame: pd.DataFrame,
        feature_columns: list[str],
        categorical_columns: list[str],
        random_seed: int,
    ) -> None:
        return None

    def predict(self, feature_frame: pd.DataFrame) -> pd.Series:
        prediction = feature_frame[f"lag_{self.seasonal_lag}"].fillna(feature_frame["lag_1"]).fillna(0.0)
        return prediction.clip(lower=0.0)


class NaiveDriftModel(ForecastModel):
    """Random walk with drift: y_hat_{t+h} = y_t + h * slope, where ``slope`` is
    the average per-step change over the last ``lookback`` training days.

    The horizon multiplier ``h`` is realised through the backtester's recursive
    loop: each step consumes the previous step's prediction via ``lag_1`` and
    adds ``slope`` again, so the forecast genuinely drifts across the horizon
    instead of repeating a flat one-step value. Trivial baseline whose RMSE
    often beats simple ML on highly intermittent or short-history series;
    including it sets a meaningful floor for the "is ML actually helping?"
    question.
    """

    def __init__(self, lookback: int = 28):
        self.model_name = "naive_drift"
        self.lookback = lookback
        self._drift_per_series: dict[str, tuple[float, float]] = {}

    def fit(self, train_frame, feature_columns, categorical_columns, random_seed):
        self._drift_per_series.clear()
        for series_id, group in train_frame.groupby("series_id"):
            values = group.sort_values("date")["demand"].to_numpy(dtype=float)
            if len(values) < 2:
                self._drift_per_series[series_id] = (float(values.mean()) if values.size else 0.0, 0.0)
                continue
            window = values[-self.lookback:] if len(values) > self.lookback else values
            slope = float((window[-1] - window[0]) / max(1, len(window) - 1))
            self._drift_per_series[series_id] = (float(values[-1]), slope)

    def predict(self, feature_frame: pd.DataFrame) -> pd.Series:
        if "series_id" not in feature_frame.columns:
            raise RuntimeError("naive_drift requires series_id in the feature frame")
        slopes = feature_frame["series_id"].map(
            lambda sid: self._drift_per_series.get(sid, (0.0, 0.0))[1]
        ).to_numpy(dtype=float)
        last_values = feature_frame["series_id"].map(
            lambda sid: self._drift_per_series.get(sid, (0.0, 0.0))[0]
        ).to_numpy(dtype=float)
        # ``lag_1`` carries the most recent (recursively updated) demand, so the
        # drift compounds step-by-step over the horizon. Fall back to the stored
        # last training value when the lag is unavailable (first step / no feature).
        if "lag_1" in feature_frame.columns:
            base = pd.to_numeric(feature_frame["lag_1"], errors="coerce").to_numpy(dtype=float)
            base = np.where(np.isnan(base), last_values, base)
        else:
            base = last_values
        return pd.Series(base + slopes, index=feature_frame.index).clip(lower=0.0)

