"""Intermittent-demand forecasting baselines.

* **Croston (1972)** — splits the series into non-zero magnitudes and the
  inter-arrival intervals between them, smoothing each separately.
* **SBA — Syntetos-Boylan Approximation (2005)** — bias-correction of
  Croston's estimator.
* **TSB (Teunter-Syntetos-Babai, 2011)** — replaces interval smoothing with
  an exponentially smoothed demand probability, recommended for very
  intermittent series.

All three produce a flat horizon forecast equal to the smoothed demand
rate. They store one forecast per series, used by lookup at predict time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base import ForecastModel


def _croston_classic(series: np.ndarray, alpha: float) -> float:
    nz = np.where(series > 0)[0]
    if nz.size == 0:
        return 0.0
    z = float(series[nz[0]])
    p = float(nz[0] + 1)
    last = nz[0]
    for idx in nz[1:]:
        interval = float(idx - last)
        magnitude = float(series[idx])
        z = alpha * magnitude + (1 - alpha) * z
        p = alpha * interval + (1 - alpha) * p
        last = idx
    return float(z / p) if p > 0 else 0.0


def _croston_sba(series: np.ndarray, alpha: float) -> float:
    rate = _croston_classic(series, alpha)
    return float((1 - alpha / 2) * rate)


def _croston_tsb(series: np.ndarray, alpha_d: float, alpha_p: float) -> float:
    if series.size == 0:
        return 0.0
    p = 1.0 if series[0] > 0 else 0.0
    z = float(series[0]) if series[0] > 0 else float(series[series > 0].mean()) if (series > 0).any() else 0.0
    for value in series[1:]:
        if value > 0:
            z = alpha_d * float(value) + (1 - alpha_d) * z
            p = alpha_p * 1.0 + (1 - alpha_p) * p
        else:
            p = alpha_p * 0.0 + (1 - alpha_p) * p
    return float(p * z)


class CrostonForecastModel(ForecastModel):
    """Classical Croston with single smoothing parameter alpha."""

    def __init__(self, alpha: float = 0.1):
        self.model_name = "croston"
        self.alpha = alpha
        self._rate_per_series: dict[str, float] = {}

    def fit(self, train_frame, feature_columns, categorical_columns, random_seed):
        self._rate_per_series.clear()
        for series_id, group in train_frame.groupby("series_id"):
            self._rate_per_series[series_id] = _croston_classic(
                group.sort_values("date")["demand"].to_numpy(dtype=float), self.alpha
            )

    def predict(self, feature_frame: pd.DataFrame) -> pd.Series:
        if "series_id" not in feature_frame.columns:
            raise RuntimeError("croston requires series_id in the feature frame")
        return pd.Series(
            [self._rate_per_series.get(s, 0.0) for s in feature_frame["series_id"]],
            index=feature_frame.index,
        ).clip(lower=0.0)


class CrostonSBAForecastModel(CrostonForecastModel):
    """Syntetos-Boylan bias-corrected Croston."""

    def __init__(self, alpha: float = 0.1):
        super().__init__(alpha=alpha)
        self.model_name = "croston_sba"

    def fit(self, train_frame, feature_columns, categorical_columns, random_seed):
        self._rate_per_series.clear()
        for series_id, group in train_frame.groupby("series_id"):
            self._rate_per_series[series_id] = _croston_sba(
                group.sort_values("date")["demand"].to_numpy(dtype=float), self.alpha
            )


class TSBForecastModel(ForecastModel):
    """Teunter-Syntetos-Babai with separate demand and probability smoothing."""

    def __init__(self, alpha_demand: float = 0.1, alpha_prob: float = 0.1):
        self.model_name = "tsb"
        self.alpha_demand = alpha_demand
        self.alpha_prob = alpha_prob
        self._rate_per_series: dict[str, float] = {}

    def fit(self, train_frame, feature_columns, categorical_columns, random_seed):
        self._rate_per_series.clear()
        for series_id, group in train_frame.groupby("series_id"):
            self._rate_per_series[series_id] = _croston_tsb(
                group.sort_values("date")["demand"].to_numpy(dtype=float),
                self.alpha_demand,
                self.alpha_prob,
            )

    def predict(self, feature_frame: pd.DataFrame) -> pd.Series:
        if "series_id" not in feature_frame.columns:
            raise RuntimeError("tsb requires series_id in the feature frame")
        return pd.Series(
            [self._rate_per_series.get(s, 0.0) for s in feature_frame["series_id"]],
            index=feature_frame.index,
        ).clip(lower=0.0)
