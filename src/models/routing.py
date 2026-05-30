"""Intermittency-aware and segment-aware routing wrappers.

Two ideas:

1. **IntermittentRouter** — at fit time, classify each series into
   "intermittent" (zero ratio above threshold) vs "smooth"; train an
   intermittent specialist (TSB) on the former and a general ML model on the
   latter. At predict time, route each series to its specialist. Faithful to
   the Syntetos-Boylan-Croston taxonomy: smooth / intermittent / lumpy /
   erratic.
2. **SegmentRouter** — same idea but split by demand-volatility segments
   (calm / volatile from :class:`StabilityAnalyzer.assign_segments`).

Both wrappers implement the standard :class:`ForecastModel` protocol so they
plug straight into the factory and the backtester.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.models.base import ForecastModel

LOGGER = logging.getLogger(__name__)


def classify_intermittent(history: np.ndarray, zero_threshold: float = 0.3,
                          adi_threshold: float = 1.32, cv2_threshold: float = 0.49) -> str:
    """Syntetos-Boylan classification: smooth / intermittent / erratic / lumpy.

    ADI = average inter-demand interval. CV² = squared coefficient of variation
    of non-zero magnitudes. Default thresholds follow the SBC paper.
    """
    history = np.asarray(history, dtype=float)
    if history.size == 0:
        return "smooth"
    nonzero_mask = history > 0
    nonzero = history[nonzero_mask]
    if nonzero.size < 2:
        return "intermittent"
    indices = np.where(nonzero_mask)[0]
    intervals = np.diff(indices)
    adi = float(intervals.mean()) if intervals.size else 1.0
    mean_nz = float(nonzero.mean())
    cv2 = float((nonzero.std(ddof=1) / mean_nz) ** 2) if mean_nz > 0 else 0.0
    if adi < adi_threshold and cv2 < cv2_threshold:
        return "smooth"
    if adi >= adi_threshold and cv2 < cv2_threshold:
        return "intermittent"
    if adi < adi_threshold and cv2 >= cv2_threshold:
        return "erratic"
    return "lumpy"


class IntermittentRouter(ForecastModel):
    """Routes each series to either a smooth-demand model or an intermittent specialist."""

    def __init__(self, smooth: ForecastModel, intermittent: ForecastModel,
                 zero_threshold: float = 0.3):
        self.model_name = "router_intermittent"
        self.smooth = smooth
        self.intermittent = intermittent
        self.zero_threshold = zero_threshold
        self.routing: dict[str, str] = {}

    def fit(self, train_frame, feature_columns, categorical_columns, random_seed):
        self.routing.clear()
        for sid, group in train_frame.groupby("series_id"):
            history = group.sort_values("date")["demand"].to_numpy(dtype=float)
            zero_ratio = float(np.mean(history == 0))
            label = classify_intermittent(history)
            self.routing[sid] = "intermittent" if (zero_ratio >= self.zero_threshold or label in {"intermittent", "lumpy"}) else "smooth"
        # Both models train on the full frame — they're distinct learners.
        self.smooth.fit(train_frame, feature_columns, categorical_columns, random_seed)
        self.intermittent.fit(train_frame, feature_columns, categorical_columns, random_seed)

    def predict(self, feature_frame: pd.DataFrame) -> pd.Series:
        if "series_id" not in feature_frame.columns:
            raise RuntimeError("IntermittentRouter requires series_id in the feature frame")
        smooth_pred = self.smooth.predict(feature_frame)
        try:
            intermittent_pred = self.intermittent.predict(feature_frame)
        except Exception as exc:
            LOGGER.warning(
                "IntermittentRouter specialist predict failed (%s); routing the "
                "intermittent-labelled series to the smooth model as a fallback.", exc,
            )
            intermittent_pred = smooth_pred
        choices = feature_frame["series_id"].map(lambda s: self.routing.get(s, "smooth"))
        out = np.where(choices.to_numpy() == "intermittent",
                       intermittent_pred.to_numpy(), smooth_pred.to_numpy())
        return pd.Series(out, index=feature_frame.index).clip(lower=0.0)

    def get_feature_importance(self, feature_names: list[str]) -> pd.DataFrame:
        return self.smooth.get_feature_importance(feature_names)


class SegmentRouter(ForecastModel):
    """Routes calm vs volatile series to different specialists."""

    def __init__(self, calm: ForecastModel, volatile: ForecastModel,
                 volatility_quantile: float = 0.7):
        self.model_name = "router_segment"
        self.calm = calm
        self.volatile = volatile
        self.volatility_quantile = volatility_quantile
        self.routing: dict[str, str] = {}

    def fit(self, train_frame, feature_columns, categorical_columns, random_seed):
        self.routing.clear()
        cv = (
            train_frame.groupby("series_id")["demand"]
            .agg(lambda s: float(s.std(ddof=1) / s.mean()) if s.mean() else 0.0)
        )
        threshold = float(cv.quantile(self.volatility_quantile)) if not cv.empty else 0.0
        for sid, value in cv.items():
            self.routing[sid] = "volatile" if value >= threshold else "calm"
        self.calm.fit(train_frame, feature_columns, categorical_columns, random_seed)
        self.volatile.fit(train_frame, feature_columns, categorical_columns, random_seed)

    def predict(self, feature_frame: pd.DataFrame) -> pd.Series:
        if "series_id" not in feature_frame.columns:
            raise RuntimeError("SegmentRouter requires series_id in the feature frame")
        calm_pred = self.calm.predict(feature_frame)
        vol_pred = self.volatile.predict(feature_frame)
        choices = feature_frame["series_id"].map(lambda s: self.routing.get(s, "calm"))
        out = np.where(choices.to_numpy() == "volatile",
                       vol_pred.to_numpy(), calm_pred.to_numpy())
        return pd.Series(out, index=feature_frame.index).clip(lower=0.0)

    def get_feature_importance(self, feature_names: list[str]) -> pd.DataFrame:
        return self.calm.get_feature_importance(feature_names)
