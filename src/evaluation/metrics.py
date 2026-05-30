from __future__ import annotations

import numpy as np
import pandas as pd


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y_true - y_pred))))


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denominator = np.where(np.abs(y_true) < 1e-8, 1.0, np.abs(y_true))
    return float(np.mean(np.abs((y_true - y_pred) / denominator)) * 100)


def symmetric_mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denominator = np.maximum(np.abs(y_true) + np.abs(y_pred), 1e-8)
    return float(np.mean(2.0 * np.abs(y_true - y_pred) / denominator) * 100)


def mean_absolute_scaled_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    insample: np.ndarray,
    seasonality: int = 7,
) -> float:
    """MASE = MAE / mean(|y_t - y_{t-m}|) on the in-sample series.

    Insensitive to scale and to zero-valued targets, hence preferred for
    intermittent demand. A value below 1 means the forecast beats the
    seasonal-naive baseline computed on the training window.
    """
    insample = np.asarray(insample, dtype=float)
    if len(insample) <= seasonality:
        seasonality = max(1, len(insample) - 1)
    diffs = np.abs(insample[seasonality:] - insample[:-seasonality])
    scale = float(np.mean(diffs)) if diffs.size else 0.0
    if scale < 1e-8:
        first_diffs = np.abs(np.diff(insample))
        scale = float(np.mean(first_diffs)) if first_diffs.size else 1.0
    if not np.isfinite(scale) or scale < 1e-8:
        # Degenerate constant / single-observation history: fall back to a
        # neutral unit scale instead of silently returning NaN/inf.
        scale = 1.0
    return float(np.mean(np.abs(y_true - y_pred)) / scale)


def pinball_loss(y_true: np.ndarray, y_pred_q: np.ndarray, q: float) -> float:
    """Quantile (pinball) loss for predicted quantile q in (0, 1)."""
    diff = y_true - y_pred_q
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Empirical coverage of a prediction interval."""
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(np.asarray(upper) - np.asarray(lower)))


def weighted_rmsse(
    predictions: pd.DataFrame,
    insample: pd.DataFrame,
    weights: pd.Series | None = None,
    seasonality: int = 1,
) -> float:
    """WRMSSE — weighted root-mean-squared scaled error (M5 official metric).

    Per series the scale is the mean squared **1-step naive** error on the
    training window — ``scale = mean_{t=2..n}((y_t − y_{t-1})²)`` — exactly as
    defined by the M5 competition (Makridakis et al. 2022). RMSSE =
    ``sqrt(MSE_test / scale)`` and WRMSSE is the (optionally weighted) average
    across series; weights default to equal.

    The ``seasonality`` argument is retained only for call-site symmetry with
    MASE and intentionally does **not** enter the M5 scaling, which always uses
    the 1-step naive denominator regardless of seasonal period.
    """
    rmsse_per_series: list[tuple[str, float]] = []
    insample_groups = insample.groupby("series_id")["demand"]
    for series_id, group in predictions.groupby("series_id"):
        train = insample_groups.get_group(series_id).to_numpy(dtype=float) if series_id in insample_groups.groups else None
        if train is None or len(train) < 2:
            continue
        diffs = np.diff(train)
        scale = float(np.mean(diffs ** 2))
        if scale < 1e-12:
            scale = 1.0
        mse = float(np.mean((group["actual"].to_numpy() - group["prediction"].to_numpy()) ** 2))
        rmsse_per_series.append((series_id, float(np.sqrt(mse / scale))))
    if not rmsse_per_series:
        return float("nan")
    rmsse_frame = pd.DataFrame(rmsse_per_series, columns=["series_id", "rmsse"])
    if weights is None:
        return float(rmsse_frame["rmsse"].mean())
    rmsse_frame = rmsse_frame.merge(
        weights.rename("weight").reset_index(), on="series_id", how="left"
    )
    rmsse_frame["weight"] = rmsse_frame["weight"].fillna(1.0)
    return float((rmsse_frame["rmsse"] * rmsse_frame["weight"]).sum() / rmsse_frame["weight"].sum())


def evaluate_predictions(
    frame: pd.DataFrame,
    insample: pd.DataFrame | None = None,
    seasonality: int = 7,
) -> dict[str, float]:
    """Compute the project metrics for a prediction frame.

    If ``insample`` is provided, MASE is added (per-series scale, averaged).
    """
    y_true = frame["actual"].to_numpy(dtype=float)
    y_pred = frame["prediction"].to_numpy(dtype=float)
    metrics = {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "mape": mean_absolute_percentage_error(y_true, y_pred),
        "smape": symmetric_mean_absolute_percentage_error(y_true, y_pred),
    }
    if insample is not None and not insample.empty:
        per_series = []
        insample_groups = insample.groupby("series_id")["demand"]
        for series_id, group in frame.groupby("series_id"):
            if series_id not in insample_groups.groups:
                continue
            train = insample_groups.get_group(series_id).to_numpy(dtype=float)
            mase_value = mean_absolute_scaled_error(
                group["actual"].to_numpy(dtype=float),
                group["prediction"].to_numpy(dtype=float),
                train,
                seasonality=seasonality,
            )
            per_series.append(mase_value)
        metrics["mase"] = float(np.mean(per_series)) if per_series else float("nan")
    return metrics
