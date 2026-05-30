"""Sensitivity analysis for analytic choices made by the pipeline.

Currently exposes:

* :func:`volatility_quantile_sweep` — recompute calm/volatile segment metrics
  for several quantile cut-offs and report how stable model rankings are.

Designed to answer the examiner question "your conclusions depend on the 70-th
percentile choice; what happens at 60 or 80?".
"""
from __future__ import annotations


import numpy as np
import pandas as pd


def volatility_quantile_sweep(
    base_frame: pd.DataFrame,
    predictions: pd.DataFrame,
    quantiles: list[float],
) -> pd.DataFrame:
    """For each cut-off in ``quantiles`` produce per-(model, segment) RMSE.

    Returns a long frame with columns
    ``[quantile, model_name, segment, rmse, mae, n_obs]``.
    """
    rows = []
    cv = (
        base_frame.groupby("series_id")["demand"]
        .agg(lambda s: float(s.std(ddof=1) / s.mean()) if s.mean() else 0.0)
    )
    for q in quantiles:
        threshold = float(cv.quantile(q)) if not cv.empty else 0.0
        seg = pd.DataFrame({
            "series_id": cv.index,
            "segment": np.where(cv.values >= threshold, "volatile", "calm"),
        })
        merged = predictions.merge(seg, on="series_id", how="left")
        for (model_name, segment), group in merged.groupby(["model_name", "segment"]):
            err = group["actual"] - group["prediction"]
            rows.append({
                "quantile": q, "model_name": model_name, "segment": segment,
                "rmse": float(np.sqrt(np.mean(err ** 2))),
                "mae": float(np.mean(np.abs(err))),
                "n_obs": int(len(group)),
            })
    return pd.DataFrame(rows)
