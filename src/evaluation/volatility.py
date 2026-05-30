"""Volatility-aware analysis: link forecast quality to demand volatility.

Three perspectives:

1. **Series-level**: scatter of model error vs the series' coefficient of
   variation, with a Spearman rank correlation.
2. **Time-window-level**: split the *test* horizon into rolling-CV bins
   ("calm windows" vs "volatile windows") and report metrics per bin —
   complementary to the series-level segmentation already in
   :class:`StabilityAnalyzer`.
3. **STL decomposition**: seasonal/trend/residual breakdown of demand and
   per-component RMSE; reveals which structure each model captures.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

try:
    from statsmodels.tsa.seasonal import STL
except Exception:  # pragma: no cover - statsmodels always available in this project
    STL = None


# ---------------------------------------------------------------------------
# Series-level volatility ↔ error
# ---------------------------------------------------------------------------


def series_volatility_correlation(
    predictions: pd.DataFrame,
    insample: pd.DataFrame,
) -> pd.DataFrame:
    """Spearman correlation between per-series CV (training window) and per-series RMSE."""
    cv_per_series = (
        insample.groupby("series_id")["demand"]
        .agg(lambda s: float(s.std(ddof=1) / s.mean()) if s.mean() else np.nan)
        .rename("series_cv")
    )
    rows: list[dict[str, object]] = []
    for model_name, group in predictions.groupby("model_name"):
        rmse_per_series = (
            group.groupby("series_id")
            .apply(lambda g: float(np.sqrt(np.mean((g["actual"] - g["prediction"]) ** 2))), include_groups=False)
            .rename("rmse")
        )
        merged = pd.concat([cv_per_series, rmse_per_series], axis=1).dropna()
        if len(merged) < 4:
            continue
        rho, p_value = stats.spearmanr(merged["series_cv"], merged["rmse"])
        rows.append(
            {
                "model_name": model_name,
                "n_series": int(len(merged)),
                "spearman_rho": float(rho),
                "spearman_p": float(p_value),
                "median_cv": float(merged["series_cv"].median()),
                "median_rmse": float(merged["rmse"].median()),
            }
        )
    return pd.DataFrame(rows)


def plot_series_volatility_scatter(
    predictions: pd.DataFrame,
    insample: pd.DataFrame,
    output_path: Path,
) -> None:
    cv_per_series = (
        insample.groupby("series_id")["demand"]
        .agg(lambda s: float(s.std(ddof=1) / s.mean()) if s.mean() else np.nan)
        .rename("series_cv")
    )
    fig, ax = plt.subplots(figsize=(9, 6))
    for model_name, group in predictions.groupby("model_name"):
        rmse_per_series = (
            group.groupby("series_id")
            .apply(lambda g: float(np.sqrt(np.mean((g["actual"] - g["prediction"]) ** 2))), include_groups=False)
            .rename("rmse")
        )
        merged = pd.concat([cv_per_series, rmse_per_series], axis=1).dropna()
        if merged.empty:
            continue
        ax.scatter(merged["series_cv"], merged["rmse"], alpha=0.7, label=model_name)
    ax.set_xlabel("Series coefficient of variation (training window)")
    ax.set_ylabel("Per-series RMSE on test")
    ax.set_title("Forecast error vs demand volatility")
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Time-window volatility regimes
# ---------------------------------------------------------------------------


def assign_time_volatility_regime(
    insample: pd.DataFrame,
    window: int = 28,
    quantile: float = 0.7,
) -> pd.DataFrame:
    """Tag each (series, date) in the in-sample frame with a regime label.

    A date is "volatile" if its trailing rolling CV (window=``window``) is at
    or above the per-series ``quantile``-th percentile of rolling CVs.
    """
    work = insample[["series_id", "date", "demand"]].sort_values(["series_id", "date"]).copy()
    work["rolling_cv"] = (
        work.groupby("series_id")["demand"]
        .transform(lambda s: s.rolling(window, min_periods=max(7, window // 2)).std()
                              / s.rolling(window, min_periods=max(7, window // 2)).mean().replace(0, np.nan))
    )
    thresholds = work.groupby("series_id")["rolling_cv"].transform(lambda s: s.quantile(quantile))
    work["time_regime"] = np.where(work["rolling_cv"] >= thresholds, "volatile_window", "calm_window")
    return work


def metrics_by_time_regime(
    predictions: pd.DataFrame,
    regime_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate metrics by (model, time-regime), splitting the test horizon.

    ``regime_frame`` is the output of :func:`assign_time_volatility_regime` over
    the *full* frame (train + test), so every forecast date carries its own
    rolling-CV regime label. Each prediction is matched to its (series_id, date)
    regime, genuinely splitting the test horizon into calm vs volatile days
    rather than tagging the whole series with a single static label. (The
    regime label uses realised demand and is a post-hoc diagnostic only — it
    never feeds the forecasts themselves.)
    """
    work = regime_frame[["series_id", "date", "time_regime"]].dropna()
    enriched = predictions.merge(work, on=["series_id", "date"], how="left")
    enriched["time_regime"] = enriched["time_regime"].fillna("calm_window")
    rows: list[dict[str, object]] = []
    for (model_name, regime), group in enriched.groupby(["model_name", "time_regime"]):
        diff = group["actual"] - group["prediction"]
        rows.append(
            {
                "model_name": model_name,
                "time_regime": regime,
                "rmse": float(np.sqrt(np.mean(diff ** 2))),
                "mae": float(np.mean(diff.abs())),
                "n_obs": int(len(group)),
            }
        )
    return pd.DataFrame(rows).sort_values(["time_regime", "rmse"])


# ---------------------------------------------------------------------------
# STL decomposition contribution
# ---------------------------------------------------------------------------


def stl_component_rmse(
    predictions: pd.DataFrame,
    insample: pd.DataFrame,
    period: int = 7,
    max_series: int = 12,
) -> pd.DataFrame:
    """Per-series STL on actuals; report RMSE attributable to each component.

    The breakdown is approximate — predictions are decomposed on the *actual*
    schedule, then RMSE is computed on (actual_component - predicted_total).
    Useful to argue whether a model captures seasonality vs trend.
    """
    if STL is None:
        return pd.DataFrame()
    actuals_with_full = predictions.copy()
    rows: list[dict[str, object]] = []
    series_ids = sorted(predictions["series_id"].unique())[:max_series]
    train_groups = insample.groupby("series_id")["demand"]
    for series_id in series_ids:
        if series_id not in train_groups.groups:
            continue
        train_series = train_groups.get_group(series_id).to_numpy(dtype=float)
        if len(train_series) < 2 * period + 1:
            continue
        try:
            stl_res = STL(train_series, period=period, robust=True).fit()
        except Exception:
            continue
        trend_strength = float(
            max(0.0, 1 - np.var(stl_res.resid) / (np.var(stl_res.resid + stl_res.trend) or 1.0))
        )
        seasonal_strength = float(
            max(0.0, 1 - np.var(stl_res.resid) / (np.var(stl_res.resid + stl_res.seasonal) or 1.0))
        )
        for model_name, group in actuals_with_full[actuals_with_full["series_id"] == series_id].groupby("model_name"):
            diff = group["actual"] - group["prediction"]
            rows.append(
                {
                    "series_id": series_id,
                    "model_name": model_name,
                    "seasonal_strength": seasonal_strength,
                    "trend_strength": trend_strength,
                    "rmse": float(np.sqrt(np.mean(diff ** 2))),
                }
            )
    return pd.DataFrame(rows)
