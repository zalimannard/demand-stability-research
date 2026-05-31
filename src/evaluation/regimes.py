"""Regime-switching analysis and structural-break detection.

* :func:`fit_markov_regimes` — fits a 2-state Markov-switching mean-variance
  model (Hamilton 1989 / statsmodels MarkovRegression) to a series and returns
  smoothed regime probabilities + per-regime RMSE breakdown.
* :func:`detect_breaks_cusum` — OLS-CUSUM test (cumulative sum of deviations
  from the mean) for structural breaks in mean. Returns the dates where the CUSUM statistic
  crosses the 5% boundary.
* :func:`detect_breaks_binseg` — binary-segmentation change-point detection on
  rolling-mean. Pure NumPy fallback when ruptures is not available.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Markov-switching regimes
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RegimeFit:
    series_id: str
    n_obs: int
    regime_probs: np.ndarray   # (T, K) smoothed probabilities
    regime_means: np.ndarray   # (K,)
    regime_vars: np.ndarray    # (K,)
    aic: float


def fit_markov_regimes(values: np.ndarray, k_regimes: int = 2) -> RegimeFit | None:
    """Fit a Markov-switching AR(0) model with state-dependent variance.

    Returns ``None`` on numerical failure rather than raising — calling code
    can then fall back to rolling-CV regimes.
    """
    try:
        from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    except Exception as exc:  # pragma: no cover
        LOGGER.warning("statsmodels MarkovRegression unavailable: %s", exc)
        return None
    values = np.asarray(values, dtype=float)
    if values.size < 30 or np.std(values) < 1e-6:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = MarkovRegression(values, k_regimes=k_regimes, switching_variance=True)
            res = model.fit(disp=False)
        regime_probs = np.asarray(res.smoothed_marginal_probabilities)
        means = np.asarray([res.params[f"const[{k}]"] for k in range(k_regimes)])
        vars_ = np.asarray([res.params[f"sigma2[{k}]"] for k in range(k_regimes)])
        return RegimeFit(
            series_id="",
            n_obs=int(values.size),
            regime_probs=regime_probs,
            regime_means=means,
            regime_vars=vars_,
            aic=float(res.aic),
        )
    except Exception as exc:
        LOGGER.debug("MarkovRegression failed: %s", exc)
        return None


def regime_summary(
    insample: pd.DataFrame,
    predictions: pd.DataFrame,
    k_regimes: int = 2,
    max_series: int = 30,
) -> pd.DataFrame:
    """Aggregate per-regime RMSE for each model on each series.

    Limited to ``max_series`` for runtime — Markov fit is ~50 ms per series so
    full M5 dept_store at 70 series stays under a few seconds.
    """
    rows: list[dict] = []
    series_ids = list(insample["series_id"].drop_duplicates())[:max_series]
    for sid in series_ids:
        history = insample[insample["series_id"] == sid].sort_values("date")["demand"].to_numpy(dtype=float)
        fit = fit_markov_regimes(history, k_regimes=k_regimes)
        if fit is None:
            continue
        # Assign regime by argmax over smoothed probs.
        regimes = fit.regime_probs.argmax(axis=1)
        # Order: new regime 0 = lower-variance, regime 1 = higher-variance.
        # IMPORTANT: relabel BOTH the per-step assignment array and the
        # means/vars arrays consistently, otherwise high/low-var means get
        # swapped relative to the relabelled share.
        sort_order = np.argsort(fit.regime_vars)
        relabel = {old: new for new, old in enumerate(sort_order)}
        regimes = np.array([relabel[r] for r in regimes])
        means_sorted = fit.regime_means[sort_order]
        regime_share = float(np.mean(regimes == 1))
        # Volatility regime "in effect" at the forecast origin (last obs) — used
        # to bucket the forecast error by the regime the series was leaving.
        origin_regime = "high_var" if regimes[-1] == 1 else "low_var"

        # On test predictions: split by which series is volatile-regime-dominant.
        sub = predictions[predictions["series_id"] == sid]
        for model_name, group in sub.groupby("model_name"):
            err = group["actual"] - group["prediction"]
            rows.append({
                "series_id": sid,
                "model_name": model_name,
                "high_var_share": regime_share,
                "origin_regime": origin_regime,
                "high_var_mean": float(means_sorted[1]) if k_regimes > 1 else float("nan"),
                "low_var_mean": float(means_sorted[0]),
                "rmse": float(np.sqrt(np.mean(err ** 2))),
                "regime_aic": fit.aic,
            })
    return pd.DataFrame(rows)


def regime_error_breakdown(regime_rows: pd.DataFrame) -> pd.DataFrame:
    """Aggregate forecast RMSE by model and forecast-origin volatility regime.

    Turns the per-series :func:`regime_summary` rows into the per-regime error
    table the thesis question actually asks for: *how much worse does each model
    forecast series that are in a high-volatility regime versus a calm one?*
    """
    if regime_rows.empty or "origin_regime" not in regime_rows.columns:
        return pd.DataFrame()
    agg = (
        regime_rows.groupby(["model_name", "origin_regime"])
        .agg(mean_rmse=("rmse", "mean"), n_series=("series_id", "nunique"))
        .reset_index()
    )
    pivot = agg.pivot(index="model_name", columns="origin_regime", values="mean_rmse")
    pivot = pivot.rename(columns={"high_var": "rmse_high_var", "low_var": "rmse_low_var"})
    if "rmse_high_var" in pivot.columns and "rmse_low_var" in pivot.columns:
        pivot["volatility_penalty"] = pivot["rmse_high_var"] - pivot["rmse_low_var"]
    return pivot.reset_index().sort_values(
        "volatility_penalty" if "volatility_penalty" in pivot.columns else "model_name"
    )


# ---------------------------------------------------------------------------
# Structural breaks
# ---------------------------------------------------------------------------


def detect_breaks_cusum(values: np.ndarray) -> dict:
    """OLS-CUSUM (cumulative sum of deviations from the mean) for break in mean.

    Returns the index where the cumulative deviation first crosses the 5%
    boundary, plus the maximum normalised CUSUM value. Vectorised NumPy.
    """
    values = np.asarray(values, dtype=float)
    n = values.size
    if n < 10:
        return {"break_index": -1, "max_cusum": float("nan"), "crossing_5pct": False}
    mu = float(values.mean())
    sigma = float(values.std(ddof=1))
    if sigma < 1e-9:
        return {"break_index": -1, "max_cusum": 0.0, "crossing_5pct": False}
    cusum = np.cumsum((values - mu) / sigma)
    # Because ``mu`` is the sample mean, the standardized cumulative sum is tied
    # down at both ends, i.e. it behaves like a Brownian *bridge*: norm(t) ≈
    # B(t) with Var = t(1-t). The two-sided 5% critical value for sup|B(t)| is
    # the Kolmogorov constant 1.358 (1.628 at 1%). The previous 0.948 was far
    # too low and produced a ~27% false-positive rate on pure noise.
    norm = cusum / np.sqrt(n)
    boundary = 1.358  # Kolmogorov 5% critical value for sup of a Brownian bridge.
    crossing_idx = int(np.argmax(np.abs(norm) > boundary)) if np.any(np.abs(norm) > boundary) else -1
    return {
        "break_index": crossing_idx,
        "max_cusum": float(np.max(np.abs(norm))),
        "crossing_5pct": bool(crossing_idx >= 0),
    }


def detect_breaks_binseg(values: np.ndarray, n_breaks: int = 1) -> list[int]:
    """Binary segmentation: greedy single-break detection by max ΔSSE.

    Returns ``[break_index]`` for ``n_breaks=1``. Pure-NumPy implementation,
    sufficient for sanity-check breaks; if ruptures is installed, callers can
    swap in the more accurate Pelt/Binseg algorithms.
    """
    values = np.asarray(values, dtype=float)
    n = values.size
    if n < 20:
        return []
    breaks: list[int] = []
    segments = [(0, n)]
    for _ in range(n_breaks):
        best_score = 0.0
        best_index = -1
        best_segment = None
        for start, end in segments:
            if end - start < 8:
                continue
            seg = values[start:end]
            mean_total = seg.mean()
            sse_total = float(np.sum((seg - mean_total) ** 2))
            for cut in range(start + 4, end - 3):
                left = values[start:cut]
                right = values[cut:end]
                sse = float(np.sum((left - left.mean()) ** 2) + np.sum((right - right.mean()) ** 2))
                gain = sse_total - sse
                if gain > best_score:
                    best_score = gain
                    best_index = cut
                    best_segment = (start, end)
        if best_index < 0:
            break
        breaks.append(best_index)
        if best_segment:
            segments.remove(best_segment)
            segments.extend([(best_segment[0], best_index), (best_index, best_segment[1])])
    return sorted(breaks)


def break_summary(
    insample: pd.DataFrame,
    max_series: int = 50,
) -> pd.DataFrame:
    """For each series compute CUSUM + Binseg break stats."""
    rows = []
    for sid, group in list(insample.groupby("series_id"))[:max_series]:
        values = group.sort_values("date")["demand"].to_numpy(dtype=float)
        cusum = detect_breaks_cusum(values)
        binseg = detect_breaks_binseg(values, n_breaks=1)
        rows.append({
            "series_id": sid,
            "n_obs": int(values.size),
            "cusum_max": cusum["max_cusum"],
            "cusum_break_idx": cusum["break_index"],
            "cusum_crossing_5pct": cusum["crossing_5pct"],
            "binseg_break_idx": binseg[0] if binseg else -1,
        })
    return pd.DataFrame(rows)
