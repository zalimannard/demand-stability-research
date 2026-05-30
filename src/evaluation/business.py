"""Business-aware analyses: cost-aware loss, promo uplift, price elasticity,
anomaly detection on residuals.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Cost-aware loss
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class InventoryCostParams:
    overstock: float = 1.0    # cost per unit of over-prediction (holding)
    understock: float = 4.0   # cost per unit of under-prediction (lost sale)


def asymmetric_cost(
    actual: np.ndarray,
    prediction: np.ndarray,
    params: InventoryCostParams,
) -> dict[str, float]:
    """Newsvendor-style asymmetric cost: penalises over- and under-prediction
    differently. Default parameters reflect typical retail where lost sales
    cost ~4× holding cost.
    """
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    diff = prediction - actual
    over = np.clip(diff, 0, None) * params.overstock
    under = np.clip(-diff, 0, None) * params.understock
    return {
        "mean_overstock_cost": float(over.mean()),
        "mean_understock_cost": float(under.mean()),
        "mean_total_cost": float((over + under).mean()),
        "overstock_units": float(np.clip(diff, 0, None).mean()),
        "understock_units": float(np.clip(-diff, 0, None).mean()),
    }


def cost_summary(
    predictions: pd.DataFrame,
    params: InventoryCostParams | None = None,
) -> pd.DataFrame:
    params = params or InventoryCostParams()
    rows = []
    for model_name, group in predictions.groupby("model_name"):
        out = asymmetric_cost(group["actual"].to_numpy(), group["prediction"].to_numpy(), params)
        out["model_name"] = model_name
        out["overstock_unit_cost"] = params.overstock
        out["understock_unit_cost"] = params.understock
        rows.append(out)
    df = pd.DataFrame(rows).sort_values("mean_total_cost")
    cols = ["model_name", "mean_total_cost", "mean_overstock_cost", "mean_understock_cost",
            "overstock_units", "understock_units", "overstock_unit_cost", "understock_unit_cost"]
    return df[cols]


# ---------------------------------------------------------------------------
# Promo uplift
# ---------------------------------------------------------------------------


def promo_uplift(insample: pd.DataFrame, event_col: str = "event_type_1") -> pd.DataFrame:
    """Mean demand on promo days vs non-promo days, per series. Returns a
    per-series uplift ratio + counts. Pure descriptive — no causal claim
    without exchangeability assumptions.
    """
    if event_col not in insample.columns:
        return pd.DataFrame()
    work = insample.copy()
    work["is_promo"] = (work[event_col].fillna("None") != "None").astype(int)
    rows = []
    for sid, group in work.groupby("series_id"):
        promo = group[group["is_promo"] == 1]["demand"]
        no_promo = group[group["is_promo"] == 0]["demand"]
        if len(promo) < 3 or len(no_promo) < 3:
            continue
        rows.append({
            "series_id": sid,
            "n_promo": int(len(promo)),
            "n_no_promo": int(len(no_promo)),
            "promo_mean": float(promo.mean()),
            "no_promo_mean": float(no_promo.mean()),
            "uplift_ratio": float(promo.mean() / no_promo.mean()) if no_promo.mean() > 0 else float("nan"),
            "uplift_abs": float(promo.mean() - no_promo.mean()),
        })
    df = pd.DataFrame(rows)
    return df.sort_values("uplift_ratio", ascending=False, na_position="last")


# ---------------------------------------------------------------------------
# Price elasticity
# ---------------------------------------------------------------------------


def price_elasticity(insample: pd.DataFrame) -> pd.DataFrame:
    """Per-series log-log regression of demand on price → elasticity coefficient.

    Skips series where price doesn't vary or demand is identically zero.
    """
    if "sell_price" not in insample.columns:
        return pd.DataFrame()
    rows = []
    for sid, group in insample.groupby("series_id"):
        x = group["sell_price"].to_numpy(dtype=float)
        y = group["demand"].to_numpy(dtype=float)
        mask = (x > 0) & (y > 0)
        if mask.sum() < 30:
            continue
        log_x = np.log(x[mask])
        log_y = np.log(y[mask])
        if log_x.std() < 1e-6:
            continue
        slope, intercept = np.polyfit(log_x, log_y, 1)
        # R²
        pred = slope * log_x + intercept
        ss_res = float(np.sum((log_y - pred) ** 2))
        ss_tot = float(np.sum((log_y - log_y.mean()) ** 2)) or 1.0
        rows.append({
            "series_id": sid,
            "elasticity": float(slope),
            "log_intercept": float(intercept),
            "r_squared": float(1 - ss_res / ss_tot),
            "n_obs": int(mask.sum()),
        })
    return pd.DataFrame(rows).sort_values("elasticity")


# ---------------------------------------------------------------------------
# Residual anomaly detection
# ---------------------------------------------------------------------------


def residual_anomalies(predictions: pd.DataFrame, contamination: float = 0.05) -> pd.DataFrame:
    """IsolationForest on per-(series, date) residuals; returns flagged rows.

    Useful for finding outlier days that disproportionately drive RMSE.
    """
    try:
        from sklearn.ensemble import IsolationForest
    except Exception:
        return pd.DataFrame()
    rows = []
    for model_name, group in predictions.groupby("model_name"):
        residuals = (group["actual"] - group["prediction"]).to_numpy(dtype=float).reshape(-1, 1)
        if residuals.size < 20:
            continue
        clf = IsolationForest(contamination=contamination, random_state=42, n_jobs=1)
        flags = clf.fit_predict(residuals) == -1
        flagged = group[flags].copy()
        flagged["model_name"] = model_name
        flagged["residual"] = (flagged["actual"] - flagged["prediction"]).abs()
        rows.append(flagged)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True).sort_values("residual", ascending=False)


# ---------------------------------------------------------------------------
# Cold-start prior
# ---------------------------------------------------------------------------


def cold_start_priors(insample: pd.DataFrame, levels: tuple[str, ...] = ("dept_id", "cat_id", "store_id")) -> pd.DataFrame:
    """Hierarchical fallback priors for new series.

    Returns per-level mean demand; a thin downstream model can then forecast a
    new series_id by averaging the parent levels' priors with empirical-Bayes
    weights once enough history has accumulated. The thesis text uses these
    priors to discuss cold-start strategies without committing the pipeline to
    a particular hierarchical Bayesian model.
    """
    rows = []
    for level in levels:
        if level not in insample.columns:
            continue
        agg = insample.groupby(level)["demand"].agg(["mean", "std", "count"]).reset_index()
        agg = agg.rename(columns={"mean": "prior_mean", "std": "prior_std", "count": "n_obs"})
        agg["level"] = level
        rows.append(agg.rename(columns={level: "value"}))
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)
