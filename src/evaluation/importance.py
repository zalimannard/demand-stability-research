"""Model-agnostic feature importance.

* :func:`permutation_importance_with_ci` — repeated permutation importance
  (Δ-RMSE when a feature column is shuffled). Returns the mean importance per
  feature plus a 95% confidence interval obtained as a normal approximation on
  the mean across the ``n_repeats`` independent permutation rounds.
* :func:`maybe_shap_summary` — best-effort SHAP summary; returns an empty
  DataFrame if shap is not installed (it is heavyweight, so we treat it as
  optional).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.evaluation.metrics import root_mean_squared_error

LOGGER = logging.getLogger(__name__)


def permutation_importance_with_ci(
    model,
    feature_frame: pd.DataFrame,
    target: np.ndarray,
    feature_columns: list[str],
    n_repeats: int = 10,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Permutation importance (Δ-RMSE on shuffling each feature) with a 95% CI.

    The CI is a normal approximation on the mean Δ-RMSE across ``n_repeats``
    independent permutation rounds: ``mean ± 1.96 · std / sqrt(n_repeats)``.
    This is well-defined for any ``n_repeats`` (unlike empirical percentiles,
    which are unstable for the small repeat counts used in the pipeline).
    """
    rng = np.random.default_rng(random_seed)
    base_pred = np.asarray(model.predict(feature_frame), dtype=float)
    base_score = root_mean_squared_error(target, base_pred)
    rows = []
    for col in feature_columns:
        if col not in feature_frame.columns:
            continue
        deltas = []
        for _ in range(n_repeats):
            permuted = feature_frame.copy()
            permuted[col] = rng.permutation(permuted[col].to_numpy())
            permuted_pred = np.asarray(model.predict(permuted), dtype=float)
            deltas.append(root_mean_squared_error(target, permuted_pred) - base_score)
        deltas = np.asarray(deltas, dtype=float)
        mean = float(deltas.mean())
        std = float(deltas.std(ddof=1)) if deltas.size > 1 else 0.0
        std_error = std / np.sqrt(deltas.size) if deltas.size > 0 else 0.0
        rows.append({
            "feature": col,
            "importance_mean": mean,
            "importance_std": std,
            "ci_lower": mean - 1.96 * std_error,
            "ci_upper": mean + 1.96 * std_error,
            "n_repeats": int(n_repeats),
        })
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False)


def maybe_shap_summary(model, feature_frame: pd.DataFrame, max_display: int = 20) -> pd.DataFrame:
    """Best-effort SHAP — works for tree-based models if ``shap`` is installed."""
    try:
        import shap  # noqa: F401
    except Exception:
        LOGGER.info("shap not installed — skipping SHAP analysis.")
        return pd.DataFrame()
    try:
        import shap
        explainer = shap.TreeExplainer(getattr(model, "model", None) or model)
        values = explainer.shap_values(feature_frame)
        importance = np.abs(values).mean(axis=0)
        result = (
            pd.DataFrame({"feature": feature_frame.columns, "shap_mean_abs": importance})
            .sort_values("shap_mean_abs", ascending=False)
            .head(max_display)
        )
        return result
    except Exception as exc:
        LOGGER.warning("SHAP failed: %s", exc)
        return pd.DataFrame()


def power_analysis_friedman(n_series: int, n_models: int, alpha: float = 0.05) -> dict[str, float]:
    """Effective Nemenyi critical distance for the chosen sample size.

    Returns the CD (in mean-rank units) and a "min Δ-rank that's significant",
    plus a heuristic "recommended_n_series" to detect a Δ-rank of 1 unit.
    """
    from scipy import stats
    if n_series < 2 or n_models < 2:
        return {"critical_distance": float("nan"), "recommended_n_series": float("nan")}
    q_alpha = stats.studentized_range.ppf(1 - alpha, n_models, np.inf) / np.sqrt(2)
    cd = float(q_alpha * np.sqrt(n_models * (n_models + 1) / (6.0 * n_series)))
    # Solve cd <= 1 for n: 1 = q*sqrt(K(K+1)/(6n)) → n = q² * K(K+1) / 6
    needed = float(q_alpha ** 2 * n_models * (n_models + 1) / 6.0)
    return {"critical_distance": cd, "recommended_n_series": needed}
