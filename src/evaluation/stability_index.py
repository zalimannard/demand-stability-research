"""Operationalised stability: the formal §1 criterion + a composite index.

Two artifacts that turn the thesis's qualitative stability discussion into
ranked numbers:

* :func:`evaluate_practical_stability` — applies the *exact* four-condition
  "practically stable" definition from ``docs/methodology.md §1`` to every model
  and reports, per condition, whether it is satisfied plus an overall verdict.
* :func:`composite_stability_index` — collapses accuracy (mean RMSE) and
  robustness (CV of RMSE across perturbations + rank spread) into a single
  0–1 score so models can be ranked by the accuracy/robustness trade-off the
  thesis is ultimately about.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _minmax(series: pd.Series) -> pd.Series:
    """Min-max scale to [0, 1]; constant input maps to all-zeros."""
    values = series.astype(float)
    lo, hi = float(values.min()), float(values.max())
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - lo) / (hi - lo)


def evaluate_practical_stability(
    nemenyi: dict | None,
    stability_summary: pd.DataFrame,
    segment_stability: pd.DataFrame,
    top_k: int = 3,
    max_worst_fold: float = 0.15,
    max_volatile_degradation: float = 0.05,
) -> pd.DataFrame:
    """Apply the four-condition "practically stable" criterion (methodology §1).

    A model is *practically stable* iff it (1) ranks in the top-``top_k`` of the
    Friedman/Nemenyi ranking, (2) has a CV(RMSE) at or below the across-model
    median, (3) has worst-fold degradation below ``max_worst_fold``, and (4) does
    not lose more than ``max_volatile_degradation`` relative RMSE on the volatile
    segment under perturbation. Conditions whose inputs are unavailable are
    treated as not satisfied (conservative).
    """
    if stability_summary is None or stability_summary.empty:
        return pd.DataFrame()
    df = stability_summary[["model_name", "cv_rmse", "worst_fold_degradation"]].copy()

    # Condition 1 — top-k Nemenyi rank.
    ranks = nemenyi.get("mean_ranks") if isinstance(nemenyi, dict) else None
    if isinstance(ranks, pd.DataFrame) and not ranks.empty:
        ordered = ranks.sort_values("mean_rank").reset_index(drop=True)
        ordered["rank_position"] = np.arange(1, len(ordered) + 1)
        df = df.merge(ordered[["model_name", "mean_rank", "rank_position"]], on="model_name", how="left")
        df["c_top_rank"] = (df["rank_position"] <= top_k).fillna(False)
    else:
        df["mean_rank"] = np.nan
        df["rank_position"] = np.nan
        df["c_top_rank"] = False

    # Condition 2 — CV(RMSE) at or below the across-model median.
    cv_median = float(df["cv_rmse"].median())
    df["cv_median"] = cv_median
    df["c_cv_below_median"] = df["cv_rmse"] <= cv_median

    # Condition 3 — bounded worst-fold degradation.
    df["c_worst_fold"] = df["worst_fold_degradation"] < max_worst_fold

    # Condition 4 — robustness on the volatile segment.
    if (
        segment_stability is not None and not segment_stability.empty
        and {"segment", "mean_rmse", "mean_rmse_delta"}.issubset(segment_stability.columns)
    ):
        vol = segment_stability[segment_stability["segment"] == "volatile"].copy()
        vol["baseline_vol"] = vol["mean_rmse"] - vol["mean_rmse_delta"]
        vol["volatile_rel_degradation"] = vol["mean_rmse_delta"] / vol["baseline_vol"].replace(0, np.nan)
        df = df.merge(vol[["model_name", "volatile_rel_degradation"]], on="model_name", how="left")
        df["c_volatile_robust"] = (df["volatile_rel_degradation"] <= max_volatile_degradation).fillna(False)
    else:
        df["volatile_rel_degradation"] = np.nan
        df["c_volatile_robust"] = False

    cond_cols = ["c_top_rank", "c_cv_below_median", "c_worst_fold", "c_volatile_robust"]
    for col in cond_cols:
        df[col] = df[col].astype(bool)
    df["conditions_met"] = df[cond_cols].sum(axis=1).astype(int)
    df["practically_stable"] = df[cond_cols].all(axis=1)
    return df.sort_values(["practically_stable", "conditions_met", "cv_rmse"],
                          ascending=[False, False, True]).reset_index(drop=True)


def composite_stability_index(
    stability_summary: pd.DataFrame,
    accuracy_weight: float = 0.5,
    robustness_weight: float = 0.5,
) -> pd.DataFrame:
    """Single 0–1 stability index combining accuracy and robustness.

    ``accuracy_score`` rewards low mean RMSE; ``robustness_score`` rewards low
    CV(RMSE) across perturbations and a tight rank spread. The weighted sum
    (default 50/50) gives ``stability_index`` — higher is better — so models can
    be ranked by the accuracy/robustness trade-off rather than by accuracy alone.
    """
    if stability_summary is None or stability_summary.empty:
        return pd.DataFrame()
    df = stability_summary.copy()
    df["accuracy_score"] = 1.0 - _minmax(df["mean_rmse"])
    cv_component = _minmax(df["cv_rmse"]) if "cv_rmse" in df.columns else pd.Series(0.0, index=df.index)
    if "rank_std" in df.columns:
        rank_component = _minmax(df["rank_std"].fillna(0.0))
    else:
        rank_component = pd.Series(0.0, index=df.index)
    df["robustness_score"] = 1.0 - 0.5 * (cv_component + rank_component)
    total = accuracy_weight + robustness_weight or 1.0
    df["stability_index"] = (
        accuracy_weight * df["accuracy_score"] + robustness_weight * df["robustness_score"]
    ) / total
    cols = [c for c in ["model_name", "mean_rmse", "cv_rmse", "rank_std",
                        "accuracy_score", "robustness_score", "stability_index"] if c in df.columns]
    return df[cols].sort_values("stability_index", ascending=False).reset_index(drop=True)
