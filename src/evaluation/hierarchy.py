"""Hierarchical forecast reconciliation (MinT).

Implements the Minimum Trace estimator (Wickramasuriya, Athanasopoulos &
Hyndman 2019) — the de-facto state-of-the-art for hierarchical forecast
reconciliation. Three covariance assumptions:

* **OLS**  — identity covariance; equivalent to least-squares aggregation.
* **WLS_struct** — weights = inverse of structural variance (1 over node count).
* **WLS_var** — weights = inverse of variance of base residuals.

The function operates on a long-format prediction frame plus an explicit
``S`` summing matrix that maps bottom-level nodes to all hierarchy levels.

For M5 the natural hierarchy is::

    Total → State → Cat × State → Dept × State → Item × Store

We provide a helper that auto-builds the M5 summing matrix from the dataset.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class Hierarchy:
    summing_matrix: np.ndarray  # (n_nodes, n_bottom)
    node_labels: list[str]
    bottom_labels: list[str]


def build_m5_hierarchy(frame: pd.DataFrame) -> Hierarchy:
    """Build a small but illustrative hierarchy: dept_store → store → state → total."""
    bottom = sorted(frame["series_id"].drop_duplicates())
    levels: list[tuple[str, list[str]]] = [("Total", ["Total"])]
    if "state_id" in frame.columns:
        states = sorted(frame["state_id"].drop_duplicates())
        levels.append(("State", [f"state_{s}" for s in states]))
    if "store_id" in frame.columns:
        stores = sorted(frame["store_id"].drop_duplicates())
        levels.append(("Store", [f"store_{s}" for s in stores]))
    levels.append(("Bottom", bottom))

    node_labels: list[str] = []
    rows: list[np.ndarray] = []
    bottom_idx = {b: i for i, b in enumerate(bottom)}

    # Total
    node_labels.append("Total")
    rows.append(np.ones(len(bottom)))

    # State level
    if "state_id" in frame.columns:
        per_state: dict[str, list[str]] = {s: [] for s in frame["state_id"].drop_duplicates()}
        lookup = frame[["series_id", "state_id"]].drop_duplicates()
        for _, row in lookup.iterrows():
            per_state.setdefault(row["state_id"], []).append(row["series_id"])
        for s, members in per_state.items():
            node_labels.append(f"state_{s}")
            vec = np.zeros(len(bottom))
            for m in members:
                if m in bottom_idx:
                    vec[bottom_idx[m]] = 1.0
            rows.append(vec)

    # Store level
    if "store_id" in frame.columns:
        per_store: dict[str, list[str]] = {s: [] for s in frame["store_id"].drop_duplicates()}
        lookup = frame[["series_id", "store_id"]].drop_duplicates()
        for _, row in lookup.iterrows():
            per_store.setdefault(row["store_id"], []).append(row["series_id"])
        for s, members in per_store.items():
            node_labels.append(f"store_{s}")
            vec = np.zeros(len(bottom))
            for m in members:
                if m in bottom_idx:
                    vec[bottom_idx[m]] = 1.0
            rows.append(vec)

    # Bottom level
    for sid in bottom:
        node_labels.append(sid)
        vec = np.zeros(len(bottom))
        vec[bottom_idx[sid]] = 1.0
        rows.append(vec)

    summing_matrix = np.vstack(rows)
    return Hierarchy(summing_matrix=summing_matrix, node_labels=node_labels, bottom_labels=bottom)


def reconcile_mint(
    base_forecasts: np.ndarray,
    hierarchy: Hierarchy,
    weighting: str = "ols",
    residuals: np.ndarray | None = None,
) -> np.ndarray:
    """Apply MinT reconciliation.

    ``base_forecasts`` shape: (n_nodes, h) — base, possibly inconsistent forecasts at every level.
    Returns reconciled forecasts of shape (n_nodes, h).
    """
    S = hierarchy.summing_matrix
    n_nodes, n_bottom = S.shape
    if base_forecasts.shape[0] != n_nodes:
        raise ValueError(f"base_forecasts has {base_forecasts.shape[0]} nodes, expected {n_nodes}")
    if weighting == "ols":
        W = np.eye(n_nodes)
    elif weighting == "wls_struct":
        W = np.diag(1.0 / S.sum(axis=1))
    elif weighting == "wls_var":
        if residuals is None:
            raise ValueError("wls_var requires base residuals.")
        diag = residuals.var(axis=1) + 1e-9
        W = np.diag(1.0 / diag)
    else:
        raise ValueError(f"Unknown weighting: {weighting}")
    # MinT formula: y_tilde = S * (S' W S)^{-1} S' W * y_hat
    StWS = S.T @ W @ S
    StW = S.T @ W
    try:
        proj = S @ np.linalg.solve(StWS, StW)
    except np.linalg.LinAlgError:
        proj = S @ np.linalg.pinv(StWS) @ StW
    return proj @ base_forecasts


def hierarchical_reconciliation_report(
    frame: pd.DataFrame,
    predictions: pd.DataFrame,
    weighting: str = "ols",
) -> pd.DataFrame:
    """Reconcile per-model predictions and report Δ-RMSE vs unreconciled bottom level.

    Reads ``predictions`` (long: series_id × date × actual × prediction × model_name),
    builds an M5-style hierarchy, lifts predictions to all levels by aggregation,
    runs MinT, and reports per-model RMSE before and after reconciliation
    (computed on the bottom level so comparison is apples-to-apples).
    """
    hier = build_m5_hierarchy(frame)
    rows: list[dict] = []

    for model_name, group in predictions.groupby("model_name"):
        # Pivot to (series, date) grid.
        pivot_pred = group.pivot_table(index="series_id", columns="date", values="prediction", aggfunc="mean")
        pivot_actual = group.pivot_table(index="series_id", columns="date", values="actual", aggfunc="mean")
        pivot_pred = pivot_pred.reindex(hier.bottom_labels)
        pivot_actual = pivot_actual.reindex(hier.bottom_labels)
        pivot_pred = pivot_pred.fillna(0.0)
        pivot_actual = pivot_actual.fillna(0.0)
        if pivot_pred.empty:
            continue

        bottom_preds = pivot_pred.to_numpy()
        # Lift predictions to all levels by S @ bottom.
        full_preds = hier.summing_matrix @ bottom_preds
        bottom_actual = pivot_actual.to_numpy()

        rec = reconcile_mint(full_preds, hier, weighting=weighting)
        # Bottom rows in S are an identity, so the last n_bottom rows of `rec`
        # are the reconciled bottom-level forecasts.
        n_bottom = len(hier.bottom_labels)
        bottom_rec = rec[-n_bottom:]
        bottom_rmse_before = float(np.sqrt(np.mean((bottom_preds - bottom_actual) ** 2)))
        bottom_rmse_after = float(np.sqrt(np.mean((bottom_rec - bottom_actual) ** 2)))
        rows.append({
            "model_name": model_name,
            "weighting": weighting,
            "rmse_unreconciled": bottom_rmse_before,
            "rmse_reconciled": bottom_rmse_after,
            "delta_rmse": bottom_rmse_after - bottom_rmse_before,
            "improvement_pct": float(100 * (bottom_rmse_before - bottom_rmse_after) / max(bottom_rmse_before, 1e-9)),
            "n_levels": int(len(hier.node_labels)),
            "n_bottom": int(n_bottom),
        })
    return pd.DataFrame(rows).sort_values("delta_rmse")
