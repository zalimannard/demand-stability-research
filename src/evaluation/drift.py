"""Train→test feature/target distribution drift diagnostics.

* :func:`population_stability_index` — PSI (Siddiqi 2006), industry-standard
  banking metric. Bins the reference distribution at deciles and computes
  ``Σ (test_pct − train_pct) × log(test_pct / train_pct)``. Values:

  * < 0.1 — no drift
  * 0.1–0.25 — moderate
  * > 0.25 — significant drift

* :func:`ks_drift` — Kolmogorov–Smirnov two-sample test.
* :func:`drift_report` — runs both for every numeric column.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def population_stability_index(
    reference: np.ndarray,
    candidate: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    reference = reference[np.isfinite(reference)]
    candidate = candidate[np.isfinite(candidate)]
    if reference.size == 0 or candidate.size == 0:
        return float("nan")
    quantiles = np.linspace(0, 1, n_bins + 1)
    breaks = np.quantile(reference, quantiles)
    breaks = np.unique(breaks)
    if breaks.size < 2:
        return 0.0
    ref_counts, _ = np.histogram(reference, bins=breaks)
    cand_counts, _ = np.histogram(candidate, bins=breaks)
    ref_share = ref_counts / max(1, ref_counts.sum())
    cand_share = cand_counts / max(1, cand_counts.sum())
    ref_share = np.clip(ref_share, eps, None)
    cand_share = np.clip(cand_share, eps, None)
    return float(np.sum((cand_share - ref_share) * np.log(cand_share / ref_share)))


def ks_drift(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, float]:
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    reference = reference[np.isfinite(reference)]
    candidate = candidate[np.isfinite(candidate)]
    if reference.size < 2 or candidate.size < 2:
        return float("nan"), float("nan")
    stat = stats.ks_2samp(reference, candidate)
    return float(stat.statistic), float(stat.pvalue)


def drift_report(train_frame: pd.DataFrame, test_frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """For every numeric column compute PSI + KS statistic and label drift severity."""
    if columns is None:
        columns = [c for c in train_frame.columns if pd.api.types.is_numeric_dtype(train_frame[c])]
    rows = []
    for col in columns:
        if col not in test_frame.columns:
            continue
        psi = population_stability_index(train_frame[col].to_numpy(), test_frame[col].to_numpy())
        ks_stat, ks_p = ks_drift(train_frame[col].to_numpy(), test_frame[col].to_numpy())
        if np.isnan(psi):
            severity = "n/a"
        elif psi < 0.1:
            severity = "low"
        elif psi < 0.25:
            severity = "moderate"
        else:
            severity = "significant"
        rows.append({
            "feature": col, "psi": psi, "ks_stat": ks_stat, "ks_p": ks_p, "severity": severity,
        })
    return pd.DataFrame(rows).sort_values("psi", ascending=False, na_position="last")
