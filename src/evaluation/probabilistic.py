"""Distribution-free probabilistic forecasting and proper scoring rules.

Building blocks for thesis-grade probabilistic evaluation:

* :func:`split_conformal_intervals` / :func:`evaluate_conformal_intervals` —
  split conformal prediction (Lei et al., 2018). Guarantees marginal coverage
  of at least ``1 - alpha`` *under exchangeability* and is the gold standard for
  distribution-free intervals.
* :func:`crps_quantile`, :func:`crps_sample` — the Continuous Ranked
  Probability Score from a quantile grid or from raw samples (proper scoring).
* :func:`pit_values`, :func:`plot_pit_histogram` — Probability Integral
  Transform calibration diagnostics (uniform PIT = perfect calibration).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Split conformal
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ConformalIntervalResult:
    quantile_frame: pd.DataFrame
    coverage: float
    mean_width: float
    q_lo: float
    q_hi: float


def split_conformal_intervals(
    calibration_residuals: np.ndarray,
    point_predictions: np.ndarray,
    alpha: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute symmetric split-conformal intervals.

    Parameters
    ----------
    calibration_residuals : 1-D array
        Absolute residuals on the calibration set (held-out from training).
    point_predictions : 1-D array
        Point predictions for the test set.
    alpha : float
        Mis-coverage rate (0.1 → 90% intervals).

    Returns
    -------
    (lower, upper) arrays the same length as ``point_predictions``.
    """
    n = len(calibration_residuals)
    if n == 0:
        return point_predictions, point_predictions
    # Quantile level adjusted for finite-sample correction.
    level = float(np.ceil((n + 1) * (1 - alpha))) / max(n, 1)
    level = min(level, 1.0)
    q_hat = float(np.quantile(np.abs(calibration_residuals), level))
    return point_predictions - q_hat, point_predictions + q_hat


def evaluate_conformal_intervals(
    actual: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    coverage = float(np.mean((actual >= lower) & (actual <= upper)))
    mean_width = float(np.mean(upper - lower))
    target = 1 - alpha
    return {
        "alpha": float(alpha),
        "target_coverage": float(target),
        "empirical_coverage": coverage,
        "coverage_gap": coverage - target,
        "mean_width": mean_width,
    }


# ---------------------------------------------------------------------------
# CRPS
# ---------------------------------------------------------------------------


def crps_quantile(actual: np.ndarray, quantile_predictions: dict[float, np.ndarray]) -> float:
    """Approximate CRPS from a fixed grid of predicted quantiles.

    The quantiles are integrated with the trapezoidal rule against the indicator
    ``1{actual <= q}``. Pass a dense, multi-level grid (e.g. {0.05, 0.1, …,
    0.95}) for a tight estimate — a single quantile level integrates to ``0``,
    so at least two levels are required for a meaningful value.
    """
    if not quantile_predictions:
        return float("nan")
    levels = sorted(quantile_predictions)
    actual = np.asarray(actual, dtype=float)
    n = actual.size
    if n == 0:
        return float("nan")
    integrals = np.zeros(n)
    prev_level = levels[0]
    prev_q = np.asarray(quantile_predictions[prev_level], dtype=float)
    for level in levels[1:]:
        cur_q = np.asarray(quantile_predictions[level], dtype=float)
        # Pinball at midpoint
        mid_level = (prev_level + level) / 2.0
        mid_q = (prev_q + cur_q) / 2.0
        diff = actual - mid_q
        pinball = np.maximum(mid_level * diff, (mid_level - 1) * diff)
        integrals += pinball * (level - prev_level)
        prev_level = level
        prev_q = cur_q
    return float(2.0 * integrals.mean())


def crps_sample(actual: np.ndarray, samples: np.ndarray) -> float:
    """CRPS from raw forecast samples.

    Uses the energy-form estimator ``E|X-y| - 0.5 E|X-X'|``. ``samples`` is
    shape (n_samples, n_obs). Computational cost is O(n_samples^2 * n_obs) so
    keep n_samples <= 200.
    """
    samples = np.asarray(samples, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != actual.size:
        raise ValueError("samples must be (S, N) with N matching actual")
    abs_term = np.mean(np.abs(samples - actual[None, :]), axis=0)
    pairwise = np.mean(
        np.abs(samples[:, None, :] - samples[None, :, :]), axis=(0, 1)
    )
    return float(np.mean(abs_term - 0.5 * pairwise))


# ---------------------------------------------------------------------------
# PIT (Probability Integral Transform)
# ---------------------------------------------------------------------------


def pit_values(actual: np.ndarray, quantile_predictions: dict[float, np.ndarray]) -> np.ndarray:
    """Empirical PIT values: P_i = F_i(y_i), estimated by interpolating the
    predicted quantile grid linearly.
    """
    levels = np.array(sorted(quantile_predictions))
    matrix = np.column_stack([quantile_predictions[level] for level in levels])
    pit = np.zeros(len(actual))
    for i, y in enumerate(actual):
        qs = matrix[i]
        # Sort to ensure monotonicity.
        order = np.argsort(qs)
        qs_sorted = qs[order]
        levels_sorted = levels[order]
        if y <= qs_sorted[0]:
            pit[i] = float(levels_sorted[0])
        elif y >= qs_sorted[-1]:
            pit[i] = float(levels_sorted[-1])
        else:
            pit[i] = float(np.interp(y, qs_sorted, levels_sorted))
    return pit


def plot_pit_histogram(
    pit: np.ndarray,
    output_path: Path,
    n_bins: int = 10,
    title: str | None = None,
) -> None:
    """Histogram of PIT values; perfect calibration = uniform [0, 1]."""
    if pit.size == 0:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(pit, bins=n_bins, density=True, color="tab:blue", alpha=0.85, edgecolor="white")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="ideal (uniform)")
    ax.set_xlabel("PIT value")
    ax.set_ylabel("Density")
    ax.set_title(title or "PIT histogram (uniform = perfect calibration)")
    ax.set_xlim(0, 1)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
