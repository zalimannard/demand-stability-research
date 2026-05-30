"""Statistical significance and confidence interval tools for forecast comparison.

Implements:

* Diebold-Mariano test (Harvey, Leybourne, Newbold small-sample correction)
* Wilcoxon signed-rank test on per-series MAE differences
* Friedman + Nemenyi post-hoc and the MCB (Multiple Comparisons with the Best)
  variant used in the forecasting literature (Koning et al.)
* Bootstrap confidence intervals on RMSE / MAE by resampling series

All routines accept long-format prediction frames with columns
``series_id``, ``date``, ``actual``, ``prediction``, ``model_name`` and
return ``pandas.DataFrame`` artifacts ready to be written to CSV.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Diebold-Mariano
# ---------------------------------------------------------------------------


def _dm_statistic(loss_a: np.ndarray, loss_b: np.ndarray, h: int = 1) -> tuple[float, float]:
    """Compute the HLN-corrected Diebold-Mariano statistic and two-sided p-value."""
    diff = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = diff.size
    if n < 4:
        return float("nan"), float("nan")
    mean_diff = float(np.mean(diff))
    # Newey-West variance with truncation lag h-1.
    gamma0 = float(np.var(diff, ddof=0))
    var = gamma0
    for lag in range(1, h):
        if lag >= n:
            break
        # Newey-West autocovariance estimator normalises by the full sample
        # size n (not the n-lag overlapping pairs), matching gamma0 = var(ddof=0).
        cov = float(np.sum((diff[lag:] - mean_diff) * (diff[:-lag] - mean_diff)) / n)
        var += 2.0 * (1.0 - lag / h) * cov
    if var <= 0:
        return float("nan"), float("nan")
    dm = mean_diff / np.sqrt(var / n)
    # Harvey-Leybourne-Newbold small-sample adjustment.
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_hln = dm * correction
    p_value = float(2.0 * (1.0 - stats.t.cdf(abs(dm_hln), df=n - 1)))
    return float(dm_hln), p_value


def diebold_mariano_pairwise(
    predictions: pd.DataFrame,
    horizon: int = 1,
    loss: str = "se",
) -> pd.DataFrame:
    """Pairwise DM test across all model pairs.

    Errors are computed per (series, date), then aggregated across series by
    averaging — the resulting time series of mean losses feeds the standard
    Diebold-Mariano machinery.
    """
    loss_func = {
        "se": lambda a, p: (a - p) ** 2,
        "ae": lambda a, p: np.abs(a - p),
    }[loss]
    work = predictions.copy()
    work["loss"] = loss_func(work["actual"], work["prediction"])
    pivot = (
        work.groupby(["date", "model_name"])["loss"]
        .mean()
        .unstack("model_name")
        .sort_index()
    )
    rows: list[dict[str, object]] = []
    for model_a, model_b in combinations(pivot.columns, 2):
        valid = pivot[[model_a, model_b]].dropna()
        if len(valid) < 4:
            continue
        stat, p_value = _dm_statistic(valid[model_a].to_numpy(), valid[model_b].to_numpy(), h=horizon)
        if np.isnan(stat) or np.isnan(p_value):
            verdict = "insufficient_sample"
        elif stat < 0 and p_value < 0.05:
            verdict = model_a
        elif stat > 0 and p_value < 0.05:
            verdict = model_b
        else:
            verdict = "tie"
        rows.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "loss": loss,
                "n_obs": int(len(valid)),
                "dm_stat": stat,
                "p_value": p_value,
                "winner": verdict,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Wilcoxon signed-rank on per-series MAE
# ---------------------------------------------------------------------------


def wilcoxon_pairwise(predictions: pd.DataFrame) -> pd.DataFrame:
    """Wilcoxon signed-rank test on per-series MAE differences."""
    mae_per_series = (
        predictions.assign(abs_err=lambda d: (d["actual"] - d["prediction"]).abs())
        .groupby(["series_id", "model_name"])["abs_err"]
        .mean()
        .unstack("model_name")
    )
    rows: list[dict[str, object]] = []
    for model_a, model_b in combinations(mae_per_series.columns, 2):
        valid = mae_per_series[[model_a, model_b]].dropna()
        if len(valid) < 6:
            continue
        try:
            stat = stats.wilcoxon(valid[model_a], valid[model_b], zero_method="wilcox", correction=False)
            p_value = float(stat.pvalue)
            statistic = float(stat.statistic)
        except ValueError:
            continue
        median_diff = float((valid[model_a] - valid[model_b]).median())
        rows.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "n_series": int(len(valid)),
                "wilcoxon_stat": statistic,
                "p_value": p_value,
                "median_mae_diff": median_diff,
                "winner": (
                    model_a if median_diff < 0 and p_value < 0.05
                    else model_b if median_diff > 0 and p_value < 0.05
                    else "tie"
                ),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Friedman + Nemenyi (Demšar, 2006) and MCB (Koning et al., 2005)
# ---------------------------------------------------------------------------


def friedman_nemenyi(
    predictions: pd.DataFrame,
    metric: str = "rmse",
    alpha: float = 0.05,
) -> dict[str, pd.DataFrame | float]:
    """Run Friedman test + Nemenyi post-hoc on per-series losses.

    Returns mean ranks, the Friedman p-value, the Nemenyi critical distance,
    and a pairwise rank-difference matrix marked with significance.
    """
    if metric == "rmse":
        per_series = (
            predictions.assign(sq_err=lambda d: (d["actual"] - d["prediction"]) ** 2)
            .groupby(["series_id", "model_name"])["sq_err"]
            .mean()
            .pow(0.5)
            .unstack("model_name")
        )
    elif metric == "mae":
        per_series = (
            predictions.assign(abs_err=lambda d: (d["actual"] - d["prediction"]).abs())
            .groupby(["series_id", "model_name"])["abs_err"]
            .mean()
            .unstack("model_name")
        )
    else:
        raise ValueError(f"Unsupported metric: {metric}")
    per_series = per_series.dropna(how="any")
    n_series = len(per_series)
    n_models = per_series.shape[1]
    if n_series < 3 or n_models < 2:
        return {
            "mean_ranks": pd.DataFrame(),
            "friedman_p": float("nan"),
            "critical_distance": float("nan"),
            "pairwise_significance": pd.DataFrame(),
        }
    ranks = per_series.rank(axis=1, method="average")
    mean_ranks = (
        ranks.mean(axis=0)
        .sort_values()
        .rename("mean_rank")
        .reset_index()
        .rename(columns={"model_name": "model_name"})
    )
    friedman_p = float(stats.friedmanchisquare(*[per_series[col].to_numpy() for col in per_series.columns]).pvalue)
    # Nemenyi critical difference. q_alpha values are tabulated; we use the
    # Studentized range distribution at infinity, which matches Demšar's table
    # for n_models in [2, 30] within the precision required for visualisation.
    q_alpha = stats.studentized_range.ppf(1 - alpha, n_models, np.inf) / np.sqrt(2)
    cd = float(q_alpha * np.sqrt(n_models * (n_models + 1) / (6.0 * n_series)))
    diff_matrix = pd.DataFrame(
        np.abs(np.subtract.outer(mean_ranks["mean_rank"].to_numpy(), mean_ranks["mean_rank"].to_numpy())),
        index=mean_ranks["model_name"],
        columns=mean_ranks["model_name"],
    )
    significance = (diff_matrix > cd).astype(int)
    return {
        "mean_ranks": mean_ranks,
        "friedman_p": friedman_p,
        "critical_distance": cd,
        "pairwise_significance": significance,
        "pairwise_diff": diff_matrix,
    }


def plot_mcb_diagram(
    mean_ranks: pd.DataFrame,
    critical_distance: float,
    output_path: Path,
    title: str = "MCB / critical-difference diagram",
) -> None:
    """Critical-difference diagram (Demšar 2006 style)."""
    if mean_ranks.empty or not np.isfinite(critical_distance):
        return
    ranks = mean_ranks.sort_values("mean_rank").reset_index(drop=True)
    n = len(ranks)
    fig, ax = plt.subplots(figsize=(max(7, n * 1.1), 2.6))
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # Top axis with rank scale.
    for r in range(1, n + 1):
        ax.text(r, 0.7, str(r), ha="center", va="bottom", fontsize=10)
        ax.plot([r, r], [0.62, 0.66], color="black")
    ax.plot([0.7, n + 0.3], [0.65, 0.65], color="black")
    # Plot model names anchored to their mean rank.
    for idx, row in ranks.iterrows():
        ax.plot([row["mean_rank"]], [0.45], marker="o", color="black")
        offset = 0.20 if idx % 2 == 0 else 0.10
        ax.text(
            row["mean_rank"], 0.45 - offset,
            f"{row['model_name']}\n({row['mean_rank']:.2f})",
            ha="center", va="top", fontsize=9,
        )
    # Critical distance bar.
    bar_y = 0.92
    ax.plot([1, 1 + critical_distance], [bar_y, bar_y], color="tab:red", linewidth=2)
    ax.plot([1, 1], [bar_y - 0.04, bar_y + 0.04], color="tab:red", linewidth=2)
    ax.plot(
        [1 + critical_distance, 1 + critical_distance],
        [bar_y - 0.04, bar_y + 0.04],
        color="tab:red", linewidth=2,
    )
    ax.text(1 + critical_distance / 2, bar_y + 0.04,
            f"CD = {critical_distance:.3f}", ha="center", va="bottom", color="tab:red", fontsize=10)
    ax.set_title(title)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Bootstrap CIs over series
# ---------------------------------------------------------------------------


def bootstrap_metric_ci(
    predictions: pd.DataFrame,
    metric: str = "rmse",
    n_boot: int = 1000,
    alpha: float = 0.05,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Bootstrap CI on a metric by resampling series with replacement."""
    rng = np.random.default_rng(random_seed)
    if metric == "rmse":
        agg = lambda group: float(np.sqrt(np.mean((group["actual"] - group["prediction"]) ** 2)))
    elif metric == "mae":
        agg = lambda group: float(np.mean(np.abs(group["actual"] - group["prediction"])))
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    rows: list[dict[str, object]] = []
    for model_name, model_frame in predictions.groupby("model_name"):
        per_series = (
            model_frame.groupby("series_id")
            .apply(agg, include_groups=False)
            .rename("value")
        )
        if per_series.empty:
            continue
        values = per_series.to_numpy()
        n = values.size
        if n_boot > 0:
            samples = values[rng.integers(0, n, size=(n_boot, n))]
            means = samples.mean(axis=1)
            lower = float(np.quantile(means, alpha / 2))
            upper = float(np.quantile(means, 1 - alpha / 2))
            sd = float(means.std(ddof=1))
        else:
            lower = float("nan")
            upper = float("nan")
            sd = float("nan")
        rows.append(
            {
                "model_name": model_name,
                "metric": metric,
                "point_estimate": float(values.mean()),
                "ci_lower": lower,
                "ci_upper": upper,
                "bootstrap_std": sd,
                "n_series": int(n),
            }
        )
    return pd.DataFrame(rows).sort_values("point_estimate")


def plot_bootstrap_ci(
    bootstrap_frame: pd.DataFrame,
    output_path: Path,
    metric_label: str | None = None,
) -> None:
    if bootstrap_frame.empty:
        return
    df = bootstrap_frame.sort_values("point_estimate").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.5 * len(df))))
    y = np.arange(len(df))
    ax.errorbar(
        df["point_estimate"], y,
        xerr=[df["point_estimate"] - df["ci_lower"], df["ci_upper"] - df["point_estimate"]],
        fmt="o", color="tab:blue", capsize=4,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(df["model_name"])
    metric = metric_label or df["metric"].iloc[0].upper()
    ax.set_xlabel(f"{metric} (bootstrap mean ± 95% CI)")
    ax.set_title(f"Bootstrap confidence intervals for {metric}")
    ax.invert_yaxis()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
