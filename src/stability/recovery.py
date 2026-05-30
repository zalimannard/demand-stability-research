"""Recovery dynamics after a synthetic shock during the forecast window.

The recovery analysis answers the headline thesis question — *how quickly does a
model recover when a market shock strikes during the forecast period?* — with a
clean, honest setup:

1. Fix the forecast origin at the last backtest fold and train each model on the
   (unshocked) training window.
2. Inject the shock into the **forecast window itself** (:func:`shocks.apply_shock_to_window`),
   active over its first ``duration_fraction``, then back to normal.
3. Forecast one-step-ahead with realised-demand refresh, so the model actually
   *sees* the shock as it unfolds and can react.
4. The per-step RMSE rises when the shock hits and decays afterwards; the
   **recovery half-life** is the number of steps until the error returns — and
   stays — within ``(1 + tolerance)`` of the no-shock baseline error.

This is in contrast to the earlier design, where the shock lived only in the
training window and the "recovery curve" was really just forecast-horizon error
growth on a shock-free test set.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


def per_step_rmse(predictions: pd.DataFrame) -> pd.DataFrame:
    """Per-day RMSE keyed by (model_name, days_into_horizon).

    The step index is computed *within each backtest fold* (``split_id``) so
    that day-0 of every test window lines up. Aggregation then averages over
    series and folds at each horizon step. Failing to group by ``split_id``
    (when ``n_splits > 1``, as in every thesis config) would chain folds
    end-to-end and produce spurious steps beyond the horizon length.
    """
    if predictions.empty:
        return pd.DataFrame()
    work = predictions.copy()
    step_keys = ["series_id", "model_name"]
    if "split_id" in work.columns:
        step_keys.append("split_id")
    work["step"] = (
        work.groupby(step_keys)["date"].rank(method="first").astype(int) - 1
    )
    rows = []
    for (model_name, step), group in work.groupby(["model_name", "step"]):
        err = group["actual"] - group["prediction"]
        rows.append({
            "model_name": model_name,
            "step": int(step),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "n_obs": int(len(group)),
        })
    return pd.DataFrame(rows).sort_values(["model_name", "step"])


def half_life_to_recovery(
    shocked_rmse: pd.DataFrame,
    baseline_rmse: pd.DataFrame,
    tolerance: float = 0.10,
) -> pd.DataFrame:
    """Per-model number of steps until the shocked error *sustainably* returns
    to within ``(1 + tolerance)`` of the baseline error, **compared per step**.

    The comparison is done step-by-step (shocked RMSE at step *s* vs the
    baseline RMSE at the *same* step), not against the scalar mean baseline —
    otherwise the high per-step variance of the baseline would let post-shock
    steps cross a mean threshold purely from shared noise and wrongly read as
    "never recovered". ``recovered_step`` is the first step after which the
    shocked per-step RMSE never again exceeds ``baseline_step · (1 + tolerance)``
    (a brief dip during the shock does not count). 0 = never knocked out of
    tolerance; -1 (``still_recovering``) = not recovered by the horizon end;
    NaN = no overlapping baseline to compare against. Both frames are
    :func:`per_step_rmse` outputs.
    """
    if shocked_rmse.empty or baseline_rmse.empty:
        return pd.DataFrame()
    base = baseline_rmse[["model_name", "step", "rmse"]].rename(columns={"rmse": "baseline_rmse"})
    merged = shocked_rmse.merge(base, on=["model_name", "step"], how="left")
    rows = []
    for model_name, group in merged.groupby("model_name"):
        group = group.sort_values("step")
        max_step = int(group["step"].max())
        baseline_mean = float(group["baseline_rmse"].mean())
        if not group["baseline_rmse"].notna().any():
            # Model present in the shocked curve but absent from the baseline —
            # cannot assess recovery; flag rather than report a bogus 0.
            LOGGER.warning("Recovery: no baseline overlap for %s — recovered_step set to NaN.", model_name)
            rows.append({
                "model_name": model_name, "baseline_rmse": float("nan"),
                "peak_rmse": float(group["rmse"].max()), "recovered_step": float("nan"),
                "max_step_observed": max_step, "still_recovering": True,
            })
            continue
        threshold = group["baseline_rmse"] * (1 + tolerance)
        exceed_steps = group.loc[group["rmse"] > threshold, "step"]  # NaN baseline → not counted
        if exceed_steps.empty:
            recovered_step = 0
            still_recovering = False
        else:
            last_exceed = int(exceed_steps.max())
            if last_exceed >= max_step:
                recovered_step = -1
                still_recovering = True
            else:
                recovered_step = last_exceed + 1
                still_recovering = False
        rows.append({
            "model_name": model_name,
            "baseline_rmse": baseline_mean,
            "peak_rmse": float(group["rmse"].max()),
            "recovered_step": recovered_step,
            "max_step_observed": max_step,
            "still_recovering": still_recovering,
        })
    return pd.DataFrame(rows).sort_values("recovered_step")


def evaluate_recovery(
    config: dict,
    frame: pd.DataFrame,
    backtester,
    feature_builder,
    model_factory,
    shocks: list,
    tolerance: float = 0.10,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    """Run the shock-recovery experiment on the last backtest fold.

    Returns ``(half_life_table, per_shock_curves, baseline_curve)``. ``shocks``
    is a list of :class:`~src.stability.shocks.ShockSpec`. Each model is fit once
    on the unshocked training window and evaluated one-step-ahead (with realised
    refresh) on both the clean and the shocked forecast window.
    """
    from dataclasses import replace

    from src.stability.shocks import apply_shock_to_window

    if not shocks:
        return pd.DataFrame(), {}, pd.DataFrame()
    splits = backtester.generate_splits(frame)
    if not splits:
        return pd.DataFrame(), {}, pd.DataFrame()
    split = splits[-1]
    seed = int(config["project"]["seed"])
    train = frame[frame["date"].isin(split["train_dates"])].copy()
    test_dates = split["test_dates"]
    artifacts = feature_builder.prepare_training_frame(train)
    feature_columns = artifacts.feature_columns

    models = model_factory(config)
    for model in models.values():
        try:
            model.fit(
                train_frame=artifacts.train_frame,
                feature_columns=feature_columns,
                categorical_columns=artifacts.categorical_columns,
                random_seed=seed,
            )
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.warning("Recovery: fit failed for a model (%s)", exc)

    def _curve(source_frame: pd.DataFrame) -> pd.DataFrame:
        preds = []
        for name, model in models.items():
            try:
                p = backtester._forecast_split(
                    full_frame=source_frame, train_frame=train, test_dates=test_dates,
                    model=model, feature_columns=feature_columns, noise_level=0.0,
                    split_id=0, feedback_actuals=True,
                )
            except Exception as exc:  # pragma: no cover - defensive
                LOGGER.warning("Recovery: forecast failed for %s (%s)", name, exc)
                continue
            if not p.empty:
                p["model_name"] = name
                preds.append(p)
        return per_step_rmse(pd.concat(preds, ignore_index=True)) if preds else pd.DataFrame()

    baseline_curve = _curve(frame)
    if baseline_curve.empty:
        return pd.DataFrame(), {}, pd.DataFrame()

    rows: list[pd.DataFrame] = []
    curves: dict[str, pd.DataFrame] = {}
    for spec in shocks:
        try:
            # Place the shock at the start of the forecast window so the full
            # horizon is available to observe recovery (the configured
            # start_fraction is calibrated for whole-series training shocks).
            shocked = apply_shock_to_window(frame, replace(spec, start_fraction=0.0), test_dates)
            shocked_curve = _curve(shocked)
            if shocked_curve.empty:
                continue
            curves[f"{spec.kind}_{spec.magnitude}"] = shocked_curve
            half_life = half_life_to_recovery(shocked_curve, baseline_curve, tolerance=tolerance)
            half_life["shock_kind"] = spec.kind
            half_life["shock_magnitude"] = spec.magnitude
            rows.append(half_life)
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.warning("Recovery failed for shock %s: %s", spec.kind, exc)
    half_life_table = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return half_life_table, curves, baseline_curve


def plot_recovery_curves(
    shock_results: dict[str, pd.DataFrame],
    baseline: pd.DataFrame,
    output_path,
) -> None:
    """One curve per (shock, model). Marks baseline RMSE as a horizontal line."""
    import matplotlib.pyplot as plt
    if not shock_results:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    base_per_model = baseline.groupby("model_name")["rmse"].mean() if not baseline.empty else pd.Series(dtype=float)
    for shock_label, frame in shock_results.items():
        for model_name, group in frame.groupby("model_name"):
            label = f"{shock_label} / {model_name}"
            ax.plot(group["step"], group["rmse"], marker="o", linewidth=1, alpha=0.7, label=label)
    for model, value in base_per_model.items():
        ax.axhline(value, color="grey", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Steps into forecast horizon (shock strikes at step 0)")
    ax.set_ylabel("RMSE")
    ax.set_title("Recovery curves after a shock during the forecast window")
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
