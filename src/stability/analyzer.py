from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import pandas as pd

from src.evaluation.backtesting import Backtester
from src.evaluation.metrics import evaluate_predictions
from src.stability.shocks import ShockSpec, apply_shock

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class _ScenarioRequest:
    scenario_type: str
    scenario_value: str
    frame: pd.DataFrame
    seed: int
    history_fraction: float = 1.0
    drop_feature_groups: tuple[str, ...] = ()
    noise_level: float = 0.0
    is_baseline: bool = False  # no-op scenario reproducing the unperturbed run


def _run_one(req: _ScenarioRequest, backtester: Backtester, models_factory: callable):
    result = backtester.run(
        frame=req.frame,
        models=models_factory(),
        random_seed=req.seed,
        history_fraction=req.history_fraction,
        drop_feature_groups=list(req.drop_feature_groups),
        noise_level=req.noise_level,
    )
    return req, result


class StabilityAnalyzer:
    """Run sensitivity studies and aggregate robustness metrics.

    Scenarios are executed in parallel when ``stability.n_jobs`` > 1 in the
    config; per-scenario results stream into ``outputs/checkpoints/`` so that a
    long thesis run can be resumed if interrupted.
    """

    def __init__(self, config: dict, backtester: Backtester):
        self.config = config
        self.backtester = backtester
        self.checkpoint_dir = None  # set externally before run() if desired
        self.n_jobs = int(self.config.get("stability", {}).get("n_jobs", 1))

    # ------------------------------------------------------------------
    # Segments and per-fold helpers (unchanged behaviour)
    # ------------------------------------------------------------------

    def assign_segments(self, frame: pd.DataFrame) -> pd.DataFrame:
        quantile = self.config["stability"]["volatility_quantile"]
        stats = (
            frame.groupby("series_id")["demand"]
            .agg(mean_demand="mean", std_demand="std")
            .reset_index()
        )
        stats["cv"] = stats["std_demand"] / stats["mean_demand"].replace(0, 1.0)
        threshold = stats["cv"].quantile(quantile)
        stats["segment"] = stats["cv"].apply(lambda value: "volatile" if value >= threshold else "calm")
        return frame.merge(stats[["series_id", "segment"]], on="series_id", how="left")

    def summarize_fold_stability(self, metrics: pd.DataFrame) -> pd.DataFrame:
        summary = (
            metrics.groupby("model_name")
            .agg(mean_rmse=("rmse", "mean"), std_rmse=("rmse", "std"), worst_rmse=("rmse", "max"))
            .reset_index()
        )
        summary["std_rmse"] = summary["std_rmse"].fillna(0.0)
        summary["cv_rmse"] = summary["std_rmse"] / summary["mean_rmse"].replace(0, 1.0)
        summary["worst_fold_degradation"] = (
            (summary["worst_rmse"] - summary["mean_rmse"]) / summary["mean_rmse"].replace(0, 1.0)
        )
        summary["scenario"] = "time_splits"
        return summary

    # ------------------------------------------------------------------
    # Scenario assembly + execution
    # ------------------------------------------------------------------

    def _build_requests(self, frame: pd.DataFrame) -> list[_ScenarioRequest]:
        seed = self.config["project"]["seed"]
        cfg = self.config["stability"]
        reqs: list[_ScenarioRequest] = []
        # A scenario is a *no-op baseline* when it reproduces the unperturbed run
        # (base seed / full history / no feature drop / zero noise). Those are
        # kept for the heatmap but flagged so the robustness aggregation does not
        # get its variance deflated by re-counting the baseline several times.
        for s in cfg.get("seeds", []):
            reqs.append(_ScenarioRequest("seed", f"seed_{s}", frame, int(s),
                                         is_baseline=(int(s) == int(seed))))
        for fr in cfg.get("history_fractions", []):
            reqs.append(_ScenarioRequest("history_fraction", str(fr), frame, seed,
                                         history_fraction=float(fr),
                                         is_baseline=(float(fr) == 1.0)))
        for groups in cfg.get("feature_groups_to_drop", []):
            label = "none" if not groups else "+".join(groups)
            reqs.append(_ScenarioRequest("feature_drop", label, frame, seed,
                                         drop_feature_groups=tuple(groups or ()),
                                         is_baseline=(not groups)))
        for nl in cfg.get("noise_levels", []):
            reqs.append(_ScenarioRequest("feature_noise", str(nl), frame, seed,
                                         noise_level=float(nl),
                                         is_baseline=(float(nl) == 0.0)))
        for shock_cfg in cfg.get("shocks", []) or []:
            spec = ShockSpec(**shock_cfg)
            shocked = apply_shock(frame, spec)
            label = f"{spec.kind}_{spec.magnitude}"
            reqs.append(_ScenarioRequest("shock", label, shocked, seed))
        return reqs

    def run(
        self,
        frame: pd.DataFrame,
        models_factory: callable,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        requests = self._build_requests(frame)
        scenario_rows: list[pd.DataFrame] = []
        segment_rows: list[pd.DataFrame] = []

        # Stability scenarios are independent full backtests, so they parallelise
        # cleanly. We use the PROCESS-based loky backend (not threads): the heavy
        # per-scenario work includes GIL-bound statsmodels fits, which threads
        # cannot speed up. joblib auto-disables nested parallelism inside the
        # workers, so each scenario runs single-threaded internally and the
        # cores are spent across scenarios instead. Results are identical to the
        # sequential path (each scenario is deterministic). Falls back to
        # sequential on any backend/pickling failure. Opt in via stability.n_jobs.
        if self.n_jobs > 1 and len(requests) > 1:
            try:
                from joblib import Parallel, delayed
                results = Parallel(n_jobs=self.n_jobs, backend="loky")(
                    delayed(_run_one)(req, self.backtester, models_factory) for req in requests
                )
            except Exception as exc:
                LOGGER.warning("Parallel scenarios failed (%s); falling back to sequential.", exc)
                results = [_run_one(req, self.backtester, models_factory) for req in requests]
        else:
            results = [_run_one(req, self.backtester, models_factory) for req in requests]

        for req, result in results:
            self._maybe_checkpoint(req, result)
            summary = self._summarize_scenario(
                result.metrics, req.scenario_type, req.scenario_value, req.is_baseline
            )
            scenario_rows.append(summary)
            segment_rows.append(
                self._segment_scenario_summary(frame, result.predictions, req.scenario_type, req.scenario_value)
            )

        if not scenario_rows:
            return pd.DataFrame(), pd.DataFrame()
        return pd.concat(scenario_rows, ignore_index=True), pd.concat(segment_rows, ignore_index=True)

    def _maybe_checkpoint(self, req: _ScenarioRequest, result) -> None:
        if not self.checkpoint_dir:
            return
        try:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            path = os.path.join(
                self.checkpoint_dir, f"scenario_{req.scenario_type}_{req.scenario_value}.parquet",
            )
            if not result.predictions.empty:
                result.predictions.to_parquet(path, index=False)
        except Exception as exc:
            LOGGER.debug("Checkpoint failed for %s: %s", req.scenario_value, exc)

    def _summarize_scenario(self, metrics: pd.DataFrame, scenario_type: str,
                            scenario_value: str, is_baseline: bool = False) -> pd.DataFrame:
        summary = (
            metrics.groupby("model_name")
            .agg(mean_rmse=("rmse", "mean"), std_rmse=("rmse", "std"), worst_rmse=("rmse", "max"))
            .reset_index()
            .sort_values("mean_rmse")
        )
        summary["std_rmse"] = summary["std_rmse"].fillna(0.0)
        summary["cv_rmse"] = summary["std_rmse"] / summary["mean_rmse"].replace(0, 1.0)
        summary["worst_fold_degradation"] = (
            (summary["worst_rmse"] - summary["mean_rmse"]) / summary["mean_rmse"].replace(0, 1.0)
        )
        summary["scenario"] = scenario_type
        summary["scenario_value"] = scenario_value
        summary["is_baseline"] = bool(is_baseline)
        summary["rank"] = range(1, len(summary) + 1)
        return summary

    def _segment_scenario_summary(
        self,
        frame: pd.DataFrame,
        predictions: pd.DataFrame,
        scenario_type: str,
        scenario_value: str,
    ) -> pd.DataFrame:
        segmented = self.assign_segments(frame)[["series_id", "segment"]].drop_duplicates()
        merged = predictions.merge(segmented, on="series_id", how="left")
        rows: list[dict[str, object]] = []
        for (model_name, segment), group in merged.groupby(["model_name", "segment"]):
            metrics = evaluate_predictions(group)
            rows.append(
                {
                    "model_name": model_name,
                    "segment": segment,
                    "scenario": scenario_type,
                    "scenario_value": scenario_value,
                    "rmse": metrics["rmse"],
                    "mae": metrics["mae"],
                }
            )
        return pd.DataFrame(rows)


def compute_rank_stability(stability_summary: pd.DataFrame) -> pd.DataFrame:
    if stability_summary.empty:
        return pd.DataFrame(columns=["model_name", "rank_std", "rank_min", "rank_max"])
    # Exclude no-op baseline scenarios so rank stability reflects genuine
    # perturbations only (re-counting the unperturbed run would artificially
    # shrink the rank spread and overstate stability).
    work = stability_summary
    if "is_baseline" in work.columns:
        perturbations = work[~work["is_baseline"].astype(bool)]
        if perturbations["scenario_value"].nunique() >= 2:
            work = perturbations
    rank_summary = (
        work.groupby("model_name")["rank"]
        .agg(rank_std="std", rank_min="min", rank_max="max")
        .reset_index()
    )
    rank_summary["rank_std"] = rank_summary["rank_std"].fillna(0.0)
    return rank_summary


def build_segment_stability_table(
    baseline_segment_summary: pd.DataFrame,
    scenario_segment_summary: pd.DataFrame,
) -> pd.DataFrame:
    baseline = baseline_segment_summary.rename(
        columns={"rmse": "baseline_rmse", "mae": "baseline_mae"}
    )[["model_name", "segment", "baseline_rmse", "baseline_mae"]]
    merged = scenario_segment_summary.merge(baseline, on=["model_name", "segment"], how="left")
    merged["rmse_delta"] = merged["rmse"] - merged["baseline_rmse"]
    merged["mae_delta"] = merged["mae"] - merged["baseline_mae"]
    summary = (
        merged.groupby(["model_name", "segment"])
        .agg(
            mean_rmse=("rmse", "mean"),
            mean_rmse_delta=("rmse_delta", "mean"),
            worst_rmse_delta=("rmse_delta", "max"),
            mean_mae_delta=("mae_delta", "mean"),
        )
        .reset_index()
        .sort_values(["segment", "mean_rmse"])
    )
    return summary
