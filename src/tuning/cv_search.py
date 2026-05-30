"""Time-series-aware random search for ML models.

Per model, splits the prepared training frame chronologically (TimeSeriesSplit
on global dates), evaluates random parameter combinations against RMSE on
the validation fold, and returns the best configuration. The result is
written to ``outputs/best_hparams.json`` so the next pipeline run can pick
the tuned parameters up.

Tuning is opt-in (``tuning.enabled: true`` in YAML) — for thesis runs you
flip it on once, regenerate ``best_hparams.json``, and then keep it off
during the heavy backtest to save wall-clock time.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.evaluation.metrics import root_mean_squared_error
from src.features.builder import FeatureArtifacts, FeatureBuilder

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class TuningResult:
    model_name: str
    best_params: dict[str, Any]
    best_score: float
    history: list[dict[str, Any]]


def _sample_params(spec: dict[str, list], rng: np.random.Generator) -> dict[str, Any]:
    sampled: dict[str, Any] = {}
    for name, values in spec.items():
        sampled[name] = rng.choice(values).item() if hasattr(rng.choice(values), "item") else rng.choice(values)
    return sampled


def _ensure_native(value: Any) -> Any:
    """Convert numpy scalars to Python natives for JSON serialisation."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def random_search_model(
    factory: Callable[[dict], Any],
    artifacts: FeatureArtifacts,
    param_spec: dict[str, list],
    n_iter: int = 20,
    n_splits: int = 3,
    random_seed: int = 42,
    model_name: str = "model",
) -> TuningResult:
    """Random search with TimeSeriesSplit on already-prepared features.

    ``factory(params)`` must return a fresh, fit-ready model instance.
    """
    rng = np.random.default_rng(random_seed)
    df = artifacts.train_frame.sort_values(["date", "series_id"]).reset_index(drop=True)
    splits = list(TimeSeriesSplit(n_splits=n_splits).split(df))

    history: list[dict[str, Any]] = []
    best_score = float("inf")
    best_params: dict[str, Any] | None = None
    for trial in range(n_iter):
        params = {k: _ensure_native(v) for k, v in _sample_params(param_spec, rng).items()}
        scores: list[float] = []
        for train_idx, val_idx in splits:
            train_part = df.iloc[train_idx]
            val_part = df.iloc[val_idx]
            model = factory(params)
            try:
                model.fit(
                    train_frame=train_part,
                    feature_columns=artifacts.feature_columns,
                    categorical_columns=artifacts.categorical_columns,
                    random_seed=random_seed,
                )
                preds = model.predict(val_part[artifacts.feature_columns])
                score = root_mean_squared_error(val_part["demand"].to_numpy(), preds.to_numpy())
            except Exception as exc:  # pragma: no cover
                LOGGER.warning("trial %d (%s) failed: %s", trial, model_name, exc)
                score = float("inf")
            scores.append(score)
        mean_score = float(np.mean(scores))
        history.append({"trial": trial, "params": params, "score": mean_score})
        if mean_score < best_score:
            best_score = mean_score
            best_params = params
        LOGGER.info("[%s] trial %d -> %.4f (best %.4f)", model_name, trial, mean_score, best_score)

    return TuningResult(
        model_name=model_name,
        best_params=best_params or {},
        best_score=best_score,
        history=history,
    )


def run_tuning(
    config: dict,
    frame: pd.DataFrame,
) -> dict[str, TuningResult]:
    """Tune the models listed under ``tuning.models`` in the config."""
    tuning_cfg = config.get("tuning", {})
    if not tuning_cfg.get("enabled"):
        return {}
    feature_builder = FeatureBuilder(config)
    artifacts = feature_builder.prepare_training_frame(frame)
    n_iter = int(tuning_cfg.get("n_iter", 20))
    n_splits = int(tuning_cfg.get("n_splits", 3))
    random_seed = int(config["project"]["seed"])

    from src.models.ml import (
        ElasticNetForecastModel,
        GradientBoostingForecastModel,
        LightGBMForecastModel,
        RandomForestForecastModel,
    )

    factories: dict[str, Callable[[dict], Any]] = {
        "elastic_net": lambda p: ElasticNetForecastModel(**p),
        "random_forest": lambda p: RandomForestForecastModel(n_jobs=-1, **p),
        "gradient_boosting": lambda p: GradientBoostingForecastModel(**p),
        "lightgbm": lambda p: LightGBMForecastModel(n_jobs=-1, **p),
    }

    grids: dict[str, dict[str, list]] = tuning_cfg.get("grids", {})

    results: dict[str, TuningResult] = {}
    for model_name in tuning_cfg.get("models", []):
        if model_name not in factories or model_name not in grids:
            LOGGER.warning("Skipping %s: no factory or grid", model_name)
            continue
        results[model_name] = random_search_model(
            factory=factories[model_name],
            artifacts=artifacts,
            param_spec=grids[model_name],
            n_iter=n_iter,
            n_splits=n_splits,
            random_seed=random_seed,
            model_name=model_name,
        )
    return results
