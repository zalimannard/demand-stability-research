"""Cross-horizon stability evaluation.

:func:`run_horizon_sweep` re-runs the backtester for several forecast horizons
and returns one :class:`HorizonRun` per horizon, plus a comparison table that
shows whether the *ranking* of models is stable across horizons — a direct
probe of stability under a changing forecasting task.
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.evaluation.backtesting import Backtester
from src.features.builder import FeatureBuilder

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class HorizonRun:
    horizon: int
    metrics: pd.DataFrame
    predictions: pd.DataFrame


def run_horizon_sweep(
    config: dict,
    frame: pd.DataFrame,
    horizons: list[int],
    model_factory,
) -> tuple[list[HorizonRun], pd.DataFrame]:
    """Run the backtester at each horizon and return per-horizon metrics + ranking comparison.

    ``model_factory`` must accept a config dict and return a fresh ``{name: model}``
    mapping. The per-horizon config is passed in so that horizon-aware models
    (ARIMA/ETS/Theta, which forecast a fixed-length vector at fit time) are built
    with the *swept* horizon rather than the base config's horizon.
    """
    runs: list[HorizonRun] = []
    rank_rows: list[dict] = []
    for h in horizons:
        cfg = copy.deepcopy(config)
        cfg["backtesting"]["horizon"] = int(h)
        # Step ≤ horizon avoids overlapping splits; clamp.
        cfg["backtesting"]["step"] = min(cfg["backtesting"].get("step", h), h)
        feature_builder = FeatureBuilder(cfg)
        backtester = Backtester(cfg, feature_builder)
        result = backtester.run(frame=frame, models=model_factory(cfg),
                                random_seed=cfg["project"]["seed"])
        runs.append(HorizonRun(horizon=int(h), metrics=result.metrics, predictions=result.predictions))
        ranking = (
            result.metrics.groupby("model_name")["rmse"].mean()
            .sort_values().reset_index()
        )
        ranking["rank"] = np.arange(1, len(ranking) + 1)
        ranking["horizon"] = int(h)
        rank_rows.append(ranking)
    rank_frame = pd.concat(rank_rows, ignore_index=True) if rank_rows else pd.DataFrame()
    return runs, rank_frame
