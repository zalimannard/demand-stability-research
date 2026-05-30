from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from src.models.base import ForecastModel

LOGGER = logging.getLogger(__name__)


class WeightedEnsembleForecastModel(ForecastModel):
    """Weighted-average ensemble with fixed weights from config."""

    def __init__(self, members: dict[str, ForecastModel], weights: dict[str, float]):
        self.model_name = "ensemble"
        self.members = members
        self.weights = weights

    def fit(
        self,
        train_frame: pd.DataFrame,
        feature_columns: list[str],
        categorical_columns: list[str],
        random_seed: int,
    ) -> None:
        for model in self.members.values():
            model.fit(
                train_frame=train_frame,
                feature_columns=feature_columns,
                categorical_columns=categorical_columns,
                random_seed=random_seed,
            )

    def predict(self, feature_frame: pd.DataFrame) -> pd.Series:
        weighted_sum = None
        total_weight = sum(self.weights.values()) or 1.0
        for model_name, model in self.members.items():
            prediction = model.predict(feature_frame) * self.weights.get(model_name, 0.0)
            weighted_sum = prediction if weighted_sum is None else weighted_sum.add(prediction, fill_value=0.0)
        return (weighted_sum / total_weight).clip(lower=0.0)


class StackingEnsembleForecastModel(ForecastModel):
    """Stacking ensemble: weights fitted via non-negative least squares on a
    held-out portion of the training window.

    The training window is split into stack_train (first 1-stack_holdout
    fraction) and stack_val (last stack_holdout fraction). Each base learner
    is fit on stack_train and predicts stack_val; NNLS finds the optimal
    weight combination over base predictions to match val targets, with
    the constraint that weights are non-negative (for interpretability).

    The final base learners are then re-fitted on the full training window
    using the discovered weights — a standard one-shot stacking recipe.
    """

    def __init__(
        self,
        members: dict[str, ForecastModel],
        stack_holdout: float = 0.2,
        normalise: bool = True,
    ):
        self.model_name = "ensemble"
        self.members = members
        self.stack_holdout = stack_holdout
        self.normalise = normalise
        self.weights: dict[str, float] = {name: 1.0 / len(members) for name in members}

    def fit(
        self,
        train_frame: pd.DataFrame,
        feature_columns: list[str],
        categorical_columns: list[str],
        random_seed: int,
    ) -> None:
        # Stack holdout MUST be a chronological tail across series, not a row-position
        # tail (which would land on the alphabetically-last series). We slice by
        # unique dates instead.
        if "date" in train_frame.columns:
            unique_dates = pd.Index(sorted(train_frame["date"].drop_duplicates()))
            split_idx = max(1, int(len(unique_dates) * (1 - self.stack_holdout)))
            train_dates = set(unique_dates[:split_idx])
            stack_train = train_frame[train_frame["date"].isin(train_dates)]
            stack_val = train_frame[~train_frame["date"].isin(train_dates)]
        else:
            ordered = train_frame.sort_values(["series_id"])
            cutoff = max(1, int(len(ordered) * (1 - self.stack_holdout)))
            stack_train = ordered.iloc[:cutoff]
            stack_val = ordered.iloc[cutoff:]

        if stack_val.empty or len(self.members) < 2:
            LOGGER.warning("Stacking holdout empty — falling back to equal weights")
        else:
            preds = []
            names = list(self.members)
            for name in names:
                model = self.members[name]
                model.fit(
                    train_frame=stack_train,
                    feature_columns=feature_columns,
                    categorical_columns=categorical_columns,
                    random_seed=random_seed,
                )
                cols = list(feature_columns) + [c for c in ("series_id", "date") if c in stack_val.columns]
                pred = model.predict(stack_val[cols])
                preds.append(np.asarray(pred, dtype=float))
            X = np.column_stack(preds)
            y = stack_val["demand"].to_numpy(dtype=float)
            try:
                w, _ = nnls(X, y)
                if w.sum() > 0:
                    if self.normalise:
                        w = w / w.sum()
                    self.weights = {name: float(w[idx]) for idx, name in enumerate(names)}
                LOGGER.info("Stacking weights: %s", self.weights)
            except Exception as exc:  # pragma: no cover
                LOGGER.warning("NNLS failed (%s) — keeping equal weights", exc)

        for model in self.members.values():
            model.fit(
                train_frame=train_frame,
                feature_columns=feature_columns,
                categorical_columns=categorical_columns,
                random_seed=random_seed,
            )

    def predict(self, feature_frame: pd.DataFrame) -> pd.Series:
        weighted_sum = None
        for name, model in self.members.items():
            pred = model.predict(feature_frame) * self.weights.get(name, 0.0)
            weighted_sum = pred if weighted_sum is None else weighted_sum.add(pred, fill_value=0.0)
        return weighted_sum.clip(lower=0.0)

