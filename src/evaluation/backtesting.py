from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate_predictions
from src.features.builder import FeatureBuilder

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class BacktestResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    feature_importance: pd.DataFrame
    feature_columns: list[str]


class Backtester:
    """Run rolling or expanding-window backtests with recursive multi-step forecasting."""

    def __init__(self, config: dict, feature_builder: FeatureBuilder):
        self.config = config
        self.feature_builder = feature_builder

    def generate_splits(self, frame: pd.DataFrame) -> list[dict[str, object]]:
        """Generate time-based splits using global dates."""
        unique_dates = pd.Index(sorted(frame["date"].drop_duplicates()))
        bt_cfg = self.config["backtesting"]
        horizon = bt_cfg["horizon"]
        step = bt_cfg["step"]
        train_window = bt_cfg["train_window"]
        n_splits = bt_cfg["n_splits"]
        expanding = bt_cfg.get("expanding", False)

        max_start = len(unique_dates) - horizon - (n_splits - 1) * step
        start_train_end = max(train_window, max_start)
        train_ends = [start_train_end + split_index * step for split_index in range(n_splits)]

        splits: list[dict[str, object]] = []
        for split_index, train_end_idx in enumerate(train_ends):
            if train_end_idx + horizon > len(unique_dates):
                break
            train_start_idx = 0 if expanding else max(0, train_end_idx - train_window)
            train_dates = unique_dates[train_start_idx:train_end_idx]
            test_dates = unique_dates[train_end_idx : train_end_idx + horizon]
            splits.append(
                {
                    "split_id": split_index,
                    "train_start": train_dates[0],
                    "train_end": train_dates[-1],
                    "test_start": test_dates[0],
                    "test_end": test_dates[-1],
                    "train_dates": set(train_dates),
                    "test_dates": list(test_dates),
                }
            )
        return splits

    def run(
        self,
        frame: pd.DataFrame,
        models: dict[str, object],
        random_seed: int,
        history_fraction: float = 1.0,
        drop_feature_groups: list[str] | None = None,
        noise_level: float = 0.0,
    ) -> BacktestResult:
        """Run backtesting and return predictions, metrics, and feature importances."""
        drop_feature_groups = drop_feature_groups or []
        base_train_artifacts = self.feature_builder.prepare_training_frame(frame)
        feature_columns = self._select_feature_columns(base_train_artifacts.feature_columns, base_train_artifacts.feature_groups, drop_feature_groups)

        all_predictions: list[pd.DataFrame] = []
        metrics_rows: list[dict[str, object]] = []
        feature_importance_rows: list[pd.DataFrame] = []
        splits = self.generate_splits(frame)

        for split in splits:
            split_train = frame[frame["date"].isin(split["train_dates"])].copy()
            if history_fraction < 1.0:
                split_train = self._shorten_history(split_train, history_fraction)
            train_artifacts = self.feature_builder.prepare_training_frame(split_train)
            train_feature_columns = self._select_feature_columns(
                train_artifacts.feature_columns,
                train_artifacts.feature_groups,
                drop_feature_groups,
            )
            train_frame = train_artifacts.train_frame
            for model_name, model in models.items():
                LOGGER.info("Training %s on split %s", model_name, split["split_id"])
                model.fit(
                    train_frame=train_frame,
                    feature_columns=train_feature_columns,
                    categorical_columns=train_artifacts.categorical_columns,
                    random_seed=random_seed,
                )
                split_predictions = self._forecast_split(
                    full_frame=frame,
                    train_frame=split_train,
                    test_dates=split["test_dates"],
                    model=model,
                    feature_columns=train_feature_columns,
                    noise_level=noise_level,
                    split_id=split["split_id"],
                )
                split_predictions["model_name"] = model_name
                all_predictions.append(split_predictions)
                mase_seasonality = int(self.config.get("metrics", {}).get("mase_seasonality", 7))
                metrics = evaluate_predictions(
                    split_predictions, insample=split_train, seasonality=mase_seasonality
                )
                metrics_rows.append(
                    {
                        "model_name": model_name,
                        "split_id": split["split_id"],
                        "train_start": split["train_start"],
                        "train_end": split["train_end"],
                        "test_start": split["test_start"],
                        "test_end": split["test_end"],
                        **metrics,
                    }
                )
                importance = model.get_feature_importance(train_feature_columns)
                if not importance.empty:
                    importance["model_name"] = model_name
                    importance["split_id"] = split["split_id"]
                    feature_importance_rows.append(importance)

        predictions = pd.concat(all_predictions, ignore_index=True) if all_predictions else pd.DataFrame()
        metrics_frame = pd.DataFrame(metrics_rows)
        feature_importance = (
            pd.concat(feature_importance_rows, ignore_index=True) if feature_importance_rows else pd.DataFrame()
        )
        return BacktestResult(
            predictions=predictions,
            metrics=metrics_frame,
            feature_importance=feature_importance,
            feature_columns=feature_columns,
        )

    def _forecast_split(
        self,
        full_frame: pd.DataFrame,
        train_frame: pd.DataFrame,
        test_dates: list[pd.Timestamp],
        model: object,
        feature_columns: list[str],
        noise_level: float,
        split_id: int,
        feedback_actuals: bool = False,
    ) -> pd.DataFrame:
        """Vectorised recursive multi-step forecast.

        For each forecast date, we build feature rows for every series at once
        and call ``model.predict`` on the batch. Compared with the previous
        cell-by-cell loop this is an order of magnitude faster on large
        ``dept_store``-sized runs because we skip ~``n_series`` ``DataFrame``
        constructions per date.

        ``feedback_actuals`` controls what is appended to each series' recursive
        history after a step: ``False`` (default) feeds back the model's own
        prediction — the standard recursive multi-step regime used for the main
        backtest; ``True`` feeds back the realised demand from ``full_frame`` —
        a one-step-ahead-with-refresh regime used by the recovery analysis so
        that a model genuinely "sees" a shock as it unfolds and can react to it.
        """
        rng = np.random.default_rng(self.config["project"]["seed"] + split_id)

        exog_frame = full_frame[full_frame["date"].isin(test_dates)].copy()
        exog_lookup: dict[tuple[str, pd.Timestamp], dict] = {
            (row.series_id, row.date): row._asdict()
            for row in exog_frame.itertuples(index=False)
        }
        actual_lookup = {
            (row.series_id, row.date): float(row.demand)
            for row in exog_frame[["series_id", "date", "demand"]].itertuples(index=False)
        }

        history_per_series: dict[str, list[float]] = {
            series_id: g.sort_values("date")["demand"].astype(float).tolist()
            for series_id, g in train_frame.groupby("series_id")
        }
        series_ids = list(history_per_series.keys())
        records: list[dict[str, object]] = []

        for forecast_date in test_dates:
            batch_rows: list[dict[str, object]] = []
            batch_series: list[str] = []
            for sid in series_ids:
                exog_row = exog_lookup.get((sid, forecast_date))
                if exog_row is None:
                    continue
                feature_row = self.feature_builder.make_future_feature_row(
                    history_per_series[sid], exog_row, forecast_date,
                )
                batch_rows.append(feature_row)
                batch_series.append(sid)
            if not batch_rows:
                continue
            feature_frame = pd.DataFrame(batch_rows).reindex(columns=feature_columns, fill_value=0.0)
            if noise_level > 0:
                feature_frame = self._apply_feature_noise(feature_frame, noise_level, rng)
            feature_frame["series_id"] = batch_series
            feature_frame["date"] = forecast_date

            preds = np.asarray(model.predict(feature_frame), dtype=float)
            preds = np.clip(preds, 0.0, None)

            for sid, predicted in zip(batch_series, preds):
                actual = actual_lookup[(sid, forecast_date)]
                records.append(
                    {
                        "split_id": split_id,
                        "series_id": sid,
                        "date": forecast_date,
                        "actual": actual,
                        "prediction": float(predicted),
                    }
                )
                history_per_series[sid].append(actual if feedback_actuals else float(predicted))

        return pd.DataFrame(records)

    @staticmethod
    def _shorten_history(train_frame: pd.DataFrame, history_fraction: float) -> pd.DataFrame:
        shortened_parts: list[pd.DataFrame] = []
        for _, series_frame in train_frame.groupby("series_id"):
            cutoff = max(1, int(len(series_frame) * history_fraction))
            shortened_parts.append(series_frame.sort_values("date").tail(cutoff))
        return pd.concat(shortened_parts, ignore_index=True)

    @staticmethod
    def _select_feature_columns(
        feature_columns: list[str],
        feature_groups: dict[str, list[str]],
        drop_feature_groups: list[str],
    ) -> list[str]:
        drop_columns: set[str] = set()
        for group in drop_feature_groups:
            drop_columns.update(feature_groups.get(group, []))
        return [column for column in feature_columns if column not in drop_columns]

    @staticmethod
    def _apply_feature_noise(
        feature_frame: pd.DataFrame,
        noise_level: float,
        rng: np.random.Generator,
    ) -> pd.DataFrame:
        noisy = feature_frame.copy()
        numeric_columns = noisy.select_dtypes(include=["number"]).columns
        for column in numeric_columns:
            base_value = float(noisy[column].abs().mean()) if not noisy[column].empty else 0.0
            scale = max(base_value, 1.0)
            noisy[column] = noisy[column] + rng.normal(0.0, scale * noise_level, size=len(noisy))
        return noisy
