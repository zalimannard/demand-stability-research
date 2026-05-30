from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


BASE_CATEGORICAL_COLUMNS = [
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "event_name_1",
    "event_type_1",
]


@dataclass(slots=True)
class FeatureArtifacts:
    train_frame: pd.DataFrame
    feature_columns: list[str]
    categorical_columns: list[str]
    numeric_columns: list[str]
    feature_groups: dict[str, list[str]]


class FeatureBuilder:
    """Create time-series features for model training and recursive inference.

    A small in-process cache (keyed on the frame's identity tuple) avoids
    rebuilding the lag/rolling/Fourier matrix when the same frame is passed in
    repeatedly across stability scenarios.
    """

    def __init__(self, config: dict):
        self.config = config
        self.lag_days = config["features"]["lag_days"]
        self.rolling_windows = config["features"]["rolling_windows"]
        self.fourier_periods = config["features"].get("fourier_periods", [])
        self.fourier_orders = int(config["features"].get("fourier_orders", 2))
        self.use_cross_series = bool(config["features"].get("use_cross_series_features", False))
        self.use_time_since_event = bool(config["features"].get("use_time_since_event", False))
        self.use_log_target = bool(config["features"].get("use_log_target", False))
        self._cache: dict[tuple[int, int, str, str], FeatureArtifacts] = {}
        self._cache_max = 8

    def prepare_training_frame(self, frame: pd.DataFrame) -> FeatureArtifacts:
        """Build lagged features from historical data (memoised by content).

        The cache key is a cheap *content* fingerprint (row count, series count,
        demand sum/endpoints, date span) rather than ``id(frame)``. Keying on the
        object id is unsafe because CPython recycles ids of garbage-collected
        objects, so a fresh frame could alias a stale cache entry; a content
        fingerprint also lets two equal frames legitimately share the result.
        """
        if len(frame):
            demand = frame["demand"].to_numpy(dtype=float)
            cache_key = (
                len(frame),
                int(frame["series_id"].nunique()),
                float(np.nansum(demand)),
                float(demand[0]), float(demand[-1]),
                str(frame["date"].min()), str(frame["date"].max()),
            )
        else:
            cache_key = (0,)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        df = frame.sort_values(["series_id", "date"]).copy()
        grouped = df.groupby("series_id", group_keys=False)

        for lag in self.lag_days:
            df[f"lag_{lag}"] = grouped["demand"].shift(lag)

        for window in self.rolling_windows:
            shifted = grouped["demand"].shift(1)
            df[f"rolling_mean_{window}"] = shifted.groupby(df["series_id"]).transform(
                lambda series: series.rolling(window, min_periods=window).mean()
            )
            df[f"rolling_std_{window}"] = shifted.groupby(df["series_id"]).transform(
                lambda series: series.rolling(window, min_periods=window).std()
            )
            df[f"rolling_median_{window}"] = shifted.groupby(df["series_id"]).transform(
                lambda series: series.rolling(window, min_periods=window).median()
            )
            df[f"zero_ratio_{window}"] = shifted.groupby(df["series_id"]).transform(
                lambda series: (series == 0).rolling(window, min_periods=window).mean()
            )

        self._add_calendar_features(df)
        self._add_price_features(df)
        self._add_volatility_features(df)
        self._add_fourier_features(df)
        if self.use_cross_series:
            self._add_cross_series_features(df)
        if self.use_time_since_event:
            self._add_time_since_event_features(df)
        df["promo_flag"] = (df["event_type_1"].fillna("None") != "None").astype(int)
        df["snap_any"] = df[["snap_CA", "snap_TX", "snap_WI"]].fillna(0).max(axis=1)
        df["is_zero_demand"] = (df["demand"] == 0).astype(int)

        numeric_columns = [
            column
            for column in df.columns
            if column
            not in {
                "series_id",
                "date",
                "demand",
                *BASE_CATEGORICAL_COLUMNS,
            }
        ]
        categorical_columns = [column for column in BASE_CATEGORICAL_COLUMNS if column in df.columns]
        for column in categorical_columns:
            df[column] = df[column].fillna("None").astype(str)

        df[numeric_columns] = df[numeric_columns].replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=[f"lag_{max(self.lag_days)}"]).fillna(0.0)

        feature_groups = {
            "lag": [column for column in numeric_columns if column.startswith("lag_")],
            "rolling": [column for column in numeric_columns if column.startswith("rolling_")],
            "calendar": ["day_of_week", "week_of_year", "month", "quarter", "is_weekend"],
            "price": [column for column in numeric_columns if column.startswith("price_") or column == "sell_price"],
            "volatility": [column for column in numeric_columns if "volatility" in column or column.startswith("zero_ratio_")],
            "fourier": [column for column in numeric_columns if column.startswith("fourier_")],
            "cross_series": [column for column in numeric_columns if column.startswith("xs_")],
            "events_time": [column for column in numeric_columns if column.startswith("days_since_") or column.startswith("days_until_")],
        }
        feature_columns = categorical_columns + numeric_columns
        artifacts = FeatureArtifacts(
            train_frame=df,
            feature_columns=feature_columns,
            categorical_columns=categorical_columns,
            numeric_columns=numeric_columns,
            feature_groups=feature_groups,
        )
        if len(self._cache) >= self._cache_max:
            self._cache.pop(next(iter(self._cache)))
        self._cache[cache_key] = artifacts
        return artifacts

    def make_future_feature_row(
        self,
        history: list[float],
        series_context: dict[str, object],
        forecast_date: pd.Timestamp,
    ) -> dict[str, object]:
        """Build one recursive feature row for a future timestamp."""
        row: dict[str, object] = {"date": forecast_date, **series_context}
        self._fill_lag_features(row, history)
        self._fill_rolling_features(row, history)
        self._fill_calendar_values(row, forecast_date)
        self._fill_price_values(row, history, series_context)
        self._fill_volatility_values(row, history)
        self._fill_fourier_values(row, forecast_date)
        # Cross-series and time-since-event features cannot be reconstructed
        # without the global frame; the backtester reindexes missing columns
        # to 0.0 before predict, which is a benign approximation here.
        row["promo_flag"] = int(str(series_context.get("event_type_1", "None")) != "None")
        row["snap_any"] = int(
            max(
                float(series_context.get("snap_CA", 0) or 0),
                float(series_context.get("snap_TX", 0) or 0),
                float(series_context.get("snap_WI", 0) or 0),
            )
        )
        row["is_zero_demand"] = int(history[-1] == 0 if history else 0)
        for column in BASE_CATEGORICAL_COLUMNS:
            if column in row:
                row[column] = str(row[column] if row[column] is not None else "None")
        return row

    def _add_calendar_features(self, df: pd.DataFrame) -> None:
        self._fill_calendar_values_on_series(df)

    def _add_price_features(self, df: pd.DataFrame) -> None:
        grouped = df.groupby("series_id", group_keys=False)
        df["sell_price"] = df.get("sell_price", 0.0)
        df["price_lag_1"] = grouped["sell_price"].shift(1).fillna(df["sell_price"])
        df["price_change_1"] = df["sell_price"] - df["price_lag_1"]
        df["price_ratio_7"] = df["sell_price"] / grouped["sell_price"].shift(7).replace(0, np.nan)
        df["price_ratio_7"] = df["price_ratio_7"].fillna(1.0)

    def _add_fourier_features(self, df: pd.DataFrame) -> None:
        if not self.fourier_periods:
            return
        day_of_year = df["date"].dt.dayofyear.astype(float)
        for period in self.fourier_periods:
            for order in range(1, self.fourier_orders + 1):
                df[f"fourier_sin_{int(period)}_{order}"] = np.sin(2 * np.pi * order * day_of_year / float(period))
                df[f"fourier_cos_{int(period)}_{order}"] = np.cos(2 * np.pi * order * day_of_year / float(period))

    def _add_cross_series_features(self, df: pd.DataFrame) -> None:
        """Average lag-7 demand within dept and store on the same date.

        Captures category-level seasonal pulses without leaking the target:
        we use the lag_7 column already present.
        """
        if "lag_7" not in df.columns:
            return
        if "dept_id" in df.columns:
            df["xs_dept_lag7_mean"] = (
                df.groupby(["dept_id", "date"])["lag_7"].transform("mean").fillna(0.0)
            )
        if "store_id" in df.columns:
            df["xs_store_lag7_mean"] = (
                df.groupby(["store_id", "date"])["lag_7"].transform("mean").fillna(0.0)
            )

    def _add_time_since_event_features(self, df: pd.DataFrame) -> None:
        """Days since the most recent promo / event for each series."""
        if "event_type_1" not in df.columns:
            return
        work = df.sort_values(["series_id", "date"])
        is_event = (work["event_type_1"].fillna("None") != "None").astype(int)
        # days since last event: increment counter, reset at event.
        days_since: list[int] = []
        last_event_per_series: dict[str, pd.Timestamp | None] = {}
        for series_id, date, event in zip(work["series_id"], work["date"], is_event):
            last = last_event_per_series.get(series_id)
            if event == 1:
                last_event_per_series[series_id] = date
                days_since.append(0)
            elif last is None:
                days_since.append(365)
            else:
                days_since.append(int((date - last).days))
        df["days_since_event"] = pd.Series(days_since, index=work.index).reindex(df.index).fillna(365).astype(int)

    def _add_volatility_features(self, df: pd.DataFrame) -> None:
        grouped = df.groupby("series_id", group_keys=False)
        shifted = grouped["demand"].shift(1)
        df["demand_volatility_28"] = shifted.groupby(df["series_id"]).transform(
            lambda series: series.rolling(28, min_periods=14).std()
        )
        df["demand_mean_28"] = shifted.groupby(df["series_id"]).transform(
            lambda series: series.rolling(28, min_periods=14).mean()
        )
        df["volatility_ratio_28"] = df["demand_volatility_28"] / df["demand_mean_28"].replace(0, np.nan)
        df["volatility_ratio_28"] = df["volatility_ratio_28"].fillna(0.0)

    @staticmethod
    def _fill_calendar_values_on_series(df: pd.DataFrame) -> None:
        df["day_of_week"] = df["date"].dt.dayofweek
        df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
        df["month"] = df["date"].dt.month
        df["quarter"] = df["date"].dt.quarter
        df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    @staticmethod
    def _fill_calendar_values(row: dict[str, object], forecast_date: pd.Timestamp) -> None:
        row["day_of_week"] = forecast_date.dayofweek
        row["week_of_year"] = int(forecast_date.isocalendar().week)
        row["month"] = forecast_date.month
        row["quarter"] = forecast_date.quarter
        row["is_weekend"] = int(forecast_date.dayofweek in (5, 6))

    def _fill_fourier_values(self, row: dict[str, object], forecast_date: pd.Timestamp) -> None:
        if not self.fourier_periods:
            return
        day_of_year = float(forecast_date.dayofyear)
        for period in self.fourier_periods:
            for order in range(1, self.fourier_orders + 1):
                row[f"fourier_sin_{int(period)}_{order}"] = float(np.sin(2 * np.pi * order * day_of_year / float(period)))
                row[f"fourier_cos_{int(period)}_{order}"] = float(np.cos(2 * np.pi * order * day_of_year / float(period)))

    def _fill_lag_features(self, row: dict[str, object], history: list[float]) -> None:
        for lag in self.lag_days:
            row[f"lag_{lag}"] = history[-lag] if len(history) >= lag else np.nan

    def _fill_rolling_features(self, row: dict[str, object], history: list[float]) -> None:
        history_array = np.asarray(history, dtype=float)
        for window in self.rolling_windows:
            if len(history_array) >= window:
                values = history_array[-window:]
                row[f"rolling_mean_{window}"] = float(np.mean(values))
                row[f"rolling_std_{window}"] = float(np.std(values, ddof=1)) if window > 1 else 0.0
                row[f"rolling_median_{window}"] = float(np.median(values))
                row[f"zero_ratio_{window}"] = float(np.mean(values == 0))
            else:
                row[f"rolling_mean_{window}"] = np.nan
                row[f"rolling_std_{window}"] = np.nan
                row[f"rolling_median_{window}"] = np.nan
                row[f"zero_ratio_{window}"] = np.nan

    @staticmethod
    def _fill_price_values(row: dict[str, object], history: list[float], series_context: dict[str, object]) -> None:
        sell_price = float(series_context.get("sell_price", 0.0) or 0.0)
        row["sell_price"] = sell_price
        row["price_lag_1"] = float(series_context.get("price_lag_1", sell_price) or sell_price)
        row["price_change_1"] = sell_price - row["price_lag_1"]
        lagged_price = float(series_context.get("price_lag_7", sell_price) or sell_price)
        row["price_ratio_7"] = sell_price / lagged_price if lagged_price else 1.0

    @staticmethod
    def _fill_volatility_values(row: dict[str, object], history: list[float]) -> None:
        if len(history) >= 14:
            window = np.asarray(history[-28:], dtype=float)
            row["demand_volatility_28"] = float(np.std(window, ddof=1)) if len(window) > 1 else 0.0
            row["demand_mean_28"] = float(np.mean(window))
            denominator = row["demand_mean_28"] if row["demand_mean_28"] else 1.0
            row["volatility_ratio_28"] = row["demand_volatility_28"] / denominator
        else:
            row["demand_volatility_28"] = 0.0
            row["demand_mean_28"] = 0.0
            row["volatility_ratio_28"] = 0.0
