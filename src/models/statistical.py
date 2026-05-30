"""Classical statistical baselines (ARIMA, ETS, Theta).

These models do not consume the ML feature matrix — they are fitted on
the raw demand history of each series and produce the full forecast for
the held-out horizon. The :class:`Backtester` already calls models in a
recursive loop over forecast dates, but for these baselines the full
horizon is computed once in :meth:`fit` and looked up in :meth:`predict`
(``feature_frame`` exposes ``series_id`` and ``date`` via the recursive
forecast row, so the lookup is exact).
"""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

from src.models.base import ForecastModel

LOGGER = logging.getLogger(__name__)


def _maybe_parallel(items, fn, n_jobs: int):
    """Run ``fn`` on each item, optionally in parallel via joblib.

    statsmodels fits (ARIMA/ETS/Theta) are GIL-bound — their optimisation loops
    spend most time in Python, so a thread backend pins a single core and gives
    no speed-up. We therefore use the process-based ``loky`` backend, which
    genuinely spreads the per-series fits across cores. Falls back to sequential
    execution on any backend/pickling failure (never slower than serial).
    """
    if n_jobs == 1 or len(items) <= 1:
        return [fn(item) for item in items]
    try:
        from joblib import Parallel, delayed
        # Default (loky/process) backend: parallelises the GIL-bound fits across
        # cores in the serial phases, and — crucially — joblib auto-runs this
        # inner call *sequentially* when it is already inside a parallel worker
        # (the stability scenarios), avoiding a nested-process-pool hang.
        return Parallel(n_jobs=n_jobs)(delayed(fn)(item) for item in items)
    except Exception:
        return [fn(item) for item in items]


class _SeriesForecastCache(ForecastModel):
    """Shared scaffolding: fit per-series, store horizon forecasts in a dict.

    Subclasses implement :meth:`_fit_predict_one` returning a numpy array of
    forecasts of length equal to the requested horizon.
    """

    def __init__(self, seasonality: int, horizon: int, n_jobs: int = -1):
        self.seasonality = seasonality
        self.horizon = horizon
        self.n_jobs = int(n_jobs)
        self._cache: dict[tuple[str, pd.Timestamp], float] = {}
        self._fallback_per_series: dict[str, float] = {}
        self.failure_count = 0
        self.fitted_count = 0

    def fit(
        self,
        train_frame: pd.DataFrame,
        feature_columns: list[str],
        categorical_columns: list[str],
        random_seed: int,
    ) -> None:
        self._cache.clear()
        self._fallback_per_series.clear()
        self.failure_count = 0
        self.fitted_count = 0
        history = (
            train_frame.sort_values(["series_id", "date"])
            .loc[:, ["series_id", "date", "demand"]]
        )

        def _process_one(item: tuple[str, pd.DataFrame]):
            series_id, group = item
            values = group["demand"].to_numpy(dtype=float)
            if values.size < max(2, self.seasonality + 1):
                return series_id, None, float(values.mean()) if values.size else 0.0, group["date"].iloc[-1] if len(group) else None, "thin"
            try:
                forecasts = self._fit_predict_one(values)
                return series_id, np.asarray(forecasts, dtype=float), float(values.mean()), group["date"].iloc[-1], "ok"
            except Exception as exc:
                LOGGER.debug("%s failed for %s: %s", self.model_name, series_id, exc)
                return series_id, None, float(values.mean()), group["date"].iloc[-1], "failed"

        groups = list(history.groupby("series_id"))
        n_jobs = self.n_jobs if self.n_jobs > 0 else (os.cpu_count() or 1)
        # statsmodels under threads is risky; default to processes only when
        # the workload is large enough to dominate process-spawn overhead.
        backend = 1 if len(groups) < 16 else n_jobs
        results = _maybe_parallel(groups, _process_one, n_jobs=backend)

        for series_id, forecasts, fallback, last_date, status in results:
            self._fallback_per_series[series_id] = fallback
            if status == "failed":
                self.failure_count += 1
                continue
            if forecasts is None or last_date is None:
                continue
            self.fitted_count += 1
            future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1),
                                         periods=self.horizon, freq="D")
            for date, value in zip(future_dates, forecasts):
                self._cache[(series_id, date)] = float(max(value, 0.0))
        if self.failure_count and self.fitted_count == 0:
            LOGGER.warning("%s: 0/%d series fitted — falling back to per-series mean.",
                           self.model_name, len(groups))
        elif self.failure_count:
            LOGGER.warning(
                "%s: %d/%d series failed to fit — using per-series-mean fallback for those.",
                self.model_name, self.failure_count, len(groups),
            )

    def predict(self, feature_frame: pd.DataFrame) -> pd.Series:
        # The Backtester calls predict() one (series, date) at a time.
        if "series_id" not in feature_frame.columns or "date" not in feature_frame.columns:
            raise RuntimeError(
                f"{self.model_name} requires series_id and date columns in the feature frame."
            )
        out: list[float] = []
        for series_id, date in zip(feature_frame["series_id"], feature_frame["date"]):
            value = self._cache.get((series_id, pd.Timestamp(date)))
            if value is None:
                value = self._fallback_per_series.get(series_id, 0.0)
            out.append(value)
        return pd.Series(out, index=feature_frame.index).clip(lower=0.0)

    def _fit_predict_one(self, values: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class ArimaForecastModel(_SeriesForecastCache):
    """SARIMA fitted per series via :mod:`statsmodels`."""

    def __init__(self, order: tuple[int, int, int] = (1, 1, 1),
                 seasonal_order: tuple[int, int, int, int] = (0, 1, 1, 7),
                 horizon: int = 28, n_jobs: int = -1):
        super().__init__(seasonality=seasonal_order[3], horizon=horizon, n_jobs=n_jobs)
        self.model_name = "arima"
        self.order = tuple(order)
        self.seasonal_order = tuple(seasonal_order)

    def _fit_predict_one(self, values: np.ndarray) -> np.ndarray:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        model = SARIMAX(
            values,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fit_res = model.fit(disp=False)
        return np.asarray(fit_res.forecast(steps=self.horizon))


class EtsForecastModel(_SeriesForecastCache):
    """Holt-Winters / ETS via :mod:`statsmodels`."""

    def __init__(self, trend: str | None = "add", seasonal: str | None = "add",
                 seasonal_periods: int = 7, horizon: int = 28, n_jobs: int = -1):
        super().__init__(seasonality=seasonal_periods, horizon=horizon, n_jobs=n_jobs)
        self.model_name = "ets"
        self.trend = trend
        self.seasonal = seasonal
        self.seasonal_periods = seasonal_periods

    def _fit_predict_one(self, values: np.ndarray) -> np.ndarray:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        model = ExponentialSmoothing(
            values,
            trend=self.trend,
            seasonal=self.seasonal,
            seasonal_periods=self.seasonal_periods,
            initialization_method="estimated",
        )
        fit_res = model.fit(optimized=True)
        return np.asarray(fit_res.forecast(steps=self.horizon))


class ThetaForecastModel(_SeriesForecastCache):
    """Theta method (Assimakopoulos & Nikolopoulos)."""

    def __init__(self, seasonality: int = 7, horizon: int = 28, n_jobs: int = -1):
        super().__init__(seasonality=seasonality, horizon=horizon, n_jobs=n_jobs)
        self.model_name = "theta"

    def _fit_predict_one(self, values: np.ndarray) -> np.ndarray:
        from statsmodels.tsa.forecasting.theta import ThetaModel
        # Theta requires strictly positive values for the multiplicative
        # decomposition. We add a constant shift when the series contains
        # zeros/negatives and subtract the *same* shift back from the forecast,
        # otherwise every zero-containing (intermittent) series is biased
        # upward by one unit.
        shift = 1.0 if (values <= 0).any() else 0.0
        adjusted = values + shift
        model = ThetaModel(adjusted, period=self.seasonality, deseasonalize=True)
        fit_res = model.fit()
        return np.asarray(fit_res.forecast(self.horizon)) - shift
