from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.models.base import ForecastModel


def _prepare_model_frame(frame: pd.DataFrame, categorical_columns: list[str]) -> pd.DataFrame:
    prepared = frame.copy()
    for column in categorical_columns:
        if column in prepared.columns:
            prepared[column] = prepared[column].fillna("None").astype(str)
    return prepared


class ElasticNetForecastModel(ForecastModel):
    """Linear baseline on lagged features."""

    def __init__(self, alpha: float, l1_ratio: float, max_iter: int):
        self.model_name = "elastic_net"
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.pipeline: Pipeline | None = None
        self.transformed_feature_names: list[str] = []

    def fit(
        self,
        train_frame: pd.DataFrame,
        feature_columns: list[str],
        categorical_columns: list[str],
        random_seed: int,
    ) -> None:
        numeric_columns = [column for column in feature_columns if column not in categorical_columns]
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numeric_columns,
                ),
                (
                    "cat",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    categorical_columns,
                ),
            ]
        )
        self.pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    ElasticNet(
                        alpha=self.alpha,
                        l1_ratio=self.l1_ratio,
                        max_iter=self.max_iter,
                        random_state=random_seed,
                    ),
                ),
            ]
        )
        prepared_train = _prepare_model_frame(train_frame[feature_columns], categorical_columns)
        self.pipeline.fit(prepared_train, train_frame["demand"])
        self.transformed_feature_names = list(
            self.pipeline.named_steps["preprocessor"].get_feature_names_out(feature_columns)
        )

    def predict(self, feature_frame: pd.DataFrame) -> pd.Series:
        if self.pipeline is None:
            raise RuntimeError("Model is not fitted.")
        categorical_columns = list(
            self.pipeline.named_steps["preprocessor"].transformers_[1][2]
            if len(self.pipeline.named_steps["preprocessor"].transformers_) > 1
            else []
        )
        prepared_frame = _prepare_model_frame(feature_frame, categorical_columns)
        prediction = self.pipeline.predict(prepared_frame)
        return pd.Series(prediction, index=feature_frame.index).clip(lower=0.0)

    def get_feature_importance(self, feature_names: list[str]) -> pd.DataFrame:
        if self.pipeline is None:
            return super().get_feature_importance(feature_names)
        coef = self.pipeline.named_steps["model"].coef_
        importances = pd.DataFrame(
            {"feature": self.transformed_feature_names, "importance": np.abs(coef)}
        )
        return importances.sort_values("importance", ascending=False).reset_index(drop=True)


class RandomForestForecastModel(ForecastModel):
    """Non-linear tree baseline on lagged features."""

    def __init__(self, n_estimators: int, max_depth: int, min_samples_leaf: int, n_jobs: int):
        self.model_name = "random_forest"
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_jobs = n_jobs
        self.pipeline: Pipeline | None = None
        self.transformed_feature_names: list[str] = []

    def fit(
        self,
        train_frame: pd.DataFrame,
        feature_columns: list[str],
        categorical_columns: list[str],
        random_seed: int,
    ) -> None:
        numeric_columns = [column for column in feature_columns if column not in categorical_columns]
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", SimpleImputer(strategy="median"), numeric_columns),
                (
                    "cat",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    categorical_columns,
                ),
            ]
        )
        self.pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=self.n_estimators,
                        max_depth=self.max_depth,
                        min_samples_leaf=self.min_samples_leaf,
                        n_jobs=self.n_jobs,
                        random_state=random_seed,
                    ),
                ),
            ]
        )
        prepared_train = _prepare_model_frame(train_frame[feature_columns], categorical_columns)
        self.pipeline.fit(prepared_train, train_frame["demand"])
        self.transformed_feature_names = list(
            self.pipeline.named_steps["preprocessor"].get_feature_names_out(feature_columns)
        )

    def predict(self, feature_frame: pd.DataFrame) -> pd.Series:
        if self.pipeline is None:
            raise RuntimeError("Model is not fitted.")
        categorical_columns = list(
            self.pipeline.named_steps["preprocessor"].transformers_[1][2]
            if len(self.pipeline.named_steps["preprocessor"].transformers_) > 1
            else []
        )
        prepared_frame = _prepare_model_frame(feature_frame, categorical_columns)
        prediction = self.pipeline.predict(prepared_frame)
        return pd.Series(prediction, index=feature_frame.index).clip(lower=0.0)

    def get_feature_importance(self, feature_names: list[str]) -> pd.DataFrame:
        if self.pipeline is None:
            return super().get_feature_importance(feature_names)
        model = self.pipeline.named_steps["model"]
        importances = pd.DataFrame(
            {"feature": self.transformed_feature_names, "importance": model.feature_importances_}
        )
        return importances.sort_values("importance", ascending=False).reset_index(drop=True)


class GradientBoostingForecastModel(ForecastModel):
    """Histogram-based gradient boosting (sklearn HistGradientBoosting, analogue of LightGBM)."""

    def __init__(self, max_iter: int, max_depth: int, learning_rate: float, min_samples_leaf: int):
        self.model_name = "gradient_boosting"
        self.max_iter = max_iter
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_samples_leaf = min_samples_leaf
        self.pipeline: Pipeline | None = None

    def fit(
        self,
        train_frame: pd.DataFrame,
        feature_columns: list[str],
        categorical_columns: list[str],
        random_seed: int,
    ) -> None:
        numeric_columns = [c for c in feature_columns if c not in categorical_columns]
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", SimpleImputer(strategy="median"), numeric_columns),
                (
                    "cat",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ]
                    ),
                    categorical_columns,
                ),
            ]
        )
        self.pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=self.max_iter,
                        max_depth=self.max_depth,
                        learning_rate=self.learning_rate,
                        min_samples_leaf=self.min_samples_leaf,
                        random_state=random_seed,
                    ),
                ),
            ]
        )
        prepared_train = _prepare_model_frame(train_frame[feature_columns], categorical_columns)
        self.pipeline.fit(prepared_train, train_frame["demand"])

    def predict(self, feature_frame: pd.DataFrame) -> pd.Series:
        if self.pipeline is None:
            raise RuntimeError("Model is not fitted.")
        categorical_columns = list(
            self.pipeline.named_steps["preprocessor"].transformers_[1][2]
            if len(self.pipeline.named_steps["preprocessor"].transformers_) > 1
            else []
        )
        prepared_frame = _prepare_model_frame(feature_frame, categorical_columns)
        prediction = self.pipeline.predict(prepared_frame)
        return pd.Series(prediction, index=feature_frame.index).clip(lower=0.0)


class LightGBMForecastModel(ForecastModel):
    """Native LightGBM regressor.

    Including LightGBM lets the thesis position results against the
    M5 competition literature, where LightGBM is the de-facto baseline.
    """

    def __init__(
        self,
        n_estimators: int = 400,
        learning_rate: float = 0.05,
        num_leaves: int = 63,
        min_data_in_leaf: int = 20,
        feature_fraction: float = 0.9,
        bagging_fraction: float = 0.9,
        bagging_freq: int = 1,
        n_jobs: int = -1,
        device: str = "cpu",
    ):
        self.model_name = "lightgbm"
        self.params = dict(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_data_in_leaf=min_data_in_leaf,
            feature_fraction=feature_fraction,
            bagging_fraction=bagging_fraction,
            bagging_freq=bagging_freq,
            n_jobs=n_jobs,
            device_type=device,
        )
        self.model = None
        self._feature_columns: list[str] = []
        self._categorical_columns: list[str] = []
        self._categories: dict[str, pd.Index] = {}

    def fit(
        self,
        train_frame: pd.DataFrame,
        feature_columns: list[str],
        categorical_columns: list[str],
        random_seed: int,
    ) -> None:
        import lightgbm as lgb
        self._feature_columns = list(feature_columns)
        self._categorical_columns = [c for c in categorical_columns if c in feature_columns]
        # LightGBM supports categorical features natively when columns are
        # encoded as pandas "category" dtype. We do that here, skip the
        # one-hot pipeline, and gain ~2× speed plus often better accuracy.
        prepared = train_frame[self._feature_columns].copy()
        for col in self._categorical_columns:
            prepared[col] = prepared[col].fillna("None").astype("category")
        self._categories = {c: prepared[c].cat.categories for c in self._categorical_columns}
        target = train_frame["demand"].to_numpy(dtype=float)
        self.model = lgb.LGBMRegressor(random_state=random_seed, verbose=-1, **self.params)
        self.model.fit(
            prepared, target,
            categorical_feature=self._categorical_columns or "auto",
        )

    def predict(self, feature_frame: pd.DataFrame) -> pd.Series:
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        prepared = feature_frame.reindex(columns=self._feature_columns, fill_value=0).copy()
        for col in self._categorical_columns:
            prepared[col] = prepared[col].fillna("None").astype("category")
            prepared[col] = prepared[col].cat.set_categories(self._categories[col])
        return pd.Series(self.model.predict(prepared), index=feature_frame.index).clip(lower=0.0)

    def get_feature_importance(self, feature_names: list[str]) -> pd.DataFrame:
        if self.model is None:
            return super().get_feature_importance(feature_names)
        return (
            pd.DataFrame({"feature": self._feature_columns, "importance": self.model.feature_importances_})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )


class QuantileGradientBoostingForecastModel(ForecastModel):
    """Quantile gradient boosting (sklearn) — emits one prediction per quantile.

    The point forecast (used by the standard backtester) is the median (P50).
    Per-quantile predictions are exposed via :meth:`predict_all_quantiles`
    and consumed by :func:`pipeline.run_quantile_diagnostics` to produce
    coverage and pinball-loss diagnostics.
    """

    def __init__(
        self,
        quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
        n_estimators: int = 200,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        min_samples_leaf: int = 20,
    ):
        self.model_name = "quantile_gbm"
        self.quantiles = tuple(quantiles)
        self.params = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
        )
        self._models: dict[float, Pipeline] = {}
        self._point_quantile = 0.5 if 0.5 in self.quantiles else self.quantiles[len(self.quantiles) // 2]

    def fit(
        self,
        train_frame: pd.DataFrame,
        feature_columns: list[str],
        categorical_columns: list[str],
        random_seed: int,
    ) -> None:
        from sklearn.ensemble import GradientBoostingRegressor
        numeric_columns = [c for c in feature_columns if c not in categorical_columns]
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", SimpleImputer(strategy="median"), numeric_columns),
                (
                    "cat",
                    Pipeline(steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]),
                    categorical_columns,
                ),
            ]
        )
        prepared_train = _prepare_model_frame(train_frame[feature_columns], categorical_columns)
        self._models.clear()
        for q in self.quantiles:
            est = GradientBoostingRegressor(
                loss="quantile", alpha=q, random_state=random_seed, **self.params,
            )
            pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", est)])
            pipe.fit(prepared_train, train_frame["demand"])
            self._models[q] = pipe

    def predict(self, feature_frame: pd.DataFrame) -> pd.Series:
        return self.predict_quantile(feature_frame, self._point_quantile)

    def predict_quantile(self, feature_frame: pd.DataFrame, q: float) -> pd.Series:
        if q not in self._models:
            raise ValueError(f"Quantile {q} was not trained. Available: {sorted(self._models)}")
        pipe = self._models[q]
        cat_cols = list(pipe.named_steps["preprocessor"].transformers_[1][2])
        prepared = _prepare_model_frame(feature_frame, cat_cols)
        return pd.Series(pipe.predict(prepared), index=feature_frame.index).clip(lower=0.0)

    def predict_all_quantiles(self, feature_frame: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {f"q_{q}": self.predict_quantile(feature_frame, q) for q in self.quantiles},
            index=feature_frame.index,
        )
