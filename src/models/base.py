from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class ForecastModel(ABC):
    """Interface for forecasting models used in backtesting."""

    model_name: str

    @abstractmethod
    def fit(
        self,
        train_frame: pd.DataFrame,
        feature_columns: list[str],
        categorical_columns: list[str],
        random_seed: int,
    ) -> None:
        """Fit the model."""

    @abstractmethod
    def predict(self, feature_frame: pd.DataFrame) -> pd.Series:
        """Predict demand for the provided feature frame."""

    def get_feature_importance(self, feature_names: list[str]) -> pd.DataFrame:
        """Return feature importances if the model supports them."""
        return pd.DataFrame(columns=["feature", "importance"])

