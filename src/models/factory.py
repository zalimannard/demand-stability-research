"""Factory: instantiate models from a YAML-style config dict.

Recognised model keys (each declared under ``models.enabled``):

* ``seasonal_naive``
* ``naive_drift`` — random walk with drift
* ``elastic_net``, ``random_forest``, ``gradient_boosting`` — sklearn ML
* ``lightgbm`` — native LightGBM
* ``quantile_gbm`` — quantile gradient boosting (P10/P50/P90)
* ``arima``, ``ets``, ``theta`` — classical baselines (statsmodels)
* ``croston``, ``croston_sba``, ``tsb`` — intermittent-demand baselines
* ``ensemble`` — weighted blend of any of the above (weights from config or
  fitted via NNLS by :class:`StackingEnsembleForecastModel`)
* ``router_intermittent`` — :class:`IntermittentRouter` routing each series to a
  smooth-demand model or an intermittent specialist (Syntetos-Boylan taxonomy)
* ``router_segment`` — :class:`SegmentRouter` routing calm vs volatile series

``ensemble`` members and the router sub-models are always built as *fresh*
instances (never the same object as a top-level enabled model), so fitting one
never mutates the state of another.
"""
from __future__ import annotations

from src.models.baselines import NaiveDriftModel, SeasonalNaiveModel
from src.models.ensemble import StackingEnsembleForecastModel, WeightedEnsembleForecastModel
from src.models.intermittent import CrostonForecastModel, CrostonSBAForecastModel, TSBForecastModel
from src.models.ml import (
    ElasticNetForecastModel,
    GradientBoostingForecastModel,
    LightGBMForecastModel,
    QuantileGradientBoostingForecastModel,
    RandomForestForecastModel,
)
from src.models.routing import IntermittentRouter, SegmentRouter
from src.models.statistical import ArimaForecastModel, EtsForecastModel, ThetaForecastModel

# Sensible fallbacks so router/ensemble sub-models can reference a learner even
# when its dedicated config block is absent.
_ML_DEFAULTS = {
    "elastic_net": {"alpha": 0.01, "l1_ratio": 0.5, "max_iter": 5000},
    "random_forest": {"n_estimators": 80, "max_depth": 10, "min_samples_leaf": 2, "n_jobs": -1},
    "gradient_boosting": {"max_iter": 200, "max_depth": 6, "learning_rate": 0.05, "min_samples_leaf": 20},
}

_COMPOSITE = {"ensemble", "router_intermittent", "router_segment"}


def _instantiate(name: str, config: dict, horizon: int):
    """Build a single, fresh model instance by name (None if unknown)."""
    model_cfg = config["models"]
    if name == "seasonal_naive":
        return SeasonalNaiveModel(seasonal_lag=model_cfg.get("seasonal_naive", {}).get("seasonal_lag", 7))
    if name == "naive_drift":
        return NaiveDriftModel(**model_cfg.get("naive_drift", {}))
    if name == "elastic_net":
        return ElasticNetForecastModel(**{**_ML_DEFAULTS["elastic_net"], **model_cfg.get("elastic_net", {})})
    if name == "random_forest":
        return RandomForestForecastModel(**{**_ML_DEFAULTS["random_forest"], **model_cfg.get("random_forest", {})})
    if name == "gradient_boosting":
        return GradientBoostingForecastModel(**{**_ML_DEFAULTS["gradient_boosting"], **model_cfg.get("gradient_boosting", {})})
    if name == "lightgbm":
        return LightGBMForecastModel(**model_cfg.get("lightgbm", {}))
    if name == "quantile_gbm":
        params = dict(model_cfg.get("quantile_gbm", {}))
        if "quantiles" in params:
            params["quantiles"] = tuple(params["quantiles"])
        return QuantileGradientBoostingForecastModel(**params)
    if name == "arima":
        params = dict(model_cfg.get("arima", {}))
        order = tuple(params.pop("order", (1, 1, 1)))
        seasonal_order = tuple(params.pop("seasonal_order", (0, 1, 1, 7)))
        return ArimaForecastModel(order=order, seasonal_order=seasonal_order, horizon=horizon, **params)
    if name == "ets":
        return EtsForecastModel(horizon=horizon, **dict(model_cfg.get("ets", {})))
    if name == "theta":
        return ThetaForecastModel(horizon=horizon, **dict(model_cfg.get("theta", {})))
    if name == "croston":
        return CrostonForecastModel(**model_cfg.get("croston", {}))
    if name == "croston_sba":
        return CrostonSBAForecastModel(**model_cfg.get("croston_sba", {}))
    if name == "tsb":
        return TSBForecastModel(**model_cfg.get("tsb", {}))
    return None


def build_models(config: dict) -> dict[str, object]:
    """Instantiate models declared in the configuration."""
    models: dict[str, object] = {}
    enabled = config["models"]["enabled"]
    horizon = int(config.get("backtesting", {}).get("horizon", 28))

    for name in enabled:
        if name in _COMPOSITE:
            continue
        model = _instantiate(name, config, horizon)
        if model is not None:
            models[name] = model

    if "ensemble" in enabled:
        ensemble_cfg = config["models"]["ensemble"]
        # Fresh member instances — never alias a top-level enabled model.
        members = {name: _instantiate(name, config, horizon) for name in ensemble_cfg["members"]}
        members = {name: m for name, m in members.items() if m is not None}
        if ensemble_cfg.get("weighting", "fixed") == "stacking":
            models["ensemble"] = StackingEnsembleForecastModel(members=members)
        else:
            models["ensemble"] = WeightedEnsembleForecastModel(
                members=members,
                weights=ensemble_cfg["weights"],
            )

    if "router_intermittent" in enabled:
        rcfg = config["models"].get("router_intermittent", {})
        smooth = _instantiate(rcfg.get("smooth", "lightgbm"), config, horizon)
        specialist = _instantiate(rcfg.get("intermittent", "tsb"), config, horizon)
        if smooth is not None and specialist is not None:
            models["router_intermittent"] = IntermittentRouter(
                smooth=smooth, intermittent=specialist,
                zero_threshold=float(rcfg.get("zero_threshold", 0.3)),
            )

    if "router_segment" in enabled:
        rcfg = config["models"].get("router_segment", {})
        calm = _instantiate(rcfg.get("calm", "lightgbm"), config, horizon)
        volatile = _instantiate(rcfg.get("volatile", "random_forest"), config, horizon)
        if calm is not None and volatile is not None:
            models["router_segment"] = SegmentRouter(
                calm=calm, volatile=volatile,
                volatility_quantile=float(rcfg.get("volatility_quantile", 0.7)),
            )

    return models
