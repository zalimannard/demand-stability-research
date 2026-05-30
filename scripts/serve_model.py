"""Minimal Flask service that exposes a forecast endpoint.

Usage::

    .venv/bin/python scripts/serve_model.py --config configs/quick_synthetic.yaml --port 8001

POST a JSON body to /forecast::

    {"series_id": "A", "history": [10, 12, 9, ...], "horizon": 7}

Returns ``{"forecast": [..]}``. The service trains the configured ensemble
once at startup using synthetic data; intended for **demo only**, not
production. It exists so the thesis can show end-to-end deployment.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

from src.data.loader import load_dataset
from src.evaluation.backtesting import Backtester
from src.features.builder import FeatureBuilder
from src.models.factory import build_models
from src.utils.config import load_config

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/quick_synthetic.yaml")
    p.add_argument("--port", type=int, default=8001)
    return p.parse_args()


def _train_pipeline(config: dict, project_root: Path):
    dataset = load_dataset(config, project_root)
    builder = FeatureBuilder(config)
    backtester = Backtester(config, builder)
    models = build_models(config)
    splits = backtester.generate_splits(dataset.frame)
    if not splits:
        raise RuntimeError("Cannot generate any backtesting split for serving demo.")
    last = splits[-1]
    train_subset = dataset.frame[dataset.frame["date"].isin(last["train_dates"])].copy()
    artifacts = builder.prepare_training_frame(train_subset)
    fitted = {}
    for name, model in models.items():
        try:
            model.fit(
                train_frame=artifacts.train_frame,
                feature_columns=artifacts.feature_columns,
                categorical_columns=artifacts.categorical_columns,
                random_seed=config["project"]["seed"],
            )
            fitted[name] = model
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("Skipping %s in serving demo: %s", name, exc)
    return fitted, builder, dataset.frame, train_subset, last["test_dates"], artifacts.feature_columns


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    config = load_config(project_root / args.config).raw
    fitted, builder, full_frame, train_subset, test_dates, feature_columns = _train_pipeline(config, project_root)

    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "models": sorted(fitted.keys())})

    @app.post("/forecast")
    def forecast():
        payload = request.get_json(force=True)
        series_id = str(payload["series_id"])
        history = list(map(float, payload.get("history", [])))
        horizon = int(payload.get("horizon", 7))
        model_name = payload.get("model", "ensemble")
        if model_name not in fitted:
            return jsonify({"error": f"unknown model {model_name}",
                            "available": sorted(fitted.keys())}), 400
        # Build a synthetic exogenous lookup using the train_subset row template.
        template_row = train_subset[train_subset["series_id"] == series_id].tail(1)
        if template_row.empty:
            return jsonify({"error": f"unknown series_id {series_id}"}), 400
        context = template_row.to_dict("records")[0]
        forecasts: list[float] = []
        for step in range(horizon):
            forecast_date = pd.Timestamp(context["date"]) + pd.Timedelta(days=step + 1)
            row = builder.make_future_feature_row(history, context, forecast_date)
            frame = pd.DataFrame([row]).reindex(columns=feature_columns, fill_value=0.0)
            frame["series_id"] = series_id
            frame["date"] = forecast_date
            value = float(np.clip(fitted[model_name].predict(frame).iloc[0], 0, None))
            forecasts.append(value)
            history.append(value)
        return jsonify({"series_id": series_id, "horizon": horizon, "model": model_name,
                        "forecast": forecasts})

    app.run(host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
