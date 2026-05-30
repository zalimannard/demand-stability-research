from pathlib import Path

from src.data.loader import load_dataset
from src.evaluation.backtesting import Backtester
from src.features.builder import FeatureBuilder
from src.models.factory import build_models
from src.utils.config import load_config


def test_synthetic_smoke_run() -> None:
    project_root = Path(__file__).resolve().parent.parent
    config = load_config(project_root / "configs/quick_synthetic.yaml").raw
    config["dataset"]["alt_raw_dirs"] = []
    config["dataset"]["source"] = "synthetic"
    # Slim the smoke run: drop slow per-series models and shock loops.
    config["models"]["enabled"] = ["seasonal_naive", "elastic_net", "random_forest"]
    config["stability"]["shocks"] = []
    dataset = load_dataset(config, project_root)
    feature_builder = FeatureBuilder(config)
    backtester = Backtester(config, feature_builder)
    result = backtester.run(dataset.frame, build_models(config), random_seed=config["project"]["seed"])
    assert not result.metrics.empty
    assert not result.predictions.empty
    # Sanity: no negative actuals leaked in.
    assert (result.predictions["prediction"] >= 0).all()
    # MASE column is present (Phase 1 fix: backtester now passes seasonality through).
    assert "mase" in result.metrics.columns
