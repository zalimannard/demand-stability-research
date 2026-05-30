"""End-to-end pipeline integration test.

Calls ``src.pipeline.main`` in-process (not via subprocess) so coverage is
collected; checks that all of the headline artifacts land on disk.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml


@pytest.mark.integration
def test_pipeline_e2e_synthetic(tmp_path: Path, monkeypatch) -> None:
    project_root = Path(__file__).resolve().parent.parent
    base_config = yaml.safe_load((project_root / "configs/quick_synthetic.yaml").read_text())
    base_config["models"]["enabled"] = ["seasonal_naive", "elastic_net", "lightgbm", "ensemble"]
    base_config["models"]["ensemble"]["members"] = ["elastic_net", "lightgbm"]
    base_config["models"]["ensemble"]["weights"] = {"elastic_net": 0.4, "lightgbm": 0.6}
    base_config["dataset"]["source"] = "synthetic"
    base_config["dataset"]["alt_raw_dirs"] = []
    base_config["dataset"]["min_history"] = 60
    base_config["project"]["output_dir"] = str(tmp_path / "outputs")
    base_config["project"]["versioned_outputs"] = False
    base_config["stability"]["seeds"] = [42]
    base_config["stability"]["history_fractions"] = [1.0]
    base_config["stability"]["feature_groups_to_drop"] = [[]]
    base_config["stability"]["noise_levels"] = [0.0]
    base_config["stability"]["shocks"] = [
        {"kind": "level_shift", "magnitude": 0.2, "start_fraction": 0.7,
         "duration_fraction": 0.2, "seed": 42},
    ]
    cfg_path = tmp_path / "smoke.yaml"
    cfg_path.write_text(yaml.safe_dump(base_config), encoding="utf-8")

    # Patch sys.argv and the pipeline's project_root so the run lands inside tmp_path.
    monkeypatch.chdir(project_root)
    with patch.object(sys, "argv", ["run_pipeline.py", "--config", str(cfg_path)]):
        from src.pipeline import main as run_main
        # The pipeline resolves output paths from cfg's output_dir relative to
        # the *project root* — so we use the absolute path written above.
        run_main()

    out = tmp_path / "outputs"
    expected = [
        "report.md",
        "tables/model_comparison.csv",
        "tables/wrmsse.csv",
        "tables/diebold_mariano.csv",
        "tables/bootstrap_rmse.csv",
        "tables/recovery_half_life.csv",
        "figures/stability_heatmap.png",
        "figures/recovery_curves.png",
        "provenance.json",
        "timing.json",
    ]
    for path in expected:
        full = out / path
        assert full.exists(), f"Missing artifact: {full}"
        assert full.stat().st_size > 0, f"Empty artifact: {full}"
