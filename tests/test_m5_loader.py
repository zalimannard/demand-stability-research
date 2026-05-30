from pathlib import Path

import pytest

from src.data.loader import load_dataset
from src.utils.config import load_config


@pytest.mark.skipif(not Path("dataset").exists(), reason="Local M5 dataset is not available")
def test_local_m5_loader_uses_dataset_folder() -> None:
    project_root = Path(__file__).resolve().parent.parent
    config = load_config(project_root / "configs/smoke_m5.yaml").raw
    loaded = load_dataset(config, project_root)
    assert loaded.source_name.startswith("m5_")
    assert not loaded.frame.empty
    assert {"series_id", "date", "demand"}.issubset(loaded.frame.columns)
