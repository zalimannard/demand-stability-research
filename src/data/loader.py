from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.data.m5 import load_m5_dataset, m5_files_exist
from src.data.synthetic import SyntheticDatasetConfig, generate_synthetic_dataset
from src.data.validation import validate_dataset

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class LoadedDataset:
    frame: pd.DataFrame
    source_name: str


def _enforce_min_history(frame: pd.DataFrame, min_history: int) -> pd.DataFrame:
    """Drop series with fewer than ``min_history`` observations.

    Safety: if the filter would drop *every* series (typical for synthetic
    fallback when min_history is calibrated for M5), we relax it to half of the
    median series length and log a warning instead of returning empty.
    """
    if not min_history or min_history <= 0:
        return frame
    counts = frame.groupby("series_id")["date"].count()
    keep = counts[counts >= min_history].index
    if len(keep) == 0:
        relaxed = max(1, int(counts.median() // 2))
        LOGGER.warning(
            "min_history=%d would drop all series (median length %d); relaxing to %d",
            min_history, int(counts.median()), relaxed,
        )
        keep = counts[counts >= relaxed].index
    if len(keep) < len(counts):
        LOGGER.info("min_history filter: kept %d / %d series", len(keep), len(counts))
    return frame[frame["series_id"].isin(keep)].copy()


def load_dataset(config: dict, project_root: Path) -> LoadedDataset:
    """Load M5 when available, otherwise fall back to synthetic data."""
    dataset_cfg = config["dataset"]
    limit_series = dataset_cfg.get("limit_series")
    min_history = int(dataset_cfg.get("min_history", 0) or 0)
    source = dataset_cfg.get("source", "auto")
    candidate_roots: list[Path] = []

    default_root = project_root / config["project"]["data_dir"] / dataset_cfg["raw_subdir"]
    candidate_roots.append(default_root)
    for raw_dir in dataset_cfg.get("alt_raw_dirs", []):
        candidate_roots.append(project_root / raw_dir)

    if source in {"auto", "m5"}:
        m5_cfg = dataset_cfg.get("m5", {})
        sales_file = m5_cfg.get("sales_file", "sales_train_validation.csv")
        aggregation_level = m5_cfg.get("aggregation_level", "item_store")
        for raw_root in candidate_roots:
            if m5_files_exist(raw_root, sales_file=sales_file):
                LOGGER.info(
                    "Loading M5 dataset from %s (aggregation_level=%s)",
                    raw_root, aggregation_level,
                )
                frame = load_m5_dataset(
                    raw_root,
                    limit_series=limit_series,
                    sales_file=sales_file,
                    aggregation_level=aggregation_level,
                )
                frame = _enforce_min_history(frame, min_history)
                validate_dataset(frame, raw_root)
                return LoadedDataset(frame=frame, source_name=f"m5_{aggregation_level}")

    if source == "m5" and not dataset_cfg.get("fallback_to_synthetic", False):
        checked = ", ".join(str(path) for path in candidate_roots)
        raise FileNotFoundError(f"M5 files were not found in any configured location: {checked}")

    LOGGER.warning("M5 files not found. Falling back to synthetic dataset.")
    synthetic_cfg = SyntheticDatasetConfig(
        n_series=dataset_cfg["synthetic"]["n_series"],
        n_days=dataset_cfg["synthetic"]["n_days"],
        seed=config["project"]["seed"],
    )
    frame = generate_synthetic_dataset(synthetic_cfg)
    if limit_series is not None:
        frame = frame[frame["series_id"].isin(frame["series_id"].drop_duplicates().head(limit_series))].copy()
    frame = _enforce_min_history(frame, min_history)
    validate_dataset(frame)
    return LoadedDataset(frame=frame, source_name="synthetic")
