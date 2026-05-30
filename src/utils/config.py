from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class AppConfig:
    """Wrapper around the raw configuration dictionary."""

    raw: dict[str, Any]
    path: Path

    def __getitem__(self, item: str) -> Any:
        return self.raw[item]


def load_config(config_path: str | Path) -> AppConfig:
    """Load YAML configuration from disk."""
    path = Path(config_path).resolve()
    with path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    return AppConfig(raw=raw, path=path)

