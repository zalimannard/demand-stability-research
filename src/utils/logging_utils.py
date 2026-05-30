from __future__ import annotations

import json
import logging
import sys
from pathlib import Path


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(log_level: str, log_file: Path, *, json_file: Path | None = None) -> None:
    """Configure console + plain-text file + optional JSON file logging.

    Parameters
    ----------
    log_level : str
        Standard log level name (DEBUG, INFO, WARNING, ERROR).
    log_file : Path
        Plain text log file (human readable; what we have always used).
    json_file : Path, optional
        If given, structured JSON logs are written here. Defaults to
        ``log_file.with_suffix('.jsonl')``.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)
    json_file = json_file if json_file is not None else log_file.with_suffix(".jsonl")
    handlers = [
        logging.StreamHandler(stream=sys.stdout),
        logging.FileHandler(log_file, encoding="utf-8"),
    ]
    text_format = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    json_handler = logging.FileHandler(json_file, encoding="utf-8")
    json_handler.setFormatter(_JsonFormatter())
    handlers.append(json_handler)
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format=text_format,
        handlers=handlers,
        force=True,
    )

