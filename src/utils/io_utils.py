"""Resilient tabular I/O helpers (Parquet preferred, automatic CSV fallback if pyarrow is absent)."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def has_parquet_engine() -> bool:
    return (
        importlib.util.find_spec("pyarrow") is not None
        or importlib.util.find_spec("fastparquet") is not None
    )


def save_table(df: pd.DataFrame, directory: Path, stem: str) -> Path:
    """Save DataFrame as `<stem>.parquet` if a parquet engine is installed, else `<stem>.csv`."""
    directory.mkdir(parents=True, exist_ok=True)
    if has_parquet_engine():
        out_path = directory / f"{stem}.parquet"
        df.to_parquet(out_path, index=False)
        return out_path

    out_path = directory / f"{stem}.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info("Parquet engine not installed; saved %s as CSV.", out_path.name)
    return out_path
