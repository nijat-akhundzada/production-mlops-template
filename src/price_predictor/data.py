"""Safe, format-aware tabular data loading."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a CSV file or a ZIP containing exactly one CSV without extracting it."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset not found: {source}")

    if source.suffix.lower() == ".csv":
        return pd.read_csv(source)
    if source.suffix.lower() != ".zip":
        raise ValueError("Dataset must be a .csv or .zip file")

    with zipfile.ZipFile(source) as archive:
        csv_members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(csv_members) != 1:
            raise ValueError(f"Expected one CSV in {source}, found {len(csv_members)}")
        with archive.open(csv_members[0]) as stream:
            return pd.read_csv(stream)


def validate_dataset(data: pd.DataFrame, target_column: str) -> None:
    """Fail early when a dataset cannot support supervised regression."""
    if data.empty:
        raise ValueError("Dataset is empty")
    if target_column not in data.columns:
        raise ValueError(f"Target column not found: {target_column}")
    if data[target_column].dropna().empty:
        raise ValueError(f"Target column has no usable values: {target_column}")
