"""Data-source boundary and deterministic dataset provenance."""

from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd


class DataSource(Protocol):
    def load(self) -> pd.DataFrame: ...


@dataclass(frozen=True)
class LocalDataSource:
    path: Path

    def load(self) -> pd.DataFrame:
        if not self.path.is_file():
            raise FileNotFoundError(f"Dataset not found: {self.path}")
        if self.path.suffix.lower() == ".csv":
            frame = pd.read_csv(self.path)
        elif self.path.suffix.lower() == ".zip":
            frame = _read_single_csv_zip(self.path)
        else:
            raise ValueError("Local dataset must be a .csv or .zip file")
        if frame.empty:
            raise ValueError("Dataset is empty")
        return frame


def _read_single_csv_zip(path: Path) -> pd.DataFrame:
    try:
        with zipfile.ZipFile(path) as archive:
            members = [
                n for n in archive.namelist() if n.lower().endswith(".csv") and not n.endswith("/")
            ]
            if len(members) != 1:
                raise ValueError(f"Expected exactly one CSV in {path}, found {len(members)}")
            with archive.open(members[0]) as stream:
                return pd.read_csv(stream)
    except zipfile.BadZipFile as error:
        raise ValueError(f"Invalid ZIP dataset: {path}") from error


def build_data_source(source_type: str, path: str | Path) -> DataSource:
    if source_type != "local":
        raise ValueError(f"Unsupported data source type: {source_type}")
    return LocalDataSource(Path(path))


def source_artifact_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dataset_content_sha256(frame: pd.DataFrame) -> str:
    """Hash logical tabular content independent of ZIP metadata and member name."""
    canonical = frame.to_csv(index=False, lineterminator="\n").encode()
    return hashlib.sha256(canonical).hexdigest()


def dataframe_from_json_bytes(value: bytes) -> pd.DataFrame:
    return pd.read_json(io.BytesIO(value), orient="records")
