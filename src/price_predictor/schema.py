"""Canonical raw feature contract shared by training and inference."""

from __future__ import annotations

import pandas as pd

NUMERIC_FEATURES = (
    "Overall Qual",
    "Gr Liv Area",
    "Garage Cars",
    "Total Bsmt SF",
    "1st Flr SF",
    "Year Built",
    "Full Bath",
)
CATEGORICAL_FEATURES = ("Neighborhood", "House Style", "Exter Qual")
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


class FeatureSchemaError(ValueError):
    """Raised when raw records do not satisfy the model feature contract."""


def select_features(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and return model features in their canonical order."""
    missing = [column for column in FEATURES if column not in data.columns]
    if missing:
        raise FeatureSchemaError(f"Missing required features: {', '.join(missing)}")
    return data.loc[:, FEATURES].copy()
