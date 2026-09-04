"""Feature contract shared by training, batch inference, and online serving."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from pandas.api.types import is_numeric_dtype

from ml_project.config import SchemaConfig


class FeatureSchemaError(ValueError):
    pass


@dataclass(frozen=True)
class FeatureSchema:
    version: str
    numerical: tuple[str, ...]
    categorical: tuple[str, ...]
    optional: frozenset[str]
    nullable: frozenset[str]
    bounds: dict[str, tuple[float | None, float | None]]

    @classmethod
    def from_config(cls, config: SchemaConfig) -> FeatureSchema:
        return cls(
            version=config.version,
            numerical=tuple(config.numerical),
            categorical=tuple(config.categorical),
            optional=frozenset(config.optional),
            nullable=frozenset(config.nullable),
            bounds={name: (bound.min, bound.max) for name, bound in config.bounds.items()},
        )

    @property
    def features(self) -> tuple[str, ...]:
        return self.numerical + self.categorical

    def validate(self, data: pd.DataFrame) -> pd.DataFrame:
        missing = [name for name in self.features if name not in data and name not in self.optional]
        if missing:
            raise FeatureSchemaError(f"Missing required features: {', '.join(missing)}")
        selected = data.reindex(columns=self.features).copy()
        for name in self.features:
            if name in data and name not in self.nullable and selected[name].isna().any():
                raise FeatureSchemaError(f"Feature '{name}' is not nullable")
        for name in self.numerical:
            if name in data and not is_numeric_dtype(data[name]):
                raise FeatureSchemaError(f"Feature '{name}' must be numeric")
        for name, (minimum, maximum) in self.bounds.items():
            values = selected[name].dropna()
            if minimum is not None and (values < minimum).any():
                raise FeatureSchemaError(f"Feature '{name}' is below minimum {minimum}")
            if maximum is not None and (values > maximum).any():
                raise FeatureSchemaError(f"Feature '{name}' is above maximum {maximum}")
        return selected

    def metadata(self) -> dict[str, object]:
        return {"schema_version": self.version, "features": list(self.features)}


def validate_training_data(data: pd.DataFrame, schema: FeatureSchema, target: str) -> None:
    if data.empty:
        raise FeatureSchemaError("Dataset is empty")
    if target not in data:
        raise FeatureSchemaError(f"Target column not found: {target}")
    if data[target].dropna().empty:
        raise FeatureSchemaError(f"Target column has no usable values: {target}")
    schema.validate(data)
