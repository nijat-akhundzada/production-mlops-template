"""Typed YAML configuration with narrow environment-variable overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class ProjectConfig(StrictModel):
    name: str
    version: str = "0.1.0"


class SourceConfig(StrictModel):
    type: Literal["local"] = "local"
    path: Path


class DataConfig(StrictModel):
    source: SourceConfig


class BoundConfig(StrictModel):
    min: float | None = None
    max: float | None = None


class SchemaConfig(StrictModel):
    version: str
    numerical: list[str]
    categorical: list[str]
    optional: list[str] = Field(default_factory=list)
    nullable: list[str] = Field(default_factory=list)
    bounds: dict[str, BoundConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_contract(self) -> SchemaConfig:
        features = self.numerical + self.categorical
        if not features or len(features) != len(set(features)):
            raise ValueError("schema features must be non-empty and unique")
        unknown = (set(self.optional) | set(self.nullable) | set(self.bounds)) - set(features)
        if unknown:
            raise ValueError(f"schema metadata references unknown features: {sorted(unknown)}")
        return self


class TargetConfig(StrictModel):
    column: str
    transform: Literal["none", "log1p"] = "none"


class SplitConfig(StrictModel):
    validation_size: float = 0.2
    test_size: float = 0.2
    random_seed: int = 42

    @model_validator(mode="after")
    def validate_sizes(self) -> SplitConfig:
        if min(self.validation_size, self.test_size) <= 0:
            raise ValueError("split sizes must be positive")
        if self.validation_size + self.test_size >= 1:
            raise ValueError("validation_size + test_size must be less than 1")
        return self


class ModelConfig(StrictModel):
    type: Literal["linear_regression", "random_forest"] = "linear_regression"
    params: dict[str, Any] = Field(default_factory=dict)


class EvaluationConfig(StrictModel):
    metrics: list[Literal["mae", "mse", "rmse", "r2"]] = ["mae", "rmse", "r2"]
    primary_metric: Literal["mae", "mse", "rmse", "r2"] = "rmse"


class QualityGatesConfig(StrictModel):
    r2_min: float | None = None
    mae_max: float | None = None
    rmse_max: float | None = None
    minimum_improvement: float = 0.0


class TrackingConfig(StrictModel):
    uri: str = "http://localhost:5000"
    experiment_name: str


class RegistryConfig(StrictModel):
    model_name: str
    candidate_alias: str = "candidate"
    champion_alias: str = "champion"


class OrchestrationConfig(StrictModel):
    enabled: bool = False


class ServingConfig(StrictModel):
    model_uri: str | None = None
    host: str = "127.0.0.1"
    port: int = 8000


class Settings(StrictModel):
    project: ProjectConfig
    data: DataConfig
    schema_config: SchemaConfig = Field(alias="schema")
    target: TargetConfig
    split: SplitConfig
    model: ModelConfig
    evaluation: EvaluationConfig
    quality_gates: QualityGatesConfig
    tracking: TrackingConfig
    registry: RegistryConfig
    orchestration: OrchestrationConfig = Field(default_factory=OrchestrationConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    environment: str = "local"

    @classmethod
    def from_yaml(cls, path: str | Path) -> Settings:
        config_path = Path(path)
        payload = _read_yaml(config_path)
        if parent := payload.pop("extends", None):
            payload = _deep_merge(_read_yaml((config_path.parent / parent).resolve()), payload)
        for dotted, value in {
            "data.source.path": os.getenv("ML_TEMPLATE_DATA_PATH"),
            "tracking.uri": os.getenv("MLFLOW_TRACKING_URI"),
            "serving.model_uri": os.getenv("ML_TEMPLATE_MODEL_URI"),
        }.items():
            if value is not None:
                _set_nested(payload, dotted, value)
        return cls.model_validate(payload)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration not found: {path}")
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return value


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _set_nested(payload: dict[str, Any], dotted: str, value: Any) -> None:
    current = payload
    parts = dotted.split(".")
    for part in parts[:-1]:
        current = current.setdefault(part, {})
    current[parts[-1]] = value
