"""Framework-independent training, evaluation, and model-selection logic."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ml_project.config import EvaluationConfig, ModelConfig, QualityGatesConfig, SplitConfig
from ml_project.schema import FeatureSchema


@dataclass(frozen=True)
class DatasetSplits:
    x_train: pd.DataFrame
    x_validation: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series


@dataclass(frozen=True)
class GateResult:
    passed: bool
    reasons: tuple[str, ...]


def split_dataset(
    data: pd.DataFrame, schema: FeatureSchema, target: str, split: SplitConfig
) -> DatasetSplits:
    usable = data.dropna(subset=[target]).copy()
    features, labels = schema.validate(usable), usable[target]
    x_development, x_test, y_development, y_test = train_test_split(
        features, labels, test_size=split.test_size, random_state=split.random_seed
    )
    relative_validation = split.validation_size / (1 - split.test_size)
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_development,
        y_development,
        test_size=relative_validation,
        random_state=split.random_seed,
    )
    return DatasetSplits(x_train, x_validation, x_test, y_train, y_validation, y_test)


def build_estimator(config: ModelConfig):
    factories = {
        "linear_regression": LinearRegression,
        "random_forest": RandomForestRegressor,
    }
    try:
        return factories[config.type](**config.params)
    except TypeError as error:
        raise ValueError(f"Invalid parameters for model '{config.type}': {error}") from error


def _identity(values):
    return values


def _target_functions(name: str):
    if name == "none":
        return _identity, _identity
    if name == "log1p":
        return np.log1p, np.expm1
    raise ValueError(f"Unsupported target transform: {name}")


def validate_target(target: pd.Series, transform: str) -> None:
    if not pd.api.types.is_numeric_dtype(target):
        raise ValueError("Regression target must be numeric")
    if transform == "log1p" and (target <= -1).any():
        raise ValueError("log1p target transform requires every target value to be greater than -1")


def build_model(schema: FeatureSchema, model: ModelConfig, target_transform: str):
    transform, inverse = _target_functions(target_transform)
    preprocessor = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), list(schema.numerical)),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                list(schema.categorical),
            ),
        ]
    )
    raw_pipeline = Pipeline([("preprocessor", preprocessor), ("regressor", build_estimator(model))])
    return TransformedTargetRegressor(regressor=raw_pipeline, func=transform, inverse_func=inverse)


def fit_model(model, features: pd.DataFrame, target: pd.Series, transform: str):
    validate_target(target, transform)
    return model.fit(features, target)


def regression_metrics(
    model, features: pd.DataFrame, target: pd.Series, requested: Sequence[str]
) -> dict[str, float]:
    predictions = model.predict(features)
    available = {
        "mae": float(mean_absolute_error(target, predictions)),
        "mse": float(mean_squared_error(target, predictions)),
        "rmse": float(mean_squared_error(target, predictions) ** 0.5),
        "r2": float(r2_score(target, predictions)),
    }
    return {name: available[name] for name in requested}


def baseline_metrics(splits: DatasetSplits, evaluation: EvaluationConfig) -> dict[str, float]:
    baseline = DummyRegressor(strategy="mean").fit(splits.x_train, splits.y_train)
    return regression_metrics(
        baseline, splits.x_validation, splits.y_validation, evaluation.metrics
    )


def evaluate_gates(metrics: dict[str, float], gates: QualityGatesConfig) -> GateResult:
    reasons = []
    checks = (
        ("r2", gates.r2_min, lambda a, b: a >= b, "minimum"),
        ("mae", gates.mae_max, lambda a, b: a <= b, "maximum"),
        ("rmse", gates.rmse_max, lambda a, b: a <= b, "maximum"),
    )
    for metric, threshold, compare, label in checks:
        if threshold is not None and (
            metric not in metrics or not compare(metrics[metric], threshold)
        ):
            reasons.append(f"{metric} did not meet {label} {threshold}")
    return GateResult(not reasons, tuple(reasons))


def improves_on(
    candidate: dict[str, float], incumbent: dict[str, float] | None, metric: str, minimum: float
) -> bool:
    if incumbent is None:
        return True
    direction = 1 if metric == "r2" else -1
    return direction * (candidate[metric] - incumbent[metric]) >= minimum


def model_parameters(config: ModelConfig, transform: str) -> dict[str, Any]:
    return {"model_type": config.type, "target_transform": transform, **config.params}
