"""ZenML orchestration layer for the reusable training workflow."""

from __future__ import annotations

from typing import Annotated

import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import train_test_split
from zenml import pipeline, step

from price_predictor.data import load_dataset, validate_dataset
from price_predictor.modeling import build_model, regression_metrics, split_features
from price_predictor.tracking import log_training_run


@step
def ingest_data(path: str, target_column: str) -> pd.DataFrame:
    """Read and validate source data."""
    data = load_dataset(path)
    validate_dataset(data, target_column)
    return data


@step
def create_splits(
    data: pd.DataFrame, target_column: str, test_size: float, random_seed: int
) -> tuple[
    Annotated[pd.DataFrame, "x_train"],
    Annotated[pd.DataFrame, "x_test"],
    Annotated[pd.Series, "y_train"],
    Annotated[pd.Series, "y_test"],
]:
    """Create deterministic training and evaluation sets."""
    features, target = split_features(data, target_column)
    return train_test_split(features, target, test_size=test_size, random_state=random_seed)


@step
def train_model(x_train: pd.DataFrame, y_train: pd.Series) -> TransformedTargetRegressor:
    """Fit the complete raw-features-to-original-price model."""
    model = build_model(x_train)
    model.fit(x_train, y_train)
    return model


@step
def evaluate_model(
    model: TransformedTargetRegressor, x_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, float]:
    """Evaluate predictions on the original SalePrice scale."""
    return regression_metrics(model, x_test, y_test)


@step(enable_cache=False)
def track_model(
    model: TransformedTargetRegressor,
    x_train: pd.DataFrame,
    metrics: dict[str, float],
    tracking_uri: str,
    experiment_name: str,
    data_path: str,
    target_column: str,
    model_name: str,
    register: bool,
    minimum_r2: float,
) -> str:
    """Record the run in MLflow; registry updates require an explicit flag and quality gate."""
    return log_training_run(
        model=model,
        x_example=x_train,
        metrics=metrics,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        data_path=data_path,
        target_column=target_column,
        model_name=model_name,
        register=register,
        minimum_r2=minimum_r2,
    )


@pipeline(name="regression_training_pipeline")
def training_pipeline(
    data_path: str,
    target_column: str,
    test_size: float,
    random_seed: int,
    tracking_uri: str,
    experiment_name: str,
    model_name: str,
    register: bool = False,
    minimum_r2: float = 0.6,
) -> tuple[TransformedTargetRegressor, dict[str, float], str]:
    """Reusable regression training pipeline."""
    data = ingest_data(path=data_path, target_column=target_column)
    x_train, x_test, y_train, y_test = create_splits(
        data=data,
        target_column=target_column,
        test_size=test_size,
        random_seed=random_seed,
    )
    model = train_model(x_train=x_train, y_train=y_train)
    metrics = evaluate_model(model=model, x_test=x_test, y_test=y_test)
    run_id = track_model(
        model=model,
        x_train=x_train,
        metrics=metrics,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        data_path=data_path,
        target_column=target_column,
        model_name=model_name,
        register=register,
        minimum_r2=minimum_r2,
    )
    return model, metrics, run_id
