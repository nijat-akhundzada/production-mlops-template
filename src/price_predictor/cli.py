"""Command-line entry points."""

from __future__ import annotations

import json
from pathlib import Path

import click
import mlflow
import pandas as pd

from price_predictor.config import Settings
from price_predictor.pipeline import training_pipeline
from price_predictor.schema import select_features


@click.group()
def cli() -> None:
    """Run and inspect the sample MLOps pipeline."""


@cli.command()
@click.option("--data-path", type=click.Path(path_type=Path), default=None)
@click.option("--target", default=None, help="Regression target column.")
@click.option("--register", is_flag=True, help="Register only if the quality threshold passes.")
def train(data_path: Path | None, target: str | None, register: bool) -> None:
    """Run the ZenML pipeline and track its model in MLflow."""
    settings = Settings.from_env()
    training_pipeline(
        data_path=str(data_path or settings.data_path),
        target_column=target or settings.target_column,
        test_size=settings.test_size,
        random_seed=settings.random_seed,
        tracking_uri=settings.mlflow_tracking_uri,
        experiment_name=settings.mlflow_experiment_name,
        model_name=settings.mlflow_model_name,
        register=register,
        minimum_r2=settings.minimum_r2,
    )
    click.echo(f"Pipeline completed. MLflow UI: {settings.mlflow_tracking_uri}")


@cli.command()
@click.option("--model-uri", required=True, help="For example: runs:/<run-id>/model")
@click.option("--input-file", type=click.Path(exists=True, path_type=Path), required=True)
def predict(model_uri: str, input_file: Path) -> None:
    """Load an MLflow model and predict rows from a JSON records file."""
    settings = Settings.from_env()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    model = mlflow.sklearn.load_model(model_uri)
    payload = json.loads(input_file.read_text())
    records = payload if isinstance(payload, list) else [payload]
    features = select_features(pd.DataFrame.from_records(records))
    predictions = model.predict(features)
    result = [{"predicted_sale_price": round(float(value), 2)} for value in predictions]
    click.echo(json.dumps(result[0] if len(result) == 1 else result, indent=2))


if __name__ == "__main__":
    cli()
