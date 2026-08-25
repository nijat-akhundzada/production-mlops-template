"""Centralized MLflow tracking and registry operations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import TransformedTargetRegressor

from price_predictor.modeling import model_parameters


def dataset_fingerprint(path: str | Path) -> str:
    """Return a short content hash for dataset traceability."""
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return digest[:16]


def log_training_run(
    *,
    model: TransformedTargetRegressor,
    x_example: pd.DataFrame,
    metrics: dict[str, float],
    tracking_uri: str,
    experiment_name: str,
    data_path: str,
    target_column: str,
    model_name: str,
    register: bool,
    minimum_r2: float,
) -> str:
    """Log one coherent run and optionally register a quality-qualified candidate."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    predictions = model.predict(x_example)
    signature = infer_signature(x_example, predictions)

    with mlflow.start_run(tags={"project": "ames-housing-sample", "lifecycle": "candidate"}) as run:
        mlflow.log_params(model_parameters(model))
        mlflow.log_param("target_column", target_column)
        mlflow.log_param("dataset_sha256", dataset_fingerprint(data_path))
        mlflow.log_metrics(metrics)
        mlflow.log_dict(
            json.loads(x_example.head(1).to_json(orient="records"))[0], "feature_example.json"
        )
        registered_name = model_name if register and metrics["r2"] >= minimum_r2 else None
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=x_example.head(3),
            registered_model_name=registered_name,
        )

        if registered_name and model_info.registered_model_version:
            client = mlflow.MlflowClient()
            client.set_registered_model_alias(
                registered_name, "candidate", model_info.registered_model_version
            )
            client.set_model_version_tag(
                registered_name,
                model_info.registered_model_version,
                "validation_status",
                "passed_r2_threshold",
            )
        return run.info.run_id
