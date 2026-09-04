"""Shared prediction and batch-inference paths."""

from __future__ import annotations

from pathlib import Path

import mlflow
import pandas as pd

from ml_project.config import Settings
from ml_project.data import build_data_source
from ml_project.schema import FeatureSchema


def load_model(model_uri: str, tracking_uri: str | None = None):
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    return mlflow.sklearn.load_model(model_uri)


def predict_frame(model, data: pd.DataFrame, schema: FeatureSchema) -> pd.DataFrame:
    features = schema.validate(data)
    return pd.DataFrame({"prediction": model.predict(features)}, index=data.index)


def batch_predict(settings: Settings, model_uri: str, input_path: Path, output_path: Path) -> Path:
    data = build_data_source("local", input_path).load()
    model = load_model(model_uri, settings.tracking.uri)
    output = predict_frame(model, data, FeatureSchema.from_config(settings.schema_config))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return output_path
