"""Local functional training workflow, independent of orchestration frameworks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ml_project.config import Settings
from ml_project.data import build_data_source, dataset_content_sha256, source_artifact_sha256
from ml_project.modeling import (
    DatasetSplits,
    GateResult,
    baseline_metrics,
    build_model,
    evaluate_gates,
    fit_model,
    regression_metrics,
    split_dataset,
)
from ml_project.schema import FeatureSchema, validate_training_data


@dataclass(frozen=True)
class TrainingResult:
    model: Any
    splits: DatasetSplits
    validation_metrics: dict[str, float]
    test_metrics: dict[str, float]
    baseline_metrics: dict[str, float]
    gates: GateResult
    provenance: dict[str, object]


def train(settings: Settings) -> TrainingResult:
    source = build_data_source(settings.data.source.type, settings.data.source.path)
    data = source.load()
    schema = FeatureSchema.from_config(settings.schema_config)
    validate_training_data(data, schema, settings.target.column)
    splits = split_dataset(data, schema, settings.target.column, settings.split)
    model = build_model(schema, settings.model, settings.target.transform)
    fit_model(model, splits.x_train, splits.y_train, settings.target.transform)
    validation = regression_metrics(
        model, splits.x_validation, splits.y_validation, settings.evaluation.metrics
    )
    test = regression_metrics(model, splits.x_test, splits.y_test, settings.evaluation.metrics)
    baseline = baseline_metrics(splits, settings.evaluation)
    gates = evaluate_gates(validation, settings.quality_gates)
    provenance = {
        "source_artifact_sha256": source_artifact_sha256(settings.data.source.path),
        "dataset_content_sha256": dataset_content_sha256(data),
        "row_count": len(data),
        "feature_count": len(schema.features),
        "target": settings.target.column,
        "schema_version": schema.version,
        "train_rows": len(splits.x_train),
        "validation_rows": len(splits.x_validation),
        "test_rows": len(splits.x_test),
        "split_seed": settings.split.random_seed,
    }
    return TrainingResult(model, splits, validation, test, baseline, gates, provenance)
