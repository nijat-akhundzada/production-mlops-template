"""Experiment logging only; registry mutations live in registry.py."""

from __future__ import annotations

import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import mlflow
from mlflow.models import infer_signature

from ml_project.config import Settings
from ml_project.modeling import model_parameters
from ml_project.training import TrainingResult


def git_provenance(cwd: str | Path = ".") -> dict[str, str]:
    def run(*args: str) -> str:
        result = subprocess.run(args, cwd=cwd, check=False, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else "unknown"

    return {
        "git_commit": run("git", "rev-parse", "HEAD"),
        "git_dirty": str(bool(run("git", "status", "--porcelain"))).lower(),
    }


def log_training_run(result: TrainingResult, settings: Settings) -> str:
    mlflow.set_tracking_uri(settings.tracking.uri)
    mlflow.set_experiment(settings.tracking.experiment_name)
    example = result.splits.x_train.head(3)
    signature = infer_signature(example, result.model.predict(example))
    tags = {
        "project": settings.project.name,
        "project_version": settings.project.version,
        "lifecycle": "qualified" if result.gates.passed else "rejected",
        "python_version": platform.python_version(),
        "trained_at": datetime.now(UTC).isoformat(),
        **git_provenance(),
    }
    with mlflow.start_run(tags=tags) as run:
        mlflow.log_params(model_parameters(settings.model, settings.target.transform))
        mlflow.log_params(
            {key: value for key, value in result.provenance.items() if not isinstance(value, dict)}
        )
        mlflow.log_metrics({f"validation_{k}": v for k, v in result.validation_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in result.test_metrics.items()})
        mlflow.log_metrics({f"baseline_{k}": v for k, v in result.baseline_metrics.items()})
        mlflow.log_dict(settings.schema_config.model_dump(), "schema.json")
        model_info = mlflow.sklearn.log_model(
            result.model,
            name="model",
            signature=signature,
            input_example=example,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        mlflow.set_tag("logged_model_uri", model_info.model_uri)
        return run.info.run_id
