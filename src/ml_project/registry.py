"""Explicit MLflow registration, candidate selection, promotion, and rollback."""

from __future__ import annotations

from contextlib import suppress

import mlflow


def register_candidate(
    run_id: str,
    model_name: str,
    *,
    qualified: bool,
    alias: str = "candidate",
    metrics: dict[str, float] | None = None,
    primary_metric: str | None = None,
    minimum_improvement: float = 0.0,
    incumbent_alias: str = "champion",
) -> str:
    if not qualified:
        raise ValueError("Refusing to register a model that failed quality gates")
    client = mlflow.MlflowClient()
    if (
        metrics
        and primary_metric
        and not _improves_on_alias(
            client,
            model_name,
            incumbent_alias,
            metrics[primary_metric],
            primary_metric,
            minimum_improvement,
        )
    ):
        raise ValueError("Candidate does not improve sufficiently on the champion")
    run = client.get_run(run_id)
    model_uri = run.data.tags.get("logged_model_uri", f"runs:/{run_id}/model")
    version = mlflow.register_model(model_uri, model_name)
    client.set_registered_model_alias(model_name, alias, version.version)
    client.set_model_version_tag(model_name, version.version, "lifecycle", "candidate")
    for name, value in (metrics or {}).items():
        client.set_model_version_tag(model_name, version.version, f"metric.{name}", str(value))
    return str(version.version)


def _improves_on_alias(
    client,
    model_name: str,
    alias: str,
    candidate: float,
    metric: str,
    minimum: float,
) -> bool:
    try:
        incumbent = client.get_model_version_by_alias(model_name, alias)
    except mlflow.MlflowException:
        return True
    value = incumbent.tags.get(f"metric.{metric}")
    if value is None:
        raise ValueError(f"Champion lacks comparison metric '{metric}'")
    improvement = candidate - float(value) if metric == "r2" else float(value) - candidate
    return improvement >= minimum


def promote_model(model_name: str, version: str, *, champion_alias: str = "champion") -> str | None:
    client = mlflow.MlflowClient()
    previous = None
    with suppress(mlflow.MlflowException):
        previous = str(client.get_model_version_by_alias(model_name, champion_alias).version)
    if previous is not None:
        client.set_model_version_tag(model_name, previous, "previous_champion", "true")
    client.set_registered_model_alias(model_name, champion_alias, version)
    client.set_model_version_tag(model_name, version, "lifecycle", "champion")
    return previous


def rollback_model(model_name: str, version: str, *, champion_alias: str = "champion") -> None:
    client = mlflow.MlflowClient()
    client.get_model_version(model_name, version)
    client.set_registered_model_alias(model_name, champion_alias, version)
    client.set_model_version_tag(model_name, version, "lifecycle", "champion_rollback")


def alias_model_uri(model_name: str, alias: str) -> str:
    return f"models:/{model_name}@{alias}"
