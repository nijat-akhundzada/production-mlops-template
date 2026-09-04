"""Lifecycle-oriented command line interface."""

from __future__ import annotations

import json
from pathlib import Path

import click
import mlflow
import pandas as pd

from ml_project.config import Settings
from ml_project.inference import batch_predict, load_model, predict_frame
from ml_project.registry import promote_model, register_candidate, rollback_model
from ml_project.schema import FeatureSchema, validate_training_data
from ml_project.tracking import log_training_run
from ml_project.training import train as run_training


def settings_option(function):
    return click.option(
        "--config",
        "config_path",
        type=click.Path(exists=True, path_type=Path),
        default=Path("configs/base.yaml"),
        show_default=True,
    )(function)


@click.group()
def cli() -> None:
    """Operate a configured tabular-regression lifecycle."""


@cli.group()
def data() -> None:
    """Inspect and validate datasets."""


@data.command("validate")
@settings_option
def data_validate(config_path: Path) -> None:
    settings = Settings.from_yaml(config_path)
    frame = (
        pd.read_csv(settings.data.source.path)
        if settings.data.source.path.suffix == ".csv"
        else None
    )
    if frame is None:
        from ml_project.data import build_data_source

        frame = build_data_source(settings.data.source.type, settings.data.source.path).load()
    validate_training_data(
        frame, FeatureSchema.from_config(settings.schema_config), settings.target.column
    )
    click.echo(f"Valid: {len(frame)} rows, schema {settings.schema_config.version}")


@cli.command()
@settings_option
@click.option("--register", is_flag=True, help="Register a qualified candidate explicitly.")
def train(config_path: Path, register: bool) -> None:
    settings = Settings.from_yaml(config_path)
    result = run_training(settings)
    run_id = log_training_run(result, settings)
    version = None
    if register:
        version = register_candidate(
            run_id,
            settings.registry.model_name,
            qualified=result.gates.passed,
            alias=settings.registry.candidate_alias,
            metrics=result.validation_metrics,
            primary_metric=settings.evaluation.primary_metric,
            minimum_improvement=settings.quality_gates.minimum_improvement,
            incumbent_alias=settings.registry.champion_alias,
        )
    click.echo(
        json.dumps(
            {
                "run_id": run_id,
                "registered_version": version,
                "validation": result.validation_metrics,
                "test": result.test_metrics,
                "gates_passed": result.gates.passed,
            },
            indent=2,
        )
    )


@cli.command()
@settings_option
@click.option("--run-id", required=True)
def register(config_path: Path, run_id: str) -> None:
    settings = Settings.from_yaml(config_path)
    mlflow.set_tracking_uri(settings.tracking.uri)
    client = mlflow.MlflowClient(tracking_uri=settings.tracking.uri)
    run = client.get_run(run_id)
    qualified = run.data.tags.get("lifecycle") == "qualified"
    click.echo(
        register_candidate(
            run_id,
            settings.registry.model_name,
            qualified=qualified,
            alias=settings.registry.candidate_alias,
        )
    )


@cli.command()
@settings_option
@click.option("--version", required=True)
def promote(config_path: Path, version: str) -> None:
    settings = Settings.from_yaml(config_path)
    mlflow.set_tracking_uri(settings.tracking.uri)
    previous = promote_model(
        settings.registry.model_name, version, champion_alias=settings.registry.champion_alias
    )
    click.echo(f"Promoted {version}; previous champion: {previous or 'none'}")


@cli.command()
@settings_option
@click.option("--version", required=True)
def rollback(config_path: Path, version: str) -> None:
    settings = Settings.from_yaml(config_path)
    mlflow.set_tracking_uri(settings.tracking.uri)
    rollback_model(
        settings.registry.model_name, version, champion_alias=settings.registry.champion_alias
    )
    click.echo(f"Champion alias now points to {version}")


@cli.command()
@settings_option
@click.option("--model-uri", required=True)
@click.option("--input-file", type=click.Path(exists=True, path_type=Path), required=True)
def predict(config_path: Path, model_uri: str, input_file: Path) -> None:
    settings = Settings.from_yaml(config_path)
    payload = json.loads(input_file.read_text())
    records = payload if isinstance(payload, list) else [payload]
    output = predict_frame(
        load_model(model_uri, settings.tracking.uri),
        pd.DataFrame.from_records(records),
        FeatureSchema.from_config(settings.schema_config),
    )
    values = output.to_dict(orient="records")
    click.echo(json.dumps(values[0] if len(values) == 1 else values, indent=2))


@cli.command("batch-predict")
@settings_option
@click.option("--model-uri", required=True)
@click.option("--input-file", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--output-file", type=click.Path(path_type=Path), required=True)
def batch_predict_command(
    config_path: Path, model_uri: str, input_file: Path, output_file: Path
) -> None:
    settings = Settings.from_yaml(config_path)
    click.echo(batch_predict(settings, model_uri, input_file, output_file))


@cli.command()
@settings_option
def serve(config_path: Path) -> None:
    try:
        import uvicorn
    except ImportError as error:
        raise click.ClickException("Install the serving extra: uv sync --extra serving") from error
    settings = Settings.from_yaml(config_path)
    if not settings.serving.model_uri:
        raise click.ClickException("serving.model_uri or ML_TEMPLATE_MODEL_URI is required")
    from ml_project.serving import create_app

    uvicorn.run(create_app(settings), host=settings.serving.host, port=settings.serving.port)


@cli.command()
@settings_option
def doctor(config_path: Path) -> None:
    settings = Settings.from_yaml(config_path)
    checks = {
        "configuration": "ok",
        "dataset": "ok" if settings.data.source.path.is_file() else "missing",
    }
    try:
        mlflow.MlflowClient(tracking_uri=settings.tracking.uri).search_experiments(max_results=1)
        checks["mlflow"] = "ok"
    except Exception as error:  # external connectivity diagnostic
        checks["mlflow"] = f"unavailable: {type(error).__name__}"
    click.echo(json.dumps(checks, indent=2))
    if "missing" in checks.values():
        raise click.ClickException("One or more required checks failed")


if __name__ == "__main__":
    cli()
