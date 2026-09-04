# Production MLOps Template

A configuration-first reference architecture for tabular regression. The reusable `ml_project`
package has no dataset-specific feature names; Ames Housing is a runnable example under
`configs/examples/` and `examples/ames/`.

## Architecture

```text
YAML config + DataSource
          |
          v
validate shared FeatureSchema -> train / validation / untouched test
          |                         |
          v                         v
 persisted sklearn pipeline   metrics + baseline + gates
 (impute/encode/model/target)       |
          |                         v
     batch / FastAPI         MLflow experiment run
                                   |
                            explicit registration
                                   |
                         candidate -> champion -> rollback
```

The functional core in `data.py`, `schema.py`, `modeling.py`, and `training.py` runs locally and
does not import ZenML. `orchestration.py` is an optional adapter. MLflow tracking, registry changes,
and serving are separate modules, so training does not imply promotion or deployment.

## Quick start

```bash
uv sync --extra serving
uv run ml-template data validate --config configs/examples/ames.yaml
uv run ml-template train --config configs/examples/ames.yaml
```

Add `--register` only when a qualified run should become the `candidate`. Promotion is separate:

```bash
uv run ml-template promote --config configs/examples/ames.yaml --version 3
uv run ml-template rollback --config configs/examples/ames.yaml --version 2
```

Start local infrastructure with `docker compose up -d --build`. Compose is a production-like
development reference, not a production deployment. Internet-facing environments need external
secrets, TLS, authentication, backups, managed durable stores, and controlled ingress.

## Configuration and adapting a dataset

Copy `configs/base.yaml`, then set the data path, ordered numerical/categorical features, target,
transform (`none` or `log1p`), split, model, metrics, gates, and MLflow names. A new regression
dataset should require configuration—not Python edits. Feature order, types, nullability, and
optional numeric bounds form one versioned contract used by training and inference.

Secrets are absent from YAML. Supported environment overrides are `ML_TEMPLATE_DATA_PATH`,
`MLFLOW_TRACKING_URI`, and `ML_TEMPLATE_MODEL_URI`.

## Lifecycle

- Training creates deterministic train/validation/test splits. Fitted imputers and encoders see only
  training data. Validation drives gates; test metrics remain a final unbiased report.
- `DummyRegressor` metrics show whether the candidate improves on a trivial baseline. Absolute gates
  support minimum R² and maximum MAE/RMSE; `improves_on` provides the relative incumbent policy.
- MLflow logs source and logical dataset hashes, row/split counts, schema/model/project versions,
  Git state, Python version, timestamp, parameters, metrics, and the model artifact.
- Registration assigns `candidate` after qualification. `promote` and `rollback` move the `champion`
  alias explicitly; deprecated MLflow stages are not used.

## Inference and serving

The artifact accepts raw named features and owns preprocessing, eliminating train-serving skew.

```bash
uv run ml-template predict --config configs/examples/ames.yaml \
  --model-uri 'models:/ames-house-price-regressor@champion' \
  --input-file examples/ames/request.json

uv run ml-template batch-predict --config path/to/project.yaml \
  --model-uri 'models:/my-model@champion' --input-file data/scoring.csv \
  --output-file artifacts/predictions.csv
```

Batch output has a generic `prediction` column. Set `serving.model_uri`, then run
`ml-template serve --config ...`. The FastAPI reference exposes `GET /health`, `/ready`, `/version`,
and `POST /predict` with `{ "records": [...] }`; responses include model and schema metadata.

## Monitoring and retraining

`PredictionObserver` is the adapter point for request counts, latency, failures, and model version.
Production adapters can emit Prometheus/OpenTelemetry metrics. Offline jobs should compare feature
and prediction distributions; delayed labels enable actual-vs-predicted monitoring. Retraining may
be schedule-, dataset-, manual-, drift-, or performance-driven and remains outside the training core.

## Analysis, testing, and CI

`analysis/EDA.ipynb` uses functions in `analysis/analysis_src`; install `uv sync --extra analysis`.
Plotting dependencies do not enter the production runtime.

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src/ml_project
uv run pytest
uv build
docker compose config --quiet
```

Tests are split into unit, integration, and smoke suites. See `docs/migration-audit.md` for the
source-to-template decisions.

## Repository map

```text
configs/                 generic base and dataset examples
src/ml_project/          reusable functional core and service adapters
analysis/analysis_src/   optional EDA utilities
examples/ames/           sample request and walkthrough
tests/{unit,integration,smoke}/
docs/migration-audit.md  migration rationale
compose.yaml             local MLflow/MinIO/ZenML reference stack
```

Environment-specific work remains: IAM, secret management, infrastructure-as-code, autoscaling,
availability targets, alert routing, retention/backups, and organization-specific approval policy.
