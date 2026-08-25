# ML Pipeline Template + Ames Housing Sample

A small, reusable tabular-regression template built around **ZenML** orchestration,
**MLflow** experiment tracking, **scikit-learn**, and **uv**. The bundled Ames Housing
archive is a working sample; replace it and the environment settings to start a new project.

## What is reusable

- `src/price_predictor/data.py`: safe CSV/ZIP ingestion and input validation
- `src/price_predictor/modeling.py`: framework-independent preprocessing, training, and metrics
- `src/price_predictor/pipeline.py`: thin ZenML steps and MLflow tracking
- `src/price_predictor/config.py`: environment-based project configuration
- `tests/`: fast unit tests that do not need Docker

The package name, model implementation, target, data path, experiment name, and deployment
credentials are intended customization points. Search for `price_predictor` and the defaults in
`.env.example` when using this repository as a template.

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/) and Docker with Compose.

```bash
cp .env.example .env
uv sync
docker compose up -d --build
```

Open ZenML at <http://localhost:8080>, create the initial user, then connect the local client:

```bash
uv run zenml login http://localhost:8080
uv run ml-template train
```

MLflow is available at <http://localhost:5000>, ZenML at <http://localhost:8080>, and the
MinIO console at <http://localhost:9001>. Stop services without deleting their volumes:

```bash
docker compose down
```

If a default port is already occupied, change `MLFLOW_PORT`, `ZENML_PORT`, or the MinIO port
variables in `.env`; keep `MLFLOW_TRACKING_URI` aligned with the selected host port.

To delete local service databases and artifacts as well, explicitly run
`docker compose down --volumes`.

## Use your own dataset

Point `DATA_PATH` at a CSV or a ZIP containing exactly one CSV, and set `TARGET_COLUMN`:

```bash
DATA_PATH=/path/to/data.csv TARGET_COLUMN=revenue uv run ml-template train
```

The default estimator accepts mixed numeric and categorical columns. Customize `build_model()`
for another estimator or preprocessing graph while leaving orchestration unchanged.

The sample deliberately uses a documented ten-feature contract. Both training and inference call
the same validator, and the persisted sklearn pipeline owns imputation, categorical encoding, and
target transformation. `TransformedTargetRegressor` trains against `log1p(SalePrice)` while
automatically returning predictions in original currency units.

## Quality commands

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Equivalent `make lint`, `make format`, and `make test` shortcuts are included. Dependencies are
declared in `pyproject.toml` and fully pinned by the committed `uv.lock`.

## Prediction example

Create a JSON file containing a list of feature records, then use an MLflow model URI shown in
the tracking UI:

```bash
uv run ml-template predict \
  --model-uri 'models:/ames-house-price-regressor@candidate' \
  --input-file examples/house.json
```

Pass `--register` to training to register a version only when its R-squared meets `MINIMUM_R2`.
Qualified versions receive the `candidate` alias; production promotion remains a deliberate manual
decision in MLflow rather than a side effect of every training run.

## Architecture

```text
Ames ZIP -> ZenML pipeline -> ingest -> split -> train -> evaluate -> track
                                      |                     |
                                      |                     v
                                      |              MLflow server
                                      |               /          \
                                      |        PostgreSQL        MinIO
                                      v
                         ZenML metadata server -> MySQL
```

ZenML owns orchestration, step lineage, and reproducible pipeline runs. MLflow owns experiment
metrics, model artifacts, and registry lifecycle. Domain training code has no ZenML decorators and
is unit-testable without either service.

ZenML OSS 0.96 supports SQLite and MySQL-compatible metadata stores, not PostgreSQL. The Compose
stack therefore uses persistent MySQL for ZenML and PostgreSQL for MLflow instead of forcing an
unsupported shared database.

## Repository structure

```text
src/price_predictor/  reusable configuration, schema, modeling, tracking, and orchestration
tests/                Docker-free unit tests
examples/             valid raw inference payloads
data/                 sample archive and provenance note
docker/               MLflow service image
analysis/              optional EDA notebook, isolated from production code
```

## From sample to template

Rename the package, replace the canonical schema and sample data, then supply another estimator
factory to `build_model`. The orchestration and tracking boundaries can remain unchanged. Linear
regression is an educational baseline, not a claim that it is optimal for every tabular problem.

## Production considerations

This Compose stack is a local reference architecture. An internet-facing deployment should use a
secrets manager, TLS and authenticated ingress, managed databases/object storage, backups,
monitoring, vulnerability scanning, and a controlled model-approval workflow.

## Repository hygiene

Generated ZenML metadata, MLflow runs, model artifacts, extracted data, virtual environments,
and local secrets are ignored. Never commit `.env`; `.env.example` contains safe development
defaults only. For internet-facing use, replace the credentials and put both UIs behind
authentication and TLS.

## Licensing before publication

The original repository did not contain reliable ownership or licensing information. `LICENSE` is
intentionally not fabricated. Confirm that you own the code and dataset rights, then add the
license and copyright holder you choose before publishing.
