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

## Design patterns and architectural decisions

The original project included separate demonstrations of the Strategy, Factory, and Template
Method patterns. Those examples were useful for learning, but the production pipeline also used
some of the same abstractions merely to wrap a single function. This refactor keeps the ideas where
they create a real extension point and explains the alternatives here.

### Strategy and dependency injection: choosing a model

A Strategy represents interchangeable behavior behind a stable interface. Creating a class
hierarchy for one regression model would add ceremony, so this project uses a lightweight Python
form of the same pattern: an estimator factory passed to `build_model()`.

```python
from sklearn.ensemble import RandomForestRegressor

from price_predictor.modeling import build_model

model = build_model(
    training_features,
    estimator_factory=lambda: RandomForestRegressor(
        n_estimators=300,
        random_state=42,
    ),
)
```

This is also dependency injection: model construction receives its variable dependency instead of
creating every possible estimator internally. Introduce a formal Strategy protocol or abstract
base class only when implementations need substantially different configuration or lifecycle
behavior.

### Factory: constructing the complete sklearn model

`build_model()` is a factory function. It creates the complete estimator graph—numeric and
categorical preprocessing, the selected regressor, and reversible target transformation. A
function is preferable to a `ModelFactory` class here because the factory has no state and exposes
only one operation.

The returned artifact accepts canonical raw features during both training and inference:

```text
raw features
  -> ColumnTransformer
       -> numeric median imputation
       -> categorical imputation and one-hot encoding
  -> regressor
  -> inverse target transformation
  -> predicted_sale_price
```

Add a class-based factory if model creation later depends on a registry of named algorithms,
plugins, credentials, or other shared state.

### Pipeline pattern: deterministic transformations

The sklearn `Pipeline` and `ColumnTransformer` are the most important patterns in the modeling
code. They keep fitted preprocessing with the estimator, prevent fitting encoders or imputers on
test data, support unseen categories, and guarantee that inference repeats the same transformations
as training.

ZenML provides a second, higher-level pipeline:

```text
ingest -> split -> train -> evaluate -> track/register
```

These pipelines have different responsibilities. sklearn transforms records and predicts prices;
ZenML orchestrates versioned workflow steps and records lineage.

### Template Method: when it is and is not useful

Template Method defines a fixed algorithm skeleton whose individual operations subclasses can
override. It can work well for multiple EDA reports that always run the same sequence, such as
`validate -> summarize -> visualize -> export`.

It was removed from the runtime pipeline because ZenML already expresses the workflow explicitly,
and subclass hooks would obscure the data flow. If several reports genuinely share a stable
sequence, a small base class can be appropriate in an optional analysis package; it should not be
required by model training.

### Adapter boundary: ZenML and MLflow

The domain functions in `data.py`, `schema.py`, and `modeling.py` know nothing about ZenML or
MLflow. `pipeline.py` adapts those functions into ZenML steps, while `tracking.py` adapts trained
models and metrics to MLflow. This separation is sometimes called a functional core with an
imperative shell:

- the core performs deterministic data and modeling work and is easy to unit test;
- the shell coordinates services, persistence, logging, and side effects.

This boundary makes it possible to replace either orchestration or tracking infrastructure without
rewriting the model logic.

### Quality Gate: explicit model lifecycle decisions

Registration is guarded by two conditions: the user must pass `--register`, and the model must meet
`MINIMUM_R2`. Passing the gate creates or updates the MLflow `candidate` alias; it does not silently
promote the model to production. This keeps training, technical validation, and business approval
as separate lifecycle decisions.

### Configuration object and feature contract

`Settings` centralizes environment configuration in one immutable dataclass instead of scattering
environment lookups throughout the project. `schema.py` is the single source of truth for ordered
raw model features. Both training and prediction validate against that contract, so schema drift
fails with a clear error instead of producing unreliable predictions.

### Practical rule for adding abstractions

Prefer a plain function or small data structure first. Add a named design pattern when there are at
least two meaningful implementations, an external system needs isolation, or the abstraction makes
testing and substitution materially easier. A pattern should clarify where change is expected—not
hide straightforward code behind extra classes.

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
