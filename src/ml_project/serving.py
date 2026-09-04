"""FastAPI reference service loading the complete persisted sklearn pipeline."""

from __future__ import annotations

from contextlib import asynccontextmanager
from time import perf_counter

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from ml_project import __version__
from ml_project.config import Settings
from ml_project.inference import load_model, predict_frame
from ml_project.monitoring import NullPredictionObserver, PredictionObserver
from ml_project.schema import FeatureSchema, FeatureSchemaError


class PredictionRequest(BaseModel):
    records: list[dict[str, object]]


def create_app(
    settings: Settings, *, model=None, observer: PredictionObserver | None = None
) -> FastAPI:
    schema = FeatureSchema.from_config(settings.schema_config)
    monitor = observer or NullPredictionObserver()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = model or load_model(
            settings.serving.model_uri or "", settings.tracking.uri
        )
        yield

    app = FastAPI(title=settings.project.name, version=settings.project.version, lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request) -> dict[str, bool]:
        return {"ready": hasattr(request.app.state, "model")}

    @app.get("/version")
    def version() -> dict[str, str]:
        return {"service_version": __version__, "schema_version": schema.version}

    @app.post("/predict")
    def predict(payload: PredictionRequest, request: Request) -> dict[str, object]:
        started = perf_counter()
        succeeded = False
        try:
            if not payload.records:
                raise FeatureSchemaError("records must not be empty")
            predictions = predict_frame(
                request.app.state.model, pd.DataFrame.from_records(payload.records), schema
            )["prediction"].tolist()
            succeeded = True
            return {
                "predictions": predictions,
                "model_name": settings.registry.model_name,
                "schema_version": schema.version,
            }
        except FeatureSchemaError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        finally:
            monitor.record(
                latency_seconds=perf_counter() - started,
                succeeded=succeeded,
                model_version=settings.serving.model_uri,
            )

    return app
