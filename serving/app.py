"""FastAPI online inference service.

Run:
    uvicorn serving.app:app --host 0.0.0.0 --port 8000
Docs:
    http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from serving.schemas import (
    BatchRequest, BatchResponse, CustomerFeatures, HealthResponse, PredictionResponse,
)
from src.inference import ChurnModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("churn.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = ChurnModel().load()  # load once, not per request
    yield


app = FastAPI(title="Telco Churn Prediction API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Process-Time-ms"] = f"{ms:.2f}"
    log.info("%s %s %d %.2fms", request.method, request.url.path, response.status_code, ms)
    return response


def _model(request: Request) -> ChurnModel:
    return request.app.state.model


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    m = _model(request)
    return HealthResponse(
        status="ok" if m.ready else "degraded",
        model_loaded=m.ready,
        model_version=m.version,
        model_name=m.metadata.get("model_name"),
        threshold=m.threshold,
        detail=m.load_error,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures, request: Request) -> PredictionResponse:
    pred = _model(request).predict([customer.model_dump()])[0]
    return PredictionResponse(**pred.__dict__)


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(body: BatchRequest, request: Request) -> BatchResponse:
    preds = _model(request).predict([r.model_dump() for r in body.records])
    return BatchResponse(predictions=[PredictionResponse(**p.__dict__) for p in preds])
