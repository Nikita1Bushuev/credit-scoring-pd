from fastapi import APIRouter, Header, Query, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.api.schemas import ClientData, PredictionResponse
from src.api.services import model_service

router = APIRouter()


@router.get("/")
def read_root():
    return {
        "message": "Credit Default Prediction API (ONNX + A/B) is alive!",
        "loaded_versions": list(model_service.sessions.keys()),
    }


@router.get("/health")
def health_check():
    return {
        "status": "ok" if model_service.is_ready else "degraded",
        "model_loaded": model_service.is_ready,
        "loaded_versions": list(model_service.sessions.keys()),
        "ab_test_split": model_service.ab_split,
    }


@router.get("/ab-stats")
def ab_stats():
    return model_service.get_ab_stats()


@router.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.post("/predict", response_model=PredictionResponse)
def predict(
    data: ClientData,
    model_version: str | None = Query(
        default=None,
        description="Optional override: auto, v1_fp32, or v2_int8",
    ),
    x_model_version: str | None = Header(default=None),
):
    chosen = model_version or x_model_version
    return model_service.predict(data.model_dump(), requested_version=chosen)
