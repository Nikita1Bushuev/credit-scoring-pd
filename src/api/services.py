import json
import logging
import os
import random
import time
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from fastapi import HTTPException
from prometheus_client import Counter, Gauge, Histogram

from src.data.make_dataset import fix_categorical_anomalies
from src.features.build_features import build_features

logger = logging.getLogger("credit_scoring_api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))

MODEL_FP32_PATH = Path(os.getenv("MODEL_FP32_PATH", "models/credit_nn.onnx"))
MODEL_INT8_PATH = Path(os.getenv("MODEL_INT8_PATH", "models/credit_nn_int8.onnx"))
PREPROCESSOR_PATH = Path(os.getenv("PREPROCESSOR_PATH", "models/nn_preprocessor.joblib"))
THRESHOLD = float(os.getenv("THRESHOLD", "0.3"))
AB_TEST_SPLIT = float(os.getenv("AB_TEST_SPLIT", "0.5"))

REQUEST_COUNTER = Counter(
    "credit_scoring_requests_total",
    "Total number of credit scoring prediction requests",
    ["model_version", "prediction", "status"],
)
LATENCY_HISTOGRAM = Histogram(
    "credit_scoring_inference_latency_seconds",
    "Model inference latency in seconds",
    ["model_version"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
PROBABILITY_HISTOGRAM = Histogram(
    "credit_scoring_default_probability",
    "Predicted default probability distribution",
    ["model_version"],
    buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
MODELS_LOADED_GAUGE = Gauge(
    "credit_scoring_models_loaded",
    "Number of ONNX model versions loaded in memory",
)


def _to_float32_array(matrix) -> np.ndarray:
    """Convert dense or sparse matrix to float32 without importing PyTorch."""
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.ascontiguousarray(matrix, dtype=np.float32)


def _log_json(event: str, **fields) -> None:
    payload = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": event}
    payload.update(fields)
    logger.info(json.dumps(payload, ensure_ascii=False))


class ModelService:
    def __init__(self) -> None:
        self.threshold = THRESHOLD
        self.ab_split = AB_TEST_SPLIT
        self.preprocessor = None
        self.sessions: dict[str, ort.InferenceSession] = {}
        self.ab_stats: dict[str, dict[str, float]] = {}
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        try:
            if PREPROCESSOR_PATH.exists():
                self.preprocessor = joblib.load(PREPROCESSOR_PATH)
            else:
                _log_json("artifact_missing", path=str(PREPROCESSOR_PATH))

            for version, path in [("v1_fp32", MODEL_FP32_PATH), ("v2_int8", MODEL_INT8_PATH)]:
                if path.exists():
                    opts = ort.SessionOptions()
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    self.sessions[version] = ort.InferenceSession(
                        str(path),
                        sess_options=opts,
                        providers=["CPUExecutionProvider"],
                    )
                    self.ab_stats[version] = {
                        "requests": 0,
                        "defaults": 0,
                        "prob_sum": 0.0,
                        "latency_ms_sum": 0.0,
                    }
                else:
                    _log_json("artifact_missing", version=version, path=str(path))

            MODELS_LOADED_GAUGE.set(len(self.sessions))
            _log_json(
                "models_initialized",
                loaded_versions=list(self.sessions.keys()),
                ab_split_v2=self.ab_split,
                threshold=self.threshold,
            )
        except Exception as exc:
            _log_json("model_load_error", error=str(exc))

    @property
    def is_ready(self) -> bool:
        return self.preprocessor is not None and len(self.sessions) > 0

    def _select_version(self, requested_version: str | None) -> str:
        if requested_version and requested_version != "auto":
            if requested_version not in self.sessions:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unknown model_version '{requested_version}'. "
                    f"Available: {list(self.sessions.keys())}",
                )
            return requested_version

        if "v1_fp32" in self.sessions and "v2_int8" in self.sessions:
            return "v2_int8" if random.random() < self.ab_split else "v1_fp32"

        return next(iter(self.sessions.keys()))

    def predict(self, data_dict: dict, requested_version: str | None = None) -> dict:
        if not self.is_ready:
            REQUEST_COUNTER.labels("none", "error", "503").inc()
            raise HTTPException(status_code=503, detail="ONNX models or preprocessor not loaded")

        version = self._select_version(requested_version)
        session = self.sessions[version]
        t_start = time.perf_counter()

        try:
            df = pd.DataFrame([data_dict])
            df = fix_categorical_anomalies(df)
            processed_df = build_features(df)
            features = _to_float32_array(self.preprocessor.transform(processed_df))
        except Exception as exc:
            REQUEST_COUNTER.labels(version, "error", "400").inc()
            _log_json("feature_engineering_error", model_version=version, error=str(exc))
            raise HTTPException(status_code=400, detail=f"Feature preprocessing failed: {exc}")

        try:
            input_name = session.get_inputs()[0].name
            outputs = session.run(None, {input_name: features})
            proba = float(outputs[0].squeeze())
            prediction = int(proba >= self.threshold)
        except Exception as exc:
            REQUEST_COUNTER.labels(version, "error", "500").inc()
            _log_json("inference_error", model_version=version, error=str(exc))
            raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")

        elapsed_sec = time.perf_counter() - t_start
        latency_ms = round(elapsed_sec * 1000.0, 3)

        REQUEST_COUNTER.labels(version, str(prediction), "200").inc()
        LATENCY_HISTOGRAM.labels(version).observe(elapsed_sec)
        PROBABILITY_HISTOGRAM.labels(version).observe(proba)

        stats = self.ab_stats[version]
        stats["requests"] += 1
        stats["defaults"] += prediction
        stats["prob_sum"] += proba
        stats["latency_ms_sum"] += latency_ms

        _log_json(
            "prediction_served",
            model_version=version,
            default_prediction=prediction,
            default_probability=round(proba, 4),
            latency_ms=latency_ms,
        )

        return {
            "default_prediction": prediction,
            "default_probability": proba,
            "threshold_used": self.threshold,
            "model_version": version,
            "latency_ms": latency_ms,
        }

    def get_ab_stats(self) -> dict:
        summary = {}
        for version, stats in self.ab_stats.items():
            req = int(stats["requests"])
            summary[version] = {
                "requests": req,
                "default_rate": round(stats["defaults"] / req, 4) if req > 0 else 0.0,
                "avg_probability": round(stats["prob_sum"] / req, 4) if req > 0 else 0.0,
                "avg_latency_ms": round(stats["latency_ms_sum"] / req, 3) if req > 0 else 0.0,
            }
        return {
            "ab_split_v2_target": self.ab_split,
            "versions": summary,
        }


model_service = ModelService()
