FROM python:3.12-slim AS builder

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements-api.txt

FROM python:3.12-slim AS dvc-stage

ARG DVC_PULL=false
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir "dvc[s3]>=3.50.0"

COPY .dvc ./.dvc
COPY dvc.yaml dvc.lock ./
COPY models/ ./models/

RUN if [ "$DVC_PULL" = "true" ]; then \
        dvc pull -f; \
    else \
        dvc --version && ls -lh models/; \
    fi

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_FP32_PATH=models/credit_nn.onnx \
    MODEL_INT8_PATH=models/credit_nn_int8.onnx \
    PREPROCESSOR_PATH=models/nn_preprocessor.joblib \
    THRESHOLD=0.3 \
    AB_TEST_SPLIT=0.5

WORKDIR /app

RUN groupadd --system appgroup && useradd --system --gid appgroup appuser

COPY --from=builder /install /usr/local
COPY --from=dvc-stage /app/models ./models
COPY src/ ./src/

RUN chown -R appuser:appgroup /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
