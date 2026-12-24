# Credit Scoring - PD (Industrial MLOps Platform)

End-to-end промышленная MLOps-система для прогнозирования вероятности дефолта клиента (Probability of Default, PD). Проект развивает базовый CRISP-DM пайплайн до полноценной production-архитектуры: обучение нейросети на PyTorch (GPU), конвертация и INT8-квантование в ONNX, оптимизированная контейнеризация с DVC, инфраструктура как код (Terraform для Yandex Cloud), развёртывание в Kubernetes, многостадийный CI/CD в GitHub Actions, observability-стек (Prometheus, Grafana, Loki), A/B-тестирование, мониторинг дрифта (PSI/KS/Chi-square + Evidently AI) и автоматическое переобучение в Apache Airflow.

**Датасет:** [Default of Credit Card Clients Dataset (UCI / Kaggle)](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)

---

## Бизнес-задача и методология

Кредитный отдел банка автоматически оценивает вероятность дефолта клиента в следующем месяце (порог классификации `0.3` выбран для баланса Precision/Recall).

1. **Анализ данных:** `notebooks/01_eda.ipynb` (исследование распределений, корреляций и аномалий).
2. **Подготовка и валидация данных:** `src/data/make_dataset.py` (очистка, стратифицированный сплит), `src/data/validation.py` (Great Expectations), `src/features/build_features.py` (агрегаты по платежам и счетам).
3. **Моделирование (Baseline → Production NN):**
   - Baseline (`src/models/train.py`): Sklearn Pipeline (`Imputer`, `Scaler`, `OHE`) + `LogReg` / `RF` / `GBC` с `RandomizedSearchCV` и логированием экспериментов в MLflow.
   - Production (`src/models/train_nn.py`): табличная нейросеть `CreditScoringMLP` на PyTorch с обучением на GPU, экспортом в ONNX FP32 и динамическим квантованием INT8.
4. **Внедрение и эксплуатация:** FastAPI + ONNX Runtime (с A/B-роутингом), отдельный Nginx Frontend, multi-stage Docker + DVC, Terraform (Yandex Cloud), Kubernetes, GitHub Actions CI/CD, Prometheus/Grafana/Loki, Evidently AI и Airflow DAG переобучения.

---

## Архитектура системы

```mermaid
flowchart LR
    Client["Web UI / Bank Systems"] --> Ingress["K8s Ingress / Nginx Frontend (:3000)"]
    Ingress --> API["FastAPI ONNX Service (:8000)<br/>A/B Router: v1_fp32 / v2_int8"]

    API -->|/metrics| Prom["Prometheus (:9090)<br/>+ 5 Alert Rules"]
    API -->|JSON logs| Promtail["Promtail"] --> Loki["Loki (:3100)"]
    Prom --> Grafana["Grafana (:3001)<br/>Auto-provisioned Dashboard"]
    Loki --> Grafana

    API -.->|Batch predictions| Evidently["Evidently AI<br/>Data & Concept Drift"]
    Evidently -->|Trigger JSON| Airflow["Airflow DAG<br/>credit_scoring_retraining"]
    Airflow -->|GPU Pod| Train["PyTorch MLP Training<br/>+ ONNX Export + Quality Gate"]
    Train -->|Metrics & Artifacts| MLflow["MLflow & DVC (Yandex S3)"]
    Train -->|Rolling Update| K8s["Yandex Managed Kubernetes<br/>CPU Nodes + Scale-to-Zero GPU"]
```

---

## Стек технологий

- **Данные и ML:** Python 3.12, Pandas, NumPy, Scikit-learn, PyTorch (CUDA), ONNX, ONNX Runtime.
- **Трекинг и версионирование:** MLflow (Tracking, Models, Registry), Git, DVC (Data Version Control).
- **Валидация и тесты:** Great Expectations, Pytest, Black, Flake8.
- **Инференс и UI:** FastAPI, Uvicorn, Pydantic, Nginx (unprivileged).
- **Инфраструктура и деплой:** Multi-stage Docker, Docker Compose, Terraform (Yandex Cloud), Kubernetes (Deployment, HPA, Ingress, NetworkPolicy).
- **CI/CD и безопасность:** GitHub Actions, Trivy, kubeconform, promtool.
- **Мониторинг и оркестрация:** Prometheus, Grafana, Loki, Promtail, Evidently AI, PSI/KS/Chi-square, Apache Airflow.

---

## Результаты экспериментов (MLflow, ONNX и бенчмарки)

### Базовые эксперименты (MLflow)

![MLflow Experiments](images/mlflow_experiments.png)

Среди классических моделей лучшим оказался `GradientBoostingClassifier` с порогом `0.3` (`ROC-AUC = 0.7806`, `F1 = 0.5423`). Для промышленного ONNX-инференса обучена нейросеть **`CreditScoringMLP`** (`87 → 256 → 256 → 128 → 64 → 1`, `BatchNorm1d`, `Dropout 0.25`, `BCEWithLogitsLoss`, Early Stopping по `val ROC-AUC`), экспортирована в **ONNX FP32** и сжата квантованием до **ONNX INT8**.

### Качество и размер модели (`test.csv`, 6 000 клиентов)

| Версия модели | Размер (KB) | ROC-AUC | Precision | Recall | F1 | Max diff vs PyTorch | Совпадение классов |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GBC Baseline (`.pkl`) | — | 0.7806 | 0.5369 | 0.5479 | 0.5423 | — | — |
| PyTorch FP32 (`.pt`) | 525.9 | 0.7738 | 0.5404 | 0.5343 | 0.5373 | `0.00e+00` | 100.00% |
| ONNX FP32 (`.onnx`) | 521.0 | 0.7738 | 0.5404 | 0.5343 | 0.5373 | `1.19e-07` | 100.00% |
| ONNX INT8 (Quantized) | **150.9 (-71.0%)** | **0.7746** | **0.5574** | 0.5268 | **0.5417** | `1.19e-01` | 98.63% |

### Нагрузочные бенчмарки CPU vs GPU (`Windows 11`, AMD 8C/16T CPU, `RTX 3060 Laptop GPU`, PyTorch 2.6.0+cu124, ORT 1.20.1)

| Конфигурация | Batch = 1 (Mean / Throughput) | Batch = 32 (Mean / Throughput) | Batch = 256 (Mean / Throughput) | Конкурентная нагрузка (4–8 потоков, batch=1) |
| :--- | :---: | :---: | :---: | :---: |
| PyTorch CPU | 0.217 ms / 4,602/s | 0.317 ms / 101,070/s | 0.611 ms / 419,138/s | ~2,100 RPS |
| PyTorch GPU (RTX 3060) | 0.761 ms / 1,313/s | 0.955 ms / 33,525/s | 0.969 ms / 264,163/s | — |
| **ONNX FP32 CPU** | **0.042 ms / 24,091/s** | 0.292 ms / 109,409/s | 1.977 ms / 129,473/s | **~19,700–21,300 RPS** |
| **ONNX INT8 CPU** | 0.043 ms / 23,100/s | **0.269 ms / 119,006/s** | 1.765 ms / 145,034/s | **~18,100–19,800 RPS** |

**Вывод для продакшена:** для онлайн REST API (`batch=1`) ONNX Runtime на CPU быстрее PyTorch CPU в **5.2x** (и до **10x** под параллельной нагрузкой), а GPU на одиночных запросах невыгоден из-за накладных расходов передачи CPU→GPU. Под онлайн-инференс выделяются CPU-поды (`requests: 250m CPU / 512Mi RAM`, `limits: 1000m CPU / 1Gi RAM`, HPA 2–10 реплик), а GPU-ноды вынесены в отдельную node group со скейлингом до нуля (`min=0`) под переобучение. Подробный отчёт: [`reports/benchmark_report.md`](reports/benchmark_report.md).

---

## Инфраструктура, контейнеризация и CI/CD

### Terraform (`infrastructure/`)
- **Модули (`infrastructure/modules/`):** `network` (VPC, подсети, Security Groups), `storage` (Yandex Object Storage для DVC с версионированием и KMS-шифрованием + Container Registry), `kubernetes` (Managed K8s `1.30`, `CALICO`, KMS для секретов, CPU и scale-to-zero GPU node groups с taint `nvidia.com/gpu=present:NoSchedule`), `monitoring` (Cloud Logging + сервисный аккаунт).
- **Окружения (`infrastructure/environments/`):** `staging` (прерываемые CPU-ноды, хранение логов 7 дней) и `production` (отказоустойчивые ноды, хранение логов 30 дней) с изолированным **remote state** в S3.
- **Валидация:** `terraform fmt -check`, `terraform validate` (обе среды валидны), `trivy config` (`0` замечаний HIGH/CRITICAL).

### Docker и Kubernetes (`Dockerfile`, `frontend/`, `deployment/kubernetes/`)
- **Multi-stage Docker:** `credit-scoring-backend` (`207 MB` content size без PyTorch, стадия `dvc-stage` с `dvc[s3]`, non-root `appuser`) и `credit-scoring-frontend` (`21 MB`, `nginxinc/nginx-unprivileged`).
- **Kubernetes:** `Namespace`, `ConfigMap`, `Secret`, `Deployment` + `Service` (`RollingUpdate` без даунтайма, `readinessProbe`/`livenessProbe`, `readOnlyRootFilesystem: true`, `drop: ["ALL"]`), `HPA` (2-10 реплик по CPU 70% / RAM 80%), `Ingress` с TLS и `NetworkPolicy`.
- **Валидация:** `kubeconform -strict` (`10/10` ресурсов валидны), `trivy config` (`0` замечаний HIGH/CRITICAL).

### GitHub Actions CI/CD (`.github/workflows/`)
- `build-and-test.yml` - 4 стадии: (1) `black`, `flake8`, `pytest`, Great Expectations; (2) `terraform validate` и `kubeconform`; (3) сборка multi-stage Docker-образов и Trivy-сканирование; (4) `promtool` проверка конфигов/алертов и smoke-тест API (`/health`, `/ab-stats`, `/metrics`).
- `deploy-staging.yml` - автоматический деплой в `staging` после успешного CI.
- `deploy-production.yml` - релиз в `production` по тегам `v*.*.*` или вручную + пост-деплой проверка метрик.
- `rollback.yml` - аварийный откат деплоя (`kubectl rollout undo`).

---

## Мониторинг, A/B-тестирование, Дрифт и Airflow

- **Observability (`monitoring/`):** Prometheus (скрейпинг `/metrics` каждые 10s + 5 правил алертов в `alerts.yml`), Loki + Promtail (сбор структурированных JSON-логов), Grafana с автопровижинингом 7-панельного дашборда `Credit Scoring PD — MLOps Overview` и инструкция реагирования на инциденты [`monitoring/RUNBOOK.md`](monitoring/RUNBOOK.md).
- **A/B-тестирование (`src/api/services.py`):** роутинг трафика между `v1_fp32` и `v2_int8` (`AB_TEST_SPLIT=0.5`, переопределение через `?model_version=` или заголовок `X-Model-Version`, живая статистика в `/ab-stats` и на UI).
- **Мониторинг дрифта:**
  - Базовый статистический расчёт (`src/monitoring/drift.py`): PSI, KS-test, Chi-square.
  - Промышленный мониторинг **Evidently AI** (`src/monitoring/evidently_drift.py`): генерирует HTML-отчёты и сводку [`reports/evidently_drift_summary.json`](reports/evidently_drift_summary.json). На стабильном `test`-батче дрифта нет (`0.0%` колонок, `ROC-AUC 0.7758 → 0.7859`, `retraining_required=false`); на стресс-сценарии фиксирует сдвиг (`15.6%` колонок) и деградацию (`ROC-AUC 0.7758 → 0.6473`, `drop=0.1285`), выставляя `retraining_required=true`.
- **Автоматическое переобучение (`scripts/orchestration/retraining_dag.py`, `src/orchestration/retraining_tasks.py`):** Airflow DAG `credit_scoring_retraining` еженедельно запускает проверку дрифта и новых данных, при срабатывании триггера поднимает GPU-под для переобучения и экспорта ONNX, проверяет кандидата через quality gate (`validate_candidate_model`) и выполняет `kubectl rollout restart`.

---

## Как использовать

### 1. Запуск полного продакшен-стека локально (Docker Compose)

```bash
docker compose up --build -d
```

После запуска доступны сервисы:
- **Frontend UI (скоринг и A/B-панель):** `http://localhost:3000`
- **Backend API & Swagger:** `http://localhost:8000/docs` (`/health`, `/ab-stats`, `/metrics`)
- **Grafana (дашборд `MLOps → Credit Scoring PD`):** `http://localhost:3001` (`admin` / `admin`)
- **Prometheus (таргеты и алерты):** `http://localhost:9090`
- **Loki API:** `http://localhost:3100`

### 2. Локальная разработка, обучение и проверки

```bash
# Установка зависимостей и воспроизведение базового пайплайна
pip install -r requirements.txt
dvc repro

# Обучение PyTorch MLP, экспорт/квантование ONNX, валидация и бенчмарк
python -m src.models.train_nn --threshold 0.3
python -m src.models.export_onnx
python -m src.models.validate_onnx
python -m src.models.benchmark

# Запуск API локально (без Docker)
uvicorn src.api.app:app --reload

# Проверка дрифта (базовый скрипт и Evidently AI)
python -m src.monitoring.drift
python -m src.monitoring.evidently_drift

# Демо-скрипт и автотесты (14 тестов)
python scripts/demo.py
black --check src/ tests/
flake8 src/ tests/
pytest
```

---

## Структура проекта

```text
credit-scoring-pd/
├── .github/workflows/           # CI/CD: build-and-test, deploy-staging, deploy-production, rollback
├── deployment/kubernetes/       # K8s манифесты: Deployment, Service, HPA, Ingress, NetworkPolicy
├── frontend/                    # Unprivileged Nginx UI + multi-stage Dockerfile
├── infrastructure/              # Модульный Terraform для Yandex Cloud (staging / production)
├── monitoring/                  # Prometheus, alerts.yml, Loki, Promtail, Grafana provisioning, RUNBOOK.md
├── notebooks/                   # EDA (01_eda.ipynb)
├── reports/                     # Метрики, onnx_validation.json, benchmark_report.md, evidently_drift_summary.json
├── scripts/orchestration/       # Airflow DAG (retraining_dag.py)
├── src/
│   ├── api/                     # FastAPI ONNX-сервис с A/B-роутингом, JSON-логами и /metrics
│   ├── data/                    # Подготовка и Great Expectations валидация данных
│   ├── features/                # Feature engineering
│   ├── models/                  # Baseline Sklearn + PyTorch MLP, ONNX export/INT8, validation, benchmarks
│   ├── monitoring/              # PSI/KS/Chi-square (drift.py) + Evidently AI (evidently_drift.py)
│   └── orchestration/           # Логика триггеров переобучения и quality gate
├── tests/                       # Автотесты API, пайплайна, фич и логики переобучения
├── Dockerfile                   # Multi-stage Backend Dockerfile с DVC-стадией
├── docker-compose.yml           # Полный локальный стек с observability
└── requirements-api.txt         # Минимальные inference-only зависимости
```
