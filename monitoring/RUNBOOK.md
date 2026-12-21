# Incident Response Runbook - Credit Scoring PD System

## 1. CreditScoringAPIDown (Critical)
- **Условие:** `up{job="credit-scoring-backend"} == 0` дольше 30 секунд.
- **Диагностика:**
  1. Проверить статус подов/контейнеров:
     - K8s: `kubectl get pods -n credit-scoring` и `kubectl describe pod -n credit-scoring <pod>`
     - Docker: `docker compose ps` и `docker compose logs --tail=100 backend`
  2. Проверить события OOMKilled или падения livenessProbe.
- **Восстановление:**
  - Перезапустить деплоймент: `kubectl rollout restart deployment/credit-scoring-backend -n credit-scoring`
  - При падении после свежего релиза выполнить откат: `kubectl rollout undo deployment/credit-scoring-backend -n credit-scoring`

## 2. CreditScoringHighErrorRate (Critical)
- **Условие:** доля ответов не-200 превышает 5% за 5 минут.
- **Диагностика:**
  1. Открыть логи в Grafana (Loki) с фильтром `{service="backend"} |= "error"`.
  2. Различить клиентские ошибки (`400` — изменилась схема входных данных) и серверные (`500`/`503` - ошибка ONNX Runtime или не загружена модель).
- **Восстановление:**
  - При `400`: проверить совместимость схемы `ClientData` с upstream-сервисом банка.
  - При `500` на одной из A/B-версий (например `v2_int8`): перевести 100% трафика на стабильную `v1_fp32` через ConfigMap (`AB_TEST_SPLIT="0.0"`).

## 3. CreditScoringHighLatencyP95 (Warning)
- **Условие:** задержка P95 инференса превышает 250 ms в течение 2 минут.
- **Диагностика:**
  1. Проверить число реплик и состояние HPA: `kubectl get hpa -n credit-scoring`.
  2. Сравнить графики P95 для `v1_fp32` и `v2_int8` на дашборде Grafana.
  3. Проверить загрузку CPU нод и наличие CPU throttling.
- **Восстановление:**
  - Увеличить `minReplicas` в `hpa.yaml` или повысить `limits.cpu` для пода.
  - При деградации конкретной версии модели переключить `AB_TEST_SPLIT` на более быструю версию.

## 4. CreditScoringModelsNotLoaded (Critical)
- **Условие:** метрика `credit_scoring_models_loaded` меньше 1 дольше 1 минуты.
- **Диагностика:**
  1. Проверить наличие артефактов `models/credit_nn.onnx`, `models/credit_nn_int8.onnx`, `models/nn_preprocessor.joblib` внутри контейнера.
  2. Проверить логи старта на события `artifact_missing` и `model_load_error`.
- **Восстановление:**
  - Убедиться, что стадия DVC pull в CI отработала корректно, пересобрать образ или откатиться на предыдущий тег Docker-образа.

## 5. CreditScoringAnomalyDefaultRate (Warning)
- **Условие:** доля предсказанных дефолтов превышает 60% за 15 минут (при базовом уровне ~22%).
- **Диагностика:**
  1. Запустить внеплановый расчёт дрифта Evidently AI (`python -m src.monitoring.evidently_drift`).
  2. Проверить входные признаки (`LIMIT_BAL`, `PAY_0`, `BILL_AMT1`) на сдвиг масштаба, пропуски или битые значения.
- **Восстановление:**
  - Если причина в сломанном ETL upstream - исправить подачу данных.
  - Если подтверждён реальный data/concept drift - запустить внеплановый прогон Airflow DAG `credit_scoring_retraining`.
