"""Airflow DAG for automated drift-triggered retraining of Credit Scoring NN."""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.models import Variable
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from kubernetes.client import models as k8s

from src.monitoring.evidently_drift import run_drift_monitoring
from src.orchestration.retraining_tasks import (
    evaluate_retraining_trigger,
    validate_candidate_model,
)

IMAGE_REGISTRY = Variable.get("image_registry", default_var="cr.yandex/credit-scoring")
MLFLOW_TRACKING_URI = Variable.get("mlflow_tracking_uri", default_var="sqlite:///mlflow.db")
DVC_REMOTE_URL = Variable.get("dvc_remote_url", default_var="s3://credit-scoring-dvc-production")

GPU_TOLERATION = k8s.V1Toleration(
    key="nvidia.com/gpu",
    operator="Equal",
    value="present",
    effect="NoSchedule",
)

default_args = {
    "owner": "ml-platform-team",
    "depends_on_past": False,
    "email_on_failure": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


def _detect_drift_task(**context) -> dict:
    return run_drift_monitoring(
        reference_path="data/processed/train.csv",
        current_path="data/processed/test.csv",
        onnx_model_path="models/credit_nn.onnx",
        preprocessor_path="models/nn_preprocessor.joblib",
        simulate_stress=False,
    )


def _branch_on_trigger(**context) -> str:
    decision = evaluate_retraining_trigger(
        drift_summary_path="reports/evidently_drift_summary.json",
        new_data_path="data/incoming/new_batch.csv",
        min_new_rows=1000,
        max_drifted_share=0.25,
    )
    context["ti"].xcom_push(key="trigger_decision", value=decision)
    return decision["branch_task_id"]


def _validate_candidate_task(**context) -> dict:
    return validate_candidate_model(
        validation_report_path="reports/onnx_validation.json",
        min_roc_auc=0.75,
    )


with DAG(
    dag_id="credit_scoring_retraining",
    default_args=default_args,
    description="Drift- and data-triggered retraining pipeline for Credit Scoring ONNX NN",
    schedule="@weekly",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "credit-scoring", "retraining", "evidently", "onnx"],
) as dag:
    detect_drift = PythonOperator(
        task_id="detect_drift",
        python_callable=_detect_drift_task,
    )

    decide_retraining = BranchPythonOperator(
        task_id="decide_retraining",
        python_callable=_branch_on_trigger,
    )

    skip_retraining = EmptyOperator(
        task_id="skip_retraining",
    )

    retrain_and_export_onnx = KubernetesPodOperator(
        task_id="retrain_and_export_onnx",
        name="credit-scoring-retrain-gpu",
        namespace="credit-scoring",
        image=f"{IMAGE_REGISTRY}/credit-scoring-trainer:latest",
        cmds=["sh", "-c"],
        arguments=[
            "dvc pull && "
            "python -m src.data.make_dataset data/raw/UCI_Credit_Card.csv data/interim && "
            "python -m src.features.build_features data/interim data/processed && "
            "python -m src.models.train_nn --threshold 0.3 && "
            "python -m src.models.export_onnx && "
            "python -m src.models.validate_onnx && "
            "dvc push"
        ],
        node_selector={"workload": "training", "accelerator": "gpu"},
        tolerations=[GPU_TOLERATION],
        container_resources=k8s.V1ResourceRequirements(
            requests={"cpu": "2", "memory": "8Gi", "nvidia.com/gpu": "1"},
            limits={"cpu": "4", "memory": "16Gi", "nvidia.com/gpu": "1"},
        ),
        env_vars={
            "MLFLOW_TRACKING_URI": MLFLOW_TRACKING_URI,
            "DVC_REMOTE_URL": DVC_REMOTE_URL,
        },
        is_delete_operator_pod=True,
        get_logs=True,
    )

    validate_candidate = PythonOperator(
        task_id="validate_candidate_model",
        python_callable=_validate_candidate_task,
    )

    deploy_updated_model = KubernetesPodOperator(
        task_id="deploy_updated_model",
        name="credit-scoring-rollout",
        namespace="credit-scoring",
        image="bitnami/kubectl:1.30",
        cmds=["sh", "-c"],
        arguments=[
            "kubectl rollout restart deployment/credit-scoring-backend -n credit-scoring && "
            "kubectl rollout status deployment/credit-scoring-backend -n credit-scoring --timeout=180s"
        ],
        is_delete_operator_pod=True,
        get_logs=True,
    )

    detect_drift >> decide_retraining
    decide_retraining >> skip_retraining
    decide_retraining >> retrain_and_export_onnx >> validate_candidate >> deploy_updated_model
