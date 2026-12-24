import ast
from pathlib import Path

import pandas as pd
import pytest

from src.orchestration.retraining_tasks import (
    evaluate_retraining_trigger,
    validate_candidate_model,
)


def test_airflow_dag_syntax_and_structure():
    dag_file = Path("scripts/orchestration/retraining_dag.py")
    assert dag_file.exists()
    source = dag_file.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert tree is not None
    assert "credit_scoring_retraining" in source
    assert "BranchPythonOperator" in source
    assert "KubernetesPodOperator" in source


def test_trigger_skips_when_no_drift_and_no_new_data():
    decision = evaluate_retraining_trigger(
        drift_summary_path="reports/evidently_drift_summary.json",
        new_data_path="data/incoming/does_not_exist.csv",
        use_stress_scenario=False,
    )
    assert decision["should_retrain"] is False
    assert decision["branch_task_id"] == "skip_retraining"


def test_trigger_fires_on_concept_drift():
    decision = evaluate_retraining_trigger(
        drift_summary_path="reports/evidently_drift_summary.json",
        new_data_path="data/incoming/does_not_exist.csv",
        use_stress_scenario=True,
    )
    assert decision["should_retrain"] is True
    assert decision["branch_task_id"] == "retrain_and_export_onnx"
    assert any("performance_decay" in r for r in decision["reasons"])


def test_trigger_fires_on_new_data_volume(tmp_path):
    incoming = tmp_path / "new_batch.csv"
    pd.DataFrame({"LIMIT_BAL": range(1200)}).to_csv(incoming, index=False)

    decision = evaluate_retraining_trigger(
        drift_summary_path=str(tmp_path / "missing.json"),
        new_data_path=str(incoming),
        min_new_rows=1000,
    )
    assert decision["should_retrain"] is True
    assert decision["branch_task_id"] == "retrain_and_export_onnx"
    assert any("new_data_rows" in r for r in decision["reasons"])


def test_validate_candidate_model_passes_and_rejects():
    approved = validate_candidate_model(
        validation_report_path="reports/onnx_validation.json",
        min_roc_auc=0.75,
    )
    assert approved["approved"] is True
    assert approved["onnx_fp32_auc"] >= 0.75

    with pytest.raises(ValueError, match="below threshold"):
        validate_candidate_model(
            validation_report_path="reports/onnx_validation.json",
            min_roc_auc=0.99,
        )
