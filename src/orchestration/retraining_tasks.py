import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def evaluate_retraining_trigger(
    drift_summary_path: str = "reports/evidently_drift_summary.json",
    new_data_path: str = "data/incoming/new_batch.csv",
    min_new_rows: int = 1000,
    max_drifted_share: float = 0.25,
    use_stress_scenario: bool = False,
) -> dict:
    """Decide whether model retraining should be triggered by drift or new data."""
    reasons: list[str] = []

    summary_file = Path(drift_summary_path)
    if summary_file.exists():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        section_key = (
            "simulated_drift_scenario"
            if use_stress_scenario and "simulated_drift_scenario" in summary
            else "current_batch"
        )
        batch = summary.get(section_key, {})
        data_drift = batch.get("data_drift", {})

        if data_drift.get("dataset_drift_detected"):
            reasons.append("evidently_dataset_drift_detected")

        drifted_share = float(data_drift.get("share_of_drifted_columns", 0.0))
        if drifted_share >= max_drifted_share:
            reasons.append(f"drifted_columns_share={drifted_share:.2f}>={max_drifted_share}")

        if batch.get("performance_decay_detected"):
            auc_drop = batch.get("auc_drop", 0.0)
            reasons.append(f"performance_decay_auc_drop={auc_drop:.4f}")

    incoming_file = Path(new_data_path)
    if incoming_file.exists():
        new_rows = len(pd.read_csv(incoming_file))
        if new_rows >= min_new_rows:
            reasons.append(f"new_data_rows={new_rows}>={min_new_rows}")

    should_retrain = len(reasons) > 0
    return {
        "should_retrain": should_retrain,
        "reasons": reasons,
        "branch_task_id": "retrain_and_export_onnx" if should_retrain else "skip_retraining",
    }


def validate_candidate_model(
    validation_report_path: str = "reports/onnx_validation.json",
    min_roc_auc: float = 0.75,
    min_int8_agreement: float = 0.95,
) -> dict:
    """Quality gate: ensure retrained ONNX FP32/INT8 models meet production thresholds."""
    report_file = Path(validation_report_path)
    if not report_file.exists():
        raise FileNotFoundError(f"Validation report not found: {report_file}")

    report = json.loads(report_file.read_text(encoding="utf-8"))
    if not report.get("fp32_conversion_passed", False):
        raise ValueError("Candidate rejected: ONNX FP32 equivalence validation failed.")

    fp32_auc = float(report["metrics"]["onnx_fp32"]["roc_auc"])
    int8_auc = float(report["metrics"]["onnx_int8"]["roc_auc"])
    int8_agreement = float(report["diff_vs_pytorch"]["onnx_int8"]["class_agreement"])

    if fp32_auc < min_roc_auc or int8_auc < min_roc_auc:
        raise ValueError(
            f"Candidate rejected: ROC-AUC below threshold {min_roc_auc} "
            f"(fp32={fp32_auc:.4f}, int8={int8_auc:.4f})"
        )

    if int8_agreement < min_int8_agreement:
        raise ValueError(
            f"Candidate rejected: INT8 agreement {int8_agreement:.4f} < {min_int8_agreement}"
        )

    model_version = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")
    return {
        "approved": True,
        "model_version": model_version,
        "onnx_fp32_auc": fp32_auc,
        "onnx_int8_auc": int8_auc,
        "int8_agreement": int8_agreement,
    }
