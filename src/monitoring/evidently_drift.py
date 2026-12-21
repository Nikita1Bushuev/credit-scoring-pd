import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import (
    ClassificationPreset,
    DataDriftPreset,
    TargetDriftPreset,
)
from evidently.report import Report
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from src.models.pipeline import CATEGORICAL_FEATURES, NUMERIC_FEATURES

TARGET_COL = "default"
PREDICTION_COL = "prediction"
MONITORED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _to_float32_array(matrix) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.ascontiguousarray(matrix, dtype=np.float32)


def add_onnx_predictions(
    df: pd.DataFrame,
    preprocessor,
    session: ort.InferenceSession,
) -> pd.DataFrame:
    scored = df.copy()
    X = _to_float32_array(preprocessor.transform(scored.drop(columns=[TARGET_COL])))
    input_name = session.get_inputs()[0].name
    proba = session.run(None, {input_name: X})[0].squeeze(1)
    scored[PREDICTION_COL] = proba.astype(np.float64)
    return scored


def simulate_drifted_batch(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Create a realistic stressed batch with both feature drift and concept drift."""
    rng = np.random.default_rng(seed)
    drifted = df.copy()

    drifted["LIMIT_BAL"] = drifted["LIMIT_BAL"] * 0.65
    drifted["BILL_AMT1"] = drifted["BILL_AMT1"] * 1.45 + 15000.0
    drifted["PAY_0"] = np.clip(
        drifted["PAY_0"] + rng.choice([0, 1, 2], size=len(drifted), p=[0.4, 0.35, 0.25]), -2, 8
    )
    drifted["PAY_2"] = np.clip(
        drifted["PAY_2"] + rng.choice([0, 1], size=len(drifted), p=[0.6, 0.4]), -2, 8
    )
    drifted["AGE"] = np.clip(drifted["AGE"] - 6, 18, 90)

    flip_mask = (drifted[TARGET_COL] == 0) & (rng.random(len(drifted)) < 0.18)
    drifted.loc[flip_mask, TARGET_COL] = 1
    return drifted


def compute_classification_metrics(
    df: pd.DataFrame,
    threshold: float = 0.3,
) -> dict[str, float]:
    y_true = df[TARGET_COL].to_numpy(dtype=int)
    y_proba = df[PREDICTION_COL].to_numpy(dtype=float)
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "default_rate_true": round(float(y_true.mean()), 4),
        "default_rate_pred": round(float(y_pred.mean()), 4),
    }


def extract_dataset_drift(report_dict: dict) -> dict:
    for metric in report_dict.get("metrics", []):
        res = metric.get("result", {})
        if "dataset_drift" in res:
            return {
                "dataset_drift_detected": bool(res["dataset_drift"]),
                "number_of_columns": int(res.get("number_of_columns", 0)),
                "number_of_drifted_columns": int(res.get("number_of_drifted_columns", 0)),
                "share_of_drifted_columns": round(
                    float(res.get("share_of_drifted_columns", 0.0)), 4
                ),
            }
    return {
        "dataset_drift_detected": False,
        "number_of_columns": 0,
        "number_of_drifted_columns": 0,
        "share_of_drifted_columns": 0.0,
    }


def evaluate_batch(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    column_mapping: ColumnMapping,
    threshold: float,
    auc_drop_threshold: float,
    data_drift_html: Path | None = None,
    perf_drift_html: Path | None = None,
) -> dict:
    cols = MONITORED_FEATURES + [TARGET_COL, PREDICTION_COL]
    ref_view = reference_df[cols].copy()
    cur_view = current_df[cols].copy()

    data_drift_report = Report(metrics=[DataDriftPreset()])
    data_drift_report.run(
        reference_data=ref_view[MONITORED_FEATURES],
        current_data=cur_view[MONITORED_FEATURES],
    )
    if data_drift_html is not None:
        data_drift_html.parent.mkdir(parents=True, exist_ok=True)
        data_drift_report.save_html(str(data_drift_html))

    drift_stats = extract_dataset_drift(data_drift_report.as_dict())

    perf_report = Report(metrics=[TargetDriftPreset(), ClassificationPreset()])
    perf_report.run(
        reference_data=ref_view,
        current_data=cur_view,
        column_mapping=column_mapping,
    )
    if perf_drift_html is not None:
        perf_drift_html.parent.mkdir(parents=True, exist_ok=True)
        perf_report.save_html(str(perf_drift_html))

    ref_metrics = compute_classification_metrics(ref_view, threshold=threshold)
    cur_metrics = compute_classification_metrics(cur_view, threshold=threshold)
    auc_drop = round(ref_metrics["roc_auc"] - cur_metrics["roc_auc"], 4)
    performance_decay = auc_drop > auc_drop_threshold

    return {
        "data_drift": drift_stats,
        "reference_metrics": ref_metrics,
        "current_metrics": cur_metrics,
        "auc_drop": auc_drop,
        "performance_decay_detected": bool(performance_decay),
        "retraining_required": bool(drift_stats["dataset_drift_detected"] or performance_decay),
    }


def run_drift_monitoring(
    reference_path: str = "data/processed/train.csv",
    current_path: str = "data/processed/test.csv",
    onnx_model_path: str = "models/credit_nn.onnx",
    preprocessor_path: str = "models/nn_preprocessor.joblib",
    html_dir: str = "monitoring/reports",
    summary_json: str = "reports/evidently_drift_summary.json",
    threshold: float = 0.3,
    auc_drop_threshold: float = 0.03,
    sample_size: int = 3000,
    simulate_stress: bool = True,
) -> dict:
    ref_df = pd.read_csv(reference_path)
    cur_df = pd.read_csv(current_path)

    if sample_size and len(ref_df) > sample_size:
        ref_df = ref_df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    if sample_size and len(cur_df) > sample_size:
        cur_df = cur_df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    preprocessor = joblib.load(preprocessor_path)
    session = ort.InferenceSession(onnx_model_path, providers=["CPUExecutionProvider"])

    ref_scored = add_onnx_predictions(ref_df, preprocessor, session)
    cur_scored = add_onnx_predictions(cur_df, preprocessor, session)

    column_mapping = ColumnMapping(
        target=TARGET_COL,
        prediction=PREDICTION_COL,
        pos_label=1,
        numerical_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
    )

    out_html_dir = Path(html_dir)
    out_html_dir.mkdir(parents=True, exist_ok=True)

    print("[evidently] Evaluating current production batch (test split)...")
    baseline_result = evaluate_batch(
        reference_df=ref_scored,
        current_df=cur_scored,
        column_mapping=column_mapping,
        threshold=threshold,
        auc_drop_threshold=auc_drop_threshold,
        data_drift_html=out_html_dir / "data_drift_report.html",
        perf_drift_html=out_html_dir / "performance_concept_drift_report.html",
    )

    summary = {
        "threshold": threshold,
        "auc_drop_threshold": auc_drop_threshold,
        "reference_samples": len(ref_scored),
        "current_samples": len(cur_scored),
        "current_batch": baseline_result,
    }

    if simulate_stress:
        print("[evidently] Evaluating simulated crisis drift scenario (data + concept drift)...")
        drifted_raw = simulate_drifted_batch(cur_df)
        drifted_scored = add_onnx_predictions(drifted_raw, preprocessor, session)
        stress_result = evaluate_batch(
            reference_df=ref_scored,
            current_df=drifted_scored,
            column_mapping=column_mapping,
            threshold=threshold,
            auc_drop_threshold=auc_drop_threshold,
            data_drift_html=out_html_dir / "drifted_scenario_data_drift.html",
            perf_drift_html=out_html_dir / "drifted_scenario_concept_drift.html",
        )
        summary["simulated_drift_scenario"] = stress_result

    out_json = Path(summary_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nEvidently AI Drift Summary")
    print(
        f"[Current batch] Data Drift: {baseline_result['data_drift']['dataset_drift_detected']} "
        f"({baseline_result['data_drift']['share_of_drifted_columns']*100:.1f}% cols) | "
        f"ROC-AUC: {baseline_result['reference_metrics']['roc_auc']} -> {baseline_result['current_metrics']['roc_auc']} "
        f"(drop={baseline_result['auc_drop']}) | Retrain: {baseline_result['retraining_required']}"
    )
    if simulate_stress:
        st = summary["simulated_drift_scenario"]
        print(
            f"[Stress batch]  Data Drift: {st['data_drift']['dataset_drift_detected']} "
            f"({st['data_drift']['share_of_drifted_columns']*100:.1f}% cols) | "
            f"ROC-AUC: {st['reference_metrics']['roc_auc']} -> {st['current_metrics']['roc_auc']} "
            f"(drop={st['auc_drop']}) | Retrain: {st['retraining_required']}"
        )
    print(f"[evidently] Saved JSON summary: {out_json}")
    print(f"[evidently] Saved HTML dashboards in: {out_html_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Evidently AI data & concept drift monitoring."
    )
    parser.add_argument("--reference", type=str, default="data/processed/train.csv")
    parser.add_argument("--current", type=str, default="data/processed/test.csv")
    parser.add_argument("--model", type=str, default="models/credit_nn.onnx")
    parser.add_argument("--preprocessor", type=str, default="models/nn_preprocessor.joblib")
    parser.add_argument("--html-dir", type=str, default="monitoring/reports")
    parser.add_argument("--summary-json", type=str, default="reports/evidently_drift_summary.json")
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--auc-drop-threshold", type=float, default=0.03)
    parser.add_argument("--no-stress", action="store_true", help="Skip simulated drift scenario")
    args = parser.parse_args()

    run_drift_monitoring(
        reference_path=args.reference,
        current_path=args.current,
        onnx_model_path=args.model,
        preprocessor_path=args.preprocessor,
        html_dir=args.html_dir,
        summary_json=args.summary_json,
        threshold=args.threshold,
        auc_drop_threshold=args.auc_drop_threshold,
        simulate_stress=not args.no_stress,
    )


if __name__ == "__main__":
    main()
