import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from src.models.export_onnx import load_pytorch_prob_model
from src.models.nn_model import to_float32_array


def compute_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
    }


def predict_onnx(onnx_path: str | Path, X: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: X})
    return outputs[0].squeeze(1)


def validate_models(
    data_dir: str = "data/processed",
    checkpoint_path: str = "models/credit_nn.pt",
    preprocessor_path: str = "models/nn_preprocessor.joblib",
    onnx_fp32_path: str = "models/credit_nn.onnx",
    onnx_int8_path: str = "models/credit_nn_int8.onnx",
    output_json: str = "reports/onnx_validation.json",
    atol: float = 1e-4,
) -> dict:
    test_df = pd.read_csv(Path(data_dir) / "test.csv")
    X_test_df = test_df.drop(columns=["default"])
    y_test = test_df["default"].to_numpy(dtype=np.int64)

    preprocessor = joblib.load(preprocessor_path)
    X_test = to_float32_array(preprocessor.transform(X_test_df))

    prob_model, checkpoint = load_pytorch_prob_model(checkpoint_path)
    threshold = float(checkpoint.get("threshold", 0.3))

    with torch.no_grad():
        pt_proba = prob_model(torch.from_numpy(X_test)).squeeze(1).numpy()

    fp32_proba = predict_onnx(onnx_fp32_path, X_test)
    int8_proba = predict_onnx(onnx_int8_path, X_test)

    fp32_diff = np.abs(pt_proba - fp32_proba)
    int8_diff = np.abs(pt_proba - int8_proba)

    max_diff_fp32 = float(np.max(fp32_diff))
    mean_diff_fp32 = float(np.mean(fp32_diff))
    max_diff_int8 = float(np.max(int8_diff))
    mean_diff_int8 = float(np.mean(int8_diff))

    fp32_exact = bool(np.allclose(pt_proba, fp32_proba, atol=atol, rtol=1e-3))

    pt_pred = (pt_proba >= threshold).astype(int)
    fp32_pred = (fp32_proba >= threshold).astype(int)
    int8_pred = (int8_proba >= threshold).astype(int)

    fp32_agreement = float(np.mean(pt_pred == fp32_pred))
    int8_agreement = float(np.mean(pt_pred == int8_pred))

    pt_metrics = compute_metrics(y_test, pt_proba, threshold)
    fp32_metrics = compute_metrics(y_test, fp32_proba, threshold)
    int8_metrics = compute_metrics(y_test, int8_proba, threshold)

    sizes_kb = {
        "pytorch_pt": round(Path(checkpoint_path).stat().st_size / 1024, 2),
        "onnx_fp32": round(Path(onnx_fp32_path).stat().st_size / 1024, 2),
        "onnx_int8": round(Path(onnx_int8_path).stat().st_size / 1024, 2),
    }

    report = {
        "samples_validated": int(len(X_test)),
        "threshold": threshold,
        "fp32_conversion_passed": fp32_exact,
        "atol": atol,
        "diff_vs_pytorch": {
            "onnx_fp32": {
                "max_abs_diff": max_diff_fp32,
                "mean_abs_diff": mean_diff_fp32,
                "class_agreement": fp32_agreement,
            },
            "onnx_int8": {
                "max_abs_diff": max_diff_int8,
                "mean_abs_diff": mean_diff_int8,
                "class_agreement": int8_agreement,
            },
        },
        "metrics": {
            "pytorch_fp32": pt_metrics,
            "onnx_fp32": fp32_metrics,
            "onnx_int8": int8_metrics,
        },
        "model_size_kb": sizes_kb,
    }

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[validate_onnx] Validated on {len(X_test)} test samples (threshold={threshold})")
    print(
        f"ONNX FP32 vs PyTorch: max_diff={max_diff_fp32:.2e}, "
        f"mean_diff={mean_diff_fp32:.2e}, agreement={fp32_agreement:.4%}"
    )
    print(
        f"ONNX INT8 vs PyTorch: max_diff={max_diff_int8:.2e}, "
        f"mean_diff={mean_diff_int8:.2e}, agreement={int8_agreement:.4%}"
    )
    print("\nQuality Metrics Comparison")
    for name, m in report["metrics"].items():
        print(
            f"  {name:14s} | ROC-AUC={m['roc_auc']:.4f} | "
            f"Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | F1={m['f1']:.4f}"
        )

    if not fp32_exact:
        raise AssertionError(
            f"ONNX FP32 conversion mismatch: max_abs_diff={max_diff_fp32:.2e} > atol={atol}"
        )

    print(f"\n[validate_onnx] PASSED. Saved report to {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate ONNX FP32 and INT8 models.")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--checkpoint", type=str, default="models/credit_nn.pt")
    parser.add_argument("--preprocessor", type=str, default="models/nn_preprocessor.joblib")
    parser.add_argument("--onnx-fp32", type=str, default="models/credit_nn.onnx")
    parser.add_argument("--onnx-int8", type=str, default="models/credit_nn_int8.onnx")
    parser.add_argument("--output-json", type=str, default="reports/onnx_validation.json")
    args = parser.parse_args()
    validate_models(
        data_dir=args.data_dir,
        checkpoint_path=args.checkpoint,
        preprocessor_path=args.preprocessor,
        onnx_fp32_path=args.onnx_fp32,
        onnx_int8_path=args.onnx_int8,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
