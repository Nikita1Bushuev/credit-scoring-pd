import argparse
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from src.models.nn_model import CreditScoringMLP, CreditScoringProbabilityWrapper


def load_pytorch_prob_model(
    checkpoint_path: str | Path,
) -> tuple[CreditScoringProbabilityWrapper, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    base_model = CreditScoringMLP(
        input_dim=checkpoint["input_dim"],
        hidden_dims=tuple(checkpoint["hidden_dims"]),
        dropout=checkpoint["dropout"],
    )
    base_model.load_state_dict(checkpoint["state_dict"])
    base_model.eval()

    prob_model = CreditScoringProbabilityWrapper(base_model)
    prob_model.eval()
    return prob_model, checkpoint


def export_and_quantize(
    checkpoint_path: str = "models/credit_nn.pt",
    onnx_fp32_path: str = "models/credit_nn.onnx",
    onnx_int8_path: str = "models/credit_nn_int8.onnx",
    opset_version: int = 17,
) -> None:
    prob_model, checkpoint = load_pytorch_prob_model(checkpoint_path)
    input_dim = int(checkpoint["input_dim"])
    dummy_input = torch.randn(1, input_dim, dtype=torch.float32)

    fp32_out = Path(onnx_fp32_path)
    int8_out = Path(onnx_int8_path)
    fp32_out.parent.mkdir(parents=True, exist_ok=True)

    print(f"[export_onnx] Exporting FP32 ONNX model (input_dim={input_dim})...")
    torch.onnx.export(
        prob_model,
        dummy_input,
        str(fp32_out),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["features"],
        output_names=["default_probability"],
        dynamic_axes={
            "features": {0: "batch_size"},
            "default_probability": {0: "batch_size"},
        },
    )

    onnx_model = onnx.load(str(fp32_out))
    onnx.checker.check_model(onnx_model)
    print(f"[export_onnx] FP32 ONNX model passed onnx.checker: {fp32_out}")

    print("[export_onnx] Applying dynamic quantization (FP32 -> INT8)...")
    quantize_dynamic(
        model_input=str(fp32_out),
        model_output=str(int8_out),
        weight_type=QuantType.QUInt8,
    )

    int8_model = onnx.load(str(int8_out))
    onnx.checker.check_model(int8_model)
    print(f"[export_onnx] INT8 ONNX model passed onnx.checker: {int8_out}")

    pt_kb = Path(checkpoint_path).stat().st_size / 1024
    fp32_kb = fp32_out.stat().st_size / 1024
    int8_kb = int8_out.stat().st_size / 1024
    reduction_pct = (1.0 - int8_kb / fp32_kb) * 100.0

    print("\nModel File Sizes")
    print(f"PyTorch (.pt):       {pt_kb:7.1f} KB")
    print(f"ONNX FP32 (.onnx):   {fp32_kb:7.1f} KB")
    print(f"ONNX INT8 (.onnx):   {int8_kb:7.1f} KB  (-{reduction_pct:.1f}% vs FP32)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PyTorch NN to ONNX and quantize.")
    parser.add_argument("--checkpoint", type=str, default="models/credit_nn.pt")
    parser.add_argument("--onnx-fp32", type=str, default="models/credit_nn.onnx")
    parser.add_argument("--onnx-int8", type=str, default="models/credit_nn_int8.onnx")
    args = parser.parse_args()
    export_and_quantize(args.checkpoint, args.onnx_fp32, args.onnx_int8)


if __name__ == "__main__":
    main()
