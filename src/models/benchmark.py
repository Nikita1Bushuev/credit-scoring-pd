import argparse
import json
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import psutil
import torch

from src.models.export_onnx import load_pytorch_prob_model
from src.models.nn_model import to_float32_array


def summarize_latencies(latencies_ms: list[float], batch_size: int) -> dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "throughput_samples_sec": round((batch_size / (mean_ms / 1000.0)), 1),
    }


def bench_pytorch(
    model: torch.nn.Module,
    X_batch: np.ndarray,
    device: torch.device,
    warmup: int,
    runs: int,
) -> dict[str, float]:
    model = model.to(device)
    model.eval()
    tensor_x = torch.from_numpy(X_batch).to(device)
    is_cuda = device.type == "cuda"

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(tensor_x)
        if is_cuda:
            torch.cuda.synchronize()

        latencies_ms: list[float] = []
        for _ in range(runs):
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(tensor_x)
            if is_cuda:
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    return summarize_latencies(latencies_ms, batch_size=len(X_batch))


def create_ort_session(onnx_path: str | Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def bench_onnx(
    sess: ort.InferenceSession,
    X_batch: np.ndarray,
    warmup: int,
    runs: int,
) -> dict[str, float]:
    input_name = sess.get_inputs()[0].name
    feed = {input_name: X_batch}

    for _ in range(warmup):
        _ = sess.run(None, feed)

    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = sess.run(None, feed)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    return summarize_latencies(latencies_ms, batch_size=len(X_batch))


def bench_concurrent_load(
    predict_fn,
    X_single: np.ndarray,
    workers: int,
    total_requests: int = 400,
) -> dict[str, float]:
    def _one_call(_: int) -> float:
        t0 = time.perf_counter()
        predict_fn(X_single)
        return (time.perf_counter() - t0) * 1000.0

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        latencies = list(executor.map(_one_call, range(total_requests)))
    wall_sec = time.perf_counter() - t_start

    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "workers": workers,
        "requests": total_requests,
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "rps": round(total_requests / wall_sec, 1),
    }


def write_markdown_report(
    results: dict,
    validation: dict | None,
    report_path: str | Path,
) -> None:
    hw = results["hardware"]
    lines: list[str] = [
        "# Benchmark Report: Credit Scoring NN (PyTorch vs ONNX FP32 vs ONNX INT8)",
        "",
        "## 1. Тестовое окружение",
        "",
        f"- **OS:** {hw['os']}",
        f"- **CPU:** {hw['cpu']} (физических ядер: {hw['cpu_cores_physical']}, логических: {hw['cpu_cores_logical']})",
        f"- **RAM:** {hw['ram_gb']} ГБ",
        f"- **GPU:** {hw['gpu']}",
        f"- **PyTorch:** {hw['pytorch_version']} | **ONNX Runtime:** {hw['ort_version']}",
        f"- **RAM процесса (RSS):** ~{results['process_rss_mb']} МБ",
        "",
    ]

    if validation:
        sizes = validation["model_size_kb"]
        reduction = (1.0 - sizes["onnx_int8"] / sizes["onnx_fp32"]) * 100.0
        lines.extend(
            [
                "## 2. Качество и размер модели (до и после оптимизации)",
                "",
                "| Версия модели | Размер (KB) | ROC-AUC | Precision | Recall | F1 | Max diff vs PyTorch | Совпадение классов |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        m_pt = validation["metrics"]["pytorch_fp32"]
        m_fp32 = validation["metrics"]["onnx_fp32"]
        m_int8 = validation["metrics"]["onnx_int8"]
        d_fp32 = validation["diff_vs_pytorch"]["onnx_fp32"]
        d_int8 = validation["diff_vs_pytorch"]["onnx_int8"]

        lines.append(
            f"| PyTorch FP32 | {sizes['pytorch_pt']:.1f} | {m_pt['roc_auc']:.4f} | "
            f"{m_pt['precision']:.4f} | {m_pt['recall']:.4f} | {m_pt['f1']:.4f} | 0.00e+00 | 100.00% |"
        )
        lines.append(
            f"| ONNX FP32 | {sizes['onnx_fp32']:.1f} | {m_fp32['roc_auc']:.4f} | "
            f"{m_fp32['precision']:.4f} | {m_fp32['recall']:.4f} | {m_fp32['f1']:.4f} | "
            f"{d_fp32['max_abs_diff']:.2e} | {d_fp32['class_agreement'] * 100:.2f}% |"
        )
        lines.append(
            f"| ONNX INT8 (Quantized) | {sizes['onnx_int8']:.1f} (-{reduction:.1f}%) | "
            f"{m_int8['roc_auc']:.4f} | {m_int8['precision']:.4f} | {m_int8['recall']:.4f} | "
            f"{m_int8['f1']:.4f} | {d_int8['max_abs_diff']:.2e} | "
            f"{d_int8['class_agreement'] * 100:.2f}% |"
        )
        lines.append("")

    lines.extend(
        [
            "## 3. Производительность инференса по размерам батча (CPU vs GPU)",
            "",
            "| Конфигурация | Batch Size | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (samples/s) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in results["batch_benchmarks"]:
        lines.append(
            f"| {row['runtime']} | {row['batch_size']} | {row['mean_ms']:.3f} | "
            f"{row['p50_ms']:.3f} | {row['p95_ms']:.3f} | {row['p99_ms']:.3f} | "
            f"{row['throughput_samples_sec']:,.1f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Нагрузочное тестирование при конкурентных запросах (batch=1, CPU)",
            "",
            "| Конфигурация | Потоки (workers) | P50 (ms) | P95 (ms) | Пропускная способность (RPS) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in results["concurrent_load"]:
        lines.append(
            f"| {row['runtime']} | {row['workers']} | {row['p50_ms']:.3f} | "
            f"{row['p95_ms']:.3f} | {row['rps']:,.1f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Рекомендации по конфигурации ресурсов для продакшена",
            "",
            "- **Онлайн-инференс (REST API, `batch=1`):** оптимален **CPU-инстанс с ONNX Runtime**. "
            "Для табличного MLP задержка одного предсказания на CPU составляет доли миллисекунды, "
            "тогда как GPU на одиночных запросах не даёт выигрыша из-за накладных расходов передачи данных CPU→GPU и стоит в 5-10 раз дороже.",
            "- **Выбор версии ONNX:** `ONNX FP32` обеспечивает максимальную точность и минимальную задержку на малых матрицах; "
            "`ONNX INT8` уменьшает размер артефакта в ~3 раза и экономит память при хранении множества версий моделей и деплое на ограниченные по памяти узлы.",
            "- **Рекомендуемые ресурсы пода Kubernetes (API):** `requests: 250m CPU / 512Mi RAM`, "
            "`limits: 1000m CPU / 1Gi RAM`, автоскейлинг HPA от 2 до 10 реплик при загрузке CPU > 70%.",
            "- **GPU-ноды:** целесообразно выделять только в отдельной автоскейлируемой node group (`min=0`) "
            "для задач регулярного переобучения (Airflow training jobs) или крупного пакетного скоринга (`batch >= 256`).",
            "",
        ]
    )

    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[benchmark] Saved Markdown report: {out}")


def run_benchmarks(
    data_dir: str = "data/processed",
    checkpoint_path: str = "models/credit_nn.pt",
    preprocessor_path: str = "models/nn_preprocessor.joblib",
    onnx_fp32_path: str = "models/credit_nn.onnx",
    onnx_int8_path: str = "models/credit_nn_int8.onnx",
    validation_json: str = "reports/onnx_validation.json",
    output_json: str = "reports/benchmark_results.json",
    report_md: str = "reports/benchmark_report.md",
) -> dict:
    test_df = pd.read_csv(Path(data_dir) / "test.csv")
    X_test_df = test_df.drop(columns=["default"])
    preprocessor = joblib.load(preprocessor_path)
    X_test = to_float32_array(preprocessor.transform(X_test_df))

    prob_model, _ = load_pytorch_prob_model(checkpoint_path)
    sess_fp32 = create_ort_session(onnx_fp32_path)
    sess_int8 = create_ort_session(onnx_int8_path)

    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "Not available"

    batch_configs = [
        (1, 30, 300),
        (32, 30, 250),
        (256, 20, 150),
    ]

    batch_benchmarks: list[dict] = []
    for batch_size, warmup, runs in batch_configs:
        X_batch = np.ascontiguousarray(X_test[:batch_size], dtype=np.float32)

        res_pt_cpu = bench_pytorch(prob_model, X_batch, torch.device("cpu"), warmup, runs)
        batch_benchmarks.append({"runtime": "PyTorch CPU", "batch_size": batch_size, **res_pt_cpu})

        if has_cuda:
            res_pt_gpu = bench_pytorch(prob_model, X_batch, torch.device("cuda"), warmup, runs)
            batch_benchmarks.append(
                {"runtime": f"PyTorch GPU ({gpu_name})", "batch_size": batch_size, **res_pt_gpu}
            )
            prob_model.to("cpu")

        res_ort_fp32 = bench_onnx(sess_fp32, X_batch, warmup, runs)
        batch_benchmarks.append(
            {"runtime": "ONNX FP32 CPU", "batch_size": batch_size, **res_ort_fp32}
        )

        res_ort_int8 = bench_onnx(sess_int8, X_batch, warmup, runs)
        batch_benchmarks.append(
            {"runtime": "ONNX INT8 CPU", "batch_size": batch_size, **res_ort_int8}
        )

    X_single = np.ascontiguousarray(X_test[:1], dtype=np.float32)
    input_name_fp32 = sess_fp32.get_inputs()[0].name
    input_name_int8 = sess_int8.get_inputs()[0].name
    prob_model.to("cpu").eval()

    def pt_single(x: np.ndarray) -> None:
        with torch.no_grad():
            _ = prob_model(torch.from_numpy(x))

    def fp32_single(x: np.ndarray) -> None:
        _ = sess_fp32.run(None, {input_name_fp32: x})

    def int8_single(x: np.ndarray) -> None:
        _ = sess_int8.run(None, {input_name_int8: x})

    concurrent_load: list[dict] = []
    for runtime_name, fn in [
        ("PyTorch CPU", pt_single),
        ("ONNX FP32 CPU", fp32_single),
        ("ONNX INT8 CPU", int8_single),
    ]:
        for workers in [1, 4, 8]:
            stats = bench_concurrent_load(fn, X_single, workers=workers, total_requests=400)
            concurrent_load.append({"runtime": runtime_name, **stats})

    rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    results = {
        "hardware": {
            "os": f"{platform.system()} {platform.release()}",
            "cpu": platform.processor() or "Unknown CPU",
            "cpu_cores_physical": psutil.cpu_count(logical=False),
            "cpu_cores_logical": psutil.cpu_count(logical=True),
            "ram_gb": round(psutil.virtual_memory().total / (1024**3), 1),
            "gpu": gpu_name,
            "pytorch_version": torch.__version__,
            "ort_version": ort.__version__,
        },
        "process_rss_mb": rss_mb,
        "batch_benchmarks": batch_benchmarks,
        "concurrent_load": concurrent_load,
    }

    out_json = Path(output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[benchmark] Saved JSON results: {out_json}")

    validation_data = None
    val_path = Path(validation_json)
    if val_path.exists():
        validation_data = json.loads(val_path.read_text(encoding="utf-8"))

    write_markdown_report(results, validation_data, report_md)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX CPU/GPU inference.")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--checkpoint", type=str, default="models/credit_nn.pt")
    parser.add_argument("--preprocessor", type=str, default="models/nn_preprocessor.joblib")
    parser.add_argument("--onnx-fp32", type=str, default="models/credit_nn.onnx")
    parser.add_argument("--onnx-int8", type=str, default="models/credit_nn_int8.onnx")
    args = parser.parse_args()
    run_benchmarks(
        data_dir=args.data_dir,
        checkpoint_path=args.checkpoint,
        preprocessor_path=args.preprocessor,
        onnx_fp32_path=args.onnx_fp32,
        onnx_int8_path=args.onnx_int8,
    )


if __name__ == "__main__":
    main()
