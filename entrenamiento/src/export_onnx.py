"""Exporta el mejor checkpoint a ONNX, verifica equivalencia con PyTorch y mide latencia CPU.

Uso:
  python src/export_onnx.py --run runs/<carpeta_del_run>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from train import build_model


def benchmark_onnx_cpu(session: ort.InferenceSession, img_size: int, runs: int = 10) -> dict[str, float]:
    """Mide latencia P50 y P95 en milisegundos para inferencia de 1 imagen en CPU."""
    input_name = session.get_inputs()[0].name
    sample = np.random.randn(1, 3, img_size, img_size).astype(np.float32)
    for _ in range(2):
        session.run(None, {input_name: sample})
    timings_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: sample})
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "cpu_latency_ms_p50": round(float(np.percentile(arr, 50)), 2),
        "cpu_latency_ms_p95": round(float(np.percentile(arr, 95)), 2),
    }


def export_run(run_dir: Path) -> dict[str, object]:
    """Exporta best.pt -> model.onnx + model_meta.json y devuelve métricas de exportación."""
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    met = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    model, _ = build_model(ck["arch"], len(ck["labels"]), False)
    model.load_state_dict(ck["state"])
    model.eval()

    x = torch.randn(2, 3, ck["img_size"], ck["img_size"])
    onnx_path = run_dir / "model.onnx"
    export_kwargs = dict(
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
    )
    try:
        torch.onnx.export(model, x, onnx_path, **export_kwargs, dynamo=False)
    except TypeError:
        torch.onnx.export(model, x, onnx_path, **export_kwargs)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_out = session.run(None, {"image": x.numpy()})[0]
    with torch.no_grad():
        torch_out = model(x).numpy()
    max_diff = float(np.abs(onnx_out - torch_out).max())
    print(f"Diferencia máxima ONNX vs PyTorch: {max_diff:.2e}")
    assert max_diff < 1e-3, f"Diferencia ONNX excesiva: {max_diff}"

    latency = benchmark_onnx_cpu(session, int(ck["img_size"]))
    onnx_size_mb = round(onnx_path.stat().st_size / 1e6, 2)

    meta = {
        "labels": ck["labels"],
        "img_size": ck["img_size"],
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "resize": int(ck["img_size"] * 1.14),
        "temperature": met["temperature"],
        "threshold": met["threshold"],
        "model_run": run_dir.name,
        "arch": ck["arch"],
        "onnx_size_mb": onnx_size_mb,
        **latency,
    }
    (run_dir / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"OK -> {onnx_path} | tamaño MB: {onnx_size_mb} | "
        f"CPU p50={latency['cpu_latency_ms_p50']}ms p95={latency['cpu_latency_ms_p95']}ms"
    )
    return {
        "onnx_path": str(onnx_path),
        "max_diff": max_diff,
        "onnx_size_mb": onnx_size_mb,
        **latency,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    export_run(args.run)


if __name__ == "__main__":
    main()
