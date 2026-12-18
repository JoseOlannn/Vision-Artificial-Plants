"""Orquestador de comparativa reproducible entre arquitecturas de redes neuronales.

Ejecuta `train.py` + `export_onnx.py` bajo las mismas particiones, semillas y
calibración, y genera `runs/benchmark_summary.csv` y `runs/benchmark_summary.json`
ordenados por `test_field_macro_f1`.

Ejemplos:
  # Prueba rápida en CPU (aprendizaje / verificación)
  python src/benchmark_models.py --archs custom_cnn mobilenet_v3_large --crops corn tomato --smoke --workers 0 --no-pretrained

  # Comparativa completa en GPU (93 clases, 5 modelos x 3 semillas)
  python src/benchmark_models.py --archs custom_cnn mobilenet_v3_large efficientnet_b0 resnet50 convnext_tiny --seeds 42 123 777 --crops --min-train 0 --min-field-test 0
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from export_onnx import export_run
from train import ARCH_CHOICES

ENTRENAMIENTO_ROOT = Path(__file__).resolve().parents[1]


def _run_dir_snapshot(out_dir: Path) -> set[Path]:
    if not out_dir.exists():
        return set()
    return {p for p in out_dir.iterdir() if p.is_dir() and p.name != "logs"}


def _round_opt(value: object, digits: int = 4) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def main() -> None:
    p = argparse.ArgumentParser(description="Comparativa homogénea de modelos en Verdia.")
    p.add_argument("--archs", nargs="+", default=ARCH_CHOICES, choices=ARCH_CHOICES)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--datasets-dir", type=Path, default=Path("datasets"))
    p.add_argument("--manifest", type=Path, default=Path("outputs/dataset_clean_manifest.csv"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--crops", nargs="*", default=[])
    p.add_argument("--min-train", type=int, default=50)
    p.add_argument("--min-field-test", type=int, default=10)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--head-epochs", type=int, default=2)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--samples-per-epoch", type=int, default=20000)
    p.add_argument("--wild-frac", type=float, default=0.7)
    p.add_argument("--target-acc", type=float, default=0.90)
    p.add_argument("--loss", default="focal", choices=["ce", "focal"])
    p.add_argument("--mixup-alpha", type=float, default=0.2)
    p.add_argument("--class-weights", action="store_true")
    p.add_argument("--tta", action="store_true")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="Corrida rápida en CPU para pruebas")
    p.add_argument("--no-pretrained", action="store_true", help="Evita descargar pesos ImageNet")
    args = p.parse_args()

    out_dir = args.out if args.out.is_absolute() else (ENTRENAMIENTO_ROOT / args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    head_epochs = 1 if args.smoke else args.head_epochs
    epochs = 1 if args.smoke else args.epochs
    samples_per_epoch = 256 if args.smoke else args.samples_per_epoch
    batch = min(args.batch, 16) if args.smoke else args.batch

    rows: list[dict[str, object]] = []
    for arch in args.archs:
        for seed in args.seeds:
            before = _run_dir_snapshot(out_dir)
            cmd = [
                sys.executable,
                "-u",
                str(ENTRENAMIENTO_ROOT / "src" / "train.py"),
                "--datasets-dir",
                str(args.datasets_dir),
                "--manifest",
                str(args.manifest),
                "--out",
                str(args.out),
                "--arch",
                arch,
                "--img-size",
                str(args.img_size),
                "--batch",
                str(batch),
                "--head-epochs",
                str(head_epochs),
                "--epochs",
                str(epochs),
                "--samples-per-epoch",
                str(samples_per_epoch),
                "--wild-frac",
                str(args.wild_frac),
                "--target-acc",
                str(args.target_acc),
                "--loss",
                args.loss,
                "--mixup-alpha",
                str(args.mixup_alpha),
                "--min-train",
                str(args.min_train),
                "--min-field-test",
                str(args.min_field_test),
                "--workers",
                str(args.workers),
                "--seed",
                str(seed),
                "--crops",
                *args.crops,
            ]
            if args.class_weights:
                cmd.append("--class-weights")
            if args.tta:
                cmd.append("--tta")
            if args.no_pretrained:
                cmd.append("--no-pretrained")

            print(f"\n=== Benchmark {arch} (seed={seed}) ===", flush=True)
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=ENTRENAMIENTO_ROOT, check=False)
            duration_sec = round(time.perf_counter() - t0, 1)
            if proc.returncode != 0:
                raise RuntimeError(f"Falló train.py para {arch} seed={seed} (código {proc.returncode})")

            after = _run_dir_snapshot(out_dir)
            created = sorted(after - before, key=lambda d: d.stat().st_mtime)
            if not created:
                raise RuntimeError(f"No se encontró carpeta de salida para {arch} seed={seed}")
            run_dir = created[-1]

            export_info = export_run(run_dir)
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            lab = metrics.get("test_lab") or {}
            field = metrics.get("test_field") or {}
            lab_f1 = _round_opt(lab.get("macro_f1"))
            field_f1 = _round_opt(field.get("macro_f1"))
            gap = (
                round(lab_f1 - field_f1, 4)
                if lab_f1 is not None and field_f1 is not None
                else None
            )

            rows.append(
                {
                    "run_dir": run_dir.name,
                    "arch": arch,
                    "seed": seed,
                    "num_classes": len(metrics.get("labels", [])),
                    "test_field_macro_f1": field_f1,
                    "test_field_accuracy": _round_opt(field.get("accuracy")),
                    "test_lab_macro_f1": lab_f1,
                    "domain_gap_f1": gap,
                    "coverage_at_threshold": _round_opt(field.get("coverage_at_threshold")),
                    "accuracy_on_accepted": _round_opt(field.get("accuracy_on_accepted")),
                    "threshold": _round_opt(metrics.get("threshold"), 2),
                    "onnx_size_mb": export_info["onnx_size_mb"],
                    "cpu_latency_ms_p50": export_info["cpu_latency_ms_p50"],
                    "cpu_latency_ms_p95": export_info["cpu_latency_ms_p95"],
                    "duration_sec": duration_sec,
                }
            )

    rows.sort(
        key=lambda r: float(r["test_field_macro_f1"]) if r["test_field_macro_f1"] is not None else -1.0,
        reverse=True,
    )

    json_path = out_dir / "benchmark_summary.json"
    csv_path = out_dir / "benchmark_summary.csv"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print("\n=== Resumen de comparativa ===")
    for r in rows:
        print(
            f"{r['arch']:18} | seed={r['seed']} | field_f1={r['test_field_macro_f1']} | "
            f"lab_f1={r['test_lab_macro_f1']} | size={r['onnx_size_mb']}MB | "
            f"cpu_p50={r['cpu_latency_ms_p50']}ms"
        )
    print(f"\nGuardado en:\n  - {csv_path}\n  - {json_path}")


if __name__ == "__main__":
    main()
