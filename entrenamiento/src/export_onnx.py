"""Exporta el mejor checkpoint a ONNX y verifica equivalencia con PyTorch.
Uso: python src/export_onnx.py --run runs/<carpeta_del_run>
"""
import argparse, json
from pathlib import Path
import numpy as np, torch
from train import build_model

p = argparse.ArgumentParser(); p.add_argument("--run", type=Path, required=True); a = p.parse_args()
ck = torch.load(a.run / "best.pt", map_location="cpu"); met = json.load(open(a.run / "metrics.json"))
model, _ = build_model(ck["arch"], len(ck["labels"]), False); model.load_state_dict(ck["state"]); model.eval()
x = torch.randn(2, 3, ck["img_size"], ck["img_size"])
onnx_path = a.run / "model.onnx"
torch.onnx.export(model, x, onnx_path, input_names=["image"], output_names=["logits"], opset_version=17,
                  dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
import onnxruntime as ort
s = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
d = np.abs(s.run(None, {"image": x.numpy()})[0] - model(x).detach().numpy()).max()
print(f"Diferencia máxima ONNX vs PyTorch: {d:.2e}"); assert d < 1e-3
json.dump({"labels": ck["labels"], "img_size": ck["img_size"], "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
           "resize": int(ck["img_size"] * 1.14), "temperature": met["temperature"], "threshold": met["threshold"]},
          open(a.run / "model_meta.json", "w"), indent=2)
print("OK ->", onnx_path, "| tamaño MB:", round(onnx_path.stat().st_size / 1e6, 1))
