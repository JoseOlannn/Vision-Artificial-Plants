from __future__ import annotations

import hmac
import io
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

API_ROOT = Path(__file__).resolve().parent


def _resolve_model_dir() -> Path:
    raw = os.environ.get("MODEL_DIR", "./models").strip() or "./models"
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (API_ROOT / candidate).resolve()


def _is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _tta_enabled() -> bool:
    raw = os.environ.get("ENABLE_TTA")
    if raw is None or not raw.strip():
        return True
    return _is_truthy(raw)


def _verify_api_key(x_api_key: str | None) -> None:
    expected = os.environ.get("ML_API_KEY", "").strip()
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key.strip(), expected):
        raise HTTPException(status_code=401, detail="API key inválida o faltante.")


@lru_cache(maxsize=2)
def _load_onnx_artifacts(model_dir_str: str) -> tuple[ort.InferenceSession, dict[str, Any]]:
    model_dir = Path(model_dir_str)
    onnx_path = model_dir / "model.onnx"
    meta_path = model_dir / "model_meta.json"
    if not onnx_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError("Faltan model.onnx o model_meta.json en MODEL_DIR.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    return session, meta


def model_artifacts_present(model_dir: Path | None = None) -> bool:
    target = model_dir or _resolve_model_dir()
    return (target / "model.onnx").is_file() and (target / "model_meta.json").is_file()


def prepare_image(raw_bytes: bytes, meta: dict[str, Any]) -> np.ndarray:
    img_size = int(meta.get("img_size", 224))
    resize_short = int(meta.get("resize", int(img_size * 1.14)))
    mean = np.asarray(meta.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    std = np.asarray(meta.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)

    try:
        with Image.open(io.BytesIO(raw_bytes)) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
    except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError) as error:
        raise ValueError("No se pudo leer la imagen enviada.") from error

    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("Dimensiones de imagen inválidas.")

    if width < height:
        new_w = resize_short
        new_h = max(img_size, round(height * (resize_short / width)))
    else:
        new_h = resize_short
        new_w = max(img_size, round(width * (resize_short / height)))

    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    left = max(0, (resized.width - img_size) // 2)
    top = max(0, (resized.height - img_size) // 2)
    cropped = resized.crop((left, top, left + img_size, top + img_size))

    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    arr = (arr - mean) / std
    nchw = np.transpose(arr, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(nchw, dtype=np.float32)


def run_inference(
    raw_bytes: bytes,
    model_dir: Path | None = None,
    crop: str | None = None,
    use_tta: bool | None = None,
) -> dict[str, Any]:
    target = model_dir or _resolve_model_dir()
    session, meta = _load_onnx_artifacts(str(target))
    batch = prepare_image(raw_bytes, meta)

    input_name = session.get_inputs()[0].name
    tta_requested = _tta_enabled() if use_tta is None else use_tta
    tta_used = False

    if tta_requested:
        flipped = batch[..., ::-1]
        tta_batch = np.ascontiguousarray(np.concatenate([batch, flipped], axis=0), dtype=np.float32)
        try:
            outputs = session.run(None, {input_name: tta_batch})
            logits = np.asarray(outputs[0], dtype=np.float64).mean(axis=0).reshape(-1)
            tta_used = True
        except Exception:
            outputs = session.run(None, {input_name: batch})
            logits = np.asarray(outputs[0], dtype=np.float64).reshape(-1)
    else:
        outputs = session.run(None, {input_name: batch})
        logits = np.asarray(outputs[0], dtype=np.float64).reshape(-1)

    labels: list[str] = list(meta["labels"])
    normalized_crop = (crop or "").strip().lower()
    crop_filter_applied: str | None = None
    if normalized_crop:
        prefix = f"{normalized_crop}__"
        matching_mask = np.asarray([lbl.lower().startswith(prefix) for lbl in labels], dtype=bool)
        if np.any(matching_mask):
            logits = np.where(matching_mask, logits, -np.inf)
            crop_filter_applied = normalized_crop

    temperature = float(meta.get("temperature", 1.0))
    scaled = logits / max(temperature, 1e-6)
    finite_max = np.max(scaled[np.isfinite(scaled)])
    scaled = scaled - finite_max
    exp = np.where(np.isfinite(scaled), np.exp(scaled), 0.0)
    probs = exp / np.sum(exp)

    candidate_count = int(np.sum(np.isfinite(scaled)))
    top_indices = np.argsort(probs)[::-1][: min(5, candidate_count)]
    top_k = [
        {"label": labels[int(idx)], "probability": float(probs[int(idx)])}
        for idx in top_indices
    ]

    confidence = top_k[0]["probability"]
    threshold = float(meta.get("threshold", 0.60))
    model_is_smoke = _is_truthy(os.environ.get("MODEL_IS_SMOKE")) or bool(meta.get("is_smoke", False))
    model_run = os.environ.get("MODEL_RUN", "").strip() or str(meta.get("model_run", "efficientnet_b0"))
    status = "needs_review" if (confidence < threshold or model_is_smoke) else "completed"

    return {
        "label": top_k[0]["label"],
        "confidence": confidence,
        "top_k": top_k,
        "status": status,
        "model_run": model_run,
        "model_is_smoke": model_is_smoke,
        "tta_used": tta_used,
        "crop_filter_applied": crop_filter_applied,
    }


app = FastAPI(title="Verdia ML ONNX API", version="1.0.0")


@app.get("/health")
def health(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> dict[str, Any]:
    _verify_api_key(x_api_key)
    model_dir = _resolve_model_dir()
    configured = model_artifacts_present(model_dir)
    loaded = False
    if configured:
        try:
            _load_onnx_artifacts(str(model_dir))
            loaded = True
        except Exception:
            loaded = False
    return {
        "status": "ok",
        "model_configured": configured,
        "model_loaded": loaded,
        "model_run": os.environ.get("MODEL_RUN", "efficientnet_b0").strip() or "efficientnet_b0",
        "tta_enabled": _tta_enabled(),
    }


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    crop: str | None = Form(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict[str, Any]:
    _verify_api_key(x_api_key)
    model_dir = _resolve_model_dir()
    if not model_artifacts_present(model_dir):
        raise HTTPException(status_code=503, detail="El modelo ONNX todavía no está disponible.")

    max_upload_mb = int(os.environ.get("MAX_UPLOAD_MB", "10") or "10")
    raw_bytes = await image.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="La imagen está vacía.")
    if len(raw_bytes) > max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"La imagen supera el límite de {max_upload_mb} MB.")

    try:
        return run_inference(raw_bytes, model_dir, crop=crop)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail="El modelo ONNX todavía no está disponible.") from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8002"))
    uvicorn.run("app:app", host=host, port=port)
