# API HTTP de Inferencia ONNX (`api/`)

Microservicio **FastAPI + ONNX Runtime** ([api/app.py](../api/app.py)) que sirve `model.onnx` y `model_meta.json` por HTTP para conectarse con el backend Node.js de [`Vision-Artificial-Plants-Frontandbackend`](https://github.com/JoseOlannn/Vision-Artificial-Plants-Frontandbackend).

## Arquitectura de conexión

```mermaid
flowchart LR
  Frontend["Frontend Next.js (:3000)"] --> Backend["Backend Node.js (:8001)"]
  Backend -->|"GET /health · POST /predict"| MLAPI["API FastAPI ONNX (:8002)"]
  MLAPI -->|"CPUExecutionProvider"| ONNX["api/models/model.onnx + model_meta.json"]
```

## Variables de entorno (`api/.env.example`)

| Variable | Default | Uso |
| --- | --- | --- |
| `HOST` / `PORT` | `127.0.0.1` / `8002` | Dirección y puerto donde escucha `uvicorn` |
| `MODEL_DIR` | `./models` | Carpeta que debe contener `model.onnx` y `model_meta.json` |
| `ML_API_KEY` | *(vacío)* | Si se define, exige el header `X-API-Key` en `/health` y `/predict` (`401` si falta o no coincide) |
| `MODEL_RUN` | `efficientnet_b0` | Identificador de versión/corrida devuelto en la respuesta |
| `MODEL_IS_SMOKE` | `false` | Si es `true`, marca todas las predicciones como `needs_review` |
| `ENABLE_TTA` | `true` | Promedia logits de imagen original + espejo horizontal (*Test-Time Augmentation*) |
| `MAX_UPLOAD_MB` | `10` | Tamaño máximo por imagen subida |

## Endpoints

### `GET /health`
Verifica disponibilidad del servicio y de los artefactos en `MODEL_DIR`:

```json
{
  "status": "ok",
  "model_configured": true,
  "model_loaded": true,
  "model_run": "efficientnet_b0",
  "tta_enabled": true
}
```

### `POST /predict`
Recibe `multipart/form-data` con campo `image` (JPEG/PNG/WEBP) y campo opcional `crop` (slug del cultivo, p. ej. `tomato`, enviado automáticamente por el backend cuando el diagnóstico pertenece a una parcela con cultivo).

1. **Preprocesamiento idéntico a `train.py` + TTA**: `ImageOps.exif_transpose` → RGB → redimensionado del lado menor a `meta["resize"]` (`255`) con `BILINEAR` → `CenterCrop` `(img_size, img_size)` → `/ 255.0` → `(x - mean) / std` → tensor `float32`. Si `ENABLE_TTA=true`, evalúa batch `(2, 3, H, W)` (original + flip horizontal) y promedia los logits.
2. **Filtro por cultivo (`crop`)**: si `crop` coincide con clases `<crop>__*` en `model_meta.json`, enmascara las clases de otros cultivos antes del softmax; si no coincide, evalúa todas las clases.
3. **Postprocesamiento**: escalado por temperatura (`logits / temperature`), softmax estable, Top-5 (`top_k`), y estado `needs_review` si `confidence < threshold` o `model_is_smoke == true`; de lo contrario `completed`.

Respuesta `200 OK`:
```json
{
  "label": "tomato__early_blight",
  "confidence": 0.9412,
  "top_k": [
    { "label": "tomato__early_blight", "probability": 0.9412 }
  ],
  "status": "completed",
  "model_run": "efficientnet_b0",
  "model_is_smoke": false,
  "tta_used": true,
  "crop_filter_applied": "tomato"
}
```

Códigos de error: `400` (imagen vacía, corrupta o > `MAX_UPLOAD_MB`), `401` (`X-API-Key` inválida), `503` (faltan `model.onnx` o `model_meta.json`, ante lo cual el backend Node.js guarda el diagnóstico como `pending_model`).

## Ejecución local y Docker

### Windows (PowerShell)
```powershell
cd api
uv venv --python 3.12 --cache-dir .uv-cache
uv pip install --python .\.venv\Scripts\python.exe --cache-dir .uv-cache -r requirements.txt
.\.venv\Scripts\uvicorn.exe app:app --host 127.0.0.1 --port 8002
```

### Docker ([api/Dockerfile](../api/Dockerfile))
```powershell
cd api
docker build -t verdia-ml-api .
docker run --rm -p 127.0.0.1:8002:8002 -v "${PWD}\models:/app/models:ro" verdia-ml-api
```

### Conexión con el backend Node.js
En `Vision-Artificial-Plants-Frontandbackend/backend/.env.local`:
```env
ML_API_URL=http://127.0.0.1:8002
```
Y para reprocesar análisis previos en `pending_model`, ejecuta desde `backend/`: `npm.cmd run reprocess`.
