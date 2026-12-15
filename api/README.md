# API HTTP de Inferencia ONNX (`Vision-Artificial-Plants`)

Microservicio FastAPI que sirve el modelo exportado desde `../entrenamiento/src/export_onnx.py` (`model.onnx` + `model_meta.json`) y cumple el contrato HTTP que consume el backend Node.js de Verdia (`ML_API_URL`).

## Endpoints

- `GET /health` → `{ "status": "ok", "model_configured": bool, "model_loaded": bool, "model_run": str }`
- `POST /predict` (`multipart/form-data` con campo `image`, header opcional `X-API-Key`) → `{ "label", "confidence", "top_k", "status", "model_run", "model_is_smoke" }` (devuelve `503` si faltan `model.onnx` o `model_meta.json`).

## Cómo iniciarlo en Windows (PowerShell)

1. Copia los artefactos generados por `export_onnx.py` dentro de `api/models/`:
   - `api/models/model.onnx`
   - `api/models/model_meta.json`
2. Crea e instala el entorno virtual desde `api/`:

```powershell
uv venv --python 3.12 --cache-dir .uv-cache
uv pip install --python .\.venv\Scripts\python.exe --cache-dir .uv-cache -r requirements.txt
.\.venv\Scripts\uvicorn.exe app:app --host 127.0.0.1 --port 8002
```

3. En el repositorio `Vision-Artificial-Plants-Frontandbackend`, agrega en `backend/.env.local`:

```env
ML_API_URL=http://127.0.0.1:8002
```

## Pruebas

```powershell
uv pip install --python .\.venv\Scripts\python.exe --cache-dir .uv-cache -r requirements-test.txt
.\.venv\Scripts\python.exe -m pytest -q
```
