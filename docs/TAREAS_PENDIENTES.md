# Tareas Pendientes — Modelo de Machine Learning e Inferencia (`Vision-Artificial-Plants`)

Lista de trabajo del repositorio **`Vision-Artificial-Plants`** (equipo de ML / Ciencia de Datos) para cerrar el modelo productivo y conectarlo por completo con el backend de Verdia.

## Qué ya está terminado y verificado

- **EDA y limpieza determinista (`notebooks/`, `scripts/`, `entrenamiento/src/clean_manifest.py`)**: indexación de 75,419 imágenes (PlantVillage, PlantWild v1, PlantDoc), limpieza sin fugas entre particiones (74,502 conservadas) y catálogo unificado de **93 clases / 33 cultivos** (`outputs/class_mapping.json`).
- **Pipeline PyTorch + exportación ONNX (`entrenamiento/`)**: entrenamiento en dos fases con calibración de temperatura y umbral, más [export_onnx.py](../entrenamiento/src/export_onnx.py) que genera `model.onnx` + `model_meta.json`. Primera corrida completada con `efficientnet_b0` (98.6 % lab, 66.5 % accuracy campo / **0.603 Macro-F1 campo**).
- **Microservicio HTTP (`api/`)**: API FastAPI + ONNX Runtime ([app.py](../api/app.py)) con `GET /health` y `POST /predict`, preprocesamiento idéntico a `train.py`, autenticación opcional `X-API-Key` y `3/3` pruebas pasando en [test_api.py](../api/tests/test_api.py).

---

## Backlog de Entrenamiento y Modelo (`entrenamiento/`)

### Prioridad P0 (Bloqueantes para conectar con la app)
- [ ] **Exportar y entregar el artefacto ganador (`model.onnx` + `model_meta.json`)**: actualmente `runs/` está vacío/ignorado en Git y no existe un artefacto publicado para colocar en `api/models/`. Ejecutar `python src\export_onnx.py --run runs\<mejor_run>` y validar que la diferencia máxima PyTorch vs. ONNX sea `< 1e-3`.
- [ ] **Comparar arquitecturas con varias semillas (`efficientnet_b0`, `mobilenet_v3_large`, `resnet50`)**: el README actual señala que solo hay una corrida de `efficientnet_b0` con una semilla. Correr las 3 arquitecturas bajo los mismos parámetros y semillas, registrando Macro-F1 en campo, tamaño del `.onnx` y latencia por imagen en CPU.
- [ ] **Definir umbral de abstención operativo y alcance de clases**: con el umbral calibrado actual (`0.90`), el modelo solo responde automáticamente en ~28 % de las fotos de campo (el otro ~72 % cae en `needs_review`). Evaluar con el equipo:
  1. Qué umbral (`0.70`, `0.80`, `0.90`) ofrece el mejor balance entre cobertura y precisión.
  2. Si en producción se mantienen las **93 clases** completas o se prioriza un subconjunto de cultivos/enfermedades (documentando la decisión frente al documento de alcance del proyecto).

### Prioridad P1 (Calidad del modelo en campo y licenciamiento)
- [ ] **Mejorar desempeño en dominio real (campo)**: actualmente el Macro-F1 en campo es `0.603` (`0.414` en PlantDoc). Probar ajustes de `--wild-frac`, más épocas en fase 2, *augmentations* de iluminación/fondo y balanceo por clase, dejando evidencia en `runs/experimentos.csv`.
- [ ] **Validar matriz de confusión por cultivo**: revisar `test_field_per_class.csv` y `test_field_confusion.csv` para detectar clases con `< 10` muestras de prueba en campo o confusiones frecuentes entre enfermedades del mismo cultivo.
- [ ] **Documentar restricción de licencia de `PlantWild v1`**: PlantWild tiene licencia `CC BY-NC-ND 4.0` (**no comercial**). Si el proyecto tendrá uso comercial o entrega pública fuera de ámbito académico, reemplazar o complementar las muestras de PlantWild con datasets compatibles.

---

## Backlog de API ONNX (`api/`) y Despliegue

### Prioridad P0 (Integración real con `Vision-Artificial-Plants-Frontandbackend`)
- [ ] **Prueba end-to-end con `model.onnx` real**: copiar `model.onnx` y `model_meta.json` reales a `api/models/`, levantar `uvicorn app:app --host 127.0.0.1 --port 8002`, apuntar `ML_API_URL=http://127.0.0.1:8002` en `Vision-Artificial-Plants-Frontandbackend/backend/.env.local` y verificar:
  1. `GET http://127.0.0.1:8001/api/v1/health` devuelve `"model_configured": true, "model_loaded": true`.
  2. `POST /api/v1/diagnoses` con fotos reales de campo clasifica correctamente (`completed` o `needs_review`) y las etiquetas coinciden 1 a 1 con las 93 clases de `conditions` en Supabase.
- [ ] **Medir latencia y memoria en CPU**: verificar el tiempo P95 de `/predict` en CPU (sin GPU) para asegurar que responda muy por debajo de `ML_API_TIMEOUT_MS` (30 s) y dimensionar RAM del contenedor.

### Prioridad P1 (Distribución de pesos, CI y despliegue)
- [ ] **Definir distribución de artefactos pesados (`model.onnx`)**: no subir archivos `.onnx` grandes directo al historial de Git; publicarlos en **GitHub Releases**, **Hugging Face Hub** o bucket S3/Supabase Storage con un script de descarga para CI/Docker.
- [ ] **Agregar `.github/workflows/ci.yml`**: hoy el repositorio no tiene CI automatizado. Crear workflow que ejecute `pytest -q` sobre `api/` en cada PR/push.
- [ ] **Desplegar el contenedor `api/Dockerfile`**: publicar el servicio FastAPI ONNX con `ML_API_KEY` configurado y HTTPS para que el backend en producción lo consuma de forma segura.

### Prioridad P2 (Mejoras futuras del servicio)
- [ ] **Alineación de `class_mapping.json` entre repos**: asegurar que cualquier cambio de etiquetas en `entrenamiento/` actualice también `Vision-Artificial-Plants-Frontandbackend/backend/outputs/class_mapping.json` y se ejecute `npm.cmd run seed:catalog`.
