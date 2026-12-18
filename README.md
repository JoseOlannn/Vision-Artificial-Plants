# Vision Artificial Plants — Modelo de Clasificación Foliar (PyTorch → ONNX) y API de Inferencia

Repositorio del **modelo de Machine Learning** del proyecto *Verdia*: análisis exploratorio de datasets, limpieza determinista sin fugas de datos, **red neuronal CNN construida desde cero (`CustomLeafCNN`)**, *transfer learning* en **PyTorch** (`mobilenet_v3_large`, `efficientnet_b0`, `efficientnet_v2_s`, `resnet50`, `convnext_tiny`, `swin_t`), pérdida `FocalLoss` + `Mixup` + `RandAugment`/`RandomErasing`, comparativa automatizada (`benchmark_models.py`), exportación a **ONNX** y microservicio HTTP en **FastAPI + ONNX Runtime** con TTA y filtro por cultivo para conectarse con [`JoseOlannn/Vision-Artificial-Plants-Frontandbackend`](https://github.com/JoseOlannn/Vision-Artificial-Plants-Frontandbackend).

## Arquitectura de extremo a extremo

```mermaid
flowchart LR
  DS["Datasets (PlantVillage + PlantWild + PlantDoc)"] --> EDA["EDA y Limpieza 0-fugas (notebooks/ · scripts/)"]
  EDA --> Train["Entrenamiento 2-fases PyTorch (entrenamiento/src/train.py)"]
  Train --> Export["Exportación y Calibración (export_onnx.py)"]
  Export --> Artifacts["model.onnx + model_meta.json"]
  Artifacts --> API["API FastAPI + ONNX Runtime (api/ :8002)"]
  API -->|"GET /health · POST /predict"| Backend["Backend Node.js Verdia (:8001)"]
```

## Estructura del repositorio

| Ruta | Contenido | Documentación |
| --- | --- | --- |
| `entrenamiento/` | Descarga de datasets, limpieza determinista (`0` fugas), entrenamiento PyTorch, métricas y exportación ONNX | [entrenamiento/README.md](entrenamiento/README.md) |
| `api/` | Servicio HTTP FastAPI + ONNX Runtime (`GET /health`, `POST /predict`), `Dockerfile` y pruebas `pytest` | [api/README.md](api/README.md) |
| `docs/` | Documentación técnica detallada del modelo, contrato de inferencia y backlog de tareas | [docs/MODELO.md](docs/MODELO.md) · [docs/API_INFERENCIA.md](docs/API_INFERENCIA.md) · [docs/TAREAS_PENDIENTES.md](docs/TAREAS_PENDIENTES.md) |
| `notebooks/` · `scripts/` | Notebook EDA (`eda_datasets_cultivos.ipynb`) y generador de metadatos (`build_metadata.py`) | — |
| `outputs/class_mapping.json` | Diccionario maestro de **93 clases** (`cultivo__condicion`) y pesos suavizados (`1/sqrt(n)`) | — |

> **Nota:** `datasets/`, `runs/`, `api/models/` y `outputs/*.csv` (~40 MB cada uno) están excluidos de Git.

## Resumen técnico del modelo ([ver detalle completo](docs/MODELO.md))

- **Datos**: 3 datasets combinados (**75,419 imágenes indexadas → 74,502 conservadas**, **0 fugas** entre `train`/`val`/`test` por `leaf_id`, `MD5` y `dHash`), cubriendo **33 cultivos** y **93 clases**.
  - **PlantVillage** (`lab` — 54,305 imágenes, 38 clases, `CC BY-SA 3.0`)
  - **PlantWild v1** (`wild` — 18,542 imágenes, 89 clases, `CC BY-NC-ND 4.0`, *no comercial*)
  - **PlantDoc** (`wild` — 2,576 imágenes, 28 clases, `CC BY 4.0`)
- **Arquitecturas disponibles (7 modelos)**: `custom_cnn` (**red residual construida desde 0** en [custom_cnn.py](entrenamiento/src/custom_cnn.py)), `mobilenet_v3_large`, `efficientnet_b0`, `efficientnet_v2_s`, `resnet50`, `convnext_tiny` y `swin_t`.
- **Entrenamiento**: *transfer learning* (`IMAGENET1K_V1`) en 2 fases (`head` 2 épocas lr `1e-3`, `full` 10 épocas lr `1e-4` con `AdamW`, `OneCycleLR`, **`FocalLoss`** + **`Mixup`** + **`RandAugment`/`RandomErasing`** y `WeightedRandomSampler` **`70 %` campo / `30 %` laboratorio** por defecto) o entrenamiento completo desde época 1 para `custom_cnn`, seleccionado por **Macro-F1 en validación de campo** (con opción `--tta`).
- **Comparativa automatizada**: `entrenamiento/src/benchmark_models.py` compara arquitecturas y semillas generando `runs/benchmark_summary.csv` (Macro-F1 campo/lab, cobertura, tamaño ONNX y latencia CPU).
- **Calibración**: ajuste de temperatura (`fit_temperature`) y umbral de abstención (`pick_threshold`, objetivo `0.95` de exactitud).
- **Resultados de la corrida base (`efficientnet_b0`, 93 clases, 12 épocas, 1 semilla)**:

| Conjunto de prueba | Imágenes | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| Laboratorio (PlantVillage) | 10,706 | 98.6 % | 0.956 |
| **Campo total** (PlantWild + PlantDoc) | 3,874 | 66.5 % | **0.603** |
| ↳ PlantWild | 3,642 | 66.6 % | 0.599 |
| ↳ PlantDoc (muestra pequeña) | 232 | 65.5 % | 0.414 |

*(Con umbral de abstención `0.90`, responde automáticamente en ~28 % de las fotos de campo con 94.6 % de exactitud en las aceptadas.)*

## Guía rápida de uso

### 1. EDA y metadatos (`uv`)
```powershell
uv sync
uv run python -m ipykernel install --user --name cultivos-uv --display-name "Python (Cultivos uv)"
uv run python scripts/build_metadata.py
```

### 2. Entrenar y exportar a ONNX ([detalle en `entrenamiento/README.md`](entrenamiento/README.md))
```powershell
cd entrenamiento
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python src\download_datasets.py
python src\clean_manifest.py
# Entrenar un modelo (ej. efficientnet_b0, custom_cnn, convnext_tiny, etc.)
python src\train.py --datasets-dir datasets --arch efficientnet_b0 --batch 32 --head-epochs 2 --epochs 10 --samples-per-epoch 20000 --wild-frac 0.5 --min-train 0 --min-field-test 0 --crops
python src\export_onnx.py --run runs\<carpeta_del_mejor_run>

# O comparar varias arquitecturas y exportar todas automáticamente:
python src\benchmark_models.py --archs custom_cnn mobilenet_v3_large efficientnet_b0 resnet50 convnext_tiny --seeds 42 --crops corn tomato --smoke --workers 0 --no-pretrained
```

### 3. Levantar la API ONNX y conectarla al Backend ([detalle en `docs/API_INFERENCIA.md`](docs/API_INFERENCIA.md))

Copia `model.onnx` y `model_meta.json` dentro de `api/models/` y arranca el servicio:

```powershell
cd api
uv venv --python 3.12 --cache-dir .uv-cache
uv pip install --python .\.venv\Scripts\python.exe --cache-dir .uv-cache -r requirements.txt
.\.venv\Scripts\uvicorn.exe app:app --host 127.0.0.1 --port 8002
```

En `Vision-Artificial-Plants-Frontandbackend/backend/.env.local` configura:
```env
ML_API_URL=http://127.0.0.1:8002
```

### 4. Pruebas de la API
```powershell
cd api
uv pip install --python .\.venv\Scripts\python.exe --cache-dir .uv-cache -r requirements-test.txt
.\.venv\Scripts\python.exe -m pytest -q
```
