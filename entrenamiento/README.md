# Entrenamiento del clasificador de plantas (laboratorio → campo)

Pipeline para entrenar y evaluar un clasificador de imágenes de hojas (cultivo + condición, 93 clases) con **transfer learning** en PyTorch. Parte del proyecto *Sistema Inteligente de Identificación de Cultivos, Detección de Plagas y Recomendación Agronómica*.

Usa el catálogo y la limpieza del EDA (`scripts/build_metadata.py` y la Sección 8 de `notebooks/eda_datasets_cultivos.ipynb` del repositorio) y añade descarga de datos, entrenamiento, evaluación por dominio y exportación a ONNX.

## Resultado de la primera corrida (EfficientNet-B0, 93 clases, 12 épocas, una sola semilla)

| Conjunto de prueba | Imágenes | Accuracy | Macro-F1 |
|---|---|---|---|
| Laboratorio | 10,706 | 98.6 % | 0.956 |
| **Campo** (PlantWild + PlantDoc) | 3,874 | 66.5 % | **0.603** |
| ↳ PlantWild | 3,642 | 66.6 % | 0.599 |
| ↳ PlantDoc (muestra pequeña) | 232 | 65.5 % | 0.414 |

- La métrica que importa para el proyecto es la de **campo**: hay una brecha grande entre fotos de laboratorio y fotos reales (*domain gap*).
- Con el umbral de abstención (0.90) el modelo responde solo en ~28 % de las fotos de campo, y acierta 94.6 % de las que responde.
- Es **una corrida con una semilla**: no basta para afirmar diferencias entre arquitecturas. Detalle en `runs/<corrida>/metrics.json`.

## Requisitos

| | Probado con |
|---|---|
| Sistema | Windows 11 (los comandos son de PowerShell) |
| Python | 3.14 (el repo pide ≥ 3.12) |
| GPU | NVIDIA RTX 5060 (8 GB). Las RTX serie 50 necesitan CUDA 12.8 o superior |
| PyTorch | 2.11.0 con CUDA 12.8 (`cu128`) |
| Espacio en disco | Los datasets bajan ~6 GB en zips (más lo extraído). Los zips se pueden borrar al terminar |

Sin GPU NVIDIA el script corre en CPU, pero es mucho más lento. Para otra GPU, cambia `cu128` por el índice que indique pytorch.org.

## Estructura

```
entrenamiento/                       (esta carpeta)
├─ src/
│  ├─ download_datasets.py           descarga y prepara los 3 datasets
│  ├─ build_metadata.py              catálogo maestro (copia de scripts/ con rutas configurables)
│  ├─ clean_manifest.py              limpieza determinista, 0 fugas entre particiones
│  ├─ train.py                       entrenamiento y evaluación
│  └─ export_onnx.py                 exporta el mejor modelo a ONNX
├─ notebooks/entrenamiento.ipynb     lanza train.py y guarda la evidencia
├─ requirements.txt
├─ datasets/        (se genera, NO se sube a Git)
├─ outputs/         (se genera, NO se sube a Git)
└─ runs/            (se genera, NO se sube a Git)
```

Todo se ejecuta **desde esta carpeta**: las rutas son relativas a ella.

## Paso a paso (PowerShell)

### 1. Entorno
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```
Comprueba la GPU:
```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
Debe imprimir `True`. Si PowerShell bloquea el script de activación: `Set-ExecutionPolicy -Scope Process Bypass`.

### 2. Descargar los datasets
```powershell
python src\download_datasets.py
```
Puedes bajar uno solo con `--only plantvillage`, `--only plantwild` o `--only plantdoc`. Si algo se corta, vuelve a correrlo: salta lo que ya terminó.

| Dataset | Dominio | Fuente | Tamaño aprox. | Licencia* |
|---|---|---|---|---|
| PlantVillage | laboratorio | Hugging Face `mohanty/PlantVillage` | 2.2 GB | CC BY-SA 3.0 |
| PlantWild v1 | campo | Hugging Face `uqtwei2/PlantWild` | 2.7 GB | CC BY-NC-ND 4.0 |
| PlantDoc | campo | GitHub `pratikkayal/PlantDoc-Dataset` | 1 GB | CC BY 4.0 |

\*Verifica las licencias en la ficha de cada dataset antes de cualquier uso comercial: PlantWild es **no comercial**.

Al terminar deben existir estas rutas (las que espera `build_metadata.py`):
```
datasets\PlantVillage\raw\color\<clase>\
datasets\PlantVillage\splits\color_train.txt, color_test.txt
datasets\PlantVillage\leaf_grouping\leaf-map.json
datasets\PlantWild\plantwild\images\<clase>\  y  trainval.txt
datasets\PlantDoc\train\<clase>\  y  test\<clase>\
```

### 3. Catálogo y limpieza (una sola vez, tarda varios minutos)
```powershell
python src\clean_manifest.py
```
Calcula MD5 y dHash de ~75 mil imágenes, quita duplicados y fugas entre train, val y test, y comprueba con aserciones que no queda ninguna. Genera `outputs\metadata_master.csv`, `outputs\dataset_clean_manifest.csv` y `outputs\class_mapping.json`.

Resultado esperado: **75,419 imágenes indexadas → 74,502 conservadas, 0 fugas, 93 clases, 33 cultivos.**

### 4. Entrenar
Con la notebook (recomendado, deja evidencia): abre `notebooks\entrenamiento.ipynb`, elige el kernel de `.venv`, edita solo la celda de configuración y corre las celdas en orden.

O por consola (mismos parámetros de la primera corrida, con las 93 clases):
```powershell
python src\train.py --datasets-dir datasets --arch efficientnet_b0 --batch 32 --head-epochs 2 --epochs 10 --samples-per-epoch 20000 --wild-frac 0.5 --min-train 0 --min-field-test 0 --crops
```
`--crops` sin valores y los mínimos en 0 desactivan el filtro de clases (usar todas). Arquitecturas disponibles: `efficientnet_b0`, `mobilenet_v3_large`, `resnet50` (con esta última, `--batch 16` si falta memoria). Prueba rápida para verificar que todo corre: añade `--epochs 1 --head-epochs 1 --samples-per-epoch 2000`.

La primera corrida tardó unos 11.5 minutos en una RTX 5060.

### 5. Resultados
Cada corrida crea `runs\<arquitectura>_<fecha>\` con:
`best.pt` (mejor modelo), `history.json`, `metrics.json`, `test_field_per_class.csv`, `test_field_confusion.csv`. La notebook además añade una fila a `runs\experimentos.csv` (bitácora) y guarda el log en `runs\logs\`.

### 6. Exportar a ONNX (para el backend)
```powershell
python src\export_onnx.py --run runs\<carpeta_del_mejor_run>
```
Verifica que ONNX y PyTorch den lo mismo y guarda `model.onnx` y `model_meta.json` (etiquetas, tamaño de entrada, normalización, temperatura y umbral).

## Cómo funciona el entrenamiento

- **Modelo:** arquitectura de `torchvision` con pesos preentrenados en ImageNet; se reemplaza la última capa por una de 93 salidas (`cultivo__condicion`).
- **Dos fases:** primero solo la cabeza con el backbone congelado (lr 1e-3), luego ajuste fino de todo el modelo (lr 1e-4, OneCycle, AdamW, *label smoothing* 0.1, precisión mixta).
- **Muestreo:** mezcla laboratorio y campo (`--wild-frac 0.5`) con pesos 1/√(n de la clase), para que el fondo uniforme de laboratorio no domine.
- **Selección:** se guarda la época con mejor macro-F1 en **validación de campo**. El test no interviene en ninguna decisión.
- **Calibración:** temperatura y umbral de abstención se ajustan en validación; el test reporta laboratorio, campo, PlantWild y PlantDoc por separado.
- **Métricas:** implementadas en NumPy (no hace falta scikit-learn).

## Problemas conocidos en Windows

- **`python` abre la Microsoft Store:** usa `py` para crear el entorno. Dentro del entorno activado, `python` ya funciona.
- **`git clone` de PlantDoc falla** (`invalid path ... ?`): algunos nombres traen `?`, inválido en NTFS. Por eso `download_datasets.py` lo baja como ZIP y renombra al extraer.
- **`hf` no se reconoce:** no hace falta; el script usa la librería `huggingface_hub`.
- **Smart App Control / App Control bloquea una DLL de scikit-learn:** por eso las métricas están en NumPy.
- **`CUDA out of memory`:** baja `--batch` a 16.
- **Windows da error de procesos al cargar datos:** usa `--workers 0`.
- **Aviso `Corrupt EXIF data` o `array is not writable`:** son avisos inofensivos.

## Decisiones del equipo pendientes

- Cuántas épocas y qué `--wild-frac` usar en las siguientes corridas.
- Comparar MobileNetV3 y ResNet50 con las mismas semillas y parámetros.
- Si el umbral de abstención (0.90) sirve para el producto.
- Cómo documentar que se usan las 93 clases frente al alcance de "hasta 5 enfermedades" del documento del proyecto.
