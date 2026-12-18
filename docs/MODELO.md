# Arquitectura y Pipeline del Modelo de Machine Learning

Documentación técnica del clasificador visual de cultivos y enfermedades foliares (**93 clases** unificadas `<cultivo>__<condicion>` en **33 cultivos**), basado en **PyTorch + torchvision** y exportado a **ONNX**.

## 1. Datasets y dominios

El pipeline combina imágenes de laboratorio y de campo real para reducir la brecha de dominio (*domain gap*):

| Dataset | Dominio | Imágenes | Clases | Fuente | Licencia |
| --- | --- | --- | --- | --- | --- |
| **PlantVillage** | `lab` (fondo uniforme) | 54,305 | 38 | Hugging Face `mohanty/PlantVillage` | `CC BY-SA 3.0` |
| **PlantWild v1** | `wild` (campo real) | 18,542 | 89 | Hugging Face `uqtwei2/PlantWild` | `CC BY-NC-ND 4.0` (no comercial) |
| **PlantDoc** | `wild` (campo real) | 2,576 | 28 | GitHub `pratikkayal/PlantDoc-Dataset` | `CC BY 4.0` |

> **Nota legal:** `PlantWild v1` es **no comercial** (`CC BY-NC-ND 4.0`). Verifica los términos de cada dataset antes de publicar o usar comercialmente derivados.

## 2. Limpieza determinista y cero fugas (`clean_manifest.py`)

Implementado en [entrenamiento/src/clean_manifest.py](../entrenamiento/src/clean_manifest.py) sobre `outputs/metadata_master.csv`:

1. **Partición de validación para PlantVillage**: separa el **10 % de las hojas físicas** (`leaf_id`, o `image_id` si no aplica) dentro de `train` usando semilla determinista (`seed = 42`).
2. **Exclusiones de calidad**:
   - `corrupt`: archivos dañados o ilegibles.
   - `tiny_lt64px`: imágenes con lado menor a `64 px`.
   - `unassigned_split`: muestras sin partición oficial asignada.
   - `cross_split_leak_leaf_id`: hojas físicas de PlantVillage presentes en `test` que aparezcan en `train` o `val`.
3. **Deduplicación global (`MD5` y `dHash`)** con prioridad **`test > val > train`**: elimina duplicados exactos (`duplicate_md5`, `cross_split_leak_md5`) y perceptuales (`duplicate_dhash`, `cross_split_leak_dhash`).
4. **Aserciones automáticas de cero fuga**: verifica intersección vacía entre `train`, `val` y `test` por `md5`, `dhash` y `leaf_id`.
5. **Resultado verificado**: **75,419 imágenes indexadas → 74,502 conservadas, 0 fugas, 93 clases, 33 cultivos**.

## 3. Arquitecturas soportadas (`train.py` y `custom_cnn.py`)

Definidas en `build_model` ([entrenamiento/src/train.py](../entrenamiento/src/train.py)): incluye **1 red neuronal construida desde 0** (`CustomLeafCNN` en [entrenamiento/src/custom_cnn.py](../entrenamiento/src/custom_cnn.py)) y **6 modelos de *transfer learning*** (`IMAGENET1K_V1`):

| Arquitectura (`--arch`) | Origen | Detalle de estructura / cabeza |
| --- | --- | --- |
| `custom_cnn` | **Desde cero** (`CustomLeafCNN`) | 4 bloques residuales (`3→32→64→128→256`, `BatchNorm2d`, `SiLU`, `MaxPool2d`) + `AdaptiveAvgPool2d` + `Dropout(0.3)` + `Linear(256, n)`. Entrena todas las capas desde la época 1. |
| `mobilenet_v3_large` | Preentrenado (`torchvision`) | Ligero y muy rápido en CPU (`model.classifier[3]`) |
| `efficientnet_b0` *(default)* | Preentrenado (`torchvision`) | Balance precisión/tamaño (`model.classifier[1]`) |
| `efficientnet_v2_s` | Preentrenado (`torchvision`) | Mayor capacidad y velocidad de convergencia que B0 (`model.classifier[1]`) |
| `resnet50` | Preentrenado (`torchvision`) | Baseline clásico de mayor capacidad (`model.fc`) |
| `convnext_tiny` | Preentrenado (`torchvision`) | CNN moderna con mejor generalización a campo real (`model.classifier[2]`) |
| `swin_t` | Preentrenado (`torchvision`) | Vision Transformer jerárquico (`model.head`) para capturar contexto global hoja/fondo |

## 4. Transformaciones, aumentos fuertes y muestreo balanceado

- **Entrenamiento (`make_tf(..., train=True, strong_aug=True)`)**:
  - `RandomResizedCrop(size, scale=(0.45, 1.0))`
  - `RandomHorizontalFlip()`, `RandomVerticalFlip(0.2)`
  - `ColorJitter(0.35, 0.35, 0.3, 0.05)`
  - `RandAugment(num_ops=2, magnitude=7)` *(se desactiva con `--no-strong-aug`)*
  - `RandomApply([GaussianBlur(5, (0.1, 1.5))], p=0.2)`
  - `ToTensor()` + normalización ImageNet (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`)
  - `RandomErasing(p=0.25, scale=(0.02, 0.15))` *(simula oclusiones en campo real; se desactiva con `--no-strong-aug`)*.
- **Validación / Prueba (`make_tf(..., train=False)`)**:
  - `Resize(int(size * 1.14))` (ej. `255` para `size=224`) → `CenterCrop(size)` → `ToTensor()` + normalización ImageNet.
- **Sampler (`build_sampler`)**: `WeightedRandomSampler` con suavizado por clase `1 / sqrt(n)` y mezcla de dominios controlada por `--wild-frac` (default **`0.7`**, priorizando 70 % muestras de campo real y 30 % de laboratorio por época).

## 5. Entrenamiento, función de pérdida (`FocalLoss` + `Mixup`), TTA y calibración

1. **Fase 1 (`head`)**: backbone congelado, solo se entrena la cabeza clasificadora (`--head-epochs 2`, `AdamW` con `lr = 1e-3`, `weight_decay = 1e-4`, `OneCycleLR`). *(En `custom_cnn` entrena toda la red desde la época 1).*
2. **Fase 2 (`full`)**: ajuste fino de todo el modelo (`--epochs 10`, `lr = 1e-4`, `OneCycleLR`, precisión mixta `torch.amp.GradScaler`, parada temprana con `--patience 4`).
3. **Función de pérdida y regularización**:
   - **`FocalLoss`** (`--loss focal`, default; `--focal-gamma 2.0`, `label_smoothing=0.1`) o `CrossEntropyLoss` (`--loss ce`), con pesos por clase opcionales `1/sqrt(n)` (`--class-weights`).
   - **`Mixup`** (`--mixup-alpha 0.2`, probabilidad `0.5` por lote) para reducir sobreajuste a fondos uniformes.
4. **Selección y TTA (`--tta`)**: guarda `best.pt` según **mejor `Macro-F1` en validación de campo** (`val[domain == "wild"]`), promediando opcionalmente logits de imagen original + flip horizontal en evaluación (`--tta`). El conjunto `test` nunca interviene en selección ni calibración.
5. **Calibración post-entrenamiento (sobre validación)**:
   - **Temperatura (`fit_temperature`)**: busca `T` en `[0.50, 4.00]` (paso `0.05`) minimizando NLL (`cross_entropy(logits / T, y)`).
   - **Umbral de abstención (`pick_threshold`)**: busca el umbral mínimo en `[0.30, 0.99]` con al menos 20 predicciones aceptadas donde la exactitud alcance `--target-acc` (default **`0.90`**; respaldo `0.90`).

## 6. Métricas de la corrida base (`efficientnet_b0`, 93 clases, 12 épocas, 1 semilla)

| Conjunto de prueba | Imágenes | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| Laboratorio (PlantVillage) | 10,706 | 98.6 % | 0.956 |
| **Campo total** (PlantWild + PlantDoc) | 3,874 | 66.5 % | **0.603** |
| ↳ PlantWild | 3,642 | 66.6 % | 0.599 |
| ↳ PlantDoc (muestra pequeña) | 232 | 65.5 % | 0.414 |

- Con el umbral de abstención calibrado (`0.90`), el modelo responde automáticamente en **~28 %** de las fotos de campo con **94.6 % de exactitud** sobre las aceptadas (el resto se marca como `needs_review` para revisión agronómica).

## 7. Parámetros principales de `train.py` y artefactos generados

| Argumento | Default | Descripción |
| --- | --- | --- |
| `--datasets-dir` | *(requerido)* | Carpeta raíz con `PlantVillage`, `PlantWild` y `PlantDoc` |
| `--arch` | `efficientnet_b0` | `custom_cnn`, `mobilenet_v3_large`, `efficientnet_b0`, `efficientnet_v2_s`, `resnet50`, `convnext_tiny`, `swin_t` |
| `--crops` | `corn tomato` | Cultivos a incluir (pasar `--crops` sin valores para usar los 33 cultivos) |
| `--min-train` / `--min-field-test` | `50` / `10` | Mínimos por clase (usar `0` y `0` para conservar las 93 clases) |
| `--samples-per-epoch` / `--wild-frac` | `20000` / `0.7` | Muestras por época y proporción de dominio campo |
| `--head-epochs` / `--epochs` | `2` / `10` | Épocas por fase |
| `--loss` / `--focal-gamma` / `--mixup-alpha` | `focal` / `2.0` / `0.2` | Pérdida (`focal` o `ce`), gamma focal y fuerza de Mixup (`0` desactiva) |
| `--class-weights` / `--no-strong-aug` / `--tta` | `false` | Pesos `1/sqrt(n)` en pérdida, desactivar `RandAugment`+`RandomErasing` y TTA en eval |
| `--target-acc` / `--workers` / `--seed` | `0.90` / `6` / `42` | Exactitud objetivo para umbral, workers de DataLoader (`0` si falla en Windows) y semilla |

Cada corrida crea `runs/<arch>_<YYYYMMDD_HHMMSS>/` con:
- `best.pt` — checkpoint PyTorch (`state`, `labels`, `arch`, `img_size`).
- `history.json` — pérdida de entrenamiento, `val_macro_f1` y duración por época.
- `metrics.json` — temperatura, umbral y métricas por dominio (`lab`, `field`, `PlantWild`, `PlantDoc`).
- `test_field_per_class.csv` y `test_field_confusion.csv` — detalle por clase y matriz de confusión en campo.

## 8. Exportación a ONNX (`export_onnx.py`) y Comparativa (`benchmark_models.py`)

[entrenamiento/src/export_onnx.py](../entrenamiento/src/export_onnx.py) exporta `best.pt` a `model.onnx` (`opset_version=17`, eje dinámico `batch`, entradas `"image"` y salidas `"logits"`), verifica con `onnxruntime` que la diferencia máxima frente a PyTorch sea `< 1e-3`, mide latencia P50/P95 en CPU y escribe `model_meta.json`:

```json
{
  "labels": ["apple__apple_scab", "..."],
  "img_size": 224,
  "mean": [0.485, 0.456, 0.406],
  "std": [0.229, 0.224, 0.225],
  "resize": 255,
  "temperature": 1.15,
  "threshold": 0.90,
  "model_run": "efficientnet_b0_...",
  "arch": "efficientnet_b0",
  "onnx_size_mb": 16.4,
  "cpu_latency_ms_p50": 18.2,
  "cpu_latency_ms_p95": 24.5
}
```

### Comparativa reproducible entre arquitecturas (`benchmark_models.py`)

[entrenamiento/src/benchmark_models.py](../entrenamiento/src/benchmark_models.py) entrena y exporta a ONNX múltiples arquitecturas y semillas bajo el mismo protocolo, generando `runs/benchmark_summary.csv` y `runs/benchmark_summary.json`:

```powershell
# Prueba rápida en CPU (aprendizaje / verificación)
.\.venv\Scripts\python.exe src\benchmark_models.py --archs custom_cnn mobilenet_v3_large --crops corn tomato --smoke --workers 0 --no-pretrained

# Comparativa completa en GPU (93 clases, 5 modelos x 3 semillas)
.\.venv\Scripts\python.exe src\benchmark_models.py --archs custom_cnn mobilenet_v3_large efficientnet_b0 resnet50 convnext_tiny --seeds 42 123 777 --crops --min-train 0 --min-field-test 0
```

### Pruebas unitarias (`entrenamiento/tests/test_models.py`)

Verifica el *forward* `(2, 3, 224, 224) -> (2, 93)` de las 5 arquitecturas, 1 paso real de entrenamiento (*backpropagation*) de `CustomLeafCNN` y la equivalencia PyTorch vs. ONNX (`< 1e-3`):

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_models.py
```
