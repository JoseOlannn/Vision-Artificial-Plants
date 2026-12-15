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

## 3. Arquitecturas soportadas (`train.py`)

Definidas en `build_model` ([entrenamiento/src/train.py](../entrenamiento/src/train.py)) con pesos preentrenados `IMAGENET1K_V1` y nueva capa lineal de salida de `93` clases:

| Arquitectura (`--arch`) | Capa de clasificación reemplazada |
| --- | --- |
| `efficientnet_b0` (predeterminada) | `model.classifier[1]` |
| `mobilenet_v3_large` | `model.classifier[3]` |
| `resnet50` | `model.fc` |

## 4. Transformaciones y muestreo balanceado

- **Entrenamiento (`make_tf(..., train=True)`)**:
  - `RandomResizedCrop(224, scale=(0.45, 1.0))`
  - `RandomHorizontalFlip()`, `RandomVerticalFlip(0.2)`
  - `ColorJitter(0.35, 0.35, 0.3, 0.05)`
  - `RandomApply([GaussianBlur(5, (0.1, 1.5))], p=0.2)`
  - `ToTensor()` + normalización ImageNet (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).
- **Validación / Prueba (`make_tf(..., train=False)`)**:
  - `Resize(int(size * 1.14))` (ej. `255` para `size=224`) → `CenterCrop(224)` → `ToTensor()` + normalización ImageNet.
- **Sampler (`build_sampler`)**: `WeightedRandomSampler` con suavizado por clase `1 / sqrt(n)` y mezcla de dominios controlada por `--wild-frac` (default `0.5`, es decir 50 % muestras de campo y 50 % de laboratorio por época).

## 5. Entrenamiento en dos fases y calibración

1. **Fase 1 (`head`)**: backbone congelado, solo se entrena la cabeza clasificadora (`--head-epochs 2`, `AdamW` con `lr = 1e-3`, `weight_decay = 1e-4`, `OneCycleLR`).
2. **Fase 2 (`full`)**: ajuste fino de todo el modelo (`--epochs 10`, `lr = 1e-4`, `OneCycleLR`, `CrossEntropyLoss(label_smoothing=0.1)`, precisión mixta `torch.amp.GradScaler`, parada temprana con `--patience 4`).
3. **Selección de checkpoint**: guarda `best.pt` según **mejor `Macro-F1` en validación de campo** (`val[domain == "wild"]`). El conjunto `test` nunca interviene en selección ni calibración.
4. **Calibración post-entrenamiento (sobre validación)**:
   - **Temperatura (`fit_temperature`)**: busca `T` en `[0.50, 4.00]` (paso `0.05`) minimizando NLL (`cross_entropy(logits / T, y)`).
   - **Umbral de abstención (`pick_threshold`)**: busca el umbral mínimo en `[0.30, 0.99]` con al menos 20 predicciones aceptadas donde la exactitud alcance `--target-acc` (default `0.95`; respaldo `0.90`).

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
| `--arch` | `efficientnet_b0` | `efficientnet_b0`, `mobilenet_v3_large`, `resnet50` |
| `--crops` | `corn tomato` | Cultivos a incluir (pasar `--crops` sin valores para usar los 33 cultivos) |
| `--min-train` / `--min-field-test` | `50` / `10` | Mínimos por clase (usar `0` y `0` para conservar las 93 clases) |
| `--samples-per-epoch` / `--wild-frac` | `20000` / `0.5` | Muestras por época y proporción de dominio campo |
| `--head-epochs` / `--epochs` | `2` / `10` | Épocas por fase |
| `--target-acc` / `--workers` / `--seed` | `0.95` / `6` / `42` | Exactitud objetivo para umbral, workers de DataLoader (`0` si falla en Windows) y semilla |

Cada corrida crea `runs/<arch>_<YYYYMMDD_HHMMSS>/` con:
- `best.pt` — checkpoint PyTorch (`state`, `labels`, `arch`, `img_size`).
- `history.json` — pérdida de entrenamiento, `val_macro_f1` y duración por época.
- `metrics.json` — temperatura, umbral y métricas por dominio (`lab`, `field`, `PlantWild`, `PlantDoc`).
- `test_field_per_class.csv` y `test_field_confusion.csv` — detalle por clase y matriz de confusión en campo.

## 8. Exportación a ONNX (`export_onnx.py`)

[entrenamiento/src/export_onnx.py](../entrenamiento/src/export_onnx.py) exporta `best.pt` a `model.onnx` (`opset_version=17`, eje dinámico `batch`, entradas `"image"` y salidas `"logits"`), verifica con `onnxruntime` que la diferencia máxima frente a PyTorch sea `< 1e-3`, y escribe `model_meta.json`:

```json
{
  "labels": ["apple__apple_scab", "..."],
  "img_size": 224,
  "mean": [0.485, 0.456, 0.406],
  "std": [0.229, 0.224, 0.225],
  "resize": 255,
  "temperature": 1.15,
  "threshold": 0.90
}
```
