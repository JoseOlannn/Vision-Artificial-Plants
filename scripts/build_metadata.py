"""
Construcción del catálogo maestro de metadatos para los datasets de Cultivos:
- PlantVillage (laboratorio limpio, splits oficiales + leaf_id)
- PlantWild v1 (campo real, splits oficiales trainval.txt)
- PlantDoc (campo real, train/test)

Extrae por cada imagen (multihilo, 100% pandas/numpy/PIL):
  identidad, dominio (lab/wild), taxonomía armonizada, leaf_id,
  resolución, modo de color, tamaño, brillo, contraste, desenfoque (Laplaciano),
  MD5 exacto y dHash perceptual (64-bit) para detectar duplicados y fuga de datos.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
_default_datasets = (
    REPO_ROOT / "entrenamiento" / "datasets"
    if (REPO_ROOT / "entrenamiento" / "datasets").exists()
    else REPO_ROOT / "datasets"
)
DATASETS_DIR = Path(os.environ.get("CULTIVOS_DATASETS_DIR", _default_datasets))
OUTPUTS_DIR = Path(os.environ.get("OUTPUTS_DIR", REPO_ROOT / "outputs"))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".jfif"}

# =============================================================================
# 1. Armonización explícita de taxonomía (raw_class -> (crop, condition, is_healthy))
# =============================================================================

PLANTVILLAGE_MAP: Dict[str, Tuple[str, str, bool]] = {
    "Apple___Apple_scab": ("apple", "scab", False),
    "Apple___Black_rot": ("apple", "black_rot", False),
    "Apple___Cedar_apple_rust": ("apple", "rust", False),
    "Apple___healthy": ("apple", "healthy", True),
    "Blueberry___healthy": ("blueberry", "healthy", True),
    "Cherry_(including_sour)___healthy": ("cherry", "healthy", True),
    "Cherry_(including_sour)___Powdery_mildew": ("cherry", "powdery_mildew", False),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": ("corn", "gray_leaf_spot", False),
    "Corn_(maize)___Common_rust_": ("corn", "rust", False),
    "Corn_(maize)___healthy": ("corn", "healthy", True),
    "Corn_(maize)___Northern_Leaf_Blight": ("corn", "northern_leaf_blight", False),
    "Grape___Black_rot": ("grape", "black_rot", False),
    "Grape___Esca_(Black_Measles)": ("grape", "esca_black_measles", False),
    "Grape___healthy": ("grape", "healthy", True),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": ("grape", "leaf_spot_blight", False),
    "Orange___Haunglongbing_(Citrus_greening)": ("citrus", "greening_hlb", False),
    "Peach___Bacterial_spot": ("peach", "bacterial_spot", False),
    "Peach___healthy": ("peach", "healthy", True),
    "Pepper,_bell___Bacterial_spot": ("bell_pepper", "bacterial_leaf_spot", False),
    "Pepper,_bell___healthy": ("bell_pepper", "healthy", True),
    "Potato___Early_blight": ("potato", "early_blight", False),
    "Potato___healthy": ("potato", "healthy", True),
    "Potato___Late_blight": ("potato", "late_blight", False),
    "Raspberry___healthy": ("raspberry", "healthy", True),
    "Soybean___healthy": ("soybean", "healthy", True),
    "Squash___Powdery_mildew": ("squash", "powdery_mildew", False),
    "Strawberry___healthy": ("strawberry", "healthy", True),
    "Strawberry___Leaf_scorch": ("strawberry", "leaf_scorch", False),
    "Tomato___Bacterial_spot": ("tomato", "bacterial_spot", False),
    "Tomato___Early_blight": ("tomato", "early_blight", False),
    "Tomato___healthy": ("tomato", "healthy", True),
    "Tomato___Late_blight": ("tomato", "late_blight", False),
    "Tomato___Leaf_Mold": ("tomato", "leaf_mold", False),
    "Tomato___Septoria_leaf_spot": ("tomato", "septoria_leaf_spot", False),
    "Tomato___Spider_mites Two-spotted_spider_mite": ("tomato", "spider_mites", False),
    "Tomato___Target_Spot": ("tomato", "target_spot", False),
    "Tomato___Tomato_mosaic_virus": ("tomato", "mosaic_virus", False),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ("tomato", "yellow_leaf_curl_virus", False),
}

PLANTDOC_MAP: Dict[str, Tuple[str, str, bool]] = {
    "Apple leaf": ("apple", "healthy", True),
    "Apple rust leaf": ("apple", "rust", False),
    "Apple Scab Leaf": ("apple", "scab", False),
    "Bell_pepper leaf": ("bell_pepper", "healthy", True),
    "Bell_pepper leaf spot": ("bell_pepper", "bacterial_leaf_spot", False),
    "Blueberry leaf": ("blueberry", "healthy", True),
    "Cherry leaf": ("cherry", "healthy", True),
    "Corn Gray leaf spot": ("corn", "gray_leaf_spot", False),
    "Corn leaf blight": ("corn", "northern_leaf_blight", False),
    "Corn rust leaf": ("corn", "rust", False),
    "grape leaf": ("grape", "healthy", True),
    "grape leaf black rot": ("grape", "black_rot", False),
    "Peach leaf": ("peach", "healthy", True),
    "Potato leaf early blight": ("potato", "early_blight", False),
    "Potato leaf late blight": ("potato", "late_blight", False),
    "Raspberry leaf": ("raspberry", "healthy", True),
    "Soyabean leaf": ("soybean", "healthy", True),
    "Squash Powdery mildew leaf": ("squash", "powdery_mildew", False),
    "Strawberry leaf": ("strawberry", "healthy", True),
    "Tomato Early blight leaf": ("tomato", "early_blight", False),
    "Tomato leaf": ("tomato", "healthy", True),
    "Tomato leaf bacterial spot": ("tomato", "bacterial_spot", False),
    "Tomato leaf late blight": ("tomato", "late_blight", False),
    "Tomato leaf mosaic virus": ("tomato", "mosaic_virus", False),
    "Tomato leaf yellow virus": ("tomato", "yellow_leaf_curl_virus", False),
    "Tomato mold leaf": ("tomato", "leaf_mold", False),
    "Tomato Septoria leaf spot": ("tomato", "septoria_leaf_spot", False),
    "Tomato two spotted spider mites leaf": ("tomato", "spider_mites", False),
}

PLANTWILD_OVERRIDES: Dict[str, Tuple[str, str, bool]] = {
    "apple black rot": ("apple", "black_rot", False),
    "apple leaf": ("apple", "healthy", True),
    "apple mosaic virus": ("apple", "mosaic_virus", False),
    "apple rust": ("apple", "rust", False),
    "apple scab": ("apple", "scab", False),
    "bell pepper leaf": ("bell_pepper", "healthy", True),
    "bell pepper leaf spot": ("bell_pepper", "bacterial_leaf_spot", False),
    "citrus canker": ("citrus", "canker", False),
    "citrus greening disease": ("citrus", "greening_hlb", False),
    "corn gray leaf spot": ("corn", "gray_leaf_spot", False),
    "corn leaf": ("corn", "healthy", True),
    "corn northern leaf blight": ("corn", "northern_leaf_blight", False),
    "corn rust": ("corn", "rust", False),
    "corn smut": ("corn", "smut", False),
    "grape black rot": ("grape", "black_rot", False),
    "grape downy mildew": ("grape", "downy_mildew", False),
    "grape leaf": ("grape", "healthy", True),
    "grape leaf spot": ("grape", "leaf_spot_blight", False),
    "grapevine leafroll disease": ("grape", "leafroll_disease", False),
    "potato early blight": ("potato", "early_blight", False),
    "potato late blight": ("potato", "late_blight", False),
    "potato leaf": ("potato", "healthy", True),
    "squash powdery mildew": ("squash", "powdery_mildew", False),
    "strawberry leaf scorch": ("strawberry", "leaf_scorch", False),
    "tomato bacterial leaf spot": ("tomato", "bacterial_spot", False),
    "tomato early blight": ("tomato", "early_blight", False),
    "tomato late blight": ("tomato", "late_blight", False),
    "tomato leaf": ("tomato", "healthy", True),
    "tomato leaf mold": ("tomato", "leaf_mold", False),
    "tomato mosaic virus": ("tomato", "mosaic_virus", False),
    "tomato septoria leaf spot": ("tomato", "septoria_leaf_spot", False),
    "tomato yellow leaf curl virus": ("tomato", "yellow_leaf_curl_virus", False),
}


def harmonize_class(dataset: str, raw_class: str) -> Tuple[str, str, bool, str]:
    """Devuelve (crop, condition, is_healthy, unified_label)."""
    if dataset == "PlantVillage":
        crop, cond, healthy = PLANTVILLAGE_MAP[raw_class]
    elif dataset == "PlantDoc":
        crop, cond, healthy = PLANTDOC_MAP[raw_class]
    elif dataset == "PlantWild":
        key = raw_class.strip().lower()
        if key in PLANTWILD_OVERRIDES:
            crop, cond, healthy = PLANTWILD_OVERRIDES[key]
        else:
            tokens = key.split()
            if len(tokens) == 2 and tokens[1] == "leaf":
                crop, cond, healthy = tokens[0], "healthy", True
            else:
                crop = tokens[0]
                cond = "_".join(tokens[1:])
                healthy = False
    else:
        slug = re.sub(r"[^a-z0-9]+", "_", raw_class.lower()).strip("_")
        crop, cond, healthy = "unknown", slug, "healthy" in slug
    return crop, cond, healthy, f"{crop}__{cond}"


# =============================================================================
# 2. Recolección de registros y metadatos oficiales de cada dataset
# =============================================================================


def _load_plantvillage_records() -> List[dict]:
    pv_root = DATASETS_DIR / "PlantVillage"
    color_root = pv_root / "raw" / "color"

    # Splits oficiales
    split_lookup: Dict[str, str] = {}
    for split_name, fname in [("train", "color_train.txt"), ("test", "color_test.txt")]:
        sp_file = pv_root / "splits" / fname
        if sp_file.exists():
            with open(sp_file, "r", encoding="utf-8") as f:
                for line in f:
                    rel = line.strip().replace("\\", "/")
                    if rel:
                        split_lookup[rel] = split_name

    # Mapa de hojas físicas (leaf_id) para auditoría de data leakage
    leaf_map_path = pv_root / "leaf_grouping" / "leaf-map.json"
    leaf_map: Dict[str, List[str]] = {}
    if leaf_map_path.exists():
        with open(leaf_map_path, "r", encoding="utf-8") as f:
            leaf_map = json.load(f)

    records: List[dict] = []
    for cls_dir in sorted(color_root.iterdir()):
        if not cls_dir.is_dir():
            continue
        raw_cls = cls_dir.name
        crop, cond, healthy, unified = harmonize_class("PlantVillage", raw_cls)
        for img_path in sorted(cls_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            pv_rel = f"raw/color/{raw_cls}/{img_path.name}"
            official_split = split_lookup.get(pv_rel, "unassigned")

            # Extraer leaf_id desde el nombre "<uuid>___<key>.JPG"
            leaf_id = ""
            if "___" in img_path.stem:
                key = img_path.stem.split("___", 1)[1].strip().lower()
                candidates = leaf_map.get(key, [])
                prefix = f"{raw_cls}:::"
                matched = [c for c in candidates if c.startswith(prefix)]
                if matched:
                    leaf_id = matched[0]
                elif candidates:
                    leaf_id = candidates[0]

            records.append(
                {
                    "dataset": "PlantVillage",
                    "domain": "lab",
                    "official_split": official_split,
                    "raw_class": raw_cls,
                    "crop": crop,
                    "condition": cond,
                    "is_healthy": healthy,
                    "unified_label": unified,
                    "leaf_id": leaf_id,
                    "abs_path": str(img_path),
                    "rel_path": str(img_path.relative_to(DATASETS_DIR)).replace("\\", "/"),
                }
            )
    return records


def _load_plantwild_records() -> List[dict]:
    pw_root = DATASETS_DIR / "PlantWild" / "plantwild"
    img_root = pw_root / "images"
    mode_map = {"0": "test", "1": "train", "2": "val"}

    split_lookup: Dict[str, str] = {}
    tv_file = pw_root / "trainval.txt"
    if tv_file.exists():
        with open(tv_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().rsplit("=", 2)
                if len(parts) == 3:
                    rel_img, _, mode = parts
                    split_lookup[rel_img.replace("\\", "/")] = mode_map.get(mode, "unassigned")

    records: List[dict] = []
    for cls_dir in sorted(img_root.iterdir()):
        if not cls_dir.is_dir():
            continue
        raw_cls = cls_dir.name
        crop, cond, healthy, unified = harmonize_class("PlantWild", raw_cls)
        for img_path in sorted(cls_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            pw_rel = f"{raw_cls}/{img_path.name}"
            official_split = split_lookup.get(pw_rel, "unassigned")
            records.append(
                {
                    "dataset": "PlantWild",
                    "domain": "wild",
                    "official_split": official_split,
                    "raw_class": raw_cls,
                    "crop": crop,
                    "condition": cond,
                    "is_healthy": healthy,
                    "unified_label": unified,
                    "leaf_id": "",
                    "abs_path": str(img_path),
                    "rel_path": str(img_path.relative_to(DATASETS_DIR)).replace("\\", "/"),
                }
            )
    return records


def _load_plantdoc_records() -> List[dict]:
    pd_root = DATASETS_DIR / "PlantDoc"
    records: List[dict] = []
    for split_name in ("train", "test"):
        split_dir = pd_root / split_name
        if not split_dir.exists():
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            raw_cls = cls_dir.name
            crop, cond, healthy, unified = harmonize_class("PlantDoc", raw_cls)
            for img_path in sorted(cls_dir.iterdir()):
                if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                    continue
                records.append(
                    {
                        "dataset": "PlantDoc",
                        "domain": "wild",
                        "official_split": split_name,
                        "raw_class": raw_cls,
                        "crop": crop,
                        "condition": cond,
                        "is_healthy": healthy,
                        "unified_label": unified,
                        "leaf_id": "",
                        "abs_path": str(img_path),
                        "rel_path": str(img_path.relative_to(DATASETS_DIR)).replace("\\", "/"),
                    }
                )
    return records


# =============================================================================
# 3. Extracción de métricas de imagen + MD5 + dHash perceptual (pure PIL+NumPy)
# =============================================================================


def _compute_dhash_hex(gray_9x8: np.ndarray) -> str:
    """Calcula dHash perceptual de 64 bits (16 hex chars) sobre matriz 8x9."""
    diff = gray_9x8[:, 1:] > gray_9x8[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}"


def _laplacian_variance(gray: np.ndarray) -> float:
    """Varianza del operador Laplaciano 3x3 (proxy de nitidez/desenfoque)."""
    g = gray.astype(np.float32)
    lap = (
        g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
        - 4.0 * g[1:-1, 1:-1]
    )
    return float(lap.var())


def _inspect_image(rec: dict) -> dict:
    p = rec["abs_path"]
    out = dict(rec)
    out["filename"] = os.path.basename(p)
    out["has_copy_suffix"] = bool(re.search(r"\s-\s*copy", out["filename"], re.IGNORECASE))
    try:
        raw_bytes = Path(p).read_bytes()
        out["file_size_kb"] = round(len(raw_bytes) / 1024.0, 2)
        out["md5"] = hashlib.md5(raw_bytes).hexdigest()

        with Image.open(p) as im:
            w, h = im.size
            mode = im.mode
            rgb = im.convert("RGB")
            # Miniatura rápida para métricas visuales + blur
            thumb = rgb.resize((64, 64), Image.Resampling.BILINEAR)
            arr = np.asarray(thumb, dtype=np.float32)
            gray_64 = (
                0.299 * arr[:, :, 0]
                + 0.587 * arr[:, :, 1]
                + 0.114 * arr[:, :, 2]
            )
            # dHash sobre 9x8 en escala de grises
            dhash_arr = np.asarray(
                rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )

        out["width"] = int(w)
        out["height"] = int(h)
        out["aspect_ratio"] = round(w / max(h, 1), 3)
        out["color_mode"] = mode
        out["is_rgb"] = mode == "RGB"
        out["is_corrupt"] = False
        out["mean_r"] = round(float(arr[:, :, 0].mean()), 2)
        out["mean_g"] = round(float(arr[:, :, 1].mean()), 2)
        out["mean_b"] = round(float(arr[:, :, 2].mean()), 2)
        out["brightness"] = round(float(gray_64.mean()), 2)
        out["contrast"] = round(float(gray_64.std()), 2)
        out["blur_score"] = round(_laplacian_variance(gray_64), 2)
        out["dhash"] = _compute_dhash_hex(dhash_arr)
    except Exception:
        out["file_size_kb"] = 0.0
        out["md5"] = ""
        out["width"] = 0
        out["height"] = 0
        out["aspect_ratio"] = 0.0
        out["color_mode"] = "ERROR"
        out["is_rgb"] = False
        out["is_corrupt"] = True
        out["mean_r"] = np.nan
        out["mean_g"] = np.nan
        out["mean_b"] = np.nan
        out["brightness"] = np.nan
        out["contrast"] = np.nan
        out["blur_score"] = np.nan
        out["dhash"] = ""
    return out


# =============================================================================
# 4. Pipeline principal de construcción y guardado de caché
# =============================================================================


def build_master_metadata(
    force_rebuild: bool = False,
    max_workers: int = 16,
    output_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Construye (o carga desde caché) outputs/metadata_master.csv."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = output_csv or (OUTPUTS_DIR / "metadata_master.csv")

    if csv_path.exists() and not force_rebuild:
        print(f"[CACHE] Cargando metadatos existentes: {csv_path}")
        return pd.read_csv(csv_path, keep_default_na=False)

    t0 = time.time()
    print("[1/3] Indexando archivos y splits oficiales...", flush=True)
    records = (
        _load_plantvillage_records()
        + _load_plantwild_records()
        + _load_plantdoc_records()
    )
    print(f"      Total indexado: {len(records):,} imágenes", flush=True)

    print(f"[2/3] Extrayendo metadatos visuales, MD5 y dHash ({max_workers} hilos)...", flush=True)
    rows: List[dict] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for i, res in enumerate(ex.map(_inspect_image, records), start=1):
            rows.append(res)
            if i % 15000 == 0 or i == len(records):
                print(f"      Procesadas {i:,}/{len(records):,} ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)

    print("[3/3] Calculando banderas de cobertura, duplicados y calidad...", flush=True)
    # Cobertura por dominio (lab vs wild)
    domains_per_label = df.groupby("unified_label")["domain"].nunique()
    shared_labels = set(domains_per_label[domains_per_label >= 2].index)
    df["in_shared_classes"] = df["unified_label"].isin(shared_labels)

    # Banderas de tamaño mínimo y duplicados
    df["is_tiny"] = (df["width"] < 64) | (df["height"] < 64)
    df["md5_count"] = df.groupby("md5")["md5"].transform("count")
    df["dhash_count"] = df.groupby("dhash")["dhash"].transform("count")
    df["is_exact_dup"] = (df["md5"] != "") & (df["md5_count"] > 1)
    df["is_near_dup"] = (df["dhash"] != "") & (df["dhash_count"] > 1)

    # ID único estable
    df.insert(0, "image_id", [f"IMG_{i:06d}" for i in range(1, len(df) + 1)])

    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"[OK] Catálogo maestro guardado en {csv_path} ({len(df):,} filas en {time.time()-t0:.1f}s)")
    return df


if __name__ == "__main__":
    build_master_metadata(force_rebuild=True)
