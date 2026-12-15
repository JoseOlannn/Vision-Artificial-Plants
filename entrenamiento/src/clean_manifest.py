"""Limpieza determinista (portada de la Sección 8 del notebook EDA).

Entrada : outputs/metadata_master.csv (lo genera build_metadata.py)
Salida  : outputs/dataset_clean_manifest.csv  y  outputs/class_mapping.json
Garantiza 0 fugas (leaf_id, MD5, dHash) entre train / val / test.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

import build_metadata as bm


def clean(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    m = df.copy()
    m["recommended_split"] = m["official_split"].copy()

    # 1) val seguro para PlantVillage: 10 % de las hojas físicas de train
    pv_train = (m["dataset"] == "PlantVillage") & (m["official_split"] == "train")
    pv_df = m[pv_train]
    groups = pv_df["leaf_id"].where(pv_df["leaf_id"] != "", pv_df["image_id"])
    rng = np.random.default_rng(seed)
    val_groups: set = set()
    for _, idx in pv_df.groupby("unified_label").groups.items():
        uniq = np.array(sorted(groups.loc[idx].unique()))
        n_val = max(1, int(round(len(uniq) * 0.10)))
        val_groups.update(rng.choice(uniq, size=n_val, replace=False).tolist())
    m.loc[pv_train & groups.reindex(m.index).isin(val_groups), "recommended_split"] = "val"

    # 2) exclusiones de calidad
    m["exclude_reason"] = ""
    m.loc[m["is_corrupt"], "exclude_reason"] = "corrupt"
    m.loc[(m["exclude_reason"] == "") & m["is_tiny"], "exclude_reason"] = "tiny_lt64px"
    m.loc[(m["exclude_reason"] == "") & (m["recommended_split"] == "unassigned"), "exclude_reason"] = "unassigned_split"

    test_leaves = set(m.loc[(m["dataset"] == "PlantVillage") & (m["recommended_split"] == "test")
                            & (m["leaf_id"] != ""), "leaf_id"])
    leak = ((m["exclude_reason"] == "") & (m["dataset"] == "PlantVillage")
            & (m["recommended_split"] != "test") & (m["leaf_id"].isin(test_leaves)))
    m.loc[leak, "exclude_reason"] = "cross_split_leak_leaf_id"

    # 3) deduplicación global con prioridad test > val > train
    prio = {"test": 0, "val": 1, "train": 2, "unassigned": 3}
    m["_p"] = m["recommended_split"].map(prio).fillna(3)
    m["_a"] = m["width"] * m["height"]
    order = m[m["exclude_reason"] == ""].sort_values(
        ["_p", "has_copy_suffix", "_a", "image_id"], ascending=[True, True, False, True]).index
    seen_md5, seen_dh = {}, {}
    for i in order:
        sp, h5, dh = m.at[i, "recommended_split"], m.at[i, "md5"], m.at[i, "dhash"]
        reason = ""
        if h5 and h5 in seen_md5:
            reason = "cross_split_leak_md5" if seen_md5[h5] != sp else "duplicate_md5"
        elif dh and dh in seen_dh:
            reason = "cross_split_leak_dhash" if seen_dh[dh] != sp else "duplicate_dhash"
        if reason:
            m.at[i, "exclude_reason"] = reason
        else:
            if h5: seen_md5[h5] = sp
            if dh: seen_dh[dh] = sp
    m["keep_for_training"] = m["exclude_reason"] == ""
    m = m.drop(columns=["_p", "_a"])

    # 4) aserciones de cero fuga
    c = m[m["keep_for_training"]]
    for col in ("md5", "dhash"):
        s = {k: set(c.loc[c["recommended_split"] == k, col]) for k in ("train", "val", "test")}
        assert not (s["train"] & s["val"]) and not (s["train"] & s["test"]) and not (s["val"] & s["test"]), f"fuga {col}"
    pv = c[(c["dataset"] == "PlantVillage") & (c["leaf_id"] != "")]
    s = {k: set(pv.loc[pv["recommended_split"] == k, "leaf_id"]) for k in ("train", "val", "test")}
    assert not (s["train"] & s["val"]) and not (s["train"] & s["test"]) and not (s["val"] & s["test"]), "fuga leaf_id"
    return m


if __name__ == "__main__":
    df = bm.build_master_metadata(force_rebuild=False)
    m = clean(df)
    out = bm.OUTPUTS_DIR
    m.to_csv(out / "dataset_clean_manifest.csv", index=False, encoding="utf-8")
    labels = sorted(m.loc[m["keep_for_training"], "unified_label"].unique())
    with open(out / "class_mapping.json", "w", encoding="utf-8") as f:
        json.dump({"num_classes": len(labels), "label_to_idx": {l: i for i, l in enumerate(labels)}}, f, indent=2)
    k = m[m["keep_for_training"]]
    print(f"[OK] 0 fugas. Conservadas {len(k):,}/{len(m):,}")
    print(pd.crosstab(k["dataset"], k["recommended_split"], margins=True))
