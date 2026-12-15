"""Entrenamiento 'laboratorio -> campo' de un clasificador cultivo__condicion.

Ejemplo (RTX 5060, 8 GB):
  python src/train.py --datasets-dir datasets --crops corn tomato --arch efficientnet_b0
Compara arquitecturas repitiendo con --arch mobilenet_v3_large / resnet50.

Decisiones clave:
 * Un solo clasificador (cultivo__condicion) con transfer learning (ImageNet).
 * Sampler que mezcla dominios (--wild-frac) y suaviza el desbalance (1/sqrt(n)).
 * Selección de modelo con macro-F1 en validación de CAMPO (si existe); test jamás se usa para elegir.
 * Calibración (temperatura) y umbral de abstención ajustados SOLO con validación.
 * Se reporta test por dominio: lab (PlantVillage) y campo (PlantWild + PlantDoc).
"""
from __future__ import annotations

import argparse, json, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms as T

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ----------------------------------------------------------------- datos
class LeafDS(Dataset):
    def __init__(self, df: pd.DataFrame, root: Path, tf, size: int):
        self.paths = [str(root / p) for p in df["rel_path"]]
        self.y = df["y"].to_numpy()
        self.tf, self.size = tf, size

    def __len__(self): return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im.draft("RGB", (self.size * 2, self.size * 2))   # decodifica JPEG grandes más rápido
            im = im.convert("RGB")
        return self.tf(im), int(self.y[i])


def make_tf(size: int, train: bool):
    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.45, 1.0)),
            T.RandomHorizontalFlip(), T.RandomVerticalFlip(0.2),
            T.ColorJitter(0.35, 0.35, 0.3, 0.05),
            T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.2),
            T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.Resize(int(size * 1.14)), T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])


def select_classes(m: pd.DataFrame, a) -> pd.DataFrame:
    m = m[m["keep_for_training"]].copy()
    if a.crops:
        m = m[m["crop"].isin(a.crops)]
    stats = []
    for lbl, g in m.groupby("unified_label"):
        tr, te = g[g.recommended_split == "train"], g[g.recommended_split == "test"]
        stats.append((lbl, len(tr), int((te.domain == "wild").sum())))
    keep = [l for l, ntr, nwt in stats if ntr >= a.min_train and nwt >= a.min_field_test]
    dropped = [(l, ntr, nwt) for l, ntr, nwt in stats if l not in keep]
    print(f"Clases conservadas ({len(keep)}): {keep}")
    print(f"Descartadas (train<{a.min_train} o test campo<{a.min_field_test}) [clase, n_train, n_test_campo]: {dropped}")
    return m[m["unified_label"].isin(keep)]


def build_sampler(df: pd.DataFrame, wild_frac: float, n: int):
    cnt = df["y"].value_counts()
    w = df["y"].map(lambda c: 1.0 / np.sqrt(cnt[c])).to_numpy()
    wild = (df["domain"] == "wild").to_numpy()
    if wild.any() and (~wild).any():
        w = np.where(wild, w / w[wild].sum() * wild_frac, w / w[~wild].sum() * (1 - wild_frac))
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=n, replacement=True)



# ----------------------------------------------------------------- métricas (NumPy puro, sin scikit-learn)
def conf_matrix(y, p, n):
    return np.bincount(np.asarray(y) * n + np.asarray(p), minlength=n * n).reshape(n, n)


def prf(cm):
    tp = np.diag(cm).astype(float)
    sup, pred = cm.sum(1).astype(float), cm.sum(0).astype(float)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros_like(tp), where=sup > 0)
    den = prec + rec
    f1 = np.divide(2 * prec * rec, den, out=np.zeros_like(tp), where=den > 0)
    return prec, rec, f1, sup, pred


def macro_f1(y, p, n):
    """Promedio de F1 sobre las clases que aparecen en y_true o en las predicciones."""
    _, _, f1, sup, pred = prf(conf_matrix(y, p, n))
    present = (sup > 0) | (pred > 0)
    return float(f1[present].mean()) if present.any() else 0.0


def accuracy(y, p):
    return float((np.asarray(y) == np.asarray(p)).mean())


# ----------------------------------------------------------------- modelo
def build_model(arch: str, n: int, pretrained: bool):
    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n); head = m.classifier
    elif arch == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n); head = m.classifier
    elif arch == "resnet50":
        m = models.resnet50(weights="IMAGENET1K_V1" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n); head = m.fc
    else:
        raise ValueError(arch)
    return m, head


@torch.no_grad()
def predict(model, loader, dev):
    model.eval(); outs, ys = [], []
    for x, y in loader:
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            outs.append(model(x.to(dev, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(outs), torch.cat(ys).numpy()


def fit_temperature(logits, y):
    best, bt = 1e9, 1.0
    yt = torch.as_tensor(y)
    for t in np.arange(0.5, 4.01, 0.05):
        nll = F.cross_entropy(logits / t, yt).item()
        if nll < best: best, bt = nll, float(t)
    return bt


def pick_threshold(probs, y, target_acc):
    conf, pred = probs.max(1)
    conf, ok = conf.numpy(), (pred.numpy() == y)
    for th in np.arange(0.30, 0.999, 0.01):
        sel = conf >= th
        if sel.sum() >= 20 and ok[sel].mean() >= target_acc:
            return float(th)
    return 0.9


def metrics(probs, y, th, n_cls):
    pred = probs.argmax(1).numpy(); conf = probs.max(1).values.numpy()
    acc_mask = conf >= th
    return {
        "n": int(len(y)), "accuracy": accuracy(y, pred),
        "macro_f1": macro_f1(y, pred, n_cls),
        "coverage_at_threshold": float(acc_mask.mean()),
        "accuracy_on_accepted": float((pred[acc_mask] == y[acc_mask]).mean()) if acc_mask.any() else None,
    }


# ----------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("outputs/dataset_clean_manifest.csv"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--arch", default="efficientnet_b0", choices=["efficientnet_b0", "mobilenet_v3_large", "resnet50"])
    p.add_argument("--crops", nargs="*", default=["corn", "tomato"], help="vacío = todos los cultivos")
    p.add_argument("--min-train", type=int, default=50)
    p.add_argument("--min-field-test", type=int, default=10)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--head-epochs", type=int, default=2)
    p.add_argument("--epochs", type=int, default=10, help="épocas de fine-tuning completo")
    p.add_argument("--samples-per-epoch", type=int, default=20000)
    p.add_argument("--wild-frac", type=float, default=0.5)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--target-acc", type=float, default=0.95, help="exactitud objetivo para fijar el umbral de abstención")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true", help="solo para pruebas rápidas sin descargar pesos")
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))

    m = select_classes(pd.read_csv(a.manifest, keep_default_na=False), a)
    labels = sorted(m["unified_label"].unique()); l2i = {l: i for i, l in enumerate(labels)}
    m["y"] = m["unified_label"].map(l2i)
    tr, va, te = (m[m.recommended_split == s] for s in ("train", "val", "test"))
    va_sel = va[va.domain == "wild"] if (va.domain == "wild").sum() >= 50 else va
    print(f"train={len(tr)} val={len(va)} (selección: {len(va_sel)} {'campo' if va_sel is not va else 'todas'}) test={len(te)}")

    tag = f"{a.arch}_{time.strftime('%Y%m%d_%H%M%S')}"; out = a.out / tag; out.mkdir(parents=True, exist_ok=True)
    mk = lambda d, train: DataLoader(LeafDS(d, a.datasets_dir, make_tf(a.img_size, train), a.img_size), batch_size=a.batch,
                                     shuffle=False, num_workers=a.workers, pin_memory=dev.type == "cuda",
                                     persistent_workers=a.workers > 0)
    tr_ds = LeafDS(tr, a.datasets_dir, make_tf(a.img_size, True), a.img_size)
    tr_ld = DataLoader(tr_ds, batch_size=a.batch, sampler=build_sampler(tr.reset_index(drop=True), a.wild_frac, a.samples_per_epoch),
                       num_workers=a.workers, pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0, drop_last=True)
    va_ld, vs_ld = mk(va, False), mk(va_sel, False)

    model, head = build_model(a.arch, len(labels), not a.no_pretrained); model.to(dev)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    hist, best, bad = [], -1.0, 0

    def run_epoch(opt, sched=None):
        model.train(); tot = 0.0; nb = 0
        for x, y in tr_ld:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if sched: sched.step()
            tot += loss.item(); nb += 1
        return tot / max(nb, 1)

    phases = [("head", a.head_epochs, 1e-3), ("full", a.epochs, 1e-4)]
    ep = 0
    for name, n_ep, lr in phases:
        for q in model.parameters(): q.requires_grad = name == "full"
        for q in head.parameters(): q.requires_grad = True
        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(n_ep, 1) * len(tr_ld)) if n_ep else None
        for _ in range(n_ep):
            ep += 1; t0 = time.time()
            loss = run_epoch(opt, sched)
            lg, yv = predict(model, vs_ld, dev); f1 = macro_f1(yv, lg.argmax(1).numpy(), len(labels))
            hist.append({"epoch": ep, "phase": name, "train_loss": loss, "val_macro_f1": float(f1), "sec": time.time() - t0})
            print(f"[{name}] ep{ep} loss={loss:.4f} val_macroF1={f1:.4f} ({time.time()-t0:.0f}s)", flush=True)
            if f1 > best:
                best, bad = f1, 0; torch.save({"state": model.state_dict(), "labels": labels, "arch": a.arch, "img_size": a.img_size}, out / "best.pt")
            else:
                bad += 1
                if name == "full" and bad >= a.patience: print("Parada temprana."); break
    json.dump(hist, open(out / "history.json", "w"), indent=2)

    # ---- evaluación final con el mejor checkpoint
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev)["state"])
    lg_v, y_v = predict(model, vs_ld, dev)
    T_ = fit_temperature(lg_v, y_v); th = pick_threshold(F.softmax(lg_v / T_, 1), y_v, a.target_acc)
    print(f"Temperatura={T_:.2f} | umbral de abstención={th:.2f} (objetivo acc {a.target_acc} en validación)")
    res = {"arch": a.arch, "labels": labels, "temperature": T_, "threshold": th, "best_val_macro_f1": best, "args": {k: str(v) for k, v in vars(a).items()}}
    te = te.reset_index(drop=True)
    lg_t, y_t = predict(model, mk(te, False), dev); pr_t = F.softmax(lg_t / T_, 1)
    for dom, sub in [("all", te), ("lab", te[te.domain == "lab"]), ("field", te[te.domain == "wild"])] + \
                    [(f"field:{d}", te[te.dataset == d]) for d in ("PlantWild", "PlantDoc")]:
        idx = sub.index.to_numpy()
        if len(idx): res[f"test_{dom}"] = metrics(pr_t[idx], y_t[idx], th, len(labels))
        print(dom, res.get(f"test_{dom}"))
    fi = te.index[te.domain == "wild"].to_numpy()
    if len(fi):
        pred = pr_t.argmax(1).numpy()
        cm = conf_matrix(y_t[fi], pred[fi], len(labels)); pr, rc, f1v, sup, _ = prf(cm)
        pd.DataFrame({"precision": pr, "recall": rc, "f1": f1v, "support": sup}, index=labels).to_csv(out / "test_field_per_class.csv")
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(out / "test_field_confusion.csv")
    json.dump(res, open(out / "metrics.json", "w"), indent=2)
    print(f"\nListo. Resultados en {out}")


if __name__ == "__main__":
    main()
