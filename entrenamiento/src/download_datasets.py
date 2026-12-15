r"""Descarga y prepara los 3 datasets en ./datasets (compatible con Windows).

Uso (desde la carpeta del proyecto):
    py src\download_datasets.py                 # los tres
    py src\download_datasets.py --only plantdoc # solo uno (plantvillage | plantwild | plantdoc)

 * PlantDoc se baja como ZIP (no con git clone) porque algunos nombres traen '?',
   carácter inválido en Windows; aquí se reemplaza por '_' al extraer.
 * Si un paso ya terminó, se salta; puedes volver a correr el script sin problema.
"""
import argparse, re, shutil, sys, urllib.request, zipfile
from pathlib import Path

DS = Path("datasets")
BAD = re.compile(r'[<>:"|?*]')


def safe_extract(zip_path: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        members = z.infolist()
        for i, m in enumerate(members, 1):
            parts = [BAD.sub("_", p) for p in m.filename.split("/")]
            target = dest.joinpath(*parts)
            if m.is_dir():
                target.mkdir(parents=True, exist_ok=True); continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
            if i % 5000 == 0: print(f"  extraídos {i}/{len(members)}", flush=True)


def show_tree(root: Path, depth=3):
    print(f"\nEstructura de {root} (primeros niveles):")
    def walk(p, d):
        if d > depth: return
        kids = sorted(p.iterdir())
        dirs = [k for k in kids if k.is_dir()]
        for k in dirs[:6]:
            print("  " * d + f"{k.name}/")
            walk(k, d + 1)
        if len(dirs) > 6: print("  " * d + f"... (+{len(dirs)-6} carpetas)")
        files = [k for k in kids if k.is_file()]
        for k in files[:4]: print("  " * d + k.name)
    walk(root, 1)


def plantvillage():
    from huggingface_hub import snapshot_download
    root = DS / "PlantVillage"
    print("== PlantVillage (HF mohanty/PlantVillage, ~2.2 GB) ==")
    snapshot_download("mohanty/PlantVillage", repo_type="dataset", local_dir=str(root))
    z = root / "data.zip"
    if z.exists() and not (root / "raw").exists():
        print("Descomprimiendo data.zip ..."); safe_extract(z, root)
    show_tree(root)


def plantwild():
    from huggingface_hub import hf_hub_download
    root = DS / "PlantWild"
    print("== PlantWild v1 (HF uqtwei2/PlantWild, ~2.7 GB) ==")
    z = Path(hf_hub_download("uqtwei2/PlantWild", "plantwild.zip", repo_type="dataset", local_dir=str(root)))
    if not (root / "plantwild").exists():
        print("Descomprimiendo plantwild.zip ..."); safe_extract(z, root)
    show_tree(root)


def plantdoc():
    root = DS / "PlantDoc"
    print("== PlantDoc (GitHub ZIP, ~1 GB) ==")
    z = DS / "plantdoc.zip"
    if not z.exists():
        DS.mkdir(exist_ok=True)
        url = "https://codeload.github.com/pratikkayal/PlantDoc-Dataset/zip/HEAD"
        urllib.request.urlretrieve(url, z, reporthook=lambda b, bs, t: print(f"\r  {b*bs/1e6:.0f} MB", end="", flush=True))
        print()
    tmp = DS / "_plantdoc_tmp"
    if tmp.exists(): shutil.rmtree(tmp)
    print("Extrayendo (renombrando nombres con '?') ..."); safe_extract(z, tmp)
    inner = next(p for p in tmp.iterdir() if p.is_dir())   # carpeta PlantDoc-Dataset-<rama>
    if root.exists(): shutil.rmtree(root)
    shutil.move(str(inner), str(root)); shutil.rmtree(tmp)
    show_tree(root)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", choices=["plantvillage", "plantwild", "plantdoc"])
    a = ap.parse_args()
    for name, fn in (("plantvillage", plantvillage), ("plantwild", plantwild), ("plantdoc", plantdoc)):
        if a.only in (None, name): fn()
    print("\nListo. Revisa que existan las rutas del README antes de seguir.")
