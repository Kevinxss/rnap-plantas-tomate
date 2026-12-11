"""Descarga lo necesario de PlantVillage (repo oficial, licencia CC BY-SA 3.0).

- data/leaf-map.json      : qué imagen corresponde a qué hoja física (para partir sin fuga)
- data/plantvillage/Tomato___*/ : las 18 160 imágenes de tomate (raw/color)

Si las carpetas de tomate ya existen en data/plantvillage/ no descarga nada.
Requiere git (usa sparse checkout para bajar solo las 10 carpetas de tomate, ~315 MB).

Uso:  python download_data.py
"""
import shutil
import subprocess
import urllib.request

import pandas as pd

from src.config import DATA_DIR, DATASET_CSV, ESPECIE, LEAF_MAP, RAIZ

REPO = "https://github.com/spMohanty/PlantVillage-Dataset"
LEAF_MAP_URL = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/leaf-map.json"


def main():
    if not LEAF_MAP.exists():
        print("Descargando leaf-map.json ...")
        urllib.request.urlretrieve(LEAF_MAP_URL, LEAF_MAP)

    datos = pd.read_csv(DATASET_CSV)
    tomate = datos[datos.especie == ESPECIE]
    clases = sorted(tomate.clase.unique())
    faltan = [c for c in clases if not (DATA_DIR / c).is_dir()]
    if faltan:
        tmp = RAIZ / "data" / "_plantvillage_repo"
        if not tmp.exists():
            subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(tmp)],
                           check=True)
        subprocess.run(["git", "-C", str(tmp), "sparse-checkout", "set", "--no-cone",
                        *[f"/raw/color/{c}/" for c in faltan]], check=True)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        for c in faltan:
            shutil.move(str(tmp / "raw" / "color" / c), str(DATA_DIR / c))
        shutil.rmtree(tmp, ignore_errors=True)

    existentes = sum((DATA_DIR / r).exists() for r in tomate.ruta)
    print(f"Imágenes de tomate encontradas: {existentes} / {len(tomate)}")
    if existentes != len(tomate):
        raise SystemExit("Faltan imágenes: revisa PLANTVILLAGE_DIR o borra data/plantvillage/Tomato___* y reintenta.")


if __name__ == "__main__":
    main()