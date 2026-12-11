import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path("data/plantvillage")
MAPA = json.loads(Path("data/leaf-map.json").read_text())

registros = []
sin_mapa = []

for carpeta in sorted(ROOT.glob("Tomato___*")):
    for imagen in sorted(carpeta.iterdir()):
        if imagen.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        clave = imagen.stem.lower()
        clave = clave.split("___")[-1]
        clave = clave.replace("_final_masked", "")
        clave = clave.split("copy")[0].strip()

        if carpeta.name == "Tomato___Target_Spot":
            alternativa = clave.replace(
                "com.g_tgs_fl", "com.g_fl"
            )

            if clave not in MAPA and alternativa in MAPA:
                clave = alternativa

        grupos = [
            g for g in MAPA.get(clave, [])
            if g.startswith(carpeta.name + ":::")
        ]

        if len(set(grupos)) != 1:
            sin_mapa.append(str(imagen))
            continue

        registros.append({
            "ruta": str(imagen.relative_to(ROOT)),
            "clase": carpeta.name,
            "hoja": grupos[0]
        })

df = pd.DataFrame(registros)

print("Clases reconocidas:", df["clase"].nunique())
print(df["clase"].value_counts())

assert df["clase"].nunique() >= 8

faltantes = sorted(
    {p.name for p in ROOT.glob("Tomato___*")}
    - set(df["clase"])
)

print("Clases excluidas del piloto:", faltantes)

Path("data/imagenes_excluidas.txt").write_text(
    "\n".join(sin_mapa)
)

hojas = df[["hoja", "clase"]].drop_duplicates()

train, resto = train_test_split(
    hojas,
    test_size=0.30,
    random_state=42,
    stratify=hojas["clase"]
)

val, test = train_test_split(
    resto,
    test_size=0.50,
    random_state=42,
    stratify=resto["clase"]
)

partes = {
    "train": set(train.hoja),
    "val": set(val.hoja),
    "test": set(test.hoja)
}

assert not partes["train"] & partes["val"]
assert not partes["train"] & partes["test"]
assert not partes["val"] & partes["test"]

asignacion = {
    hoja: nombre
    for nombre, grupos in partes.items()
    for hoja in grupos
}

df["split"] = df["hoja"].map(asignacion)

assert df["split"].notna().all()
assert df.groupby("hoja")["split"].nunique().max() == 1

Path("data").mkdir(exist_ok=True)

df.to_csv("data/particion_local.csv", index=False)

print("Imagenes identificadas:", len(df))
print("Imagenes excluidas:", len(sin_mapa))
print("Hojas fisicas:", len(hojas))

print("\nDISTRIBUCION:")
print(pd.crosstab(df["clase"], df["split"]))

print("\nTOTALES:")
print(df["split"].value_counts())

print("\nFUGA ENTRE GRUPOS IDENTIFICADOS: 0")
print("PARTICION LOCAL VERIFICADA")
