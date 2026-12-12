
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (DATASET_CSV, DATA_DIR, ESPECIE, LEAF_MAP, PARTICION_CSV,
                        PARTICION_INGENUA_CSV, RESULTADOS, SEMILLA_PARTICION)

BLOQUE = 20


def clave_imagen(ruta):
    """'Tomato___X/uuid___RS_HL 1740 copy.JPG' -> 'rs_hl 1740' (igual que el cargador oficial)."""
    nombre = ruta.rsplit("/", 1)[-1]
    ident = nombre.rsplit("___", 1)[-1].rsplit(".", 1)[0]
    return ident.split("copy")[0].strip().lower()


def hoja_de_mapa(clave, clase, mapa):
    # Target_Spot trae "_tgs" en el nombre del archivo pero no en el mapa
    for k in (clave, clave.replace("_tgs", "")):
        for sugerencia in mapa.get(k, []):
            c, h = sugerencia.split(":::")
            if c == clase:
                return f"{c}:::{h}"
    return None


def md5(ruta):
    return hashlib.md5((DATA_DIR / ruta).read_bytes()).hexdigest()


class UnionFind:
    def __init__(self):
        self.padre = {}

    def raiz(self, x):
        self.padre.setdefault(x, x)
        while self.padre[x] != x:
            self.padre[x] = self.padre[self.padre[x]]
            x = self.padre[x]
        return x

    def unir(self, a, b):
        self.padre[self.raiz(a)] = self.raiz(b)


def cargar_tomate():
    datos = pd.read_csv(DATASET_CSV)
    datos["idx_dataset"] = np.arange(len(datos))  # fila en dataset.csv (para reusar caracteristicas.npy)
    df = datos[datos["especie"] == ESPECIE].reset_index(drop=True)
    clases = sorted(df["clase"].unique())
    df["y"] = df["clase"].map({c: i for i, c in enumerate(clases)})
    return df, clases


def asignar_grupos(df, mapa, bloque=BLOQUE):
    df = df.copy()
    df["clave"] = df["ruta"].map(clave_imagen)
    df["hoja"] = [hoja_de_mapa(k, c, mapa) for k, c in zip(df["clave"], df["clase"])]
    partes = df["clave"].str.extract(r"^(.*?)(\d+)\D*$")
    df["prefijo"] = partes[0].fillna("").str.strip()
    df["numero"] = pd.to_numeric(partes[1], errors="coerce").fillna(-1)

    df["grupo"] = "hoja:" + df["hoja"].fillna("")
    sin_mapa = df[df["hoja"].isna()].sort_values(["clase", "prefijo", "numero"])
    pos = sin_mapa.groupby(["clase", "prefijo"]).cumcount() // bloque
    df.loc[sin_mapa.index, "grupo"] = ("bloque:" + sin_mapa["clase"] + "|" + sin_mapa["prefijo"]
                                       + "|" + pos.astype(str))

    # duplicados exactos -> mismo grupo
    df["md5"] = [md5(r) for r in df["ruta"]]
    uf = UnionFind()
    for _, g in df.groupby("md5"):
        grupos = g["grupo"].unique()
        for otro in grupos[1:]:
            uf.unir(otro, grupos[0])
    df["grupo"] = df["grupo"].map(uf.raiz)
    return df


def dividir(df, semilla, columna_grupo="grupo"):
    """~71/14/14 estratificado por clase sin que un grupo cruce particiones."""
    grupos = df[columna_grupo].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=semilla)
    idx_resto, idx_prueba = next(sgkf.split(df, df["y"], grupos))
    resto = df.iloc[idx_resto]
    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=semilla)
    i_ent, i_val = next(sgkf2.split(resto, resto["y"], resto[columna_grupo]))
    particion = np.empty(len(df), dtype=object)
    particion[idx_resto[i_ent]] = "train"
    particion[idx_resto[i_val]] = "val"
    particion[idx_prueba] = "test"
    return particion


def hojas_partidas(df, particion):
    """Fracción de hojas (según el mapa) cuyas fotos quedaron en más de una partición."""
    m = df["hoja"].notna()
    n = pd.Series(particion[m.to_numpy()]).groupby(df.loc[m, "hoja"].to_numpy()).nunique()
    return float((n > 1).mean())


def main():
    df, clases = cargar_tomate()
    with open(LEAF_MAP, encoding="utf-8") as f:
        mapa = json.load(f)
    df = asignar_grupos(df, mapa)

    # partición principal (por grupo)
    df["particion"] = dividir(df, SEMILLA_PARTICION)
    cruzan = df.groupby("grupo")["particion"].nunique().gt(1).sum()
    md5_cruzan = df.groupby("md5")["particion"].nunique().gt(1).sum()
    assert cruzan == 0 and md5_cruzan == 0, "Hay grupos o duplicados que cruzan particiones"

    # partición ingenua (por imagen) solo para medir cuánto infla la fuga
    df["grupo_imagen"] = np.arange(len(df)).astype(str)
    df["particion_ingenua"] = dividir(df, SEMILLA_PARTICION, "grupo_imagen")

    # ¿qué tan bien funcionan los bloques? se simulan sobre las imágenes que SÍ tienen mapa
    con_mapa = df[df["hoja"].notna()].copy()
    con_mapa["hoja_oculta"] = con_mapa["hoja"]
    con_mapa["hoja"] = None
    sim = asignar_grupos(con_mapa.drop(columns=["grupo", "md5"]), {})
    sim["hoja"] = con_mapa["hoja_oculta"].to_numpy()
    fuga_bloques = hojas_partidas(sim, dividir(sim, SEMILLA_PARTICION))

    resumen = {
        "imagenes": int(len(df)),
        "clases": clases,
        "imagenes_con_mapa_de_hoja": float(df["hoja"].notna().mean()),
        "hojas_mapeadas": int(df["hoja"].nunique()),
        "fotos_por_hoja_mediana": float(df.groupby("hoja").size().median()),
        "grupos": int(df["grupo"].nunique()),
        "archivos_duplicados_exactos": int(df["md5"].duplicated().sum()),
        "grupos_que_cruzan_particiones": int(cruzan),
        "hojas_partidas_particion_ingenua": hojas_partidas(df, df["particion_ingenua"].to_numpy()),
        "hojas_partidas_particion_por_grupo": hojas_partidas(df, df["particion"].to_numpy()),
        "hojas_partidas_si_solo_se_usaran_bloques": fuga_bloques,
        "tamanos": df["particion"].value_counts().to_dict(),
    }
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    with open(RESULTADOS / "particion_resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    dist = pd.crosstab(df["clase"], df["particion"])[["train", "val", "test"]]
    dist.to_csv(RESULTADOS / "distribucion_clases.csv")

    cols = ["ruta", "clase", "grupo", "idx_dataset"]
    df[cols].assign(split=df["particion"]).to_csv(PARTICION_CSV, index=False)
    df[cols].assign(split=df["particion_ingenua"]).to_csv(PARTICION_INGENUA_CSV, index=False)
    print(f"\nGuardado: {PARTICION_CSV.name} y {PARTICION_INGENUA_CSV.name}")

    print(dist)
    print(json.dumps({k: v for k, v in resumen.items() if k != "clases"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()