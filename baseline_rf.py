
import argparse
import itertools
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.caracteristicas import procesar_imagen
from src.config import CARACTERISTICAS_TOMATE, PARTICION_CSV, RAIZ, SEMILLAS

REJILLA = {"n_estimators": [100, 300], "max_depth": [None, 20], "max_features": ["sqrt", 0.5]}


def cargar_caracteristicas(datos, procesos):
    """Matriz de rasgos alineada con las filas de `datos` (se guarda junto con las rutas)."""
    rutas = datos["ruta"].to_numpy().astype(str)
    if CARACTERISTICAS_TOMATE.exists():
        guardado = np.load(CARACTERISTICAS_TOMATE)
        indice = {r: i for i, r in enumerate(guardado["rutas"])}
        if all(r in indice for r in rutas):
            return guardado["x"][[indice[r] for r in rutas]]
    completo = RAIZ / "data" / "caracteristicas.npy"   # el de Cómputo Paralelo (orden de dataset.csv)
    if completo.exists() and "idx_dataset" in datos and np.load(completo, mmap_mode="r").shape[0] == 54305:
        print("Reusando data/caracteristicas.npy de Cómputo Paralelo")
        x = np.asarray(np.load(completo, mmap_mode="r")[datos["idx_dataset"].to_numpy()])
    else:
        print(f"Extrayendo rasgos de {len(rutas)} imágenes con {procesos} procesos ...")
        with Pool(procesos) as pool:
            x = np.vstack(pool.map(procesar_imagen, rutas.tolist(), chunksize=64))
    np.savez(CARACTERISTICAS_TOMATE, x=x, rutas=rutas)
    return x


def submuestra_rapida(datos, semilla):
    """Igual que crear_dataloaders(rapido=True): 60 de train y 20 de val/test por clase."""
    partes = []
    for split, limite in (("train", 60), ("val", 20), ("test", 20)):
        sub = datos[datos.split == split]
        partes += [g.sample(n=min(limite, len(g)), random_state=semilla) for _, g in sub.groupby("clase")]
    return pd.concat(partes, ignore_index=True)


def nuevo_rf(combo, semilla):
    return RandomForestClassifier(**combo, class_weight="balanced", random_state=semilla, n_jobs=-1)


def guardar(salida, y, pred, clases, metricas):
    salida.mkdir(parents=True, exist_ok=True)
    etiquetas = list(range(len(clases)))
    reporte = classification_report(y, pred, labels=etiquetas, target_names=clases,
                                    output_dict=True, zero_division=0)
    pd.DataFrame(reporte).T.to_csv(salida / "reporte_clases.csv")
    pd.DataFrame(confusion_matrix(y, pred, labels=etiquetas), index=clases, columns=clases).to_csv(
        salida / "matriz_confusion.csv")
    pd.DataFrame({"real": y, "prediccion": pred}).to_csv(salida / "predicciones.csv", index=False)
    (salida / "metricas.json").write_text(json.dumps(metricas, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=str(PARTICION_CSV))
    p.add_argument("--salida", default="resultados/completo/random_forest")
    p.add_argument("--semillas", type=int, nargs="+", default=SEMILLAS)
    p.add_argument("--procesos", type=int, default=4)
    p.add_argument("--hiperparametros", default=None,
                   help="JSON con hiperparámetros fijos (se salta la búsqueda en validación)")
    p.add_argument("--rapido", action="store_true")
    a = p.parse_args()

    datos = pd.read_csv(a.csv)
    if a.rapido:
        datos = submuestra_rapida(datos, a.semillas[0])
    clases = sorted(datos["clase"].unique())
    datos["y"] = datos["clase"].map({c: i for i, c in enumerate(clases)})
    x = cargar_caracteristicas(datos, a.procesos)
    ent, val, test = (datos[datos.split == s] for s in ("train", "val", "test"))
    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)

    if a.hiperparametros:
        combo = json.loads(a.hiperparametros)
    else:
        busqueda = []
        for valores in itertools.product(*REJILLA.values()):
            c = dict(zip(REJILLA, valores))
            rf = nuevo_rf(c, a.semillas[0]).fit(x[ent.index], ent.y)
            f1 = f1_score(val.y, rf.predict(x[val.index]), average="macro")
            busqueda.append({**c, "f1_val": f1})
            print(f"  {c}  F1 val {f1:.4f}")
        pd.DataFrame(busqueda).to_csv(salida / "busqueda_hiperparametros.csv", index=False)
        combo = {k: v for k, v in max(busqueda, key=lambda r: r["f1_val"]).items() if k != "f1_val"}
    (salida / "hiperparametros.json").write_text(json.dumps(combo))
    print("Hiperparámetros:", combo)

    for s in a.semillas:
        inicio = time.time()
        rf = nuevo_rf(combo, s).fit(x[ent.index], ent.y)
        tiempo = time.time() - inicio
        pred = rf.predict(x[test.index])
        metricas = {
            "modelo": "random_forest", "semilla": s, "hiperparametros": combo,
            "f1_val": f1_score(val.y, rf.predict(x[val.index]), average="macro"),
            "accuracy": accuracy_score(test.y, pred),
            "f1_macro": f1_score(test.y, pred, average="macro", labels=list(range(len(clases))), zero_division=0),
            "f1_weighted": f1_score(test.y, pred, average="weighted", labels=list(range(len(clases))),
                                    zero_division=0),
            "tiempo_entrenamiento_s": tiempo, "n_test": int(len(test)),
        }
        guardar(salida / f"semilla_{s}", test.y.to_numpy(), pred, clases, metricas)
        print(f"  RF semilla {s}: F1 macro prueba {metricas['f1_macro']:.4f}  exactitud {metricas['accuracy']:.4f}")


if __name__ == "__main__":
    main()