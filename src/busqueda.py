

import itertools
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import RAIZ

SEMILLA = 42
PRUEBA = 0.20
PLIEGUES = 3
OBJETIVOS = ["especie", "estado"]

# Rejilla de hiperparámetros: 3 x 3 x 2 = 18 combinaciones
REJILLA = {
    "n_estimators": [50, 100, 200],
    "max_depth": [10, 20, None],
    "max_features": ["sqrt", 0.5],
}

CARACTERISTICAS_NPY = RAIZ / "data" / "caracteristicas.npy"
DATASET_CSV = RAIZ / "data" / "dataset.csv"
TIEMPOS_DIR = RAIZ / "resultados" / "tiempos"
METRICAS_DIR = RAIZ / "resultados" / "metricas"


def combinaciones():
    claves = list(REJILLA.keys())
    return [dict(zip(claves, valores)) for valores in itertools.product(*REJILLA.values())]


def cargar_particiones():
    """Regresa {objetivo: (X_ent, X_pru, y_ent, y_pru)} con la misma partición 80/20 que modelos.py."""
    x = np.load(CARACTERISTICAS_NPY)
    datos = pd.read_csv(DATASET_CSV)
    particiones = {}
    for objetivo in OBJETIVOS:
        y = datos[objetivo].to_numpy()
        particiones[objetivo] = train_test_split(
            x, y, test_size=PRUEBA, stratify=y, random_state=SEMILLA)
    return particiones


def lista_tareas(particiones):
    """Todas las tareas (objetivo, id_combinación, pliegue, índices) ordenadas de la más cara a la más barata.
    Ordenarlas así y repartirlas en turnos (0, 1, ..., p-1, 0, 1, ...) equilibra la carga entre procesos."""
    combos = combinaciones()
    tareas = []
    for objetivo in OBJETIVOS:
        _, _, y_ent, _ = particiones[objetivo]
        pliegues = StratifiedKFold(n_splits=PLIEGUES, shuffle=True, random_state=SEMILLA)
        for k, (idx_ent, idx_val) in enumerate(pliegues.split(np.zeros(len(y_ent)), y_ent)):
            for c, combo in enumerate(combos):
                tareas.append((objetivo, c, k, idx_ent, idx_val))
    # costo aproximado: número de árboles x profundidad x fracción de variables
    def costo(t):
        combo = combos[t[1]]
        prof = combo["max_depth"] or 40
        frac = combo["max_features"] if isinstance(combo["max_features"], float) else 0.15
        return combo["n_estimators"] * prof * frac
    tareas.sort(key=costo, reverse=True)
    return tareas


def nuevo_modelo(combo):
    # un solo hilo por modelo
    return RandomForestClassifier(**combo, class_weight="balanced", random_state=SEMILLA)


def evaluar_tarea(tarea, particiones):
    objetivo, c, k, idx_ent, idx_val = tarea
    x_ent, _, y_ent, _ = particiones[objetivo]
    inicio = time.perf_counter()
    modelo = nuevo_modelo(combinaciones()[c])
    modelo.fit(x_ent[idx_ent], y_ent[idx_ent])
    y_pred = modelo.predict(x_ent[idx_val])
    f1 = f1_score(y_ent[idx_val], y_pred, average="macro")
    return {"objetivo": objetivo, "combo": c, "pliegue": k, "f1_macro": f1,
            "tiempo_s": time.perf_counter() - inicio}


def resumir(resultados):
    """Promedia F1 de los pliegues por combinación y regresa la tabla y la mejor combinación por objetivo."""
    tabla = pd.DataFrame(resultados)
    resumen = (tabla.groupby(["objetivo", "combo"])
               .agg(f1_macro=("f1_macro", "mean"), f1_desv=("f1_macro", "std"), tiempo_s=("tiempo_s", "sum"))
               .reset_index())
    combos = combinaciones()
    for clave in REJILLA:
        resumen[clave] = pd.Series([combos[c][clave] for c in resumen["combo"]], dtype=object)
    # mayor F1 primero;
    #  si empatan, gana la combinación más rápida de entrenar
    resumen = resumen.sort_values(["objetivo", "f1_macro", "tiempo_s"], ascending=[True, False, True])
    mejores = {obj: combos[int(resumen[resumen.objetivo == obj].iloc[0]["combo"])] for obj in OBJETIVOS}
    return resumen, mejores