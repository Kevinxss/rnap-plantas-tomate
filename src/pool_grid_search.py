

import csv
import time
from multiprocessing import Pool

from src import busqueda

LISTA_PROCESOS = [1, 2, 4, 8, 12]
TIEMPOS_CSV = busqueda.TIEMPOS_DIR / "pool_grid_search.csv"

_particiones = None   # cada proceso del Pool guarda aquí su copia de los datos


def iniciar(particiones):
    # se ejecuta una vez por proceso
    global _particiones
    _particiones = particiones


def tarea_pool(tarea):
    return busqueda.evaluar_tarea(tarea, _particiones)


if __name__ == "__main__":
    particiones = busqueda.cargar_particiones()
    tareas = busqueda.lista_tareas(particiones)
    print(f"Tareas: {len(tareas)}")

    TIEMPOS_CSV.parent.mkdir(parents=True, exist_ok=True)
    nuevo = not TIEMPOS_CSV.exists()
    with open(TIEMPOS_CSV, "a", newline="") as f:
        escritor = csv.writer(f)
        if nuevo:
            escritor.writerow(["procesos", "tareas", "tiempo_total_s"])
        for p in LISTA_PROCESOS:
            inicio = time.perf_counter()
            if p == 1:
                resultados = [busqueda.evaluar_tarea(t, particiones) for t in tareas]
            else:
                with Pool(processes=p, initializer=iniciar, initargs=(particiones,)) as pool:
                    resultados = pool.map(tarea_pool, tareas, chunksize=1)
            t = time.perf_counter() - inicio
            escritor.writerow([p, len(resultados), round(t, 4)])
            f.flush()
            print(f"p = {p}: {t:.2f} s")