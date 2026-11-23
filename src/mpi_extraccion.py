
import csv
import socket

import numpy as np
import pandas as pd
from mpi4py import MPI

from src.caracteristicas import procesar_imagen
from src.config import DATA_DIR, RAIZ

N_IMAGENES = None      
REPETICIONES = 3       # se reporta el promedio
CALENTAR = True        # leer los archivos una vez antes de medir 

DATASET_CSV = RAIZ / "data" / "dataset.csv"
SALIDA_NPY = RAIZ / "data" / "caracteristicas.npy"
TIEMPOS_CSV = RAIZ / "resultados" / "tiempos" / "mpi_extraccion.csv"


def extraer_bloque(rutas):
    if len(rutas) == 0:
        return np.empty((0, 49), dtype=np.float32)
    return np.vstack([procesar_imagen(ruta) for ruta in rutas])


def guardar_fila(fila):
    TIEMPOS_CSV.parent.mkdir(parents=True, exist_ok=True)
    nuevo = not TIEMPOS_CSV.exists()
    with open(TIEMPOS_CSV, "a", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=list(fila.keys()))
        if nuevo:
            escritor.writeheader()
        escritor.writerow(fila)


if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()     # número de  proceso 
    p = comm.Get_size()        # total de procesos

    # La raíz prepara los bloques de rutas
    if rank == 0:
        datos = pd.read_csv(DATASET_CSV)
        if N_IMAGENES:
            datos = datos.sample(n=N_IMAGENES, random_state=42)
        rutas = datos["ruta"].tolist()
        bloques = [b.tolist() for b in np.array_split(np.array(rutas, dtype=object), p)]
        print(f"Imágenes: {len(rutas)} | Procesos: {p} | Repeticiones: {REPETICIONES}")
    else:
        bloques = None

    # Qué nodo ejecuta cada proceso 
    nodos = comm.gather(socket.gethostname(), root=0)
    if rank == 0:
        print("Nodos:", dict(zip(range(p), nodos)))

    for rep in range(1, REPETICIONES + 1):
        comm.Barrier()                      # todos arrancan al mismo tiempo
        t_inicio = MPI.Wtime()

        mis_rutas = comm.scatter(bloques, root=0)

        if CALENTAR and rep == 1:           # cada nodo calienta la caché de sus propias imágenes
            for ruta in mis_rutas:
                with open(DATA_DIR / ruta, "rb") as f:
                    f.read()
            comm.Barrier()
            t_inicio = MPI.Wtime()          # el calentamiento no cuenta en el tiempo

        t_computo = MPI.Wtime()
        mi_x = extraer_bloque(mis_rutas)
        t_computo = MPI.Wtime() - t_computo

        partes = comm.gather(mi_x, root=0)
        computos = comm.gather(t_computo, root=0)
        t_total = MPI.Wtime() - t_inicio

        if rank == 0:
            x = np.vstack(partes)
            fila = {
                "procesos": p,
                "nodos": len(set(nodos)),
                "imagenes": x.shape[0],
                "repeticion": rep,
                "tiempo_total_s": round(t_total, 4),
                "computo_max_s": round(max(computos), 4),
                "computo_min_s": round(min(computos), 4),
                # lo que no es cómputo del proceso más lento: scatter, gather y espera
                "comunicacion_s": round(t_total - max(computos), 4),
            }
            guardar_fila(fila)
            print(f"  rep {rep}: total {t_total:.2f} s | cómputo máx {max(computos):.2f} s "
                  f"| mín {min(computos):.2f} s | comunicación {fila['comunicacion_s']:.2f} s")

    if rank == 0 and N_IMAGENES is None:
        np.save(SALIDA_NPY, x)
        print("Matriz", x.shape, "guardada en", SALIDA_NPY)