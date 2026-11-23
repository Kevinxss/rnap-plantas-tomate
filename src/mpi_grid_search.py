

import csv
import socket

import matplotlib
matplotlib.use("Agg")
from mpi4py import MPI
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src import busqueda
from src.modelos import FIGURAS_DIR, graficar_confusion

REPETICIONES = 1   
ENTRENAR_FINAL = True  # entrenar y evaluar el modelo final 
TIEMPOS_CSV = busqueda.TIEMPOS_DIR / "mpi_grid_search.csv"


def guardar_fila(fila):
    TIEMPOS_CSV.parent.mkdir(parents=True, exist_ok=True)
    nuevo = not TIEMPOS_CSV.exists()
    with open(TIEMPOS_CSV, "a", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=list(fila.keys()))
        if nuevo:
            escritor.writeheader()
        escritor.writerow(fila)


def modelo_final(objetivo, combo, particiones):
    x_ent, x_pru, y_ent, y_pru = particiones[objetivo]
    modelo = busqueda.nuevo_modelo(combo).fit(x_ent, y_ent)
    y_pred = modelo.predict(x_pru)
    with open(busqueda.METRICAS_DIR / f"reporte_{objetivo}_final.txt", "w", encoding="utf-8") as f:
        f.write(f"Mejores hiperparámetros: {combo}\n\n")
        f.write(classification_report(y_pru, y_pred, digits=3, zero_division=0))
    graficar_confusion(f"{objetivo}_final", y_pru, y_pred, modelo.classes_)
    print(f"  {objetivo}: {combo} -> exactitud {accuracy_score(y_pru, y_pred):.3f} "
          f"| F1 macro {f1_score(y_pru, y_pred, average='macro'):.3f}")


if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    p = comm.Get_size()

    particiones = busqueda.cargar_particiones() if rank == 0 else None
    particiones = comm.bcast(particiones, root=0)     # los datos viajan una sola vez

    tareas = busqueda.lista_tareas(particiones)       # misma lista en todos los procesos
    mis_tareas = tareas[rank::p]

    nodos = comm.gather(socket.gethostname(), root=0)
    if rank == 0:
        print(f"Tareas: {len(tareas)} | Procesos: {p} | Nodos: {len(set(nodos))}")

    for rep in range(1, REPETICIONES + 1):
        comm.Barrier()
        t_inicio = MPI.Wtime()

        t_computo = MPI.Wtime()
        mis_resultados = [busqueda.evaluar_tarea(t, particiones) for t in mis_tareas]
        t_computo = MPI.Wtime() - t_computo

        todos = comm.gather(mis_resultados, root=0)
        computos = comm.gather(t_computo, root=0)
        t_total = MPI.Wtime() - t_inicio

        if rank == 0:
            resultados = [r for lista in todos for r in lista]
            fila = {
                "procesos": p,
                "nodos": len(set(nodos)),
                "tareas": len(resultados),
                "repeticion": rep,
                "tiempo_total_s": round(t_total, 4),
                "computo_max_s": round(max(computos), 4),
                "computo_min_s": round(min(computos), 4),
                "comunicacion_s": round(t_total - max(computos), 4),
            }
            guardar_fila(fila)
            print(f"  rep {rep}: total {t_total:.2f} s | cómputo máx {max(computos):.2f} s "
                  f"| mín {min(computos):.2f} s")

    if rank == 0:
        resumen, mejores = busqueda.resumir(resultados)
        busqueda.METRICAS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURAS_DIR.mkdir(parents=True, exist_ok=True)
        resumen.round(4).to_csv(busqueda.METRICAS_DIR / "grid_search.csv", index=False)
        print("\nMejores combinaciones (F1 macro promedio de 3 pliegues):")
        print(resumen.groupby("objetivo").head(3).round(4).to_string(index=False))
        if ENTRENAR_FINAL:
            print("\nModelo final sobre el 20% de prueba:")
            for objetivo, combo in mejores.items():
                modelo_final(objetivo, combo, particiones)