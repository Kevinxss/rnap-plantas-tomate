# Mide tiempo, speedup y eficiencia de la extracción de características
# variando el número de procesos del Pool.
# Uso (desde la raíz del repo):  python -m src.speedup
# Salida: resultados/tiempos/speedup.csv y resultados/figuras/speedup.png

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import DATA_DIR, RAIZ
from src.paralelo import extraer_paralelo, extraer_secuencial

N_IMAGENES = 50000
LISTA_PROCESOS = [2, 4, 8, 12]   # tu compu tiene 12 hilos

TIEMPOS_DIR = RAIZ / "resultados" / "tiempos"
FIGURAS_DIR = RAIZ / "resultados" / "figuras"


if __name__ == "__main__":
    TIEMPOS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURAS_DIR.mkdir(parents=True, exist_ok=True)

    datos = pd.read_csv(RAIZ / "data" / "dataset.csv").sample(n=N_IMAGENES, random_state=42)
    rutas = datos["ruta"].tolist()

    # Calentamiento: leer los archivos una vez para que todas las corridas
    # encuentren las imágenes en la caché del sistema (comparación justa).
    for ruta in rutas:
        with open(DATA_DIR / ruta, "rb") as f:
            f.read()

    # T1: versión secuencial
    inicio = time.perf_counter()
    extraer_secuencial(rutas)
    t1 = time.perf_counter() - inicio
    filas = [{"procesos": 1, "tiempo_s": t1, "speedup": 1.0, "eficiencia_%": 100.0}]
    print(f"p = 1 (secuencial): {t1:.2f} s")

    # Tp: versión paralela con distinto número de procesos
    for p in LISTA_PROCESOS:
        inicio = time.perf_counter()
        extraer_paralelo(rutas, procesos=p)
        tp = time.perf_counter() - inicio
        speedup = t1 / tp
        eficiencia = speedup / p * 100
        filas.append({"procesos": p, "tiempo_s": tp, "speedup": speedup, "eficiencia_%": eficiencia})
        print(f"p = {p}: {tp:.2f} s | speedup {speedup:.2f} | eficiencia {eficiencia:.1f} %")

    tabla = pd.DataFrame(filas).round(3)
    tabla.to_csv(TIEMPOS_DIR / "speedup.csv", index=False)
    print("\n", tabla.to_string(index=False))

    # Gráfica: speedup real vs. ideal (S = p) y eficiencia
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(tabla["procesos"], tabla["procesos"], "--", color="#6b6a63", linewidth=1.5, label="Ideal (S = p)")
    ax1.plot(tabla["procesos"], tabla["speedup"], "o-", color="#2a78d6", linewidth=2, markersize=7, label="Real")
    ax1.set_xlabel("Procesos")
    ax1.set_ylabel("Speedup")
    ax1.set_title("Speedup", loc="left")
    ax1.legend(frameon=False)

    ax2.plot(tabla["procesos"], tabla["eficiencia_%"], "o-", color="#2a78d6", linewidth=2, markersize=7)
    ax2.set_xlabel("Procesos")
    ax2.set_ylabel("Eficiencia (%)")
    ax2.set_ylim(0, 110)
    ax2.set_title("Eficiencia", loc="left")

    for ax in (ax1, ax2):
        ax.set_xticks(tabla["procesos"])
        ax.grid(axis="y", color="#e4e3dd")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"Extracción de características con multiprocessing.Pool ({N_IMAGENES} imágenes)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIGURAS_DIR / "speedup.png", dpi=150)
    print("\nGuardado en", TIEMPOS_DIR / "speedup.csv", "y", FIGURAS_DIR / "speedup.png")