

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import RAIZ

TIEMPOS_DIR = RAIZ / "resultados" / "tiempos"
FIGURAS_DIR = RAIZ / "resultados" / "figuras"

EXPERIMENTOS = {
    "mpi_extraccion": "Extracción (MPI)",
    "mpi_grid_search": "Grid Search (MPI)",
    "pool_grid_search": "Grid Search (Pool)",
}
COLORES = ["#2a78d6", "#eb6834", "#1f9e6e"]


def resumir(nombre):
    tabla = pd.read_csv(TIEMPOS_DIR / f"{nombre}.csv")
    agrupado = tabla.groupby("procesos")["tiempo_total_s"].agg(["mean", "std", "count"]).reset_index()
    agrupado.columns = ["procesos", "tiempo_s", "desv_s", "repeticiones"]
    if 1 not in agrupado["procesos"].values:
        raise ValueError(f"{nombre}: falta la corrida con 1 proceso (T1)")
    t1 = agrupado.loc[agrupado.procesos == 1, "tiempo_s"].iloc[0]
    p = agrupado["procesos"]
    agrupado["speedup"] = t1 / agrupado["tiempo_s"]
    agrupado["eficiencia_%"] = agrupado["speedup"] / p * 100
    # Karp-Flatt: fracción serial estimada e = (1/S - 1/p) / (1 - 1/p), solo para p > 1
    agrupado["fraccion_serial"] = ((1 / agrupado["speedup"] - 1 / p) / (1 - 1 / p)).where(p > 1)
    agrupado.insert(0, "experimento", EXPERIMENTOS[nombre])
    return agrupado


if __name__ == "__main__":
    FIGURAS_DIR.mkdir(parents=True, exist_ok=True)
    tablas = [resumir(n) for n in EXPERIMENTOS if (TIEMPOS_DIR / f"{n}.csv").exists()]
    if not tablas:
        raise SystemExit("No hay tiempos todavía en resultados/tiempos/")
    resumen = pd.concat(tablas, ignore_index=True)
    resumen.round(4).to_csv(TIEMPOS_DIR / "resumen_speedup.csv", index=False)
    print(resumen.round(3).to_string(index=False))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    p_max = resumen["procesos"].max()
    ax1.plot([1, p_max], [1, p_max], "--", color="#6b6a63", linewidth=1.5, label="Ideal (S = p)")
    for (nombre, t), color in zip(resumen.groupby("experimento", sort=False), COLORES):
        ax1.plot(t["procesos"], t["speedup"], "o-", color=color, linewidth=2, label=nombre)
        ax2.plot(t["procesos"], t["eficiencia_%"], "o-", color=color, linewidth=2, label=nombre)
    ax1.set(xlabel="Procesos", ylabel="Speedup")
    ax2.set(xlabel="Procesos", ylabel="Eficiencia (%)", ylim=(0, 110))
    ax1.set_title("Speedup", loc="left")
    ax2.set_title("Eficiencia", loc="left")
    for ax in (ax1, ax2):
        ax.set_xticks(sorted(resumen["procesos"].unique()))
        ax.grid(axis="y", color="#e4e3dd")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURAS_DIR / "speedup_mpi.png", dpi=150)
    print("\nGuardado en", TIEMPOS_DIR / "resumen_speedup.csv", "y", FIGURAS_DIR / "speedup_mpi.png")