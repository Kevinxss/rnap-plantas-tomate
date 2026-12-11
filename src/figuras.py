from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("resultados/piloto")
OUT = Path("resultados/figuras")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False
})

NOMBRES = {
    "cnn_simple": "CNN simple",
    "resnet18_finetune": "ResNet-18 Fine-tuning",
    "resnet18_scratch": "ResNet-18 Scratch"
}


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(OUT / nombre, bbox_inches="tight")
    plt.close(fig)
    print("Generada:", nombre)


def main():

    tabla = pd.read_csv(
        "resultados/comparacion_piloto.csv"
    )

    nombres = tabla.modelo.map(NOMBRES)
    x = np.arange(len(tabla))

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(x - .18, tabla.accuracy * 100,
           .36, label="Accuracy", color="#2563eb")

    ax.bar(x + .18, tabla.f1_macro * 100,
           .36, label="F1 macro", color="#0d9488")

    ax.set_xticks(x, nombres)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Porcentaje")
    ax.set_title("Comparacion de modelos - prueba piloto")
    ax.legend()

    for barras in ax.containers:
        ax.bar_label(barras, fmt="%.1f%%", padding=3)

    guardar(fig, "01_comparacion_modelos.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    barras = ax.bar(
        nombres,
        tabla.tiempo_entrenamiento_s,
        color=["#64748b", "#2563eb", "#0d9488"]
    )

    ax.bar_label(barras, fmt="%.2f s", padding=3)
    ax.set_ylabel("Segundos")
    ax.set_title("Tiempo de entrenamiento en CPU")
    ax.set_ylim(0, tabla.tiempo_entrenamiento_s.max() * 1.2)

    guardar(fig, "02_tiempos.png")

    for archivo in sorted(ROOT.rglob("historial.csv")):

        carpeta = archivo.parent
        modelo = carpeta.parent.name
        nombre = NOMBRES[modelo]
        h = pd.read_csv(archivo)

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.plot(h.epoca, h.loss_train, "o-",
                label="Entrenamiento")
        ax.plot(h.epoca, h.loss_val, "s-",
                label="Validacion")
        ax.set_xlabel("Epoca")
        ax.set_ylabel("Loss")
        ax.set_xticks(h.epoca)
        ax.set_title(nombre + " - perdida")
        ax.legend()

        guardar(fig, f"loss_{modelo}.png")

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.plot(h.epoca, h.accuracy_train, "o-",
                label="Accuracy train")
        ax.plot(h.epoca, h.accuracy_val, "s-",
                label="Accuracy val")
        ax.plot(h.epoca, h.f1_val, "^-",
                label="F1 validacion")

        ax.set_ylim(0, 1)
        ax.set_xticks(h.epoca)
        ax.set_xlabel("Epoca")
        ax.set_title(nombre + " - desempeno")
        ax.legend()

        guardar(fig, f"accuracy_{modelo}.png")

        cm = pd.read_csv(
            carpeta / "matriz_confusion.csv",
            index_col=0
        )

        clases = [
            c.replace("Tomato___", "")
             .replace("Tomato_", "")
             .replace("_", " ")
            for c in cm.index
        ]

        fig, ax = plt.subplots(figsize=(11, 8))
        matriz = cm.to_numpy()

        im = ax.imshow(matriz, cmap="Blues")
        fig.colorbar(im, ax=ax)

        ax.set_xticks(
            range(len(clases)), clases,
            rotation=60, ha="right"
        )

        ax.set_yticks(range(len(clases)), clases)

        for i in range(len(clases)):
            for j in range(len(clases)):
                ax.text(
                    j, i, matriz[i, j],
                    ha="center", va="center",
                    color="white"
                    if matriz[i, j] > matriz.max()/2
                    else "black"
                )

        ax.set_xlabel("Prediccion")
        ax.set_ylabel("Clase real")
        ax.set_title(nombre + " - matriz de confusion")

        guardar(fig, f"confusion_{modelo}.png")

        reporte = pd.read_csv(
            carpeta / "reporte_clases.csv",
            index_col=0
        )

        reporte = reporte[
            reporte.index.str.startswith("Tomato___")
        ]

        etiquetas = [
            c.replace("Tomato___", "")
             .replace("Tomato_", "")
             .replace("_", " ")
            for c in reporte.index
        ]

        fig, ax = plt.subplots(figsize=(10, 5))

        barras = ax.barh(
            etiquetas,
            reporte["f1-score"],
            color="#0d9488"
        )

        ax.bar_label(barras, fmt="%.2f", padding=3)
        ax.set_xlim(0, 1.12)
        ax.set_xlabel("F1-score")
        ax.set_title(nombre + " - F1 por clase")

        guardar(fig, f"f1_{modelo}.png")

    print("TODAS LAS FIGURAS GENERADAS")


if __name__ == "__main__":
    main()
