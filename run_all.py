
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from src.config import PARTICION_CSV, PARTICION_INGENUA_CSV, SEMILLAS

MODELOS = ["cnn_simple", "resnet18_scratch", "resnet18_finetune"]
LRS = {"resnet18_finetune": [1e-3, 3e-4, 1e-4], "resnet18_scratch": [3e-3, 1e-3], "cnn_simple": [3e-3, 1e-3]}
EPOCAS = {"resnet18_finetune": 12, "resnet18_scratch": 30, "cnn_simple": 30}
PACIENCIA = {"resnet18_finetune": 3, "resnet18_scratch": 5, "cnn_simple": 5}
NOMBRES = {"random_forest": "Random Forest (rasgos)", "cnn_simple": "CNN simple",
           "resnet18_scratch": "ResNet-18 desde cero", "resnet18_finetune": "ResNet-18 fine-tuning"}


def correr(*args):
    print("\n$ python " + " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True)


def entrenar(a, modelo, semilla, lr, csv, salida, epocas):
    cmd = ["-m", "src.entrenar", "--modelo", modelo, "--semilla", semilla, "--lr", lr, "--csv", csv,
           "--salida", salida, "--epocas", epocas, "--paciencia", PACIENCIA[modelo],
           "--batch", a.batch, "--tam", a.tam, "--workers", a.workers]
    correr(*cmd, *(["--rapido"] if a.rapido else []))
    return json.loads((Path(salida) / "metricas.json").read_text())


def leer_metricas(carpeta):
    filas = [json.loads(f.read_text()) for f in sorted(Path(carpeta).glob("*/semilla_*/metricas.json"))]
    return pd.DataFrame(filas)


def markdown(df):
    """Tabla en Markdown sin depender de tabulate."""
    filas = [df.columns.tolist()] + df.astype(str).values.tolist()
    lineas = ["| " + " | ".join(map(str, f)) + " |" for f in filas]
    return "\n".join([lineas[0], "|" + "---|" * len(df.columns)] + lineas[1:])


def latex(df):
    """Tabla en LaTeX (tabular) sin depender de jinja2."""
    cuerpo = [" & ".join(map(str, f)) + r" \\" for f in df.astype(str).values.tolist()]
    return "\n".join([r"\begin{tabular}{l" + "c" * (len(df.columns) - 1) + "}", r"\hline",
                      " & ".join(df.columns) + r" \\", r"\hline", *cuerpo, r"\hline",
                      r"\end{tabular}"]).replace("±", r"$\pm$")


def media_desv(serie, dec=4):
    return f"{serie.mean():.{dec}f} ± {serie.std(ddof=1) if len(serie) > 1 else 0:.{dec}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rapido", action="store_true")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--tam", type=int, default=160)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--procesos", type=int, default=4, help="procesos para los rasgos del RF")
    p.add_argument("--modelos", nargs="+", default=MODELOS, choices=MODELOS)
    p.add_argument("--sin-busqueda", action="store_true", help="usar lr por defecto (ahorra tiempo)")
    p.add_argument("--sin-fuga", action="store_true")
    a = p.parse_args()
    t0 = time.time()

    epocas = {m: (2 if a.rapido else e) for m, e in EPOCAS.items()}
    lrs = {m: (v[:1] if a.rapido else v) for m, v in LRS.items()}
    base = Path("resultados/rapido" if a.rapido else "resultados/completo")
    rapido = ["--rapido"] if a.rapido else []

    # 0. partición
    if not PARTICION_CSV.exists():
        correr("-m", "src.particion")

    # 1. línea base
    correr("baseline_rf.py", "--csv", PARTICION_CSV, "--salida", base / "random_forest",
           "--procesos", a.procesos, *rapido)

    # 2. redes: búsqueda de lr en validación + 3 semillas
    elegido, busqueda = {}, []
    for m in a.modelos:
        if a.sin_busqueda:
            elegido[m] = 1e-4 if m == "resnet18_finetune" else 1e-3
        else:
            for lr in lrs[m]:
                r = entrenar(a, m, SEMILLAS[0], lr, PARTICION_CSV, base / "busqueda_lr" / m / f"lr_{lr:g}",
                             epocas[m])
                busqueda.append({"modelo": m, "lr": lr, "f1_val": r["f1_val"], "mejor_epoca": r["mejor_epoca"]})
            elegido[m] = max((b for b in busqueda if b["modelo"] == m), key=lambda b: b["f1_val"])["lr"]
        print(f"\n>>> {m}: lr elegido = {elegido[m]:g} (por F1 en validación)")
        for s in SEMILLAS:
            entrenar(a, m, s, elegido[m], PARTICION_CSV, base / m / f"semilla_{s}", epocas[m])
    if busqueda:
        pd.DataFrame(busqueda).to_csv(base / "busqueda_lr.csv", index=False)

    # 3. fuga: misma receta con la partición por imagen
    if not a.sin_fuga:
        hp = (base / "random_forest" / "hiperparametros.json").read_text()
        correr("baseline_rf.py", "--csv", PARTICION_INGENUA_CSV, "--salida",
               base.parent / f"fuga_{base.name}" / "random_forest", "--hiperparametros", hp,
               "--procesos", a.procesos, *rapido)
        if "resnet18_finetune" in a.modelos:
            for s in SEMILLAS:
                entrenar(a, "resnet18_finetune", s, elegido["resnet18_finetune"], PARTICION_INGENUA_CSV,
                         base.parent / f"fuga_{base.name}" / "resnet18_finetune" / f"semilla_{s}",
                         epocas["resnet18_finetune"])

    # 4. tablas
    met = leer_metricas(base)
    orden = [m for m in NOMBRES if m in set(met.modelo)]
    filas = []
    for m in orden:
        g = met[met.modelo == m]
        filas.append({"Modelo": NOMBRES[m], "F1 macro (prueba)": media_desv(g.f1_macro),
                      "Exactitud (prueba)": media_desv(g.accuracy),
                      "Tiempo de entrenamiento (s)": media_desv(g.tiempo_entrenamiento_s, 1),
                      "Hiperparámetros": (json.dumps(g.hiperparametros.iloc[0]) if m == "random_forest"
                                          else f"lr={elegido[m]:g}")})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(base / "tabla_principal.csv", index=False)
    (base / "tabla_principal.md").write_text(markdown(tabla), encoding="utf-8")
    (base / "tabla_principal.tex").write_text(latex(tabla.drop(columns=["Hiperparámetros"])), encoding="utf-8")
    # promedio por modelo con las columnas que espera src/figuras.py
    (met.groupby("modelo")[["accuracy", "f1_macro", "f1_weighted", "tiempo_entrenamiento_s"]].mean()
        .reindex(orden).reset_index().to_csv(base / "comparacion.csv", index=False))

    comparaciones = {}
    if "resnet18_finetune" in orden:
        ft = met[met.modelo == "resnet18_finetune"].f1_macro
        for otro in [m for m in orden if m != "resnet18_finetune"]:
            g = met[met.modelo == otro].f1_macro
            dif, ruido = ft.mean() - g.mean(), max(ft.std(), g.std())
            comparaciones[otro] = {"diferencia_f1": round(float(dif), 4),
                                   "desv_max": round(float(ruido), 4),
                                   "diferencia_mayor_a_2_desv": bool(abs(dif) > 2 * ruido)}
    if not a.sin_fuga:
        fuga = leer_metricas(base.parent / f"fuga_{base.name}")
        tf = pd.concat([met[met.modelo.isin(fuga.modelo)].assign(particion="por hoja (sin fuga)"),
                        fuga.assign(particion="por imagen (con fuga)")])
        tf = tf.groupby(["modelo", "particion"]).f1_macro.agg(["mean", "std"]).reset_index()
        tf.to_csv(base / "tabla_fuga.csv", index=False)
        print("\nFuga:\n" + markdown(tf.round(4)))

    # 5. figuras y Grad-CAM (código de Josué)
    correr("-m", "src.figuras", base)
    if "resnet18_finetune" in orden:
        correr("-m", "src.gradcam", "--pesos", base / "resnet18_finetune" / f"semilla_{SEMILLAS[0]}" / "modelo.pth",
               "--csv", PARTICION_CSV, "--salida", base / "gradcam")

    resumen = {"lr_elegido": elegido, "comparacion_vs_resnet18_finetune": comparaciones,
               "tam": a.tam, "batch": a.batch, "semillas": SEMILLAS, "tiempo_total_min": (time.time() - t0) / 60}
    (base / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + markdown(tabla))
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    print(f"\nListo. Resultados en {base}/")


if __name__ == "__main__":
    main()