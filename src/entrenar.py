import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.datos_torch import crear_dataloaders
from src.modelos_cnn import crear_modelo


def fijar_semilla(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ejecutar_epoca(modelo, loader, perdida, dispositivo,
                   optimizador=None):

    entrenamiento = optimizador is not None
    modelo.train(entrenamiento)

    total = 0
    reales, predichas = [], []

    with torch.set_grad_enabled(entrenamiento):

        for x, y in loader:
            x, y = x.to(dispositivo), y.to(dispositivo)

            if entrenamiento:
                optimizador.zero_grad()

            logits = modelo(x)
            loss = perdida(logits, y)

            if entrenamiento:
                loss.backward()
                optimizador.step()

            total += loss.item() * y.size(0)

            reales.extend(y.cpu().tolist())
            predichas.extend(logits.argmax(1).cpu().tolist())

    return total / len(reales), reales, predichas


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--modelo", default="cnn_simple",
        choices=[
            "cnn_simple",
            "resnet18_finetune",
            "resnet18_scratch"
        ])

    parser.add_argument("--epocas", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--tam", type=int, default=128)
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--paciencia", type=int, default=3)
    parser.add_argument("--csv", default="data/particion_local.csv")
    parser.add_argument("--rapido", action="store_true")
    parser.add_argument("--lr", type=float, default=None,
                        help="tasa de aprendizaje (por defecto 1e-4 fine-tune, 1e-3 el resto)")
    parser.add_argument("--salida", default=None,
                        help="carpeta de resultados (por defecto resultados/<modo>/<modelo>/semilla_<s>)")
    parser.add_argument("--workers", type=int, default=0,
                        help="procesos del DataLoader")

    args = parser.parse_args()

    torch.set_num_threads(3)
    fijar_semilla(args.semilla)

    dispositivo = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    loaders, clases = crear_dataloaders(
        csv=args.csv,
        batch_size=args.batch,
        tam=args.tam,
        rapido=args.rapido,
        semilla=args.semilla,
        num_workers=args.workers
    )

    modelo = crear_modelo(
        args.modelo,
        num_clases=len(clases)
    ).to(dispositivo)

    perdida = nn.CrossEntropyLoss()

    lr = args.lr or (0.0001 if args.modelo == "resnet18_finetune" else 0.001)

    optimizador = torch.optim.AdamW(
        modelo.parameters(), lr=lr
    )

    modo = "piloto" if args.rapido else "completo"

    salida = Path(
        args.salida or f"resultados/{modo}/{args.modelo}/semilla_{args.semilla}"
    )
    salida.mkdir(parents=True, exist_ok=True)

    historial = []
    mejor_f1 = -1
    mejor_estado = None
    mejor_epoca = 0
    espera = 0
    inicio = time.time()

    print("Modelo:", args.modelo)
    print("Dispositivo:", dispositivo)
    print("Modo:", modo)
    print("Clases:", len(clases))

    for epoca in range(1, args.epocas + 1):

        lt, yt, pt = ejecutar_epoca(
            modelo, loaders["train"], perdida,
            dispositivo, optimizador
        )

        lv, yv, pv = ejecutar_epoca(
            modelo, loaders["val"], perdida,
            dispositivo
        )

        f1 = f1_score(
            yv, pv, average="macro",
            labels=list(range(len(clases))),
            zero_division=0
        )

        historial.append({
            "epoca": epoca,
            "loss_train": lt,
            "loss_val": lv,
            "accuracy_train": accuracy_score(yt, pt),
            "accuracy_val": accuracy_score(yv, pv),
            "f1_val": f1
        })

        print(
            f"Epoca {epoca}/{args.epocas} | "
            f"Loss train: {lt:.4f} | "
            f"Loss val: {lv:.4f} | "
            f"F1 val: {f1:.4f}",
            flush=True
        )

        if f1 > mejor_f1:
            mejor_f1 = f1
            mejor_epoca = epoca
            mejor_estado = {
                k: v.detach().cpu().clone()
                for k, v in modelo.state_dict().items()
            }
            espera = 0
        else:
            espera += 1

            if espera >= args.paciencia:
                print("Early stopping")
                break

    tiempo_entrenamiento = time.time() - inicio

    modelo.load_state_dict(mejor_estado)

    _, y, pred = ejecutar_epoca(
        modelo, loaders["test"], perdida,
        dispositivo
    )

    etiquetas = list(range(len(clases)))

    metricas = {
        "modelo": args.modelo,
        "modo": modo,
        "semilla": args.semilla,
        "tam_imagen": args.tam,
        "learning_rate": lr,
        "mejor_epoca": mejor_epoca,
        "f1_val": mejor_f1,
        "epocas_corridas": len(historial),
        "accuracy": accuracy_score(y, pred),
        "f1_macro": f1_score(
            y, pred, average="macro",
            labels=etiquetas, zero_division=0
        ),
        "f1_weighted": f1_score(
            y, pred, average="weighted",
            labels=etiquetas, zero_division=0
        ),
        "tiempo_entrenamiento_s": tiempo_entrenamiento,
        "n_test": len(y)
    }

    reporte = classification_report(
        y, pred,
        labels=etiquetas,
        target_names=clases,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(historial).to_csv(
        salida / "historial.csv", index=False
    )

    pd.DataFrame(reporte).T.to_csv(
        salida / "reporte_clases.csv"
    )

    pd.DataFrame(
        confusion_matrix(y, pred, labels=etiquetas),
        index=clases, columns=clases
    ).to_csv(salida / "matriz_confusion.csv")

    pd.DataFrame({
        "real": y,
        "prediccion": pred
    }).to_csv(salida / "predicciones.csv", index=False)

    (salida / "metricas.json").write_text(
        json.dumps(metricas, indent=2)
    )

    torch.save({
        "modelo": args.modelo,
        "clases": clases,
        "tam": args.tam,
        "state_dict": mejor_estado,
        "modo": modo
    }, salida / "modelo.pth")

    print(json.dumps(metricas, indent=2))
    print("Resultados:", salida)
    print("ENTRENAMIENTO FINALIZADO")


if __name__ == "__main__":
    main()