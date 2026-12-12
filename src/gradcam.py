import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from matplotlib import colormaps

from src.modelos_cnn import crear_modelo
from src.datos_torch import obtener_transformacion


def cargar_modelo(ruta):
    checkpoint = torch.load(
        ruta, map_location="cpu",
        weights_only=True
    )

    modelo = crear_modelo(
        checkpoint["modelo"],
        len(checkpoint["clases"]),
        cargar_preentrenado=False
    )

    modelo.load_state_dict(checkpoint["state_dict"])
    modelo.eval()

    return modelo, checkpoint


def generar_gradcam(modelo, imagen, tam=128):

    datos = {}

    capa = (
        modelo.layer4[-1].conv2
        if hasattr(modelo, "layer4")
        else modelo.features[10]
    )

    def capturar(modulo, entrada, salida):
        datos["activaciones"] = salida.detach()

        salida.register_hook(
            lambda grad: datos.update(
                {"gradientes": grad.detach()}
            )
        )

    handle = capa.register_forward_hook(capturar)

    transform = obtener_transformacion(
        tam, entrenamiento=False
    )

    imagen = imagen.convert("RGB")
    tensor = transform(imagen).unsqueeze(0)

    try:
        with torch.enable_grad():

            modelo.zero_grad(set_to_none=True)

            logits = modelo(tensor)
            probabilidades = logits.softmax(dim=1)
            indice = int(probabilidades.argmax(1))

            logits[0, indice].backward()

        activaciones = datos["activaciones"]
        gradientes = datos["gradientes"]

        pesos = gradientes.mean(
            dim=(2, 3), keepdim=True
        )

        mapa = torch.relu(
            (pesos * activaciones).sum(dim=1)
        )[0]

        mapa = mapa - mapa.min()
        mapa = mapa / (mapa.max() + 1e-8)

        mapa = mapa.cpu().numpy()

        mapa = Image.fromarray(
            (mapa * 255).astype(np.uint8)
        ).resize(imagen.size, Image.Resampling.BILINEAR)

        mapa = np.asarray(mapa) / 255.0

        colores = colormaps["jet"](mapa)[..., :3]

        original = np.asarray(imagen) / 255.0

        fusion = (
            .60 * original + .40 * colores
        )

        resultado = Image.fromarray(
            (fusion.clip(0, 1) * 255).astype(np.uint8)
        )

        return (
            indice,
            probabilidades.detach()[0].cpu().numpy(),
            resultado
        )

    finally:
        handle.remove()


def main():

    import pandas as pd

    torch.set_num_threads(2)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pesos",
        default="resultados/piloto/resnet18_finetune/semilla_42/modelo.pth"
    )

    parser.add_argument("--csv", default="data/particion_local.csv")
    parser.add_argument("--salida", default="resultados/gradcam")

    args = parser.parse_args()

    modelo, checkpoint = cargar_modelo(args.pesos)

    datos = pd.read_csv(args.csv)
    datos = datos[datos.split == "test"]

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    registros = []

    for clase, grupo in datos.groupby("clase"):

        fila = grupo.sample(
            1, random_state=42
        ).iloc[0]

        with Image.open(
            Path("data/plantvillage") / fila.ruta
        ) as img:
            imagen = img.convert("RGB")

        indice, probs, mapa = generar_gradcam(
            modelo, imagen, checkpoint["tam"]
        )

        prediccion = checkpoint["clases"][indice]

        nombre = clase.replace(" ", "_")

        imagen.save(salida / f"{nombre}_original.png")
        mapa.save(salida / f"{nombre}_gradcam.png")

        registros.append({
            "real": clase,
            "prediccion": prediccion,
            "confianza": float(probs[indice]),
            "correcta": clase == prediccion,
            "ruta": fila.ruta
        })

        print(
            clase, "->", prediccion,
            f"({probs[indice]:.2%})"
        )

    pd.DataFrame(registros).to_csv(
        salida / "predicciones_gradcam.csv",
        index=False
    )

    print("GRAD-CAM FINALIZADO")


if __name__ == "__main__":
    main()