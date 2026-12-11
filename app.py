from pathlib import Path

import gradio as gr
import torch

from src.gradcam import cargar_modelo, generar_gradcam


torch.set_num_threads(2)

ROOT = Path("resultados/piloto")

MODELOS = {
    "ResNet-18 Fine-tuning": "resnet18_finetune",
    "ResNet-18 desde cero": "resnet18_scratch",
    "CNN simple": "cnn_simple"
}

CACHE = {}


def obtener_modelo(nombre):

    if nombre not in CACHE:

        ruta = (
            ROOT / MODELOS[nombre]
            / "semilla_42" / "modelo.pth"
        )

        if not ruta.exists():
            raise gr.Error("No se encontraron los pesos.")

        CACHE[nombre] = cargar_modelo(ruta)

    return CACHE[nombre]


def clasificar(imagen, nombre):

    if imagen is None:
        raise gr.Error("Selecciona una imagen.")

    modelo, checkpoint = obtener_modelo(nombre)

    indice, probs, gradcam = generar_gradcam(
        modelo, imagen, checkpoint["tam"]
    )

    clases = checkpoint["clases"]

    predicciones = {
        c.replace("Tomato___", "")
         .replace("_", " "): float(p)
        for c, p in zip(clases, probs)
    }

    clase = clases[indice].replace(
        "Tomato___", ""
    ).replace("_", " ")

    mensaje = (
        f"### Resultado: {clase}\n"
        f"**Puntuacion del modelo:** "
        f"{probs[indice]:.2%}\n\n"
        f"**Modelo:** {nombre}\n\n"
        "Prototipo experimental de nueve clases. "
        "No sustituye una evaluacion fitosanitaria."
    )

    return predicciones, gradcam, mensaje


with gr.Blocks(
    title="Clasificador de enfermedades del tomate"
) as demo:

    gr.Markdown(
        "# Clasificacion de enfermedades del tomate\n"
        "### Redes Neuronales - Proyecto final\n"
        "PlantVillage | CNN | ResNet-18 | Grad-CAM\n\n"
        "Carga una fotografia de una hoja para "
        "obtener una prediccion y su mapa de activacion.\n\n"
        "**Modo piloto: nueve clases.**"
    )

    with gr.Row():

        with gr.Column():

            imagen = gr.Image(
                type="pil",
                label="Imagen de la hoja"
            )

            modelo = gr.Dropdown(
                choices=list(MODELOS),
                value="ResNet-18 Fine-tuning",
                label="Seleccionar modelo"
            )

            boton = gr.Button(
                "Clasificar imagen",
                variant="primary"
            )

        with gr.Column():

            resultado = gr.Label(
                num_top_classes=5,
                label="Predicciones"
            )

            mapa = gr.Image(
                label="Visualizacion Grad-CAM"
            )

            descripcion = gr.Markdown()

    boton.click(
        fn=clasificar,
        inputs=[imagen, modelo],
        outputs=[resultado, mapa, descripcion]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False
    )
