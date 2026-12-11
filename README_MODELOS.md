# Modelos neuronales y demostracion

## Contribucion de Josue

- DataLoaders y cache de imagenes.
- CNN simple.
- ResNet-18 con ajuste fino.
- ResNet-18 desde cero.
- Entrenamiento con early stopping y semillas.
- Metricas y figuras.
- Grad-CAM.
- Aplicacion Gradio.

## Entorno utilizado

- Python 3.12.16
- PyTorch 2.6.0
- Torchvision 0.21.0
- Scikit-learn 1.10.0
- Gradio 6.33.0

## Instalacion para CPU

    uv venv --python 3.12 .venv
    source .venv/bin/activate
    uv pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
    uv pip install -r requirements_neuronales.txt

## Ejecutar la aplicacion

    python app.py

Abrir http://127.0.0.1:7860

Los pesos del piloto se encuentran en resultados/piloto/.
No es necesario descargar el dataset para ejecutar la demo.

## Resultados piloto

| Modelo | Accuracy | F1 macro | Tiempo CPU |
|---|---:|---:|---:|
| CNN simple | 50.56% | 46.05% | 23.32 s |
| ResNet-18 Fine-tuning | 80.56% | 80.51% | 51.52 s |
| ResNet-18 Scratch | 49.44% | 44.67% | 48.84 s |

Configuracion:
- Semilla: 42.
- Epocas: 2.
- Resolucion: 128 x 128.
- Batch: 8.
- Optimizador: AdamW.
- Funcion de perdida: CrossEntropyLoss.
- Entrenamiento: 540 imagenes.
- Validacion: 180 imagenes.
- Prueba: 180 imagenes.

## Particion provisional

- Imagenes disponibles: 18160.
- Imagenes identificadas: 12815.
- Imagenes excluidas: 5345.
- Grupos de hojas identificados: 3205.
- Entrenamiento: 8968 imagenes.
- Validacion: 1924 imagenes.
- Prueba: 1923 imagenes.

No existe solapamiento entre los grupos identificados.

El piloto incluye nueve clases. Se excluyo Tomato Mosaic
Virus debido a la ausencia de correspondencias en el mapa.

La equivalencia de prefijos de Target Spot es provisional.

## Reproducir el piloto

Se necesita el dataset en data/plantvillage y
el archivo data/leaf-map.json.

    python preparar_particion_local.py

    python -m src.entrenar --modelo cnn_simple --rapido --epocas 2
    python -m src.entrenar --modelo resnet18_finetune --rapido --epocas 2
    python -m src.entrenar --modelo resnet18_scratch --rapido --epocas 2

    python -m src.figuras
    python -m src.gradcam

La tabla comparativa del piloto se incluye en resultados/.

## Limitaciones y pendientes

- Resultados preliminares, no definitivos.
- Falta integrar la particion definitiva de diez clases.
- Falta comparar contra Random Forest.
- Falta cuantificar la activacion de Grad-CAM en hoja y fondo.
- Una sola semilla y dos epocas no permiten conclusiones
  definitivas sobre la generalizacion de los modelos.
- La aplicacion no sustituye una evaluacion fitosanitaria.
