"""Rutas y constantes compartidas por todo el proyecto."""
from pathlib import Path
import os

RAIZ = Path(__file__).resolve().parent.parent

# Carpeta con las imágenes de PlantVillage (subcarpetas tipo Tomato___Early_blight/)
DATA_DIR = Path(os.environ.get("PLANTVILLAGE_DIR", RAIZ / "data" / "plantvillage"))
TAMANO_IMG = None  # tamaño para la extracción de rasgos del Random Forest (None = 256x256 original)

DATASET_CSV = RAIZ / "data" / "dataset.csv"            # índice de las 54 305 imágenes (src/indice.py)
LEAF_MAP = RAIZ / "data" / "leaf-map.json"             # imagen -> hoja física (repo oficial de PlantVillage)
PARTICION_CSV = RAIZ / "data" / "particion.csv"        # partición final por hoja (10 clases)
PARTICION_INGENUA_CSV = RAIZ / "data" / "particion_ingenua.csv"  # por imagen, solo para medir la fuga
CARACTERISTICAS_TOMATE = RAIZ / "data" / "caracteristicas_tomate.npz"

RESULTADOS = RAIZ / "resultados"

ESPECIE = "Tomato"
SEMILLA_PARTICION = 42
SEMILLAS = [0, 1, 2]