"""Rutas y constantes compartidas por todo el proyecto."""
from pathlib import Path
import os

RAIZ = Path(__file__).resolve().parent.parent

# Carpeta con las imágenes de PlantVillage (subcarpetas tipo Tomato___Early_blight/)
DATA_DIR = Path(os.environ.get("PLANTVILLAGE_DIR", RAIZ / "data" / "plantvillage"))
TAMANO_IMG = None  # tamaño para la extracción de rasgos del Random Forest (None = 256x256 original)

DATASET_CSV = RAIZ / "data" / "dataset.csv"          # índice de las 54 305 imágenes (src/indice.py)
LEAF_MAP = RAIZ / "data" / "leaf-map.json"           # imagen -> hoja física (repo oficial de PlantVillage)
SPLIT_CSV = RAIZ / "data" / "split_tomate.csv"       # partición principal (por hoja)
SPLIT_INGENUO_CSV = RAIZ / "data" / "split_tomate_ingenuo.csv"  # partición por imagen (solo para medir la fuga)
CARACTERISTICAS_TOMATE = RAIZ / "data" / "caracteristicas_tomate.npy"
CACHE_DIR = RAIZ / "data" / "cache"

RESULTADOS = RAIZ / "resultados"
MODELOS_DIR = RESULTADOS / "modelos"
FIGURAS_DIR = RESULTADOS / "figuras"

ESPECIE = "Tomato"
SEMILLA_PARTICION = 42
SEMILLAS = [0, 1, 2]