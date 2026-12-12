from pathlib import Path
from functools import lru_cache

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from src.config import DATA_DIR


MEDIA = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


@lru_cache(maxsize=64)
def cargar_imagen(ruta, tam):
    with Image.open(ruta) as img:
        return img.convert("RGB").resize((tam, tam))


def obtener_transformacion(tam=128, entrenamiento=False):
    operaciones = [transforms.Resize((tam, tam))]

    if entrenamiento:
        operaciones.extend([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15)
        ])

    operaciones.extend([
        transforms.ToTensor(),
        transforms.Normalize(MEDIA, STD)
    ])

    return transforms.Compose(operaciones)


class TomatoDataset(Dataset):

    def __init__(self, datos, clases, tam=128, entrenamiento=False):
        self.datos = datos.reset_index(drop=True)
        self.clases = list(clases)
        self.indices = {
            clase: i for i, clase in enumerate(clases)
        }

        self.tam = tam

        self.transform = obtener_transformacion(
            tam, entrenamiento
        )

    def __len__(self):
        return len(self.datos)

    def __getitem__(self, idx):
        fila = self.datos.iloc[idx]

        ruta = DATA_DIR / fila["ruta"]

        imagen = cargar_imagen(
            str(ruta), self.tam
        ).copy()

        return self.transform(imagen), self.indices[fila["clase"]]


def crear_dataloaders(
    csv="data/particion_local.csv",
    batch_size=8,
    tam=128,
    rapido=False,
    semilla=42,
    num_workers =0 
):
    datos = pd.read_csv(csv)
    clases = sorted(datos["clase"].unique())

    loaders = {}

    for split in ["train", "val", "test"]:
        subset = datos[datos["split"] == split]

        if rapido:
            limite = 60 if split == "train" else 20

            subset = pd.concat([
                grupo.sample(
                    n=min(limite, len(grupo)),
                    random_state=semilla
                )
                for _, grupo in subset.groupby("clase")
            ], ignore_index=True)

        dataset = TomatoDataset(
            subset, clases, tam,
            entrenamiento=(split == "train")
        )

        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(semilla)
        )

    return loaders, clases
