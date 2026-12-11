import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights


class CNNSimple(nn.Module):

    def __init__(self, num_clases=10):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_clases)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def crear_modelo(
    nombre,
    num_clases=10,
    cargar_preentrenado=True
):
    if nombre == "cnn_simple":
        return CNNSimple(num_clases)

    if nombre == "resnet18_finetune":
        pesos = (
            ResNet18_Weights.DEFAULT
            if cargar_preentrenado else None
        )
        modelo = resnet18(weights=pesos)

    elif nombre == "resnet18_scratch":
        modelo = resnet18(weights=None)

    else:
        raise ValueError(f"Modelo desconocido: {nombre}")

    modelo.fc = nn.Linear(
        modelo.fc.in_features,
        num_clases
    )

    return modelo


def contar_parametros(modelo):
    total = sum(p.numel() for p in modelo.parameters())

    entrenables = sum(
        p.numel()
        for p in modelo.parameters()
        if p.requires_grad
    )

    return total, entrenables
