"""MLP e CNN usadas nos seis experimentos controlados.

A CNN termina em global average pooling para que o número de parâmetros
não dependa da resolução de entrada.
"""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, altura: int, largura: int, n_classes: int = 6, dropout: float = 0.3):
        super().__init__()
        entrada = altura * largura * 3
        self.rede = nn.Sequential(
            nn.Flatten(),
            nn.Linear(entrada, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rede(x)


class CNN(nn.Module):
    def __init__(self, n_classes: int = 6, dropout: float = 0.3):
        super().__init__()
        self.blocos = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classificador = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.blocos(x)
        x = self.pool(x)
        return self.classificador(x)


def criar_modelo(tipo: str, altura: int, largura: int) -> nn.Module:
    if tipo == "mlp":
        return MLP(altura, largura)
    if tipo == "cnn":
        return CNN()
    raise ValueError(f"Modelo desconhecido: {tipo}")


def contar_parametros(modelo: nn.Module) -> int:
    return sum(p.numel() for p in modelo.parameters())
