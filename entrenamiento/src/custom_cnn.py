"""Red neuronal convolucional (CNN) construida desde cero en PyTorch.

Diseñada con fines educativos y como *baseline* sin pesos preentrenados para
comparar de forma justa contra modelos de *transfer learning* (`mobilenet_v3_large`,
`efficientnet_b0`, `resnet50`, `convnext_tiny`) bajo las mismas métricas y particiones.

Arquitectura (entrada 3 x 224 x 224):
  - Bloque 1:   3 ->  32 canales (residual + MaxPool2d -> 112 x 112)
  - Bloque 2:  32 ->  64 canales (residual + MaxPool2d ->  56 x  56)
  - Bloque 3:  64 -> 128 canales (residual + MaxPool2d ->  28 x  28)
  - Bloque 4: 128 -> 256 canales (residual + MaxPool2d ->  14 x  14)
  - Cabeza:   AdaptiveAvgPool2d(1) -> Flatten -> Dropout(0.3) -> Linear(256, num_classes)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResidualConvBlock(nn.Module):
    """Bloque convolucional residual con normalización por lotes y reducción espacial."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.act(out + identity)
        return self.pool(out)


class CustomLeafCNN(nn.Module):
    """CNN residual de 4 etapas entrenada desde cero para clasificación foliar."""

    def __init__(self, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ResidualConvBlock(3, 32),
            ResidualConvBlock(32, 64),
            ResidualConvBlock(64, 128),
            ResidualConvBlock(128, 256),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Devuelve (parámetros_totales, parámetros_entrenables)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
