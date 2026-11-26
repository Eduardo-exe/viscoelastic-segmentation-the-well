"""
Implementação da U-Net para segmentação de campos físicos 2D multicanais.
Arquitetura baseline convolucional com encoder-decoder e skip connections.
Suporta GroupNorm para garantir estabilidade com tamanhos de lote reduzidos (B=2, B=4) na GPU de 6GB.
"""

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv2D -> GroupNorm -> GELU/ReLU) * 2"""

    def __init__(self, in_channels: int, out_channels: int, num_groups: int = 8):
        super().__init__()
        # Ajusta número de grupos se out_channels for menor que num_groups
        groups1 = min(num_groups, out_channels)
        groups2 = min(num_groups, out_channels)

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups1, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups2, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net multicanal para segmentação semântica 2D de sistemas físicos.

    Args:
        in_channels: Número de canais de entrada do campo físico (ex.: 4 para rho, p, u, v).
        out_channels: Número de classes de saída (1 para segmentação binária com BCE).
        features: Lista de filtros em cada nível da pirâmide espacial (padrão: [32, 64, 128, 256]).
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 1,
        features: List[int] = None,
    ):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256]

        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder (Downsampling)
        curr_in = in_channels
        for feature in features:
            self.downs.append(DoubleConv(curr_in, feature))
            curr_in = feature

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # Decoder (Upsampling)
        for feature in reversed(features):
            self.ups.append(
                nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2)
            )
            self.ups.append(DoubleConv(feature * 2, feature))

        # Classificador final (1x1 conv)
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip_connections = []

        # Encoder pass
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        # Decoder pass com concatenação de skip connections
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip = skip_connections[idx // 2]

            # Garante compatibilidade de resolução espacial se dimensões forem ímpares
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)

            concat_x = torch.cat((skip, x), dim=1)
            x = self.ups[idx + 1](concat_x)

        logits = self.final_conv(x)
        return logits

