"""
Wrapper para arquitetura SegFormer (Hugging Face Transformers)
Adaptado para campos físicos multicanais 2D com saída em resolução total (H, W).
"""

from typing import Optional, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation


class SegFormerWrapper(nn.Module):
    """
    SegFormer para segmentação semântica de campos físicos contínuos.

    Args:
        in_channels: Quantidade de campos físicos de entrada (ex.: 4 para rho, p, u, v).
        num_classes: Número de classes (1 para binário com BCE/Dice, ou K para multiclasse).
        depths: Profundidades das 4 etapas do encoder hierárquico MixTransformer.
        hidden_sizes: Dimensões dos canais nos 4 blocos MiT.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 1,
        depths: Optional[List[int]] = None,
        hidden_sizes: Optional[List[int]] = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        # Configuração padrão baseada no MiT-B0 (rápido e compatível com 6GB VRAM)
        if depths is None:
            depths = [2, 2, 2, 2]
        if hidden_sizes is None:
            hidden_sizes = [32, 64, 160, 256]

        self.config = SegformerConfig(
            num_channels=in_channels,
            num_labels=num_classes,
            depths=depths,
            hidden_sizes=hidden_sizes,
            decoder_hidden_size=256,
        )
        self.model = SegformerForSemanticSegmentation(self.config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Tensor (B, C, H, W)
        Returns:
            Logits interpolados na resolução espacial nativa (B, num_classes, H, W)
        """
        orig_h, orig_w = x.shape[2], x.shape[3]
        out = self.model(pixel_values=x)
        # SegFormer decodifica em 1/4 da resolução nativa; interpolação bilinear recupera H, W
        logits = F.interpolate(
            out.logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False
        )
        return logits

