"""
Wrapper para arquitetura Mask2Former (Hugging Face Transformers).
Adaptado para campos físicos multicanais 2D com saída em resolução total (H, W).
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, SwinConfig


class Mask2FormerWrapper(nn.Module):
    """
    Mask2Former para segmentação semântica baseada em consultas de máscaras (Mask Attention).

    Args:
        in_channels: Quantidade de canais físicos de entrada (ex.: 4 para rho, p, u, v).
        num_classes: Número de classes (padrão 2 para segmentação binária: 0=fundo, 1=estrutura física).
        num_queries: Quantidade de consultas de objetos/máscaras (padrão: 50 para eficiência em 6GB).
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 2,
        num_queries: int = 100,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        # Configuração padrão robusta Mask2Former com backbone adaptado para múltiplos canais
        self.config = Mask2FormerConfig(
            num_labels=num_classes,
            num_queries=num_queries,
        )
        self.config.backbone_config.num_channels = in_channels
        self.model = Mask2FormerForUniversalSegmentation(self.config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Tensor (B, C, H, W)
        Returns:
            Logits de segmentação interpolados na resolução nativa (B, 1, H, W)
        """
        orig_h, orig_w = x.shape[2], x.shape[3]
        out = self.model(pixel_values=x)

        class_queries_logits = out.class_queries_logits  # (B, Q, num_classes + 1)
        masks_queries_logits = out.masks_queries_logits  # (B, Q, H/4, W/4)

        # Interpola máscaras de consulta para a resolução de entrada
        masks_queries = F.interpolate(
            masks_queries_logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False
        )

        # Remove a classe nula de fundo (último índice)
        masks_classes = class_queries_logits.softmax(dim=-1)[..., :-1]
        masks_probs = masks_queries.sigmoid()

        # Agregação semântica oficial do Mask2Former: (B, Q, C) x (B, Q, H, W) -> (B, C, H, W)
        semantic_scores = torch.einsum("bqc, bqhw -> bchw", masks_classes, masks_probs)

        if self.num_classes == 2:
            # Para segmentação binária, extrai o canal de primeiro plano (classe 1)
            # Converte probabilidade para logits: logit = log(p / (1 - p + eps))
            fg_prob = torch.clamp(semantic_scores[:, 1:2, ...], min=1e-6, max=1.0 - 1e-6)
            logits = torch.log(fg_prob / (1.0 - fg_prob))
            return logits

        return semantic_scores
