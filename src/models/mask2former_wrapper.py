"""
Wrapper para arquitetura Mask2Former (Hugging Face Transformers).
Adaptado para campos físicos multicanais 2D com saída em resolução total (H, W).
Inclui padding automático (sem upscaling) para resoluções menores que 224px (ex: 128x128)
e conversão numérica segura em FP32 para evitar overflow/NaN em Mixed Precision (AMP FP16).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation


class Mask2FormerWrapper(nn.Module):
    """
    Mask2Former para segmentação semântica baseada em consultas de máscaras (Mask Attention).

    Args:
        in_channels: Quantidade de canais físicos de entrada (ex.: 4 para p, c_zz, u, v).
        num_classes: Número de classes (padrão 2 para segmentação binária: 0=fundo, 1=estrutura física).
        num_queries: Quantidade de consultas de objetos/máscaras (padrão: 100).
        min_size: Tamanho espacial mínimo exigido pelo backbone Swin (padding sem upscaling).
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 2,
        num_queries: int = 100,
        min_size: int = 224,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.min_size = min_size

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
            Logits de segmentação na resolução nativa (B, 1, H, W)
        """
        orig_h, orig_w = x.shape[2], x.shape[3]

        # Padding (sem upscaling!) se menor que min_size ou não múltiplo de 32
        target_h = max(orig_h, self.min_size)
        target_w = max(orig_w, self.min_size)
        target_h = ((target_h + 31) // 32) * 32
        target_w = ((target_w + 31) // 32) * 32

        pad_h = target_h - orig_h
        pad_w = target_w - orig_w
        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
        else:
            x_in = x

        out = self.model(pixel_values=x_in)

        # Desabilita autocast para toda a agregação semântica e conversão em logits.
        # Sem isso, autocast reconverte tensores FP32 para FP16 em einsum/log,
        # causando overflow (inf) quando fg_prob ≈ 0 ou ≈ 1 em precisão half.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            class_queries_logits = out.class_queries_logits.float()  # (B, Q, num_classes + 1)
            masks_queries_logits = out.masks_queries_logits.float()  # (B, Q, H'/4, W'/4)

            masks_queries = F.interpolate(
                masks_queries_logits, size=(target_h, target_w), mode="bilinear", align_corners=False
            )

            # Recorta de volta para a resolução original (remove padding)
            if pad_h > 0 or pad_w > 0:
                masks_queries = masks_queries[:, :, :orig_h, :orig_w]

            masks_classes = class_queries_logits.softmax(dim=-1)[..., :-1]  # (B, Q, C)

            # Agrega os logits espaciais ponderados pela probabilidade de classe de cada query.
            # Evita somar probabilidades de 100 queries acima de 1.0 (que saturaria clamp/log e zeraria gradientes).
            semantic_logits = torch.einsum("bqc, bqhw -> bchw", masks_classes, masks_queries)

            if self.num_classes == 2:
                return semantic_logits[:, 1:2, ...] - semantic_logits[:, 0:1, ...]

            return semantic_logits
