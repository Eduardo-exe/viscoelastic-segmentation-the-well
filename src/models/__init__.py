"""
Módulo de modelos e arquiteturas de segmentação semântica 2D.
Disponibiliza U-Net, SegFormer e Mask2Former com interface unificada.
"""

from typing import Union
import torch.nn as nn

from .unet import UNet
from .segformer_wrapper import SegFormerWrapper
from .mask2former_wrapper import Mask2FormerWrapper


def build_model(
    name: str,
    in_channels: int = 4,
    num_classes: int = 1,
    **kwargs,
) -> nn.Module:
    """
    Instancia o modelo especificado com interface uniforme de forward pass (B, C, H, W) -> (B, 1, H, W).

    Args:
        name: Identificador da arquitetura ('unet', 'segformer', 'mask2former').
        in_channels: Quantidade de canais físicos de entrada.
        num_classes: Número de classes (padrão: 1 para binário).
    """
    name_clean = name.lower().strip()
    if name_clean == "unet":
        return UNet(in_channels=in_channels, out_channels=num_classes, **kwargs)
    elif name_clean == "segformer":
        return SegFormerWrapper(in_channels=in_channels, num_classes=num_classes, **kwargs)
    elif name_clean == "mask2former":
        # Mask2Former utiliza 2 classes para segmentação binária (background + foreground)
        m2f_classes = 2 if num_classes == 1 else num_classes
        return Mask2FormerWrapper(in_channels=in_channels, num_classes=m2f_classes, **kwargs)
    else:
        raise ValueError(f"Arquitetura '{name}' desconhecida. Opções: 'unet', 'segformer', 'mask2former'.")


__all__ = ["UNet", "SegFormerWrapper", "Mask2FormerWrapper", "build_model"]

