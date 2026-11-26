"""
Métricas de avaliação de segmentação semântica 2D.
Cálculo vetorizado em NumPy e PyTorch para IoU, Dice, Precision e Recall,
com suporte opcional a valid_mask para ignorar pixels de padding.
"""

from typing import Dict, Optional, Union
import numpy as np
import torch


def compute_binary_metrics(
    y_pred: Union[np.ndarray, torch.Tensor],
    y_true: Union[np.ndarray, torch.Tensor],
    valid_mask: Optional[Union[np.ndarray, torch.Tensor]] = None,
    eps: float = 1e-7,
) -> Dict[str, float]:
    """
    Calcula IoU, Dice, Precision e Recall para predições binárias (0 ou 1).

    Args:
        y_pred: Máscara binária prevista (H, W) ou (B, H, W) com valores em {0, 1}.
        y_true: Máscara de referência ground truth com formato compatível.
        valid_mask: Máscara booleana opcional (1 = pixel válido, 0 = padding a ignorar).
        eps: Constante de estabilidade numérica contra divisão por zero.

    Returns:
        Dicionário contendo {'iou', 'dice', 'precision', 'recall'}.
    """
    if isinstance(y_pred, torch.Tensor):
        pred_flat = (y_pred > 0.5).reshape(-1).float()
        true_flat = (y_true > 0.5).reshape(-1).float()
        if valid_mask is not None:
            v = (valid_mask > 0.5).reshape(-1).bool()
            pred_flat = pred_flat[v]
            true_flat = true_flat[v]

        tp = (pred_flat * true_flat).sum().item()
        fp = (pred_flat * (1.0 - true_flat)).sum().item()
        fn = ((1.0 - pred_flat) * true_flat).sum().item()
    else:
        pred_flat = (np.asarray(y_pred) > 0.5).ravel().astype(np.float32)
        true_flat = (np.asarray(y_true) > 0.5).ravel().astype(np.float32)
        if valid_mask is not None:
            v = (np.asarray(valid_mask) > 0.5).ravel()
            pred_flat = pred_flat[v]
            true_flat = true_flat[v]

        tp = float(np.sum(pred_flat * true_flat))
        fp = float(np.sum(pred_flat * (1.0 - true_flat)))
        fn = float(np.sum((1.0 - pred_flat) * true_flat))

    intersection = tp
    union = tp + fp + fn

    iou = (intersection + eps) / (union + eps)
    dice = (2.0 * intersection + eps) / (2.0 * tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)

    if tp == 0 and fp == 0 and fn == 0:
        iou, dice, precision, recall = 1.0, 1.0, 1.0, 1.0

    return {
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
    }
