"""
Métricas de avaliação temporal para sequências de máscaras de segmentação 2D.
Avalia estabilidade física temporal, coerência entre quadros consecutivos e dinâmicas de área/centroide.
"""

from typing import Dict, List, Optional
import numpy as np


def compute_centroid(mask: np.ndarray) -> Optional[np.ndarray]:
    """Calcula as coordenadas (y, x) do centroide da máscara binária."""
    y_indices, x_indices = np.nonzero(mask > 0.5)
    if len(y_indices) == 0:
        return None
    return np.array([np.mean(y_indices), np.mean(x_indices)], dtype=np.float32)


def compute_temporal_stability_metrics(
    sequence_masks: np.ndarray,
    eps: float = 1e-7,
    trajectory_lengths: Optional[List[int]] = None,
) -> Dict[str, float]:
    """
    Avalia a consistência temporal de uma ou mais trajetórias de máscaras (T, H, W).

    Args:
        sequence_masks: Array binário 3D de formato (T, H, W) com valores em {0, 1}.
        eps: Constante de estabilidade numérica.
        trajectory_lengths: Lista opcional com o comprimento de cada trajetória concatenada,
            garantindo que transições artificiais entre simulações distintas sejam ignoradas.

    Returns:
        Dicionário com:
          - 'temporal_iou_consistency': IoU médio entre quadros consecutivos t e t-1.
          - 'mean_area_variation': Variação percentual média da área entre quadros.
          - 'mean_centroid_displacement': Deslocamento euclidiano médio do centroide.
    """
    T, H, W = sequence_masks.shape
    if T < 2:
        return {
            "temporal_iou_consistency": 1.0,
            "mean_area_variation": 0.0,
            "mean_centroid_displacement": 0.0,
        }

    lengths = trajectory_lengths if trajectory_lengths is not None else [T]
    assert sum(lengths) == T, f"Soma de trajectory_lengths ({sum(lengths)}) difere de T ({T})."

    iou_consecutive: List[float] = []
    area_variations: List[float] = []
    centroid_shifts: List[float] = []

    offset = 0
    for seg_len in lengths:
        for t in range(1, seg_len):
            m_prev = (sequence_masks[offset + t - 1] > 0.5).astype(np.float32)
            m_curr = (sequence_masks[offset + t] > 0.5).astype(np.float32)

            area_prev = float(np.sum(m_prev))
            area_curr = float(np.sum(m_curr))

            # 1. IoU entre quadros consecutivos
            inter = float(np.sum(m_prev * m_curr))
            union = float(np.sum((m_prev + m_curr) > 0))
            if union == 0:
                iou_consecutive.append(1.0)
            else:
                iou_consecutive.append(inter / (union + eps))

            # 2. Variação relativa de área
            if area_prev == 0 and area_curr == 0:
                area_variations.append(0.0)
            else:
                area_var = abs(area_curr - area_prev) / (max(area_prev, area_curr) + eps)
                area_variations.append(area_var)

            # 3. Deslocamento do centroide
            c_prev = compute_centroid(m_prev)
            c_curr = compute_centroid(m_curr)
            if c_prev is not None and c_curr is not None:
                disp = float(np.linalg.norm(c_curr - c_prev))
                centroid_shifts.append(disp)
        offset += seg_len

    return {
        "temporal_iou_consistency": float(np.mean(iou_consecutive)) if iou_consecutive else 1.0,
        "mean_area_variation": float(np.mean(area_variations)) if area_variations else 0.0,
        "mean_centroid_displacement": float(np.mean(centroid_shifts)) if centroid_shifts else 0.0,
    }

