"""
Gerador de Ground Truth Físico para turbulent_radiative_layer_2D.
Segmenta condensações de nuvens densas e filamentos térmicos resfriados
produzidos por instabilidade térmica radiativa em camadas turbulentas.
Critério: Densidade elevada (rho > tau_rho) associada a baixas temperaturas relativas (T ~ P/rho < tau_T).
"""

from typing import Tuple, Optional
import numpy as np


def generate_radiative_cloud_ground_truth(
    density: np.ndarray,
    pressure: np.ndarray,
    density_percentile: float = 75.0,
    temp_threshold: Optional[float] = None,
    eps: float = 1e-7,
) -> np.ndarray:
    """
    Gera máscara de segmentação de nuvens densas resfriadas por processos radiativos.

    Args:
        density: Campo 2D de densidade (H, W).
        pressure: Campo 2D de pressão (H, W).
        density_percentile: Percentil de corte da densidade para considerar alta densidade.
        temp_threshold: Limiar de temperatura adimensionada (T = P / rho). Se None, usa mediana.

    Returns:
        Máscara binária (H, W) com dtype uint8.
    """
    temp = pressure / (density + eps)

    rho_thresh = float(np.percentile(density, density_percentile))
    if temp_threshold is None:
        temp_threshold = float(np.median(temp))

    cloud_mask = np.logical_and(density > rho_thresh, temp < temp_threshold)
    return cloud_mask.astype(np.uint8)

