"""
Gerador de Ground Truth Físico para viscoelastic_instability.

Segmenta regiões de alta deformação polimérica em escoamento viscoelástico 2D
(canal com solução diluída de polímeros, modelo FENE-P).

Critério principal: traço do tensor de conformação polimérica.
  tr(C) = C_xx + C_yy  (em 2D, c_zz é componente out-of-plane)

Regiões com tr(C) elevado indicam extensão significativa das cadeias poliméricas,
característica das instabilidades elasto-inerciais (EIT, CAR, SAR).

Critério alternativo: magnitude da vorticidade derivada do campo de velocidade.
"""

from typing import Optional
import numpy as np


def generate_polymer_stretch_ground_truth(
    c_xx: np.ndarray,
    c_yy: np.ndarray,
    stretch_percentile: float = 75.0,
) -> np.ndarray:
    """
    Gera máscara de segmentação de regiões de alta extensão polimérica.

    Critério: tr(C) = C_xx + C_yy > tau, onde tau é definido por percentil.

    Args:
        c_xx: Campo 2D do componente C_xx do tensor de conformação (H, W).
        c_yy: Campo 2D do componente C_yy do tensor de conformação (H, W).
        stretch_percentile: Percentil de corte para definir alta deformação.

    Returns:
        Máscara binária (H, W) com dtype uint8.
    """
    trace_c = c_xx + c_yy
    threshold = float(np.percentile(trace_c, stretch_percentile))
    mask = (trace_c > threshold).astype(np.uint8)
    return mask


def generate_vorticity_ground_truth(
    velocity_x: np.ndarray,
    velocity_y: np.ndarray,
    dx: float = 1.0,
    dy: float = 1.0,
    vorticity_percentile: float = 75.0,
) -> np.ndarray:
    """
    Gera máscara de segmentação de regiões de alta vorticidade.

    omega = dv/dx - du/dy

    Args:
        velocity_x: Campo 2D de velocidade horizontal u (H, W).
        velocity_y: Campo 2D de velocidade vertical v (H, W).
        dx: Espaçamento na direção x.
        dy: Espaçamento na direção y.
        vorticity_percentile: Percentil de magnitude de vorticidade para corte.

    Returns:
        Máscara binária (H, W) com dtype uint8.
    """
    dvdx = np.gradient(velocity_y, dx, axis=1)
    dudy = np.gradient(velocity_x, dy, axis=0)
    vorticity = dvdx - dudy
    vort_mag = np.abs(vorticity)

    threshold = float(np.percentile(vort_mag, vorticity_percentile))
    mask = (vort_mag > threshold).astype(np.uint8)
    return mask
