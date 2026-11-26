"""
Gerador de Ground Truth Físico para o dataset euler_multi_quadrants.
Extrai máscaras baseadas em propriedades das Equações de Euler 2D:
- Ondas de Choque (Gradiente de pressão relativo e compressão div(u) < 0)
- Interfaces de Cisalhamento / Vorticidade (|omega| > tau)
- Descontinuidades de Contato (|grad rho| > tau)
"""

from typing import Tuple, Optional
import numpy as np


def compute_gradients_2d(field: np.ndarray, dx: float = 1.0, dy: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Calcula gradientes espaciais 2D (df/dx, df/dy) via diferenças finitas centrais de segunda ordem."""
    grad_y, grad_x = np.gradient(field, dy, dx)
    return grad_x, grad_y


def compute_euler_velocities(density: np.ndarray, momentum_x: np.ndarray, momentum_y: np.ndarray, eps: float = 1e-7) -> Tuple[np.ndarray, np.ndarray]:
    """Deriva os campos de velocidade u e v a partir do momento m = rho * u."""
    u = momentum_x / (density + eps)
    v = momentum_y / (density + eps)
    return u, v


def generate_euler_shock_ground_truth(
    pressure: np.ndarray,
    density: np.ndarray,
    momentum_x: np.ndarray,
    momentum_y: np.ndarray,
    shock_threshold: float = 0.15,
    enforce_compression: bool = True,
    dx: float = 1.0,
    dy: float = 1.0,
    eps: float = 1e-7,
) -> np.ndarray:
    """
    Gera máscara de Ground Truth para frentes de choque em escoamento compressível.
    Critério: Sensor de choque de Jameson/Ducros modificado: ||grad p|| / p > tau_shock
    Com verificação opcional de compressão (divergência negativa de velocidade: div(u) < 0).

    Args:
        pressure: Campo escalar 2D de pressão (H, W).
        density: Campo escalar 2D de densidade (H, W).
        momentum_x: Campo vetorial de momento na direção X (H, W).
        momentum_y: Campo vetorial de momento na direção Y (H, W).
        shock_threshold: Limiar adimensional para ativação do sensor de choque.
        enforce_compression: Se True, restringe choques a zonas de compressão fluida (div(u) < 0).

    Returns:
        Máscara binária (H, W) com dtype uint8.
    """
    dp_dx, dp_dy = compute_gradients_2d(pressure, dx=dx, dy=dy)
    grad_p_norm = np.sqrt(dp_dx ** 2 + dp_dy ** 2)
    relative_grad_p = grad_p_norm / (np.abs(pressure) + eps)

    shock_cond = relative_grad_p > shock_threshold

    if enforce_compression:
        u, v = compute_euler_velocities(density, momentum_x, momentum_y, eps=eps)
        du_dx, _ = compute_gradients_2d(u, dx=dx, dy=dy)
        _, dv_dy = compute_gradients_2d(v, dx=dx, dy=dy)
        div_u = du_dx + dv_dy
        shock_cond = np.logical_and(shock_cond, div_u < 0)

    return shock_cond.astype(np.uint8)


def generate_euler_vorticity_ground_truth(
    density: np.ndarray,
    momentum_x: np.ndarray,
    momentum_y: np.ndarray,
    k_sigma: float = 2.0,
    tau_omega: Optional[float] = None,
    dx: float = 1.0,
    dy: float = 1.0,
    eps: float = 1e-7,
) -> np.ndarray:
    """
    Gera máscara de Ground Truth para regiões de alta vorticidade (estruturas de cisalhamento/vórtices).
    Critério: |omega| = |dv/dx - du/dy| > tau_omega
    """
    u, v = compute_euler_velocities(density, momentum_x, momentum_y, eps=eps)
    _, du_dy = compute_gradients_2d(u, dx=dx, dy=dy)
    dv_dx, _ = compute_gradients_2d(v, dx=dx, dy=dy)

    vorticity = dv_dx - du_dy
    abs_vort = np.abs(vorticity)

    if tau_omega is None:
        mean_v = float(np.mean(abs_vort))
        std_v = float(np.std(abs_vort))
        tau_omega = mean_v + k_sigma * std_v

    mask = (abs_vort > tau_omega).astype(np.uint8)
    return mask

