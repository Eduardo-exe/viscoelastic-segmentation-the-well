"""
Método de Pós-Processamento Temporal (Q10).
Aplica filtragem recursiva (EMA - Exponential Moving Average) ou janela móvel
ao longo da dimensão temporal para suprimir cintilações (flicker) e oscilações de alta frequência.
"""

from typing import Optional
import numpy as np


def q10_temporal_ema_filter(
    prob_sequence: np.ndarray,
    alpha: float = 0.7,
    threshold: float = 0.5,
) -> np.ndarray:
    """
    Q10 — Filtragem Temporal por Média Móvel Exponencial (EMA).

    Args:
        prob_sequence: Sequência temporal de mapas de probabilidade 3D (T, H, W).
        alpha: Fator de persistência da predição atual (1.0 = sem filtro, 0.0 = congelado).
        threshold: Limiar final para binarização.

    Returns:
        Sequência temporal de máscaras binárias (T, H, W) com valores em {0, 1}.
    """
    T, H, W = prob_sequence.shape
    smoothed_probs = np.empty_like(prob_sequence, dtype=np.float32)

    s_t = prob_sequence[0].astype(np.float32)
    smoothed_probs[0] = s_t

    for t in range(1, T):
        p_t = prob_sequence[t].astype(np.float32)
        s_t = alpha * p_t + (1.0 - alpha) * s_t
        smoothed_probs[t] = s_t

    return (smoothed_probs >= threshold).astype(np.uint8)


def q10_temporal_median_filter(
    mask_sequence: np.ndarray,
    window_size: int = 3,
) -> np.ndarray:
    """
    Variante de Q10 por mediana temporal em janela deslizante (rejeita ruídos transitórios de 1 quadro).
    """
    from scipy.ndimage import median_filter
    return (median_filter(mask_sequence.astype(np.float32), size=(window_size, 1, 1)) >= 0.5).astype(np.uint8)
