"""
Método de Pós-Processamento Temporal (Q10).
Aplica filtragem recursiva (EMA - Exponential Moving Average) ou janela móvel
ao longo da dimensão temporal para suprimir cintilações (flicker) e oscilações de alta frequência.
"""

from typing import List, Optional
import numpy as np


def q10_temporal_ema_filter(
    prob_sequence: np.ndarray,
    alpha: float = 0.7,
    threshold: float = 0.5,
    trajectory_lengths: Optional[List[int]] = None,
) -> np.ndarray:
    """
    Q10 — Filtragem Temporal por Média Móvel Exponencial (EMA).

    Args:
        prob_sequence: Sequência temporal de mapas de probabilidade 3D (T, H, W).
        alpha: Fator de persistência da predição atual (1.0 = sem filtro, 0.0 = congelado).
        threshold: Limiar final para binarização.
        trajectory_lengths: Lista opcional com o número de passos de cada trajetória
            concatenada ao longo do eixo 0. Quando informada, reinicia o estado da EMA
            no início de cada trajetória para não vazar contexto entre simulações.

    Returns:
        Sequência temporal de máscaras binárias (T, H, W) com valores em {0, 1}.
    """
    T, H, W = prob_sequence.shape
    smoothed_probs = np.empty_like(prob_sequence, dtype=np.float32)

    lengths = trajectory_lengths if trajectory_lengths is not None else [T]
    assert sum(lengths) == T, f"Soma de trajectory_lengths ({sum(lengths)}) difere de T ({T})."

    offset = 0
    for seg_len in lengths:
        if seg_len <= 0:
            continue
        s_t = prob_sequence[offset].astype(np.float32)
        smoothed_probs[offset] = s_t
        for t in range(1, seg_len):
            p_t = prob_sequence[offset + t].astype(np.float32)
            s_t = alpha * p_t + (1.0 - alpha) * s_t
            smoothed_probs[offset + t] = s_t
        offset += seg_len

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

