"""
Métodos de Pré-Processamento Numéricos (P1 a P5) conforme o Protocolo Padrão.
Garante que todos os parâmetros estatísticos (médias, desvios, RMS, percentis, mínimos e máximos)
sejam ajustados exclusivamente nos dados de treino (fit), prevenindo vazamento de dados (data leakage).

Mapeamento oficial do protocolo:
- P1: Z-score normalization
- P2: RMS normalization
- P3: Robust scaling (median/IQR)
- P4: Min-Max normalization
- P5: Percentile clipping
"""

from typing import Optional, Tuple
import numpy as np


class BaseNormalizer:
    """Classe base para normalizadores numéricos com interface scikit-learn (fit/transform)."""

    def fit(self, x: np.ndarray) -> "BaseNormalizer":
        raise NotImplementedError

    def transform(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


def _reduce_axes(x: np.ndarray) -> Optional[Tuple[int, ...]]:
    if x.ndim == 4:
        return (0, 1, 2)
    if x.ndim == 3:
        return (0, 1)
    return None


class P1ZScoreNormalizer(BaseNormalizer):
    """
    P1 — Z-score Normalization.
    x_norm = (x - mu) / (sigma + eps)
    Calculado por canal espacial sobre as amostras de treino.
    """

    def __init__(self, eps: float = 1e-7):
        self.eps = eps
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "P1ZScoreNormalizer":
        axes = _reduce_axes(x)
        self.mean = np.mean(x, axis=axes, keepdims=False)
        self.std = np.std(x, axis=axes, keepdims=False)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("Normalizador não ajustado. Execute fit() primeiro.")
        return ((x - self.mean) / (self.std + self.eps)).astype(np.float32)


class P2RMSNormalizer(BaseNormalizer):
    """
    P2 — RMS Normalization.
    x_norm = x / (rms + eps), onde rms = sqrt(mean(x^2)).
    Escala pela magnitude RMS por canal; útil para preservar sinais e amplitudes relativas.
    """

    def __init__(self, eps: float = 1e-7):
        self.eps = eps
        self.rms: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "P2RMSNormalizer":
        axes = _reduce_axes(x)
        self.rms = np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=axes, keepdims=False)).astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.rms is None:
            raise RuntimeError("Normalizador não ajustado. Execute fit() primeiro.")
        return (x / (self.rms + self.eps)).astype(np.float32)


class P3RobustNormalizer(BaseNormalizer):
    """
    P3 — Normalização Robusta (median/IQR).
    x_norm = (x - median) / (IQR + eps)
    Reduz a influência de outliers e descontinuidades abruptas.
    """

    def __init__(self, eps: float = 1e-7):
        self.eps = eps
        self.median: Optional[np.ndarray] = None
        self.iqr: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "P3RobustNormalizer":
        axes = _reduce_axes(x)
        self.median = np.median(x, axis=axes, keepdims=False)
        q75 = np.percentile(x, 75, axis=axes, keepdims=False)
        q25 = np.percentile(x, 25, axis=axes, keepdims=False)
        self.iqr = q75 - q25
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.median is None or self.iqr is None:
            raise RuntimeError("Normalizador não ajustado. Execute fit() primeiro.")
        return ((x - self.median) / (self.iqr + self.eps)).astype(np.float32)


class P4MinMaxNormalizer(BaseNormalizer):
    """
    P4 — Min-Max Normalization.
    x_norm = (x - x_min) / (x_max - x_min + eps)
    Reescala os valores para o intervalo [feature_range[0], feature_range[1]].
    """

    def __init__(self, feature_range: Tuple[float, float] = (0.0, 1.0), eps: float = 1e-7):
        self.min_val = feature_range[0]
        self.max_val = feature_range[1]
        self.eps = eps
        self.data_min: Optional[np.ndarray] = None
        self.data_max: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "P4MinMaxNormalizer":
        axes = _reduce_axes(x)
        self.data_min = np.min(x, axis=axes, keepdims=False)
        self.data_max = np.max(x, axis=axes, keepdims=False)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.data_min is None or self.data_max is None:
            raise RuntimeError("Normalizador não ajustado. Execute fit() primeiro.")
        x_std = (x - self.data_min) / (self.data_max - self.data_min + self.eps)
        return (x_std * (self.max_val - self.min_val) + self.min_val).astype(np.float32)


class P5PercentileClippingNormalizer(BaseNormalizer):
    """
    P5 — Percentile Clipping seguido de reescalonamento linear para [0, 1].
    Trunca valores extremos abaixo de p_low e acima de p_high (calculados no treino).
    """

    def __init__(self, p_low: float = 1.0, p_high: float = 99.0, eps: float = 1e-7):
        self.p_low = p_low
        self.p_high = p_high
        self.eps = eps
        self.val_low: Optional[np.ndarray] = None
        self.val_high: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "P5PercentileClippingNormalizer":
        axes = _reduce_axes(x)
        self.val_low = np.percentile(x, self.p_low, axis=axes, keepdims=False)
        self.val_high = np.percentile(x, self.p_high, axis=axes, keepdims=False)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.val_low is None or self.val_high is None:
            raise RuntimeError("Normalizador não ajustado. Execute fit() primeiro.")
        clipped = np.clip(x, self.val_low, self.val_high)
        return ((clipped - self.val_low) / (self.val_high - self.val_low + self.eps)).astype(np.float32)


# Aliases de retrocompatibilidade
P2MinMaxNormalizer = P4MinMaxNormalizer
P4PercentileClippingNormalizer = P5PercentileClippingNormalizer
