"""
Métodos de Pré-Processamento Numéricos (P1 a P5).
Garante que todos os parâmetros estatísticos (médias, desvios, percentis, mínimos e máximos)
sejam ajustados exclusivamente nos dados de treino (fit), prevenindo vazamento de dados (data leakage).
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
        # Formato esperado: (N, H, W, C) ou (H, W, C)
        # Agrega sobre todas as dimensões espaciais e amostrais, preservando apenas canais C
        if x.ndim == 4:
            self.mean = np.mean(x, axis=(0, 1, 2), keepdims=False)  # shape (C,)
            self.std = np.std(x, axis=(0, 1, 2), keepdims=False)    # shape (C,)
        elif x.ndim == 3:
            self.mean = np.mean(x, axis=(0, 1), keepdims=False)     # shape (C,)
            self.std = np.std(x, axis=(0, 1), keepdims=False)       # shape (C,)
        else:
            self.mean = np.mean(x)
            self.std = np.std(x)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("Normalizador não ajustado. Execute fit() primeiro.")
        return (x - self.mean) / (self.std + self.eps)


class P2MinMaxNormalizer(BaseNormalizer):
    """
    P2 — Min-Max Normalization.
    x_norm = (x - x_min) / (x_max - x_min + eps)
    Reescala os valores estritamente para o intervalo [feature_range[0], feature_range[1]].
    """

    def __init__(self, feature_range: Tuple[float, float] = (0.0, 1.0), eps: float = 1e-7):
        self.min_val = feature_range[0]
        self.max_val = feature_range[1]
        self.eps = eps
        self.data_min: Optional[np.ndarray] = None
        self.data_max: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "P2MinMaxNormalizer":
        if x.ndim == 4:
            self.data_min = np.min(x, axis=(0, 1, 2), keepdims=False)
            self.data_max = np.max(x, axis=(0, 1, 2), keepdims=False)
        elif x.ndim == 3:
            self.data_min = np.min(x, axis=(0, 1), keepdims=False)
            self.data_max = np.max(x, axis=(0, 1), keepdims=False)
        else:
            self.data_min = np.min(x)
            self.data_max = np.max(x)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.data_min is None or self.data_max is None:
            raise RuntimeError("Normalizador não ajustado. Execute fit() primeiro.")
        x_std = (x - self.data_min) / (self.data_max - self.data_min + self.eps)
        return x_std * (self.max_val - self.min_val) + self.min_val


class P3RobustNormalizer(BaseNormalizer):
    """
    P3 — Normalização Robusta.
    x_norm = (x - median) / (IQR + eps)
    Reduz a influência de outliers e descontinuidades abruptas.
    """

    def __init__(self, eps: float = 1e-7):
        self.eps = eps
        self.median: Optional[np.ndarray] = None
        self.iqr: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "P3RobustNormalizer":
        if x.ndim == 4:
            self.median = np.median(x, axis=(0, 1, 2), keepdims=False)
            q75 = np.percentile(x, 75, axis=(0, 1, 2), keepdims=False)
            q25 = np.percentile(x, 25, axis=(0, 1, 2), keepdims=False)
        elif x.ndim == 3:
            self.median = np.median(x, axis=(0, 1), keepdims=False)
            q75 = np.percentile(x, 75, axis=(0, 1), keepdims=False)
            q25 = np.percentile(x, 25, axis=(0, 1), keepdims=False)
        else:
            self.median = np.median(x)
            q75 = np.percentile(x, 75)
            q25 = np.percentile(x, 25)
        self.iqr = q75 - q25
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.median is None or self.iqr is None:
            raise RuntimeError("Normalizador não ajustado. Execute fit() primeiro.")
        return (x - self.median) / (self.iqr + self.eps)


class P4PercentileClippingNormalizer(BaseNormalizer):
    """
    P4 — Percentile Clipping seguido de Min-Max reescalonado.
    Trunca valores extremos abaixo de p_low e acima de p_high.
    """

    def __init__(self, p_low: float = 1.0, p_high: float = 99.0, eps: float = 1e-7):
        self.p_low = p_low
        self.p_high = p_high
        self.eps = eps
        self.val_low: Optional[np.ndarray] = None
        self.val_high: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "P4PercentileClippingNormalizer":
        if x.ndim == 4:
            self.val_low = np.percentile(x, self.p_low, axis=(0, 1, 2), keepdims=False)
            self.val_high = np.percentile(x, self.p_high, axis=(0, 1, 2), keepdims=False)
        elif x.ndim == 3:
            self.val_low = np.percentile(x, self.p_low, axis=(0, 1), keepdims=False)
            self.val_high = np.percentile(x, self.p_high, axis=(0, 1), keepdims=False)
        else:
            self.val_low = np.percentile(x, self.p_low)
            self.val_high = np.percentile(x, self.p_high)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.val_low is None or self.val_high is None:
            raise RuntimeError("Normalizador não ajustado. Execute fit() primeiro.")
        clipped = np.clip(x, self.val_low, self.val_high)
        # Reescalona linearmente para [0, 1]
        return (clipped - self.val_low) / (self.val_high - self.val_low + self.eps)


class P5LogTransformNormalizer(BaseNormalizer):
    """
    P5 — Transformação Logarítmica.
    Para dados estritamente não-negativos: log(x - x_min + 1)
    Para dados com valores negativos e positivos: sign(x) * log(1 + |x|)
    """

    def __init__(self, eps: float = 1e-7):
        self.eps = eps
        self.min_val: Optional[np.ndarray] = None
        self.is_strictly_non_negative: bool = False

    def fit(self, x: np.ndarray) -> "P5LogTransformNormalizer":
        if x.ndim == 4:
            self.min_val = np.min(x, axis=(0, 1, 2), keepdims=False)
        elif x.ndim == 3:
            self.min_val = np.min(x, axis=(0, 1), keepdims=False)
        else:
            self.min_val = np.min(x)
        self.is_strictly_non_negative = bool(np.all(self.min_val >= 0.0))
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.min_val is None:
            raise RuntimeError("Normalizador não ajustado. Execute fit() primeiro.")
        if self.is_strictly_non_negative:
            # Preserva campos puramente positivos como densidade ou energia cinética
            return np.log1p(x)
        else:
            # Preserva a simetria de campos com sinais bipolares como vorticidade ou momento
            return np.sign(x) * np.log1p(np.abs(x))
