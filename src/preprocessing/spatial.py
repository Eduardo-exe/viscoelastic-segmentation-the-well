"""
Métodos de Pré-Processamento Espaciais e Multiescala (P6 a P10).
Aplica filtros espaciais canal a canal em tensores 2D (H, W, C) ou (B, H, W, C),
preservando a coerência das variáveis físicas e a dimensionalidade.
"""

from typing import Union
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter


def p6_gaussian_filter(x: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """
    P6 — Filtro Gaussiano.
    Suavização isotrópica linear aplicada canal a canal.
    """
    out = np.empty_like(x)
    if x.ndim == 3:  # (H, W, C)
        for c in range(x.shape[-1]):
            out[..., c] = gaussian_filter(x[..., c], sigma=sigma)
    elif x.ndim == 4:  # (B, H, W, C)
        for b in range(x.shape[0]):
            for c in range(x.shape[-1]):
                out[b, ..., c] = gaussian_filter(x[b, ..., c], sigma=sigma)
    elif x.ndim == 2:
        out = gaussian_filter(x, sigma=sigma)
    else:
        raise ValueError(f"Dimensão não suportada: {x.ndim}")
    return out


def p7_median_filter(x: np.ndarray, size: int = 3) -> np.ndarray:
    """
    P7 — Filtro de Mediana.
    Atenuação não-linear de ruído impulsivo (sal e pimenta) preservando bordas.
    """
    out = np.empty_like(x)
    if x.ndim == 3:
        for c in range(x.shape[-1]):
            out[..., c] = median_filter(x[..., c], size=size)
    elif x.ndim == 4:
        for b in range(x.shape[0]):
            for c in range(x.shape[-1]):
                out[b, ..., c] = median_filter(x[b, ..., c], size=size)
    elif x.ndim == 2:
        out = median_filter(x, size=size)
    else:
        raise ValueError(f"Dimensão não suportada: {x.ndim}")
    return out


def p8_bilateral_filter(
    x: np.ndarray, d: int = 5, sigma_color: float = 0.1, sigma_space: float = 3.0
) -> np.ndarray:
    """
    P8 — Filtro Bilateral.
    Suavização de texturas preservando descontinuidades bruscas (frentes de choque / interfaces).
    """
    import cv2

    out = np.empty_like(x, dtype=np.float32)

    def _apply_channel(ch: np.ndarray) -> np.ndarray:
        c_min, c_max = float(np.min(ch)), float(np.max(ch))
        rng = c_max - c_min + 1e-7
        # Normaliza temporariamente para [0, 1] em float32 para o OpenCV
        norm = ((ch - c_min) / rng).astype(np.float32)
        filtered = cv2.bilateralFilter(norm, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
        return filtered * rng + c_min

    if x.ndim == 3:
        for c in range(x.shape[-1]):
            out[..., c] = _apply_channel(x[..., c])
    elif x.ndim == 4:
        for b in range(x.shape[0]):
            for c in range(x.shape[-1]):
                out[b, ..., c] = _apply_channel(x[b, ..., c])
    elif x.ndim == 2:
        out = _apply_channel(x)
    else:
        raise ValueError(f"Dimensão não suportada: {x.ndim}")
    return out


def p9_anisotropic_diffusion(
    x: np.ndarray, n_iter: int = 5, kappa: float = 20.0, gamma: float = 0.1, option: int = 1
) -> np.ndarray:
    """
    P9 — Difusão Anisotrópica (Equação de Perona-Malik).
    Suaviza regiões homogêneas sem difundir através de grandes gradientes físicos (bordas).
    
    Conductivity:
      option 1: c = exp(-(nabla_I / kappa)^2)
      option 2: c = 1 / (1 + (nabla_I / kappa)^2)
    """
    out = np.empty_like(x, dtype=np.float32)

    def _diffuse_2d(img: np.ndarray) -> np.ndarray:
        im = img.astype(np.float32).copy()
        for _ in range(n_iter):
            # Diferenças finitas para as 4 direções ortogonais
            delta_n = np.zeros_like(im)
            delta_s = np.zeros_like(im)
            delta_e = np.zeros_like(im)
            delta_w = np.zeros_like(im)

            delta_n[:-1, :] = im[1:, :] - im[:-1, :]
            delta_s[1:, :] = im[:-1, :] - im[1:, :]
            delta_e[:, :-1] = im[:, 1:] - im[:, :-1]
            delta_w[:, 1:] = im[:, :-1] - im[:, 1:]

            if option == 1:
                c_n = np.exp(-((delta_n / kappa) ** 2))
                c_s = np.exp(-((delta_s / kappa) ** 2))
                c_e = np.exp(-((delta_e / kappa) ** 2))
                c_w = np.exp(-((delta_w / kappa) ** 2))
            else:
                c_n = 1.0 / (1.0 + (delta_n / kappa) ** 2)
                c_s = 1.0 / (1.0 + (delta_s / kappa) ** 2)
                c_e = 1.0 / (1.0 + (delta_e / kappa) ** 2)
                c_w = 1.0 / (1.0 + (delta_w / kappa) ** 2)

            im += gamma * (c_n * delta_n + c_s * delta_s + c_e * delta_e + c_w * delta_w)
        return im

    if x.ndim == 3:
        for c in range(x.shape[-1]):
            out[..., c] = _diffuse_2d(x[..., c])
    elif x.ndim == 4:
        for b in range(x.shape[0]):
            for c in range(x.shape[-1]):
                out[b, ..., c] = _diffuse_2d(x[b, ..., c])
    elif x.ndim == 2:
        out = _diffuse_2d(x)
    else:
        raise ValueError(f"Dimensão não suportada: {x.ndim}")
    return out


def p10_wavelet_denoising(
    x: np.ndarray, wavelet: str = "db4", mode: str = "soft"
) -> np.ndarray:
    """
    P10 — Denoising por Wavelets 2D.
    Decomposição discreta (DWT 2D) com limiarização BayesShrink de alta frequência.
    """
    from skimage.restoration import denoise_wavelet

    out = np.empty_like(x, dtype=np.float32)

    def _denoise_2d(img: np.ndarray) -> np.ndarray:
        c_min, c_max = float(np.min(img)), float(np.max(img))
        rng = c_max - c_min + 1e-7
        norm = (img - c_min) / rng
        res = denoise_wavelet(
            norm,
            wavelet=wavelet,
            mode=mode,
            method="BayesShrink",
            rescale_sigma=True,
            channel_axis=None,
        )
        return (res * rng + c_min).astype(np.float32)

    if x.ndim == 3:
        for c in range(x.shape[-1]):
            out[..., c] = _denoise_2d(x[..., c])
    elif x.ndim == 4:
        for b in range(x.shape[0]):
            for c in range(x.shape[-1]):
                out[b, ..., c] = _denoise_2d(x[b, ..., c])
    elif x.ndim == 2:
        out = _denoise_2d(x)
    else:
        raise ValueError(f"Dimensão não suportada: {x.ndim}")
    return out

