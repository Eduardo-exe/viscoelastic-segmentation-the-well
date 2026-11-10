"""
Métodos de Pós-Processamento Morfológicos e de Componentes Conexos (Q1 a Q7).
Opera sobre mapas de probabilidade previstos P in [0, 1] e máscaras binárias.
"""

from typing import Optional
import numpy as np
from scipy.ndimage import binary_fill_holes, binary_opening, binary_closing, generate_binary_structure
from skimage.morphology import remove_small_objects, remove_small_holes
from skimage.measure import label, regionprops


def q1_threshold(prob_map: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    Q1 — Limiarização direta de probabilidades.
    Converte mapa de probabilidade contínuo [0, 1] em máscara binária {0, 1}.
    """
    return (prob_map >= threshold).astype(np.uint8)


def q2_morphological_opening(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    """
    Q2 — Abertura Morfológica (Erosão seguida de Dilatação).
    Elimina pequenas saliências, pontes finas e ilhas espúrias de falso positivo.
    """
    import cv2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    return opened.astype(np.uint8)


def q3_morphological_closing(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    """
    Q3 — Fechamento Morfológico (Dilatação seguida de Erosão).
    Preenche pequenas lacunas, fendas e poros internos nas estruturas segmentadas.
    """
    import cv2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return closed.astype(np.uint8)


def q4_open_close(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    """
    Q4 — Abertura seguida de Fechamento.
    Combina a remoção de ruído periférico com o selamento de fendas internas.
    """
    opened = q2_morphological_opening(mask, radius=radius)
    return q3_morphological_closing(opened, radius=radius)


def q5_remove_small_components(mask: np.ndarray, min_size: int = 32) -> np.ndarray:
    """
    Q5 — Remoção de Componentes Conexos Pequenos.
    Elimina qualquer região contígua com área inferior a min_size pixels.
    """
    bool_mask = mask.astype(bool)
    try:
        cleaned = remove_small_objects(bool_mask, max_size=min_size - 1, connectivity=2)
    except TypeError:
        cleaned = remove_small_objects(bool_mask, min_size=min_size, connectivity=2)
    return cleaned.astype(np.uint8)


def q6_hole_filling(mask: np.ndarray, max_hole_size: Optional[int] = None) -> np.ndarray:
    """
    Q6 — Preenchimento de Buracos Internos.
    Preenche cavidades completamente enclausuradas pela classe 1.
    """
    bool_mask = mask.astype(bool)
    if max_hole_size is not None:
        filled = remove_small_holes(bool_mask, area_threshold=max_hole_size, connectivity=2)
    else:
        filled = binary_fill_holes(bool_mask)
    return filled.astype(np.uint8)


def q7_select_top_k_components(mask: np.ndarray, top_k: int = 5) -> np.ndarray:
    """
    Q7 — Seleção de Componentes Conexos Prioritários.
    Mantém apenas os top_k maiores componentes conectados em área.
    """
    labeled, num_features = label(mask, connectivity=2, return_num=True)
    if num_features <= top_k:
        return mask.astype(np.uint8)

    props = regionprops(labeled)
    # Ordena por área decrescente
    props_sorted = sorted(props, key=lambda p: p.area, reverse=True)
    valid_labels = {p.label for p in props_sorted[:top_k]}

    out = np.isin(labeled, list(valid_labels)).astype(np.uint8)
    return out
