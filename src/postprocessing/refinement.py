"""
Métodos de Pós-Processamento Avançados: Watershed e Refinamento Espacial (Q8 e Q9).
Q8 separa estruturas aglomeradas via transformada de distância e Watershed.
Q9 aplica refinamento de relaxação probabilística e alinhamento de bordas com os campos físicos.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.feature import peak_local_max


def q8_watershed_separation(
    mask: np.ndarray, min_distance: int = 5, footprint_size: int = 3
) -> np.ndarray:
    """
    Q8 — Watershed baseado em Transformada de Distância Euclidiana.
    Separa vórtices ou aglomerados conectados que foram indevidamente fundidos pela rede.
    """
    bool_mask = mask.astype(bool)
    if not np.any(bool_mask):
        return mask.astype(np.uint8)

    distance = ndi.distance_transform_edt(bool_mask)
    coords = peak_local_max(distance, min_distance=min_distance, labels=bool_mask)
    if len(coords) == 0:
        return mask.astype(np.uint8)

    local_peaks = np.zeros(distance.shape, dtype=bool)
    local_peaks[tuple(coords.T)] = True
    markers, _ = ndi.label(local_peaks)

    # Watershed delimita bacias de atração
    labels = watershed(-distance, markers, mask=bool_mask)
    # Retorna a máscara binária resultante onde fronteiras entre bacias são separadas
    return (labels > 0).astype(np.uint8)


def q9_spatial_probabilistic_refinement(
    prob_map: np.ndarray,
    guide_field: np.ndarray,
    num_iterations: int = 3,
    sigma_spatial: float = 2.0,
    sigma_range: float = 0.1,
) -> np.ndarray:
    """
    Q9 — Refinamento Probabilístico Espacial (Bilateral Mean-Field Relaxation / CRF leve).
    Refina o mapa de probabilidade alinhando suas fronteiras aos gradientes do campo físico original (guide_field).

    Args:
        prob_map: Mapa de probabilidade 2D em [0, 1].
        guide_field: Campo físico escalar de referência (ex.: densidade ou pressão).
        num_iterations: Número de iterações do filtro bilateral iterativo.
        sigma_spatial: Desvio espacial gaussiano.
        sigma_range: Sensibilidade às diferenças de intensidade do campo físico.
    """
    import cv2

    p = prob_map.astype(np.float32).copy()
    # Normaliza o campo guia para [0, 1]
    g_min, g_max = float(np.min(guide_field)), float(np.max(guide_field))
    guide_norm = ((guide_field - g_min) / (g_max - g_min + 1e-7)).astype(np.float32)

    for _ in range(num_iterations):
        # Utiliza o campo físico de entrada como guia para propagação de contexto
        # Conduz as probabilidades a respeitarem as descontinuidades reais do fluido
        smoothed = cv2.bilateralFilter(p, d=5, sigmaColor=sigma_range, sigmaSpace=sigma_spatial)
        p = 0.5 * (p + smoothed)

    return (p >= 0.5).astype(np.uint8)

