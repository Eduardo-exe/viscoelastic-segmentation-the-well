"""
Avaliador do Grid Experimental de Pós-Processamentos (Q1 a Q10).
Executa as 10 técnicas de pós-processamento de forma vetorizada sobre as probabilidades armazenadas,
computando a tabela de resultados e gerando a matriz 10x10 comparativa (Pré x Pós).
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from src.metrics.segmentation import compute_binary_metrics
from src.metrics.temporal import compute_temporal_stability_metrics
from src.postprocessing.morphological import (
    q1_threshold,
    q2_morphological_opening,
    q3_morphological_closing,
    q4_open_close,
    q5_remove_small_components,
    q6_hole_filling,
    q7_select_top_k_components,
)
from src.postprocessing.refinement import (
    q8_watershed_separation,
    q9_spatial_probabilistic_refinement,
)
from src.postprocessing.temporal import q10_temporal_ema_filter


class PostprocessingGridEvaluator:
    """Aplica e avalia sistematicamente Q1 a Q10 sobre predições de probabilidade contínuas."""

    def __init__(self, prob_maps: np.ndarray, ground_truth: np.ndarray, guide_fields: Optional[np.ndarray] = None):
        """
        Args:
            prob_maps: Mapas de probabilidade previstos (N, H, W) com valores em [0, 1].
            ground_truth: Máscaras de referência reais (N, H, W) com valores em {0, 1}.
            guide_fields: Campos físicos originais opcionais (N, H, W) para Q9 (relaxação de bordas).
        """
        assert prob_maps.shape == ground_truth.shape, "Dimensões de prob_maps e ground_truth devem coincidir."
        self.prob_maps = prob_maps
        self.ground_truth = ground_truth
        self.guide_fields = guide_fields if guide_fields is not None else prob_maps

    def apply_single_method(self, q_id: str) -> np.ndarray:
        """Aplica o método de pós-processamento selecionado para todo o lote de predições."""
        N, H, W = self.prob_maps.shape
        out_masks = np.empty((N, H, W), dtype=np.uint8)

        # Base thresholded mask
        base_masks = (self.prob_maps >= 0.5).astype(np.uint8)

        if q_id == "Q1":
            return base_masks

        elif q_id == "Q2":
            for i in range(N):
                out_masks[i] = q2_morphological_opening(base_masks[i])

        elif q_id == "Q3":
            for i in range(N):
                out_masks[i] = q3_morphological_closing(base_masks[i])

        elif q_id == "Q4":
            for i in range(N):
                out_masks[i] = q4_open_close(base_masks[i])

        elif q_id == "Q5":
            for i in range(N):
                out_masks[i] = q5_remove_small_components(base_masks[i], min_size=32)

        elif q_id == "Q6":
            for i in range(N):
                out_masks[i] = q6_hole_filling(base_masks[i])

        elif q_id == "Q7":
            for i in range(N):
                out_masks[i] = q7_select_top_k_components(base_masks[i], top_k=5)

        elif q_id == "Q8":
            for i in range(N):
                out_masks[i] = q8_watershed_separation(base_masks[i])

        elif q_id == "Q9":
            for i in range(N):
                out_masks[i] = q9_spatial_probabilistic_refinement(
                    self.prob_maps[i], guide_field=self.guide_fields[i]
                )

        elif q_id == "Q10":
            # Aplica EMA temporal ao longo do eixo temporal
            out_masks = q10_temporal_ema_filter(self.prob_maps, alpha=0.7)

        else:
            raise ValueError(f"Método de pós-processamento {q_id} não reconhecido.")

        return out_masks

    def evaluate_all(
        self,
        dataset_name: str,
        prep_id: str,
        arch_name: str,
    ) -> pd.DataFrame:
        """
        Executa os 10 pós-processamentos (Q1 a Q10) e retorna DataFrame formatado para a tabela principal.
        """
        methods = [f"Q{i}" for i in range(1, 11)]
        records = []

        for q_id in methods:
            masks = self.apply_single_method(q_id)
            metrics = compute_binary_metrics(masks, self.ground_truth)
            t_metrics = compute_temporal_stability_metrics(masks)

            record = {
                "dataset": dataset_name,
                "preprocessing": prep_id,
                "architecture": arch_name,
                "postprocessing": q_id,
                "iou": metrics["iou"],
                "dice": metrics["dice"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "temporal_iou": t_metrics["temporal_iou_consistency"],
                "area_variation": t_metrics["mean_area_variation"],
                "centroid_disp": t_metrics["mean_centroid_displacement"],
            }
            records.append(record)

        return pd.DataFrame(records)
