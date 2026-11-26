"""
Avaliador do Grid Experimental de Pós-Processamentos conforme Protocolo Padrão.
Inclui Baseline + 5 técnicas padrão (Q1 a Q5) calibradas na validação e congeladas para o teste:
- BASELINE: limiarização padrão (tau = 0.5) sem pós-processamento
- Q1: Threshold optimization (limiar selecionado na validação)
- Q2: Morphological opening
- Q3: Morphological closing
- Q4: Connected-component filtering (área mínima selecionada na validação)
- Q5: Temporal consistency filtering (EMA ao longo da trajetória)
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.metrics.segmentation import compute_binary_metrics
from src.metrics.temporal import compute_temporal_stability_metrics
from src.postprocessing.morphological import (
    q1_threshold,
    q2_morphological_opening,
    q3_morphological_closing,
    q5_remove_small_components,
)
from src.postprocessing.temporal import q10_temporal_ema_filter


class PostprocessingGridEvaluator:
    """Aplica e avalia BASELINE + Q1 a Q5 sobre predições de probabilidade contínuas."""

    def __init__(
        self,
        prob_maps: np.ndarray,
        ground_truth: np.ndarray,
        calibrated_params: Optional[Dict[str, Dict]] = None,
        trajectory_lengths: Optional[List[int]] = None,
    ):
        assert prob_maps.shape == ground_truth.shape, "Dimensões de prob_maps e ground_truth devem coincidir."
        self.prob_maps = prob_maps
        self.ground_truth = ground_truth
        self.trajectory_lengths = trajectory_lengths
        self.params = calibrated_params or {
            "BASELINE": {"threshold": 0.5},
            "Q1": {"threshold": 0.5},
            "Q2": {"radius": 1},
            "Q3": {"radius": 1},
            "Q4": {"min_size": 16},
            "Q5": {"alpha": 0.7},
        }

    @staticmethod
    def calibrate_on_validation(
        val_probs: np.ndarray,
        val_gt: np.ndarray,
        trajectory_lengths: Optional[List[int]] = None,
    ) -> Dict[str, Dict]:
        """
        Seleciona os melhores hiperparâmetros de pós-processamento no conjunto de validação
        (antes de congelar e avaliar no conjunto de teste).
        """
        params: Dict[str, Dict] = {"BASELINE": {"threshold": 0.5}}

        # Q1: Threshold optimization
        best_th, best_dice = 0.5, -1.0
        for th in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
            m = compute_binary_metrics(val_probs >= th, val_gt)
            if m["dice"] > best_dice:
                best_dice = m["dice"]
                best_th = th
        params["Q1"] = {"threshold": best_th}

        base_masks = (val_probs >= best_th).astype(np.uint8)
        N = len(base_masks)

        # Q2: Morphological opening radius
        best_r2, best_d2 = 1, -1.0
        for r in [1, 2]:
            out = np.stack([q2_morphological_opening(base_masks[i], radius=r) for i in range(N)])
            d = compute_binary_metrics(out, val_gt)["dice"]
            if d > best_d2:
                best_d2, best_r2 = d, r
        params["Q2"] = {"radius": best_r2, "threshold": best_th}

        # Q3: Morphological closing radius
        best_r3, best_d3 = 1, -1.0
        for r in [1, 2]:
            out = np.stack([q3_morphological_closing(base_masks[i], radius=r) for i in range(N)])
            d = compute_binary_metrics(out, val_gt)["dice"]
            if d > best_d3:
                best_d3, best_r3 = d, r
        params["Q3"] = {"radius": best_r3, "threshold": best_th}

        # Q4: Connected-component filtering min_size
        best_ms, best_d4 = 16, -1.0
        for ms in [8, 16, 32, 64]:
            out = np.stack([q5_remove_small_components(base_masks[i], min_size=ms) for i in range(N)])
            d = compute_binary_metrics(out, val_gt)["dice"]
            if d > best_d4:
                best_d4, best_ms = d, ms
        params["Q4"] = {"min_size": best_ms, "threshold": best_th}

        # Q5: Temporal consistency filtering (EMA alpha)
        best_alpha, best_d5 = 0.7, -1.0
        for alpha in [0.5, 0.7, 0.85]:
            out = q10_temporal_ema_filter(
                val_probs, alpha=alpha, threshold=best_th, trajectory_lengths=trajectory_lengths
            )
            d = compute_binary_metrics(out, val_gt)["dice"]
            if d > best_d5:
                best_d5, best_alpha = d, alpha
        params["Q5"] = {"alpha": best_alpha, "threshold": best_th}

        return params

    def apply_single_method(self, q_id: str) -> Tuple[np.ndarray, Dict]:
        N, H, W = self.prob_maps.shape
        p = self.params.get(q_id, {})

        if q_id == "BASELINE":
            th = p.get("threshold", 0.5)
            return q1_threshold(self.prob_maps, threshold=th), {"threshold": th}

        elif q_id == "Q1":
            th = p.get("threshold", 0.5)
            return q1_threshold(self.prob_maps, threshold=th), {"threshold": th}

        elif q_id == "Q2":
            th = p.get("threshold", 0.5)
            r = p.get("radius", 1)
            base = q1_threshold(self.prob_maps, threshold=th)
            out = np.stack([q2_morphological_opening(base[i], radius=r) for i in range(N)])
            return out, {"radius": r, "threshold": th}

        elif q_id == "Q3":
            th = p.get("threshold", 0.5)
            r = p.get("radius", 1)
            base = q1_threshold(self.prob_maps, threshold=th)
            out = np.stack([q3_morphological_closing(base[i], radius=r) for i in range(N)])
            return out, {"radius": r, "threshold": th}

        elif q_id == "Q4":
            th = p.get("threshold", 0.5)
            ms = p.get("min_size", 16)
            base = q1_threshold(self.prob_maps, threshold=th)
            out = np.stack([q5_remove_small_components(base[i], min_size=ms) for i in range(N)])
            return out, {"min_size": ms, "threshold": th}

        elif q_id == "Q5":
            th = p.get("threshold", 0.5)
            alpha = p.get("alpha", 0.7)
            out = q10_temporal_ema_filter(
                self.prob_maps, alpha=alpha, threshold=th, trajectory_lengths=self.trajectory_lengths
            )
            return out, {"alpha": alpha, "threshold": th}

        else:
            raise ValueError(f"Método de pós-processamento {q_id} não reconhecido.")

    def evaluate_all(
        self,
        dataset_name: str,
        prep_id: str,
        arch_name: str,
        extra_metadata: Optional[Dict] = None,
    ) -> pd.DataFrame:
        """
        Executa BASELINE + Q1..Q5 e retorna DataFrame com as colunas padrão do protocolo.
        """
        methods = ["BASELINE", "Q1", "Q2", "Q3", "Q4", "Q5"]
        records = []
        meta = extra_metadata or {}

        for q_id in methods:
            masks, used_params = self.apply_single_method(q_id)
            metrics = compute_binary_metrics(masks, self.ground_truth)
            t_metrics = compute_temporal_stability_metrics(
                masks, trajectory_lengths=self.trajectory_lengths
            )

            record = {
                "dataset": dataset_name,
                "dataset_variant": meta.get("dataset_variant", ""),
                "trajectory_split": meta.get("trajectory_split", ""),
                "resolution_original": meta.get("resolution_original", ""),
                "resolution_used": meta.get("resolution_used", ""),
                "sample_budget_gb": meta.get("sample_budget_gb", ""),
                "preprocessing_id": prep_id,
                "preprocessing_params": meta.get("preprocessing_params", ""),
                "architecture": arch_name,
                "epochs": meta.get("epochs", 20),
                "best_epoch": meta.get("best_epoch", ""),
                "seed": meta.get("seed", 42),
                "postprocessing_id": q_id,
                "postprocessing_params": str(used_params),
                "IoU": metrics["iou"],
                "Dice": metrics["dice"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "temporal_iou": t_metrics["temporal_iou_consistency"],
                "area_variation": t_metrics["mean_area_variation"],
                "centroid_disp": t_metrics["mean_centroid_displacement"],
                "latency_ms": meta.get("latency_ms", ""),
                "peak_memory": meta.get("peak_memory", ""),
                "notes": meta.get("notes", ""),
            }
            records.append(record)

        return pd.DataFrame(records)
