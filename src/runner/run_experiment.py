"""
Orquestrador Principal de Experimentos conforme Protocolo Padrão.
Executa o pipeline completo:
1. Carregamento e reamostragem (teto 128px) dos dados físicos e Ground Truth
2. Aplicação do Pré-processamento (P1 a P10 + baseline) ajustado apenas no treino
3. Treinamento da Arquitetura (U-Net, SegFormer ou Mask2Former) por 20 épocas fixas
   com seleção do melhor checkpoint na validação (best_model.pt)
4. Inferência e salvamento das probabilidades contínuas
5. Calibração na validação e avaliação no teste do grid BASELINE + Q1 a Q5
6. Consolidação e exportação dos resultados no CSV padrão do protocolo
"""

from typing import Optional, Dict, List
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.well_loader import PhysicsSegmentationDataset
from src.preprocessing.numerical import (
    P1ZScoreNormalizer,
    P2RMSNormalizer,
    P3RobustNormalizer,
    P4MinMaxNormalizer,
    P5PercentileClippingNormalizer,
)
from src.preprocessing.spatial import (
    p6_gaussian_filter,
    p7_median_filter,
    p8_bilateral_filter,
    p9_anisotropic_diffusion,
    p10_wavelet_denoising,
)
from src.models import build_model
from src.pipeline.trainer import ModelTrainer
from src.pipeline.grid_evaluator import PostprocessingGridEvaluator


def _make_spatial_prep(spatial_fn):
    """Ajusta Z-score uma única vez no treino e aplica filtro espacial."""
    def _factory(train: np.ndarray):
        norm = P1ZScoreNormalizer().fit(train)
        return lambda x: spatial_fn(norm.transform(x))
    return _factory


PREPROCESSORS = {
    "P1": lambda train: P1ZScoreNormalizer().fit(train).transform,
    "P2": lambda train: P2RMSNormalizer().fit(train).transform,
    "P3": lambda train: P3RobustNormalizer().fit(train).transform,
    "P4": lambda train: P4MinMaxNormalizer().fit(train).transform,
    "P5": lambda train: P5PercentileClippingNormalizer().fit(train).transform,
    "P6": _make_spatial_prep(p6_gaussian_filter),
    "P7": _make_spatial_prep(p7_median_filter),
    "P8": _make_spatial_prep(p8_bilateral_filter),
    "P9": _make_spatial_prep(p9_anisotropic_diffusion),
    "P10": _make_spatial_prep(p10_wavelet_denoising),
    "BASELINE": lambda train: P1ZScoreNormalizer().fit(train).transform,
}

PREPROCESSOR_PARAMS = {
    "P1": {"method": "zscore", "scope": "per_channel_train"},
    "P2": {"method": "rms", "scope": "per_channel_train"},
    "P3": {"method": "robust_median_iqr", "scope": "per_channel_train"},
    "P4": {"method": "minmax", "feature_range": [0.0, 1.0], "scope": "per_channel_train"},
    "P5": {"method": "percentile_clipping", "p_low": 1.0, "p_high": 99.0, "scope": "per_channel_train"},
    "P6": {"base": "P1_zscore", "filter": "gaussian", "sigma": 1.0},
    "P7": {"base": "P1_zscore", "filter": "median", "size": 3},
    "P8": {"base": "P1_zscore", "filter": "bilateral", "d": 5, "sigma_color": 0.1, "sigma_space": 3.0},
    "P9": {"base": "P1_zscore", "filter": "anisotropic_diffusion", "n_iter": 5, "kappa": 20.0, "gamma": 0.1, "option": 1},
    "P10": {"base": "P1_zscore", "filter": "wavelet", "wavelet": "db4", "mode": "soft", "method": "BayesShrink"},
    "BASELINE": {"method": "zscore", "scope": "per_channel_train"},
}


def run_single_experiment(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    dataset_name: str,
    prep_id: str,
    arch_name: str,
    epochs: int = 20,
    batch_size: int = 4,
    lr: float = 1e-4,
    seed: int = 42,
    output_dir: str = "experiments",
    extra_metadata: Optional[Dict] = None,
    val_trajectory_lengths: Optional[List[int]] = None,
    test_trajectory_lengths: Optional[List[int]] = None,
) -> pd.DataFrame:
    """
    Executa um treinamento (20 épocas fixas, best_model via validação) e avalia
    BASELINE + Q1..Q5 calibrados na validação e congelados para o teste.
    """
    os.makedirs(output_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Ajusta pré-processador exclusivamente no treino e materializa splits
    #    uma única vez (evita recomputar filtros espaciais a cada época)
    prep_fn = PREPROCESSORS[prep_id](train_x)
    train_x_p = prep_fn(train_x)
    val_x_p = prep_fn(val_x)
    test_x_p = prep_fn(test_x)

    # 2. Datasets e DataLoaders
    train_ds = PhysicsSegmentationDataset(train_x_p, train_y, preprocessor=None)
    val_ds = PhysicsSegmentationDataset(val_x_p, val_y, preprocessor=None)
    test_ds = PhysicsSegmentationDataset(test_x_p, test_y, preprocessor=None)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=len(train_ds) >= batch_size)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # 3. Modelo e otimizador
    in_channels = train_x.shape[-1]
    model = build_model(arch_name, in_channels=in_channels, num_classes=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    trainer = ModelTrainer(model=model, device=device, optimizer=optimizer, use_amp=True, grad_clip=1.0)

    # 4. Treinamento padronizado (20 épocas, checkpoint na validação)
    ckpt_path = os.path.join(output_dir, "checkpoints", f"best_{dataset_name}_{prep_id}_{arch_name}_s{seed}.pt")
    fit_info = trainer.fit(train_loader, val_loader, epochs=epochs, checkpoint_path=ckpt_path)

    # 5. Predições na validação (calibrar pós-processamento) e no teste (avaliar)
    val_probs, _ = trainer.predict_probabilities(val_loader)
    test_probs, latency_ms = trainer.predict_probabilities(test_loader)

    prob_path = os.path.join(output_dir, f"probs_{dataset_name}_{prep_id}_{arch_name}_s{seed}.npz")
    np.savez_compressed(prob_path, probs=test_probs.astype(np.float16))

    # 6. Calibra Q1-Q5 na validação e avalia no teste
    calibrated_params = PostprocessingGridEvaluator.calibrate_on_validation(
        val_probs, val_y, trajectory_lengths=val_trajectory_lengths
    )

    meta = dict(extra_metadata or {})
    meta.update({
        "epochs": epochs,
        "best_epoch": fit_info["best_epoch"],
        "seed": seed,
        "latency_ms": round(latency_ms, 3),
        "peak_memory": f"{fit_info['peak_memory_mb']:.1f} MB",
    })
    if not meta.get("preprocessing_params"):
        meta["preprocessing_params"] = str(PREPROCESSOR_PARAMS.get(prep_id, {}))

    evaluator = PostprocessingGridEvaluator(
        prob_maps=test_probs,
        ground_truth=test_y,
        calibrated_params=calibrated_params,
        trajectory_lengths=test_trajectory_lengths,
    )
    df_results = evaluator.evaluate_all(dataset_name, prep_id, arch_name, extra_metadata=meta)

    master_csv = os.path.join(output_dir, "master_results.csv")
    if os.path.exists(master_csv):
        df_results.to_csv(master_csv, mode="a", header=False, index=False)
    else:
        df_results.to_csv(master_csv, mode="w", header=True, index=False)

    return df_results
