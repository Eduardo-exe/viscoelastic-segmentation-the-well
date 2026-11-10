"""
Orquestrador Principal de Experimentos.
Executa o pipeline completo:
1. Carregamento dos dados físicos e Ground Truth
2. Aplicação do Pré-processamento (P1 a P10)
3. Treinamento da Arquitetura (U-Net, SegFormer ou Mask2Former) com Mixed Precision
4. Inferência e salvamento das probabilidades contínuas
5. Execução desacoplada do grid de Pós-processamento (Q1 a Q10)
6. Consolidação e exportação dos resultados no CSV mestre
"""

from typing import Optional, Dict
import os
import time
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.well_loader import PhysicsSegmentationDataset
from src.preprocessing.numerical import (
    P1ZScoreNormalizer,
    P2MinMaxNormalizer,
    P3RobustNormalizer,
    P4PercentileClippingNormalizer,
    P5LogTransformNormalizer,
)
from src.preprocessing.spatial import (
    p6_gaussian_filter,
    p7_median_filter,
    p8_bilateral_filter,
    p9_anisotropic_diffusion,
    p10_wavelet_denoising,
)
from src.models import build_model
from src.pipeline.trainer import ModelTrainer, BCEDiceLoss
from src.pipeline.grid_evaluator import PostprocessingGridEvaluator


PREPROCESSORS = {
    "P1": lambda train: P1ZScoreNormalizer().fit(train).transform,
    "P2": lambda train: P2MinMaxNormalizer().fit(train).transform,
    "P3": lambda train: P3RobustNormalizer().fit(train).transform,
    "P4": lambda train: P4PercentileClippingNormalizer().fit(train).transform,
    "P5": lambda train: P5LogTransformNormalizer().fit(train).transform,
    "P6": lambda train: p6_gaussian_filter,
    "P7": lambda train: p7_median_filter,
    "P8": lambda train: p8_bilateral_filter,
    "P9": lambda train: p9_anisotropic_diffusion,
    "P10": lambda train: p10_wavelet_denoising,
    "P0_REF": lambda train: lambda x: x,  # Baseline sem transformação
}


def run_single_experiment(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    dataset_name: str,
    prep_id: str,
    arch_name: str,
    epochs: int = 5,
    batch_size: int = 4,
    lr: float = 1e-4,
    output_dir: str = "experiments",
) -> pd.DataFrame:
    """
    Executa um treinamento e avalia os 10 pós-processamentos associados.
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Ajusta pré-processador exclusivamente no conjunto de treino
    prep_fn = PREPROCESSORS[prep_id](train_x)

    # 2. Cria datasets e loaders
    train_dataset = PhysicsSegmentationDataset(train_x, train_y, preprocessor=prep_fn)
    test_dataset = PhysicsSegmentationDataset(test_x, test_y, preprocessor=prep_fn)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 3. Constrói modelo
    in_channels = train_x.shape[-1]
    model = build_model(arch_name, in_channels=in_channels, num_classes=1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    trainer = ModelTrainer(model=model, device=device, optimizer=optimizer, use_amp=True)

    # 4. Treina
    start_train_time = time.time()
    for ep in range(epochs):
        train_loss = trainer.train_epoch(train_loader)
    train_duration = time.time() - start_train_time

    # 5. Inferência desacoplada (salva mapas contínuos de probabilidade)
    start_infer_time = time.time()
    prob_maps = trainer.predict_probabilities(test_loader)
    infer_duration = time.time() - start_infer_time

    # Salva probabilidades comprimidas
    prob_path = os.path.join(output_dir, f"probs_{dataset_name}_{prep_id}_{arch_name}.npz")
    np.savez_compressed(prob_path, probs=prob_maps.astype(np.float16))

    # 6. Avaliação do Grid Q1 a Q10
    evaluator = PostprocessingGridEvaluator(
        prob_maps=prob_maps,
        ground_truth=test_y,
        guide_fields=test_x[..., 0],
    )
    df_results = evaluator.evaluate_all(dataset_name, prep_id, arch_name)
    df_results["train_time_sec"] = train_duration
    df_results["infer_time_sec"] = infer_duration

    # 7. Atualiza CSV mestre
    master_csv = os.path.join(output_dir, "master_results.csv")
    if os.path.exists(master_csv):
        df_results.to_csv(master_csv, mode="a", header=False, index=False)
    else:
        df_results.to_csv(master_csv, mode="w", header=True, index=False)

    return df_results
