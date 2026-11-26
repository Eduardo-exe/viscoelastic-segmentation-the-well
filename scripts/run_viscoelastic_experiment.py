"""
Script de experimento piloto para viscoelastic_instability (regime Arrowhead).
Carrega dados HDF5, gera ground truth (polymer stretch tr(C)), treina U-Net,
SegFormer e Mask2Former, avalia grid Q1-Q10 e gera visualizações.
"""

import os
import sys
import time
import numpy as np
import h5py
import torch
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Adiciona raiz do projeto ao path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.well_loader import PhysicsSegmentationDataset
from src.data.ground_truth.viscoelastic import generate_polymer_stretch_ground_truth
from src.preprocessing.numerical import P1ZScoreNormalizer
from src.models import build_model
from src.pipeline.trainer import ModelTrainer, BCEDiceLoss
from src.pipeline.grid_evaluator import PostprocessingGridEvaluator
from src.metrics.segmentation import compute_binary_metrics


def load_viscoelastic_data(filepath: str):
    """Carrega campos do HDF5 e retorna frames (N, H, W, C) e máscaras (N, H, W)."""
    with h5py.File(filepath, "r") as f:
        pressure = f["t0_fields/pressure"][:]      # (n_traj, n_steps, H, W)
        c_zz = f["t0_fields/c_zz"][:]              # (n_traj, n_steps, H, W)
        velocity = f["t1_fields/velocity"][:]      # (n_traj, n_steps, H, W, 2)
        C_tensor = f["t2_fields/C"][:]             # (n_traj, n_steps, H, W, 2, 2)

    n_traj, n_steps, H, W = pressure.shape
    print(f"Dados carregados: {n_traj} trajetórias, {n_steps} passos, {H}x{W}")

    # Extrai componentes do tensor de conformação
    C_xx = C_tensor[:, :, :, :, 0, 0]  # (n_traj, n_steps, H, W)
    C_yy = C_tensor[:, :, :, :, 1, 1]  # (n_traj, n_steps, H, W)

    # Flatten trajetórias em frames individuais
    N = n_traj * n_steps

    pressure_flat = pressure.reshape(N, H, W)
    c_zz_flat = c_zz.reshape(N, H, W)
    vel_x = velocity[:, :, :, :, 0].reshape(N, H, W)
    vel_y = velocity[:, :, :, :, 1].reshape(N, H, W)
    C_xx_flat = C_xx.reshape(N, H, W)
    C_yy_flat = C_yy.reshape(N, H, W)

    # Monta frames com 4 canais: pressure, c_zz, velocity_x, velocity_y
    frames = np.stack([pressure_flat, c_zz_flat, vel_x, vel_y], axis=-1)  # (N, H, W, 4)

    # Gera ground truth: regiões de alta extensão polimérica (tr(C) > percentil 75)
    masks = np.zeros((N, H, W), dtype=np.uint8)
    for i in range(N):
        masks[i] = generate_polymer_stretch_ground_truth(
            C_xx_flat[i], C_yy_flat[i], stretch_percentile=75.0
        )

    print(f"Frames: {frames.shape}, Masks: {masks.shape}")
    print(f"Proporção positiva: {masks.mean():.4f}")
    return frames, masks


def run_experiment():
    filepath = "data/raw/viscoelastic_instability/data/valid/viscoelastic_instability_AH.hdf5"
    output_dir = "experiments"
    os.makedirs(output_dir, exist_ok=True)

    # 1. Carrega dados
    print("=" * 60)
    print("Carregando dados viscoelastic_instability (AH)...")
    frames, masks = load_viscoelastic_data(filepath)

    # 2. Split por trajetórias (traj 0 → treino, traj 1 → teste)
    n_steps = 20
    train_x, train_y = frames[:n_steps], masks[:n_steps]   # traj 0
    test_x, test_y = frames[n_steps:], masks[n_steps:]     # traj 1
    print(f"Treino: {train_x.shape}, Teste: {test_x.shape}")

    # 3. Pré-processamento P1 (Z-score)
    normalizer = P1ZScoreNormalizer().fit(train_x)
    prep_fn = normalizer.transform

    train_ds = PhysicsSegmentationDataset(train_x, train_y, preprocessor=prep_fn)
    test_ds = PhysicsSegmentationDataset(test_x, test_y, preprocessor=prep_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    # 4. Treina 3 arquiteturas e avalia grid Q1-Q10
    architectures = ["unet", "segformer", "mask2former"]
    all_results = []

    for arch_name in architectures:
        print(f"\n{'=' * 60}")
        print(f"Arquitetura: {arch_name}")
        print("=" * 60)

        # Batch size e épocas adaptados por arquitetura
        if arch_name == "mask2former":
            batch_size = 2
            epochs = 8
            lr = 5e-5
        elif arch_name == "segformer":
            batch_size = 4
            epochs = 5
            lr = 1e-4
        else:
            batch_size = 4
            epochs = 5
            lr = 1e-4

        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, drop_last=True
        )
        test_loader = torch.utils.data.DataLoader(
            test_ds, batch_size=batch_size, shuffle=False
        )

        # Constrói modelo
        in_channels = train_x.shape[-1]  # 4
        model = build_model(arch_name, in_channels=in_channels, num_classes=1)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        trainer = ModelTrainer(model=model, device=device, optimizer=optimizer, use_amp=True)

        # Treina
        start_train = time.time()
        for ep in range(epochs):
            loss = trainer.train_epoch(train_loader)
            print(f"  Epoch {ep+1}/{epochs}, Loss: {loss:.4f}")
        train_time = time.time() - start_train

        # Inferência
        start_infer = time.time()
        prob_maps = trainer.predict_probabilities(test_loader)
        infer_time = time.time() - start_infer
        print(f"  Treino: {train_time:.1f}s, Inferência: {infer_time:.1f}s")

        # Salva probabilidades
        prob_path = os.path.join(output_dir, f"probs_viscoelastic_P1_{arch_name}.npz")
        np.savez_compressed(prob_path, probs=prob_maps.astype(np.float16))

        # Grid Q1-Q10
        evaluator = PostprocessingGridEvaluator(
            prob_maps=prob_maps,
            ground_truth=test_y,
            guide_fields=test_x[..., 0],
        )
        df = evaluator.evaluate_all("viscoelastic_instability", "P1", arch_name)
        df["train_time_sec"] = train_time
        df["infer_time_sec"] = infer_time
        all_results.append(df)
        print(df[["postprocessing", "iou", "dice"]].to_string(index=False))

        # Libera VRAM
        del model, trainer, optimizer
        torch.cuda.empty_cache()

    # 5. Consolida resultados
    df_all = pd.concat(all_results, ignore_index=True)
    csv_path = os.path.join(output_dir, "viscoelastic_results.csv")
    df_all.to_csv(csv_path, index=False)
    print(f"\nResultados salvos em {csv_path}")

    # 6. Gera visualização de amostras
    generate_sample_visualization(test_x, test_y, prob_maps, output_dir)

    return df_all


def generate_sample_visualization(test_x, test_y, prob_maps, output_dir):
    """Gera visualização com 4 amostras: input, ground truth, predição."""
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    indices = np.linspace(0, len(test_x) - 1, 4, dtype=int)

    for col, idx in enumerate(indices):
        # Campo de pressão
        axes[0, col].imshow(test_x[idx, :, :, 0], cmap="RdBu_r", aspect="equal")
        axes[0, col].set_title(f"Pressão (t={idx})", fontsize=10)
        axes[0, col].axis("off")

        # Ground truth
        axes[1, col].imshow(test_y[idx], cmap="gray", aspect="equal")
        axes[1, col].set_title("Ground Truth (tr(C))", fontsize=10)
        axes[1, col].axis("off")

        # Predição (mapa de probabilidade)
        axes[2, col].imshow(prob_maps[idx], cmap="hot", aspect="equal", vmin=0, vmax=1)
        axes[2, col].set_title("Predição (prob)", fontsize=10)
        axes[2, col].axis("off")

    plt.suptitle("Viscoelastic Instability — Regime Arrowhead (AH)", fontsize=14, y=1.02)
    plt.tight_layout()
    fig_path = os.path.join(output_dir, "sample_visualization_viscoelastic.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Visualização salva em {fig_path}")


if __name__ == "__main__":
    df = run_experiment()
    print("\n=== RESUMO ===")
    print(df.groupby("architecture")[["iou", "dice"]].max().to_string())
