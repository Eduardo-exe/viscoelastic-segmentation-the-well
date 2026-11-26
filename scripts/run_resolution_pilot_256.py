"""
Piloto de Resolução Espacial (Seção 3 do Protocolo):
Compara 128x128 (padrão do protocolo) vs 256x256 px em viscoelastic_instability
usando exatamente os mesmos splits oficiais e a melhor configuração (U-Net + P4 MinMax, 20 épocas),
para validar quantitativa e visualmente se 128x128 preserva as estruturas poliméricas relevantes.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import h5py
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.ground_truth.viscoelastic import generate_polymer_stretch_ground_truth
from src.data.well_loader import downsample_to_max_dim
from src.runner.run_experiment import run_single_experiment

RAW_ROOT = "data/raw/viscoelastic_instability/data"
DATA_256_DIR = "data/processed/viscoelastic_instability_256"
MANIFEST_128 = "data/processed/viscoelastic_instability_128/manifest.json"
OUT_DIR = "experiments/resolution_pilot_256"
FIG_OUT = "relatorio/figs/resolution_pilot_128_vs_256.png"


def prepare_256_split(split_name: str):
    out_x = os.path.join(DATA_256_DIR, f"{split_name}_x.npy")
    out_y = os.path.join(DATA_256_DIR, f"{split_name}_y.npy")
    if os.path.exists(out_x) and os.path.exists(out_y):
        return np.load(out_x, mmap_mode="r"), np.load(out_y, mmap_mode="r")

    os.makedirs(DATA_256_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(RAW_ROOT, split_name, "*.hdf5")))
    x_list, y_list = [], []
    for fpath in files:
        print(f"  [256px {split_name}] {os.path.basename(fpath)}...", flush=True)
        with h5py.File(fpath, "r") as f:
            ds_C = f["t2_fields/C"]
            ds_p = f["t0_fields/pressure"]
            ds_v = f["t1_fields/velocity"]
            n_traj, n_steps, _, _ = ds_p.shape
            for t in range(n_traj):
                C_t = ds_C[t]
                p_t = ds_p[t]
                v_t = ds_v[t]
                c_xx = C_t[:, :, :, 0, 0]
                c_yy = C_t[:, :, :, 1, 1]
                frames_t = np.stack([p_t, v_t[:, :, :, 0], v_t[:, :, :, 1], c_xx, c_yy], axis=-1).astype(np.float32)
                masks_t = np.stack(
                    [generate_polymer_stretch_ground_truth(c_xx[s], c_yy[s], 75.0) for s in range(n_steps)],
                    axis=0,
                ).astype(np.uint8)
                f_ds, m_ds = downsample_to_max_dim(frames_t, masks_t, max_dim=256)
                x_list.append(f_ds)
                y_list.append(m_ds)
                del C_t, p_t, v_t, c_xx, c_yy, frames_t, masks_t

    x_all = np.concatenate(x_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    np.save(out_x, x_all)
    np.save(out_y, y_all)
    return x_all, y_all


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(MANIFEST_128) as f:
        manifest = json.load(f)
    val_traj_lens = manifest["splits"]["valid"]["trajectory_lengths"]
    test_traj_lens = manifest["splits"]["test"]["trajectory_lengths"]

    print("[1/3] Preparando splits 256x256 (1 trajetória por vez)...", flush=True)
    val_x, val_y = prepare_256_split("valid")
    test_x, test_y = prepare_256_split("test")
    train_x, train_y = prepare_256_split("train")
    print(f"  256px shapes -> train={train_x.shape}, val={val_x.shape}, test={test_x.shape}", flush=True)

    print("[2/3] Treinando U-Net + P4 em 256x256 (20 épocas, batch_size=2)...", flush=True)
    df_256 = run_single_experiment(
        train_x=train_x, train_y=train_y,
        val_x=val_x, val_y=val_y,
        test_x=test_x, test_y=test_y,
        dataset_name="viscoelastic_instability",
        prep_id="P4",
        arch_name="unet",
        epochs=20,
        batch_size=2,
        lr=1e-4,
        seed=42,
        output_dir=OUT_DIR,
        extra_metadata={
            "dataset_variant": "multi-regime (piloto resolucao 256px)",
            "trajectory_split": "official train/valid/test (23.0 GB subset)",
            "resolution_original": "512x512",
            "resolution_used": "256x256",
            "sample_budget_gb": 23.0,
            "notes": "Piloto Seção 3 do protocolo: comparacao 256x256 vs 128x128 (batch_size=2)",
        },
        val_trajectory_lengths=val_traj_lens,
        test_trajectory_lengths=test_traj_lens,
    )
    print(df_256[["postprocessing_id", "IoU", "Dice", "latency_ms", "peak_memory"]].to_string(index=False))

    # [3/3] Gera figura comparativa 128x128 vs 256x256
    test_y_128 = np.load("data/processed/viscoelastic_instability_128/test_y.npy")
    probs_128 = np.load("experiments/viscoelastic_25gb/probs_viscoelastic_instability_P4_unet_s42.npz")["probs"]
    probs_256 = np.load(os.path.join(OUT_DIR, "probs_viscoelastic_instability_P4_unet_s42.npz"))["probs"]

    # Escolhe 1 frame rico de regime CAR/EIT (idx=130)
    idx = 130
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 8.0))
    axes[0, 0].imshow(test_y_128[idx], cmap="viridis", vmin=0, vmax=1)
    axes[0, 0].set_title("GT 128×128 (Padrão Protocolo)")
    axes[0, 1].imshow(probs_128[idx], cmap="magma", vmin=0, vmax=1)
    axes[0, 1].set_title("Predição U-Net (128×128)")
    axes[1, 0].imshow(test_y[idx], cmap="viridis", vmin=0, vmax=1)
    axes[1, 0].set_title("GT 256×256 (Piloto Referência)")
    axes[1, 1].imshow(probs_256[idx], cmap="magma", vmin=0, vmax=1)
    axes[1, 1].set_title("Predição U-Net (256×256)")
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    os.makedirs(os.path.dirname(FIG_OUT), exist_ok=True)
    plt.savefig(FIG_OUT, dpi=180)
    plt.close()
    print(f"[OK] Figura comparativa salva em {FIG_OUT}")


if __name__ == "__main__":
    main()

