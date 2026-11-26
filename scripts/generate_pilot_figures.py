"""
Gera as figuras atualizadas do experimento piloto (128x128 px, 20 épocas, BASELINE + Q1..Q5)
a partir de experiments/pilot_viscoelastic/pilot_results.csv.
"""
import os
import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.well_loader import downsample_to_max_dim
from src.data.ground_truth.viscoelastic import generate_polymer_stretch_ground_truth

CSV_PATH = "experiments/pilot_viscoelastic/pilot_results.csv"
HDF5_PATH = "data/raw/viscoelastic_instability/data/valid/viscoelastic_instability_AH.hdf5"
FIGS_DIR = "relatorio/figs"
os.makedirs(FIGS_DIR, exist_ok=True)


def plot_sample_visualization():
    with h5py.File(HDF5_PATH, "r") as f:
        C = f["t2_fields/C"][1]          # traj 1 (teste)
        pressure = f["t0_fields/pressure"][1]
        velocity = f["t1_fields/velocity"][1]

    frames = []
    masks = []
    for s in range(len(pressure)):
        c_xx = C[s, :, :, 0, 0]
        c_yy = C[s, :, :, 1, 1]
        frame = np.stack([pressure[s], velocity[s, :, :, 0], velocity[s, :, :, 1], c_xx, c_yy], axis=-1)
        frames.append(frame)
        masks.append(generate_polymer_stretch_ground_truth(c_xx, c_yy, stretch_percentile=75.0))

    frames = np.array(frames, dtype=np.float32)
    masks = np.array(masks, dtype=np.uint8)
    frames_ds, masks_ds = downsample_to_max_dim(frames, masks, max_dim=128)

    prob_npz = "experiments/pilot_viscoelastic/probs_viscoelastic_instability_P1_unet_s42.npz"
    unet_probs = np.load(prob_npz)["probs"]

    steps_to_show = [0, 6, 13, 19]
    fig, axes = plt.subplots(3, 4, figsize=(12, 8.5))
    for col, s in enumerate(steps_to_show):
        axes[0, col].imshow(frames_ds[s, :, :, 0], cmap="RdBu_r")
        axes[0, col].set_title(f"t = {s} (Pressão p*)")
        axes[0, col].axis("off")

        axes[1, col].imshow(masks_ds[s], cmap="viridis", vmin=0, vmax=1)
        axes[1, col].set_title(f"GT tr(C) > P75 (128x128)")
        axes[1, col].axis("off")

        axes[2, col].imshow(unet_probs[s], cmap="magma", vmin=0, vmax=1)
        axes[2, col].set_title(f"Predição U-Net")
        axes[2, col].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "sample_visualization_viscoelastic.png"), dpi=180)
    plt.close()


def plot_charts():
    df = pd.read_csv(CSV_PATH)
    methods = ["BASELINE", "Q1", "Q2", "Q3", "Q4", "Q5"]
    archs = ["unet", "segformer", "mask2former"]
    labels = {"unet": "U-Net", "segformer": "SegFormer", "mask2former": "Mask2Former"}
    colors = {"unet": "#1f77b4", "segformer": "#ff7f0e", "mask2former": "#d62728"}

    # 1. iou_comparison.pdf
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(methods))
    w = 0.25
    for idx, arch in enumerate(archs):
        sub = df[df["architecture"] == arch].set_index("postprocessing_id").reindex(methods)
        ax.bar(x + (idx - 1) * w, sub["IoU"], width=w, label=labels[arch], color=colors[arch])
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("IoU")
    ax.set_ylim(0, 1.08)
    ax.set_title("Comparação de IoU por Arquitetura e Pós-Processamento (128×128, P1)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "iou_comparison.pdf"))
    plt.close()

    # 2. unet_metrics.pdf
    sub_u = df[df["architecture"] == "unet"].set_index("postprocessing_id").reindex(methods)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for col, name in [("IoU", "IoU"), ("Dice", "Dice"), ("Precision", "Precision"), ("Recall", "Recall")]:
        ax.plot(methods, sub_u[col], marker="o", linewidth=2, label=name)
    ax.set_ylabel("Valor da Métrica")
    ax.set_ylim(0.97, 1.003)
    ax.set_title("U-Net: Métricas por Método de Pós-Processamento (128×128, P1)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "unet_metrics.pdf"))
    plt.close()

    # 3. temporal_consistency.pdf
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for arch in archs:
        sub = df[df["architecture"] == arch].set_index("postprocessing_id").reindex(methods)
        ax.plot(methods, sub["temporal_iou"], marker="s", linewidth=2, label=labels[arch], color=colors[arch])
    ax.set_ylabel("IoU Temporal")
    ax.set_ylim(0.45, 1.03)
    ax.set_title("Consistência Temporal por Arquitetura (128×128, P1)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "temporal_consistency.pdf"))
    plt.close()

    # 4. computational_cost.pdf (Latência ms/frame e Pico de Memória MB)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    lats = [df[df["architecture"] == a]["latency_ms"].iloc[0] for a in archs]
    mems = [float(str(df[df["architecture"] == a]["peak_memory"].iloc[0]).replace(" MB", "")) for a in archs]
    arch_labels = [labels[a] for a in archs]
    bar_colors = [colors[a] for a in archs]

    ax1.bar(arch_labels, lats, color=bar_colors)
    ax1.set_ylabel("Latência (ms / frame)")
    ax1.set_title("Latência de Inferência (RTX 2060)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for i, v in enumerate(lats):
        ax1.text(i, v + 0.6, f"{v:.2f} ms", ha="center", fontsize=9)

    ax2.bar(arch_labels, mems, color=bar_colors)
    ax2.set_ylabel("Memória de Pico (MB)")
    ax2.set_title("Uso de VRAM de Pico (Treino)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for i, v in enumerate(mems):
        ax2.text(i, v + 30, f"{v:.1f} MB", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "computational_cost.pdf"))
    plt.close()


if __name__ == "__main__":
    plot_sample_visualization()
    plot_charts()
    print("[OK] Figuras atualizadas em relatorio/figs/")
