"""
Gera as figuras do experimento completo de viscoelastic_instability (~23 GB, 128x128 px,
20 épocas, P1..P10 x 3 arquiteturas x BASELINE+Q1..Q5 = 180 avaliações)
a partir de experiments/viscoelastic_25gb/master_results.csv.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV_PATH = "experiments/viscoelastic_25gb/master_results.csv"
TEST_X = "data/processed/viscoelastic_instability_128/test_x.npy"
TEST_Y = "data/processed/viscoelastic_instability_128/test_y.npy"
BEST_PROBS = "experiments/viscoelastic_25gb/probs_viscoelastic_instability_P4_unet_s42.npz"
FIGS_DIR = "relatorio/figs"
os.makedirs(FIGS_DIR, exist_ok=True)


def plot_sample_visualization():
    test_x = np.load(TEST_X)
    test_y = np.load(TEST_Y)
    unet_probs = np.load(BEST_PROBS)["probs"]

    # Seleciona 4 frames representativos ao longo dos 7 regimes do split test (680 frames)
    indices = [10, 130, 310, 560]
    fig, axes = plt.subplots(3, 4, figsize=(12, 8.5))
    for col, idx in enumerate(indices):
        axes[0, col].imshow(test_x[idx, :, :, 0], cmap="RdBu_r")
        axes[0, col].set_title(f"Teste #{idx} (Pressão p*)")
        axes[0, col].axis("off")

        axes[1, col].imshow(test_y[idx], cmap="viridis", vmin=0, vmax=1)
        axes[1, col].set_title("GT tr(C) > P75 (128×128)")
        axes[1, col].axis("off")

        axes[2, col].imshow(unet_probs[idx], cmap="magma", vmin=0, vmax=1)
        axes[2, col].set_title("Predição U-Net (P4)")
        axes[2, col].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "sample_visualization_viscoelastic.png"), dpi=180)
    plt.close()


def plot_charts():
    df = pd.read_csv(CSV_PATH)
    preps = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10"]
    methods = ["BASELINE", "Q1", "Q2", "Q3", "Q4", "Q5"]
    archs = ["unet", "segformer", "mask2former"]
    labels = {"unet": "U-Net", "segformer": "SegFormer", "mask2former": "Mask2Former"}
    colors = {"unet": "#1f77b4", "segformer": "#ff7f0e", "mask2former": "#d62728"}

    # 1. iou_comparison.pdf — Melhor IoU por pré-processamento (P1..P10) e arquitetura
    piv = df.pivot_table(index="preprocessing_id", columns="architecture", values="IoU", aggfunc="max").reindex(preps)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(preps))
    w = 0.26
    for idx, arch in enumerate(archs):
        ax.bar(x + (idx - 1) * w, piv[arch], width=w, label=labels[arch], color=colors[arch])
    ax.set_xticks(x)
    ax.set_xticklabels(preps)
    ax.set_ylabel("Melhor IoU no Teste")
    ax.set_ylim(0, 1.02)
    ax.set_title("viscoelastic_instability (23 GB, 128×128): Melhor IoU por Pré-Processamento (P1–P10)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "iou_comparison.pdf"))
    plt.close()

    # 2. unet_metrics.pdf — U-Net (melhor pré-processamento P4) por pós-processamento
    sub_u = df[(df["architecture"] == "unet") & (df["preprocessing_id"] == "P4")].set_index("postprocessing_id").reindex(methods)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for col, name in [("IoU", "IoU"), ("Dice", "Dice"), ("Precision", "Precision"), ("Recall", "Recall")]:
        ax.plot(methods, sub_u[col], marker="o", linewidth=2, label=name)
    ax.set_ylabel("Valor da Métrica")
    ax.set_ylim(0.80, 0.99)
    ax.set_title("U-Net (P4 MinMax): Impacto do Pós-Processamento (BASELINE e Q1–Q5)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "unet_metrics.pdf"))
    plt.close()

    # 3. temporal_consistency.pdf — IoU médio por pós-processamento (média sobre P1..P10)
    piv_post = df.pivot_table(index="postprocessing_id", columns="architecture", values="IoU", aggfunc="mean").reindex(methods)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for arch in archs:
        ax.plot(methods, piv_post[arch], marker="s", linewidth=2, label=labels[arch], color=colors[arch])
    ax.set_ylabel("IoU Médio (sobre P1–P10)")
    ax.set_ylim(0.15, 0.95)
    ax.set_title("IoU Médio por Método de Pós-Processamento (180 avaliações, 23 GB)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "temporal_consistency.pdf"))
    plt.close()

    # 4. computational_cost.pdf — Latência média (ms/frame) e Pico de Memória (MB)
    df["peak_mem_mb"] = df["peak_memory"].astype(str).str.replace(" MB", "", regex=False).astype(float)
    lats = [df[df["architecture"] == a]["latency_ms"].mean() for a in archs]
    mems = [df[df["architecture"] == a]["peak_mem_mb"].mean() for a in archs]
    arch_labels = [labels[a] for a in archs]
    bar_colors = [colors[a] for a in archs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    ax1.bar(arch_labels, lats, color=bar_colors)
    ax1.set_ylabel("Latência Média (ms / frame)")
    ax1.set_title("Latência de Inferência (RTX 2060)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for i, v in enumerate(lats):
        ax1.text(i, v + 0.5, f"{v:.2f} ms", ha="center", fontsize=9)

    ax2.bar(arch_labels, mems, color=bar_colors)
    ax2.set_ylabel("Memória de Pico Média (MB)")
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
    print("[OK] Figuras de viscoelastic_25gb geradas em relatorio/figs/")
