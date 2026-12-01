"""
Gera imagens reais e graficos em tema escuro (#0B1320) para a apresentacao
no Canva (DAHcON0kZ1M), substituindo imagens geradas por IA e graficos com
fundo branco.
"""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE = "/home/eduardo-exe/Projetos/Projeto PDI"
EXP = os.path.join(BASE, "experiments")
DATA_128 = os.path.join(BASE, "data", "processed", "viscoelastic_instability_128")
DATA_256 = os.path.join(BASE, "data", "processed", "viscoelastic_instability_256")
OUT = os.path.join(BASE, "apresentacao", "assets")
os.makedirs(OUT, exist_ok=True)

BG = "#0B1320"
FG = "#E2E8F0"
MUTED = "#94A3B8"
GRID = "#1E293B"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.facecolor": BG,
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
    "text.color": FG,
    "axes.labelcolor": FG,
    "axes.edgecolor": "#334155",
    "xtick.color": FG,
    "ytick.color": FG,
    "font.size": 11,
})

OI = {
    "blue": "#38BDF8",
    "orange": "#F59E0B",
    "green": "#10B981",
    "vermillion": "#F97316",
    "fn_blue": "#0284C7",
}


def make_overlay(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*pred.shape, 3), dtype=np.float32)
    rgb[:] = [0.043, 0.075, 0.125]  # #0B1320 background for TN
    tp = (pred == 1) & (gt == 1)
    fp = (pred == 1) & (gt == 0)
    fn = (pred == 0) & (gt == 1)
    rgb[tp] = [0.95, 0.97, 1.0]
    rgb[fp] = [0.95, 0.45, 0.10]
    rgb[fn] = [0.15, 0.55, 0.90]
    return rgb


def main():
    tx256 = np.load(os.path.join(DATA_256, "test_x.npy"), mmap_mode="r")
    ty256 = np.load(os.path.join(DATA_256, "test_y.npy"), mmap_mode="r")

    tx128 = np.load(os.path.join(DATA_128, "test_x.npy"), mmap_mode="r")
    ty128 = np.load(os.path.join(DATA_128, "test_y.npy"), mmap_mode="r")
    pz = {
        "unet": np.load(os.path.join(EXP, "viscoelastic_25gb", "probs_viscoelastic_instability_P4_unet_s42.npz"))["probs"],
        "segformer": np.load(os.path.join(EXP, "viscoelastic_25gb", "probs_viscoelastic_instability_P4_segformer_s42.npz"))["probs"],
        "mask2former": np.load(os.path.join(EXP, "viscoelastic_25gb", "probs_viscoelastic_instability_P9_mask2former_s42.npz"))["probs"],
    }

    # 1. Slide 1 Cover (690x1080 aspect -> 6.9 x 10.8 in): 2 stacked 256x256 panels
    fig, axs = plt.subplots(2, 1, figsize=(6.9, 10.8), dpi=150)
    fig.subplots_adjust(left=0.08, right=0.92, top=0.93, bottom=0.05, hspace=0.14)
    c_xx = np.asarray(tx256[300, :, :, 3], dtype=np.float32)
    c_yy = np.asarray(tx256[300, :, :, 4], dtype=np.float32)
    tr_c = c_xx + c_yy
    gt300 = np.asarray(ty256[300], dtype=np.float32)

    axs[0].imshow(c_xx, cmap="cividis", interpolation="nearest")
    axs[0].set_title("CAMPO FÍSICO REAL  ·  EIT (Cₓₓ, 256×256)", fontsize=11, fontweight="bold", color="#38BDF8", pad=10)
    axs[1].imshow(gt300, cmap="Greys_r", interpolation="nearest", vmin=0, vmax=1)
    axs[1].set_title("MÁSCARA DE INSTABILIDADE  ·  tr(C) > P₇₅", fontsize=11, fontweight="bold", color="#2DD4BF", pad=10)
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#1E293B")
            sp.set_linewidth(1.5)
    fig.savefig(os.path.join(OUT, "slide1_cover.png"), dpi=150)
    plt.close(fig)

    # 2. Slide 2 Motivacao (870x520 aspect -> 8.7 x 5.2 in): C_xx vs Mask (EIT #300)
    fig, axs = plt.subplots(1, 2, figsize=(8.7, 5.2), dpi=150)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.86, bottom=0.06, wspace=0.08)
    axs[0].imshow(c_xx, cmap="cividis", interpolation="nearest")
    axs[0].set_title("Campo de conformação Cₓₓ (EIT)", fontsize=12, fontweight="bold", color=FG, pad=10)
    axs[1].imshow(gt300, cmap="Greys_r", interpolation="nearest", vmin=0, vmax=1)
    axs[1].set_title("Estruturas instáveis segmentadas", fontsize=12, fontweight="bold", color="#38BDF8", pad=10)
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#1E293B")
            sp.set_linewidth(1.5)
    fig.savefig(os.path.join(OUT, "slide2_motivacao.png"), dpi=150)
    plt.close(fig)

    # 3. Slide 4 Dataset 2x3 Grid (1050x620 aspect -> 10.5 x 6.2 in): 6 regimes
    regimes = [
        (20, "AH · Treino"),
        (500, "tc_SAR · Treino"),
        (560, "tnc_L · Treino"),
        (130, "CAR · Teste OOD"),
        (300, "EIT · Teste OOD"),
        (420, "tc_L · Teste OOD"),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 6.2), dpi=150)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.90, bottom=0.04, wspace=0.08, hspace=0.18)
    for ax, (idx, label) in zip(axs.flat, regimes):
        img = np.asarray(tx256[idx, :, :, 3], dtype=np.float32)
        ax.imshow(img, cmap="cividis", interpolation="nearest")
        is_ood = "OOD" in label
        ax.set_title(label, fontsize=11, fontweight="bold", color="#F59E0B" if is_ood else "#38BDF8", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")
            sp.set_linewidth(1.2)
    fig.savefig(os.path.join(OUT, "slide4_dataset_grid.png"), dpi=150)
    plt.close(fig)

    # 4. Slide 5 Ground Truth (680x580 aspect -> 6.8 x 5.8 in): tr(C) -> Binary Mask
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 5.8), dpi=150)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.84, bottom=0.10, wspace=0.10)
    axs[0].imshow(np.log1p(np.maximum(tr_c, 0)), cmap="cividis", interpolation="nearest")
    axs[0].set_title("tr(C) = Cₓₓ + Cᵧᵧ\n(campo contínuo)", fontsize=11, fontweight="bold", color=FG, pad=8)
    axs[1].imshow(gt300, cmap="Greys_r", interpolation="nearest", vmin=0, vmax=1)
    axs[1].set_title("Máscara binária\n(tr(C) > P₇₅ · ~25% FG)", fontsize=11, fontweight="bold", color="#2DD4BF", pad=8)
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")
            sp.set_linewidth(1.2)
    fig.savefig(os.path.join(OUT, "slide5_ground_truth.png"), dpi=150)
    plt.close(fig)

    # 5. Slide 13 Dark-mode Regime Chart (1120x520 -> 11.2 x 5.2 in)
    df = pd.read_csv(os.path.join(EXP, "viscoelastic_25gb", "per_regime_and_class_metrics.csv"))
    best_cfgs = [("unet", "P4", "Q1", "U-Net", OI["blue"]),
                 ("segformer", "P4", "Q4", "SegFormer MiT-B0", OI["orange"]),
                 ("mask2former", "P9", "Q2", "Mask2Former Swin", OI["green"])]
    reg_order = [
        ("AH", "AH"),
        ("CAR", "CAR\n(OOD)"),
        ("EIT", "EIT\n(OOD)"),
        ("transtochaos_EIT_L", "tc_L\n(OOD)"),
        ("transtochaos_EIT_SAR", "tc_SAR"),
        ("transtononchaos_EIT_L", "tnc_L"),
        ("transtononchaos_EIT_SAR", "tnc_SAR\n(OOD)"),
    ]
    in_dist = {"AH", "transtochaos_EIT_SAR", "transtononchaos_EIT_L"}

    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=150)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.16)
    x = np.arange(len(reg_order))
    w = 0.25

    for idx_r, (r_key, _) in enumerate(reg_order):
        if r_key in in_dist:
            ax.axvspan(idx_r - 0.44, idx_r + 0.44, color="#1E293B", alpha=0.65, zorder=0)

    for i, (arch, pre, post, label, color) in enumerate(best_cfgs):
        sub = df[(df["architecture"] == arch) & (df["prep_id"] == pre) & (df["post_id"] == post)]
        vals = [float(sub[sub["regime"] == r_key]["fg_IoU"].iloc[0]) for r_key, _ in reg_order]
        ax.bar(x + (i - 1) * w, vals, width=w, label=label, color=color, edgecolor=BG, linewidth=0.8, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in reg_order], fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("IoU (primeiro plano)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor="#1E293B", edgecolor="#334155", label="Presente no treino (in-dist.)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, frameon=False, fontsize=10)
    fig.savefig(os.path.join(OUT, "slide13_regime_dark.png"), dpi=150)
    plt.close(fig)

    # 6. Slide 14 Dark-mode Qualitative Matrix (1400x760 -> 14.0 x 7.6 in)
    rows = [("AH (treino)\n#20", 20), ("CAR (OOD)\n#130", 130), ("EIT (OOD)\n#300", 300)]
    archs = [("unet", "U-Net (P4)"), ("segformer", "SegFormer (P4)"), ("mask2former", "Mask2Former (P9)")]
    fig, axs = plt.subplots(3, 5, figsize=(14.0, 7.6), dpi=150)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.89, bottom=0.10, wspace=0.06, hspace=0.10)
    col_titles = ["Campo Cₓₓ", "Ground truth", "U-Net (P4)", "SegFormer (P4)", "Mask2Former (P9)"]

    for r_i, (r_label, idx) in enumerate(rows):
        field = np.asarray(tx128[idx, :, :, 3], dtype=np.float32)
        gt = np.asarray(ty128[idx], dtype=np.float32)
        axs[r_i, 0].imshow(field, cmap="cividis", interpolation="nearest")
        axs[r_i, 0].set_ylabel(r_label, fontsize=11, fontweight="bold", color=FG)
        axs[r_i, 1].imshow(gt, cmap="Greys_r", interpolation="nearest", vmin=0, vmax=1)
        for c_i, (ak, _) in enumerate(archs, start=2):
            pred = (pz[ak][idx] >= 0.5).astype(np.uint8)
            gt_u8 = (gt > 0.5).astype(np.uint8)
            inter = int(((pred == 1) & (gt_u8 == 1)).sum())
            union = int(((pred == 1) | (gt_u8 == 1)).sum())
            iou = inter / max(union, 1)
            axs[r_i, c_i].imshow(make_overlay(pred, gt_u8), interpolation="nearest")
            axs[r_i, c_i].text(
                0.04, 0.94, f"IoU={iou:.3f}", transform=axs[r_i, c_i].transAxes,
                fontsize=9.5, fontweight="bold", color="white", va="top",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#0B1320", alpha=0.82, edgecolor="none"),
            )
    for c_i, ct in enumerate(col_titles):
        axs[0, c_i].set_title(ct, fontsize=11.5, fontweight="bold", color="#38BDF8" if c_i >= 2 else FG, pad=8)
    for ax in axs.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")
            sp.set_linewidth(0.9)

    leg_handles = [
        Patch(facecolor=[0.95, 0.97, 1.0], edgecolor="#334155", label="Verdadeiro positivo (VP)"),
        Patch(facecolor=[0.95, 0.45, 0.10], edgecolor="#334155", label="Falso positivo (FP)"),
        Patch(facecolor=[0.15, 0.55, 0.90], edgecolor="#334155", label="Falso negativo (FN)"),
    ]
    fig.legend(handles=leg_handles, loc="lower center", bbox_to_anchor=(0.535, 0.015), ncol=3, frameon=False, fontsize=11)
    fig.savefig(os.path.join(OUT, "slide14_qualitative_dark.png"), dpi=150)
    plt.close(fig)
    print("Generated all 6 slide assets in", OUT)


if __name__ == "__main__":
    main()
