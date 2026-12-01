"""
Gera figuras qualitativas aprimoradas para artigo_grupo11_v2 (sem sobrescrever
as figuras originais de artigo_grupo11.pdf):
1. fig_qualitative_multiregime.pdf: comparacao multi-regime (AH in-dist, CAR OOD, EIT OOD)
2. fig_resolution_visual.pdf: comparacao visual 128x128 vs 256x256 com zoom em filamentos
3. fig_postproc_visual.pdf: efeito morfologico Q1 vs Q2 vs Q3 em recorte filamentar
"""
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

from src.metrics.segmentation import compute_binary_metrics
from src.postprocessing.morphological import (
    q2_morphological_opening,
    q3_morphological_closing,
)

BASE = "/home/eduardo-exe/Projetos/Projeto PDI"
EXP = os.path.join(BASE, "experiments")
OUT = os.path.join(BASE, "artigo", "figs")
os.makedirs(OUT, exist_ok=True)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 8.0,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
})

OI = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "yellow": "#F0E442",
    "sky": "#56B4E9",
}
FULL_W = 180 / 25.4


def make_overlay(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """RGB overlay: TP branco, FP vermillion, FN azul, TN preto."""
    rgb = np.zeros((*pred.shape, 3), dtype=np.float32)
    tp = (pred == 1) & (gt == 1)
    fp = (pred == 1) & (gt == 0)
    fn = (pred == 0) & (gt == 1)
    rgb[tp] = [1.0, 1.0, 1.0]
    rgb[fp] = [0.84, 0.37, 0.0]
    rgb[fn] = [0.0, 0.45, 0.70]
    return rgb


def load_128_data():
    d = os.path.join(BASE, "data", "processed", "viscoelastic_instability_128")
    tx = np.load(os.path.join(d, "test_x.npy"), mmap_mode="r")
    ty = np.load(os.path.join(d, "test_y.npy"), mmap_mode="r")
    pz = {
        "unet": np.load(os.path.join(EXP, "viscoelastic_25gb", "probs_viscoelastic_instability_P4_unet_s42.npz"))["probs"],
        "segformer": np.load(os.path.join(EXP, "viscoelastic_25gb", "probs_viscoelastic_instability_P4_segformer_s42.npz"))["probs"],
        "mask2former": np.load(os.path.join(EXP, "viscoelastic_25gb", "probs_viscoelastic_instability_P9_mask2former_s42.npz"))["probs"],
    }
    return tx, ty, pz


def fig_qualitative_multiregime(tx, ty, pz):
    # AH [0,40), CAR [40,220), EIT [220,400)
    rows = [
        ("AH (treino)\n#20", 20),
        ("CAR (OOD)\n#130", 130),
        ("EIT (OOD)\n#300", 300),
    ]
    archs = [("unet", "U-Net ($P_4$)"), ("segformer", "SegFormer ($P_4$)"), ("mask2former", "Mask2Former ($P_9$)")]

    fig, axs = plt.subplots(3, 5, figsize=(FULL_W, 4.7), layout="constrained")
    col_titles = ["Campo $C_{xx}$", "Ground truth\n($\\mathrm{tr}(\\mathbf{C})>P_{75}$)"] + [t for _, t in archs]

    for r_i, (r_label, idx) in enumerate(rows):
        field = np.asarray(tx[idx, :, :, 3], dtype=np.float32)
        gt = np.asarray(ty[idx], dtype=np.float32)

        im = axs[r_i, 0].imshow(field, cmap="cividis", interpolation="nearest")
        axs[r_i, 0].set_ylabel(r_label, fontsize=8.0, fontweight="bold")
        axs[r_i, 1].imshow(gt, cmap="Greys_r", interpolation="nearest", vmin=0, vmax=1)

        for c_i, (a_key, _) in enumerate(archs, start=2):
            pred = (np.asarray(pz[a_key][idx], dtype=np.float32) >= 0.5).astype(np.float32)
            iou = compute_binary_metrics(pred, gt)["iou"]
            axs[r_i, c_i].imshow(make_overlay(pred, gt), interpolation="nearest")
            axs[r_i, c_i].text(
                0.03, 0.96, f"IoU={iou:.3f}".replace(".", ","),
                transform=axs[r_i, c_i].transAxes, va="top", ha="left",
                fontsize=6.3, color="white",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.68, edgecolor="none"),
            )

    for c_i, title in enumerate(col_titles):
        axs[0, c_i].set_title(title, fontsize=8.0)

    for ax in axs.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [
        Patch(facecolor="white", edgecolor="black", label="Verdadeiro positivo (VP)"),
        Patch(facecolor=OI["vermillion"], edgecolor="black", label="Falso positivo (FP)"),
        Patch(facecolor=OI["blue"], edgecolor="black", label="Falso negativo (FN)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7.5)
    out_path = os.path.join(OUT, "fig_qualitative_multiregime.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    print("ok fig_qualitative_multiregime.pdf")


def fig_resolution_visual(tx, ty, pz):
    d256 = os.path.join(BASE, "data", "processed", "viscoelastic_instability_256")
    ty256 = np.load(os.path.join(d256, "test_y.npy"), mmap_mode="r")
    p256 = np.load(os.path.join(EXP, "resolution_pilot_256", "probs_viscoelastic_instability_P4_unet_s42.npz"))["probs"]

    idx = 130  # CAR (OOD)
    gt128 = np.asarray(ty[idx], dtype=np.float32)
    pr128 = (np.asarray(pz["unet"][idx], dtype=np.float32) >= 0.5).astype(np.float32)
    gt256 = np.asarray(ty256[idx], dtype=np.float32)
    pr256 = (np.asarray(p256[idx], dtype=np.float32) >= 0.5).astype(np.float32)

    iou128 = compute_binary_metrics(pr128, gt128)["iou"]
    iou256 = compute_binary_metrics(pr256, gt256)["iou"]

    # Recorte de zoom equivalente nas duas escalas (regiao rica em filamentos)
    y0, y1, x0, x1 = 44, 108, 12, 76

    fig, axs = plt.subplots(2, 3, figsize=(FULL_W * 0.94, 4.4), layout="constrained")
    row_cfgs = [
        ("128×128\n(Protocolo)", gt128, pr128, iou128, 1),
        ("256×256\n(Piloto)", gt256, pr256, iou256, 2),
    ]

    for r_i, (r_lab, gt, pr, iou, scale) in enumerate(row_cfgs):
        ov = make_overlay(pr, gt)
        sy0, sy1, sx0, sx1 = y0 * scale, y1 * scale, x0 * scale, x1 * scale

        axs[r_i, 0].imshow(gt, cmap="Greys_r", interpolation="nearest", vmin=0, vmax=1)
        axs[r_i, 0].set_ylabel(r_lab, fontsize=8.0, fontweight="bold")
        axs[r_i, 1].imshow(ov, interpolation="nearest")
        axs[r_i, 1].add_patch(
            Rectangle((sx0, sy0), sx1 - sx0, sy1 - sy0, linewidth=1.0, edgecolor=OI["yellow"], facecolor="none")
        )
        axs[r_i, 1].text(
            0.03, 0.96, f"IoU={iou:.3f}".replace(".", ","),
            transform=axs[r_i, 1].transAxes, va="top", ha="left",
            fontsize=6.5, color="white",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.68, edgecolor="none"),
        )
        axs[r_i, 2].imshow(ov[sy0:sy1, sx0:sx1], interpolation="nearest")

    axs[0, 0].set_title("Ground truth")
    axs[0, 1].set_title("Predição U-Net ($P_4$, limiar $0{,}5$)")
    axs[0, 2].set_title("Zoom (região destacada)")

    for ax in axs.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [
        Patch(facecolor="white", edgecolor="black", label="VP"),
        Patch(facecolor=OI["vermillion"], edgecolor="black", label="FP"),
        Patch(facecolor=OI["blue"], edgecolor="black", label="FN"),
        Patch(facecolor="none", edgecolor=OI["yellow"], linewidth=1.2, label="Região ampliada"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=7.5)
    out_path = os.path.join(OUT, "fig_resolution_visual.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    print("ok fig_resolution_visual.pdf")


def fig_postproc_visual(ty, pz):
    idx = 300  # EIT (OOD)
    gt = np.asarray(ty[idx], dtype=np.uint8)
    probs = np.asarray(pz["unet"][idx], dtype=np.float32)

    # Parametros exatos calibrados em master_results.csv (unet + P4):
    # Q1 threshold=0.65; Q2 radius=1, threshold=0.65; Q3 radius=1, threshold=0.65
    m_q1 = (probs >= 0.65).astype(np.uint8)
    m_q2 = q2_morphological_opening(m_q1, radius=1)
    m_q3 = q3_morphological_closing(m_q1, radius=1)

    # Zoom central em filamentos finos do EIT
    y0, y1, x0, x1 = 36, 100, 32, 96
    gt_z = gt[y0:y1, x0:x1]

    panels = [
        ("Ground truth (zoom EIT)", None, None),
        (f"$Q_1$: Limiar $\\tau=0{{,}}65$", m_q1, compute_binary_metrics(m_q1, gt)["iou"]),
        (f"$Q_2$: Abertura ($r=1$)", m_q2, compute_binary_metrics(m_q2, gt)["iou"]),
        (f"$Q_3$: Fechamento ($r=1$)", m_q3, compute_binary_metrics(m_q3, gt)["iou"]),
    ]

    fig, axs = plt.subplots(1, 4, figsize=(FULL_W, 2.15), layout="constrained")
    axs[0].imshow(gt_z, cmap="Greys_r", interpolation="nearest", vmin=0, vmax=1)
    axs[0].set_title(panels[0][0], fontsize=7.8)

    for ax, (title, mask, iou) in zip(axs[1:], panels[1:]):
        ov = make_overlay(mask[y0:y1, x0:x1], gt_z)
        ax.imshow(ov, interpolation="nearest")
        ax.set_title(title, fontsize=7.8)
        ax.text(
            0.03, 0.96, f"IoU={iou:.3f}".replace(".", ","),
            transform=ax.transAxes, va="top", ha="left",
            fontsize=6.3, color="white",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.68, edgecolor="none"),
        )

    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [
        Patch(facecolor="white", edgecolor="black", label="Verdadeiro positivo (VP)"),
        Patch(facecolor=OI["vermillion"], edgecolor="black", label="Falso positivo (FP)"),
        Patch(facecolor=OI["blue"], edgecolor="black", label="Falso negativo (FN)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7.5)
    out_path = os.path.join(OUT, "fig_postproc_visual.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    print("ok fig_postproc_visual.pdf")


def fig_temporal_evolution(tx, ty, pz):
    """Evolucao temporal padronizada em dt = 0, 1, 5, 10, 15, 20 (CAR traj 0, indices 40..99)."""
    car_start = 40
    frames = [0, 1, 5, 10, 15, 20]
    t0 = 2546.0

    # EMA Q5 (alpha=0.85) reiniciada no inicio da trajetoria
    probs_traj = pz["unet"][car_start:car_start + 60]
    ema = np.zeros_like(probs_traj, dtype=np.float32)
    alpha = 0.85
    ema[0] = probs_traj[0]
    for k in range(1, len(probs_traj)):
        ema[k] = alpha * probs_traj[k] + (1.0 - alpha) * ema[k - 1]

    fig, axs = plt.subplots(2, 6, figsize=(FULL_W, 2.55), layout="constrained")
    axs[0, 0].set_ylabel("Campo $C_{xx}$", fontsize=7.5, fontweight="bold")
    axs[1, 0].set_ylabel("U-Net ($P_4, Q_5$)", fontsize=7.5, fontweight="bold")

    for c_i, fr in enumerate(frames):
        idx = car_start + fr
        field = np.asarray(tx[idx, :, :, 3], dtype=np.float32)
        gt = (np.asarray(ty[idx]) > 0.5).astype(np.uint8)
        pred = (ema[fr] >= 0.5).astype(np.uint8)
        iou = compute_binary_metrics(pred, gt)["iou"]

        axs[0, c_i].imshow(field, cmap="cividis", interpolation="nearest")
        axs[0, c_i].set_title(
            f"quadro {fr}\n$\\Delta t={fr}\\;\\;({t0 + fr:.0f})$",
            fontsize=7.0,
        )

        ov = make_overlay(pred, gt)
        axs[1, c_i].imshow(ov, interpolation="nearest")
        axs[1, c_i].text(
            0.03, 0.96, f"IoU={iou:.3f}".replace(".", ","),
            transform=axs[1, c_i].transAxes, va="top", ha="left",
            fontsize=5.8, color="white",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.68, edgecolor="none"),
        )

    for ax in axs.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [
        Patch(facecolor="white", edgecolor="black", label="Verdadeiro positivo (VP)"),
        Patch(facecolor=OI["vermillion"], edgecolor="black", label="Falso positivo (FP)"),
        Patch(facecolor=OI["blue"], edgecolor="black", label="Falso negativo (FN)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7.2)
    out_path = os.path.join(OUT, "fig_temporal_evolution.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    print("ok fig_temporal_evolution.pdf")


if __name__ == "__main__":
    tx, ty, pz = load_128_data()
    fig_qualitative_multiregime(tx, ty, pz)
    fig_resolution_visual(tx, ty, pz)
    fig_postproc_visual(ty, pz)
    fig_temporal_evolution(tx, ty, pz)
