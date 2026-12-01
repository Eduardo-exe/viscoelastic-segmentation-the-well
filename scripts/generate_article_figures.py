"""
Gera as figuras do artigo do Grupo 11 (viscoelastic_instability) em PDF vetorial.
Todos os rotulos, eixos, titulos e legendas em portugues. Paleta Okabe-Ito
(acessivel a daltonismo), codificacao redundante (cor + marcador/hachura).
Fonte dos dados: CSVs reais do grid (seed=42) e arrays processados 128x128.
Nenhum numero inventado: tudo lido de experiments/ e data/processed/.
"""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

BASE = "/home/eduardo-exe/Projetos/Projeto PDI"
EXP = os.path.join(BASE, "experiments")
OUT = os.path.join(BASE, "artigo", "figs")
os.makedirs(OUT, exist_ok=True)

# ---- Estilo global (duas colunas, fonte serif compativel com elsarticle/Times) ----
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "axes.grid": True,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.35,
    "savefig.bbox": None,
    "pdf.fonttype": 42,
})

# Okabe-Ito
OI = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
    "vermillion": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
    "yellow": "#F0E442", "grey": "#808080", "black": "#000000",
}
ARCH_COLOR = {"unet": OI["blue"], "segformer": OI["orange"], "mask2former": OI["green"]}
ARCH_MARK = {"unet": "o", "segformer": "s", "mask2former": "^"}
ARCH_HATCH = {"unet": "", "segformer": "//", "mask2former": ".."}
ARCH_LABEL = {"unet": "U-Net", "segformer": "SegFormer MiT-B0", "mask2former": "Mask2Former Swin"}

COL_W = 89 / 25.4   # largura de coluna (mm->in)
FULL_W = 180 / 25.4  # largura total (duas colunas)

def vcomma(ax, axis="y"):
    fmt = mpl.ticker.FuncFormatter(lambda v, p: ("%.2f" % v).replace(".", ","))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)

m = pd.read_csv(os.path.join(EXP, "viscoelastic_25gb", "master_results.csv"))
m["peak_mb"] = m.peak_memory.astype(str).str.replace(" MB", "", regex=False).astype(float)
base = m[m.postprocessing_id == "BASELINE"].copy()
P_ORDER = [f"P{i}" for i in range(1, 11)]
P_LABEL = {"P1": "P1\nZ-score", "P2": "P2\nRMS", "P3": "P3\nRobusta", "P4": "P4\nMin-Max",
           "P5": "P5\nClip", "P6": "P6\nGauss.", "P7": "P7\nMediana", "P8": "P8\nBilat.",
           "P9": "P9\nAnisotr.", "P10": "P10\nWavelet"}

# =====================================================================
# FIG 1: Pre-processamento P1-P10 x 3 arquiteturas (IoU baseline)
# =====================================================================
def fig_preproc():
    piv = base.pivot_table(index="preprocessing_id", columns="architecture", values="IoU").reindex(P_ORDER)
    fig, ax = plt.subplots(figsize=(FULL_W, 2.7), layout="constrained")
    x = np.arange(len(P_ORDER)); w = 0.26
    for i, a in enumerate(["unet", "segformer", "mask2former"]):
        ax.bar(x + (i - 1) * w, piv[a].values, w, label=ARCH_LABEL[a],
               color=ARCH_COLOR[a], edgecolor="black", linewidth=0.4,
               hatch=ARCH_HATCH[a])
    ax.set_xticks(x)
    ax.set_xticklabels([P_LABEL[p] for p in P_ORDER])
    ax.set_ylabel("IoU (teste, primeiro plano)")
    ax.set_xlabel("Técnica de pré-processamento")
    ax.set_ylim(0, 1.0)
    vcomma(ax)
    ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.14))
    ax.axhline(0.0, color="black", lw=0.6)
    fig.savefig(os.path.join(OUT, "fig_preproc.pdf"))
    plt.close(fig)
    print("ok fig_preproc.pdf")

# =====================================================================
# FIG 2: Impacto do pos-processamento (U-Net): IoU e consistencia temporal
# =====================================================================
def fig_postproc():
    sub = m[m.architecture == "unet"]
    order = ["BASELINE", "Q1", "Q2", "Q3", "Q4", "Q5"]
    agg = sub.groupby("postprocessing_id")[["IoU", "temporal_iou", "area_variation"]].mean().reindex(order)
    labels = ["Base", "Q1\nLimiar", "Q2\nAbert.", "Q3\nFech.", "Q4\nComp.", "Q5\nTemp."]
    colors = [OI["grey"]] + [OI["blue"]] * 5
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 2.5), layout="constrained")
    x = np.arange(len(order))
    bars0 = axs[0].bar(x, agg["IoU"].values, color=colors, edgecolor="black", linewidth=0.4)
    for xi, v in zip(x, agg["IoU"].values):
        axs[0].text(xi, v + 0.003, ("%.3f" % v).replace(".", ","), ha="center", va="bottom", fontsize=6.0)
    axs[0].set_xticks(x); axs[0].set_xticklabels(labels)
    axs[0].set_ylabel("IoU média (U-Net, P1–P10)")
    axs[0].set_ylim(0.80, 0.905)
    axs[0].axhline(agg["IoU"]["BASELINE"], color=OI["vermillion"], ls="--", lw=0.8,
                   label="Referência (BASELINE)")
    axs[0].legend(loc="lower left", frameon=False)
    vcomma(axs[0])
    axs[0].set_title("(a) Acurácia de segmentação")
    axs[1].bar(x, agg["temporal_iou"].values, color=["#999999"] + [OI["green"]] * 5,
               edgecolor="black", linewidth=0.4)
    for xi, v in zip(x, agg["temporal_iou"].values):
        axs[1].text(xi, v + 0.0012, ("%.3f" % v).replace(".", ","), ha="center", va="bottom", fontsize=6.0)
    axs[1].set_xticks(x); axs[1].set_xticklabels(labels)
    axs[1].set_ylabel("IoU temporal consecutiva")
    axs[1].set_ylim(0.34, 0.39)
    axs[1].set_yticks([0.34, 0.35, 0.36, 0.37, 0.38, 0.39])
    axs[1].axhline(agg["temporal_iou"]["BASELINE"], color=OI["vermillion"], ls="--", lw=0.8)
    vcomma(axs[1])
    axs[1].set_title("(b) Consistência temporal")
    fig.savefig(os.path.join(OUT, "fig_postproc.pdf"))
    plt.close(fig)
    print("ok fig_postproc.pdf")

# =====================================================================
# FIG 3: Desempenho por regime fisico (OOD vs in-distribution)
# =====================================================================
def fig_regime():
    pr = pd.read_csv(os.path.join(EXP, "viscoelastic_25gb", "per_regime_and_class_metrics.csv"))
    regimes = ["AH", "CAR", "EIT", "transtochaos_EIT_L", "transtochaos_EIT_SAR",
               "transtononchaos_EIT_L", "transtononchaos_EIT_SAR"]
    rlab = {"AH": "AH", "CAR": "CAR", "EIT": "EIT",
            "transtochaos_EIT_L": "t→caos\nEIT-L", "transtochaos_EIT_SAR": "t→caos\nEIT-SAR",
            "transtononchaos_EIT_L": "t→ñcaos\nEIT-L", "transtononchaos_EIT_SAR": "t→ñcaos\nEIT-SAR"}
    # regimes presentes no treino (in-distribution)
    train_regimes = {"AH", "transtochaos_EIT_SAR", "transtononchaos_EIT_L"}
    fig, ax = plt.subplots(figsize=(FULL_W, 2.8), layout="constrained")
    x = np.arange(len(regimes)); w = 0.26
    for i, a in enumerate(["unet", "segformer", "mask2former"]):
        vals = []
        for rg in regimes:
            row = pr[(pr.architecture == a) & (pr.regime == rg)]
            vals.append(row["fg_IoU"].values[0] if len(row) else np.nan)
        ax.bar(x + (i - 1) * w, vals, w, label=ARCH_LABEL[a], color=ARCH_COLOR[a],
               edgecolor="black", linewidth=0.4, hatch=ARCH_HATCH[a])
    # sombreamento dos regimes in-distribution
    for j, rg in enumerate(regimes):
        if rg in train_regimes:
            ax.axvspan(j - 0.45, j + 0.45, color=OI["yellow"], alpha=0.18, zorder=0)
    ax.set_xticks(x); ax.set_xticklabels([rlab[r] for r in regimes])
    ax.set_ylabel("IoU por regime (primeiro plano)")
    ax.set_xlabel("Regime físico  (faixa amarela = presente no treino; demais = OOD)")
    ax.set_ylim(0, 1.0)
    vcomma(ax)
    handles = [Patch(facecolor=ARCH_COLOR[a], edgecolor="black", hatch=ARCH_HATCH[a],
                     label=ARCH_LABEL[a]) for a in ["unet", "segformer", "mask2former"]]
    handles.append(Patch(facecolor=OI["yellow"], alpha=0.3, label="In-distribution (treino)"))
    ax.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
              bbox_to_anchor=(0.5, 1.13))
    fig.savefig(os.path.join(OUT, "fig_regime.pdf"))
    plt.close(fig)
    print("ok fig_regime.pdf")

# =====================================================================
# FIG 4: Piloto de resolucao 128 vs 256 (U-Net, P4)
# =====================================================================
def fig_resolution():
    p256 = pd.read_csv(os.path.join(EXP, "resolution_pilot_256", "master_results.csv"))
    r128 = m[(m.architecture == "unet") & (m.preprocessing_id == "P4")]
    def getv(df, q, col):
        r = df[df.postprocessing_id == q]
        return float(r[col].values[0])
    cats = ["BASELINE", "Q1", "Q5"]
    clabel = ["BASELINE", "Q1 (limiar)", "Q5 (temporal)"]
    iou128 = [getv(r128, q, "IoU") for q in cats]
    iou256 = [getv(p256, q, "IoU") for q in cats]
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 2.4), layout="constrained",
                            gridspec_kw={"width_ratios": [1.5, 1]})
    x = np.arange(len(cats)); w = 0.36
    axs[0].bar(x - w / 2, iou128, w, label="128×128", color=OI["sky"],
               edgecolor="black", linewidth=0.4)
    axs[0].bar(x + w / 2, iou256, w, label="256×256", color=OI["vermillion"],
               edgecolor="black", linewidth=0.4, hatch="//")
    for xi, (a, b) in enumerate(zip(iou128, iou256)):
        axs[0].text(xi - w / 2, a + 0.004, ("%.3f" % a).replace(".", ","), ha="center", va="bottom", fontsize=6.3)
        axs[0].text(xi + w / 2, b + 0.004, ("%.3f" % b).replace(".", ","), ha="center", va="bottom", fontsize=6.3)
    axs[0].set_xticks(x); axs[0].set_xticklabels(clabel)
    axs[0].set_ylabel("IoU (teste)")
    axs[0].set_ylim(0.88, 1.005)
    vcomma(axs[0])
    axs[0].legend(frameon=False, loc="upper center", ncol=2)
    axs[0].set_title("(a) Acurácia vs. resolução")
    # custo
    lat = [getv(r128, "BASELINE", "latency_ms"), getv(p256, "BASELINE", "latency_ms")]
    mem = [float(r128[r128.postprocessing_id == "BASELINE"]["peak_mb"].values[0]),
           float(str(p256[p256.postprocessing_id == "BASELINE"]["peak_memory"].values[0]).replace(" MB", ""))]
    x2 = np.arange(2)
    ax2 = axs[1]; ax2b = ax2.twinx()
    ax2.grid(False); ax2b.grid(False)
    b1 = ax2.bar(x2 - 0.2, lat, 0.4, color=OI["blue"], edgecolor="black", linewidth=0.4, label="Latência")
    b2 = ax2b.bar(x2 + 0.2, mem, 0.4, color=OI["green"], edgecolor="black", linewidth=0.4,
                  hatch="..", label="VRAM pico")
    ax2.set_xticks(x2); ax2.set_xticklabels(["128²", "256²"])
    ax2.set_ylabel("Latência (ms/quadro)", color=OI["blue"])
    ax2b.set_ylabel("VRAM de pico (MB)", color=OI["green"])
    ax2.tick_params(axis="y", colors=OI["blue"]); ax2b.tick_params(axis="y", colors=OI["green"])
    ax2.set_title("(b) Custo computacional")
    ax2.legend(handles=[b1, b2], loc="upper left", frameon=False)
    fig.savefig(os.path.join(OUT, "fig_resolution.pdf"))
    plt.close(fig)
    print("ok fig_resolution.pdf")

# =====================================================================
# FIG 5: Compromisso acuracia x latencia x VRAM (melhor config por arq.)
# =====================================================================
def fig_tradeoff():
    # melhor IoU de cada arquitetura (qualquer P, BASELINE)
    fig, ax = plt.subplots(figsize=(COL_W, 2.5), layout="constrained")
    offsets = {"unet": (8, -2), "segformer": (7, -2), "mask2former": (-22, 16)}
    for a in ["unet", "segformer", "mask2former"]:
        sub = base[base.architecture == a].sort_values("IoU", ascending=False).iloc[0]
        size = sub["peak_mb"]
        ax.scatter(sub["latency_ms"], sub["IoU"], s=size * 0.45, color=ARCH_COLOR[a],
                   marker=ARCH_MARK[a], edgecolor="black", linewidth=0.6, alpha=0.85)
        ox, oy = offsets[a]
        ax.annotate(sub["preprocessing_id"], (sub["latency_ms"], sub["IoU"]),
                    textcoords="offset points", xytext=(ox, oy), fontsize=6.5)
    ax.set_xlabel("Latência de inferência (ms/quadro)")
    ax.set_ylabel("Melhor IoU (BASELINE)")
    ax.set_xscale("log")
    ax.set_xlim(1.3, 45)
    ax.set_xticks([2, 3, 5, 10, 20, 30])
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, p: ("%g" % v)))
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_ylim(0, 1.0)
    vcomma(ax)
    handles = [
        Line2D([0], [0], marker=ARCH_MARK[a], color="w", label=ARCH_LABEL[a],
               markerfacecolor=ARCH_COLOR[a], markeredgecolor="black", markeredgewidth=0.6,
               markersize=6.5)
        for a in ["unet", "segformer", "mask2former"]
    ]
    ax.legend(handles=handles, frameon=False, loc="lower left", fontsize=6.8)
    ax.text(0.97, 0.03, "área ∝ VRAM de pico", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=6.3, style="italic", color=OI["grey"])
    fig.savefig(os.path.join(OUT, "fig_tradeoff.pdf"))
    plt.close(fig)
    print("ok fig_tradeoff.pdf")

# =====================================================================
# FIG 6: Qualitativa - campo + GT + predicoes das 3 arquiteturas (quadro OOD EIT)
# =====================================================================
def fig_qualitative():
    d = os.path.join(BASE, "data", "processed", "viscoelastic_instability_128")
    tx = np.load(os.path.join(d, "test_x.npy"), mmap_mode="r")
    ty = np.load(os.path.join(d, "test_y.npy"), mmap_mode="r")
    # offsets de regime no teste: AH40, CAR180, EIT180,...
    # escolhe um quadro no regime EIT (OOD), ~meio da 1a trajetoria EIT
    idx = 250  # dentro de CAR(40-219)->EIT(220-399); 250 ∈ EIT? CAR=40..219, EIT=220..399
    # garante EIT:
    idx = 300
    pz = {
        "unet": np.load(os.path.join(EXP, "viscoelastic_25gb", "probs_viscoelastic_instability_P4_unet_s42.npz"))["probs"],
        "segformer": np.load(os.path.join(EXP, "viscoelastic_25gb", "probs_viscoelastic_instability_P4_segformer_s42.npz"))["probs"],
        "mask2former": np.load(os.path.join(EXP, "viscoelastic_25gb", "probs_viscoelastic_instability_P9_mask2former_s42.npz"))["probs"],
    }
    field = np.asarray(tx[idx, :, :, 3], dtype=np.float32)  # canal C_xx
    gt = np.asarray(ty[idx], dtype=np.float32)
    fig, axs = plt.subplots(1, 5, figsize=(FULL_W, 1.9), layout="constrained")
    im = axs[0].imshow(field, cmap="cividis", interpolation="nearest")
    axs[0].set_title("Campo $C_{xx}$ (entrada)")
    fig.colorbar(im, ax=axs[0], fraction=0.046, pad=0.02)
    axs[1].imshow(gt, cmap="Greys_r", interpolation="nearest", vmin=0, vmax=1)
    axs[1].set_title("Ground truth\n(tr$(C)>P_{75}$)")
    titles = {"unet": "U-Net (P4)", "segformer": "SegFormer (P4)", "mask2former": "Mask2Former (P9)"}
    for ax, a in zip(axs[2:], ["unet", "segformer", "mask2former"]):
        pred = (np.asarray(pz[a][idx], dtype=np.float32) >= 0.5).astype(np.float32)
        # overlay: TP branco, FP vermelho, FN azul
        rgb = np.zeros((*pred.shape, 3))
        tp = (pred == 1) & (gt == 1); fp = (pred == 1) & (gt == 0); fn = (pred == 0) & (gt == 1)
        rgb[tp] = [1, 1, 1]
        rgb[fp] = [0.84, 0.37, 0.0]   # vermillion
        rgb[fn] = [0.0, 0.45, 0.70]   # blue
        ax.imshow(rgb, interpolation="nearest")
        ax.set_title(titles[a])
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
    # legenda de overlay
    handles = [Patch(facecolor="white", edgecolor="black", label="VP"),
               Patch(facecolor=OI["vermillion"], label="FP"),
               Patch(facecolor=OI["blue"], label="FN")]
    axs[4].legend(handles=handles, loc="lower right", fontsize=6.0, frameon=True,
                  framealpha=0.85, handlelength=1.0)
    fig.savefig(os.path.join(OUT, "fig_qualitative.pdf"))
    plt.close(fig)
    print("ok fig_qualitative.pdf  (quadro idx=%d, regime EIT/OOD)" % idx)

if __name__ == "__main__":
    fig_preproc()
    fig_postproc()
    fig_regime()
    fig_resolution()
    fig_tradeoff()
    fig_qualitative()
    print("Figuras geradas em", OUT)
