"""
Recalcula (SEM RETREINAR) os itens apontados na auditoria do protocolo para viscoelastic_instability:
1. Calibra Q5 (EMA) na validação e avalia Q5 + métricas temporais no teste respeitando
   rigorosamente as fronteiras das trajetórias (manifest.json).
2. Preenche a coluna preprocessing_params e registra batch_size em notes no master_results.csv.
3. Calcula métricas por classe (fundo=0, extensão polimérica=1) e por regime físico no teste
   (AH, CAR, EIT, transtochaos_EIT_L, transtochaos_EIT_SAR, transtononchaos_EIT_L, transtononchaos_EIT_SAR)
   para as melhores configurações de cada arquitetura.
"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.well_loader import PhysicsSegmentationDataset
from src.metrics.segmentation import compute_binary_metrics
from src.metrics.temporal import compute_temporal_stability_metrics
from src.models import build_model
from src.pipeline.grid_evaluator import PostprocessingGridEvaluator
from src.pipeline.trainer import ModelTrainer
from src.runner.run_experiment import PREPROCESSORS, PREPROCESSOR_PARAMS

DATA_DIR = "data/processed/viscoelastic_instability_128"
EXP_DIR = "experiments/viscoelastic_25gb"
CSV_PATH = os.path.join(EXP_DIR, "master_results.csv")
BACKUP_PATH = os.path.join(EXP_DIR, "master_results_pre_audit_backup.csv")
PER_REGIME_CSV = os.path.join(EXP_DIR, "per_regime_and_class_metrics.csv")
SEED = 42


def infer_val_probs(val_x_p, val_y, prep_id, arch, device):
    batch_size = 2 if arch == "mask2former" else 4
    val_ds = PhysicsSegmentationDataset(val_x_p, val_y, preprocessor=None)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = build_model(arch, in_channels=val_x_p.shape[-1], num_classes=1)
    ckpt_path = os.path.join(EXP_DIR, "checkpoints", f"best_viscoelastic_instability_{prep_id}_{arch}_s{SEED}.pt")
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    trainer = ModelTrainer(model=model, device=device, optimizer=optimizer, use_amp=True)
    val_probs, _ = trainer.predict_probabilities(val_loader)
    del model, trainer, state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return val_probs


def compute_binary_and_background_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray):
    fg = compute_binary_metrics(pred_mask, gt_mask)
    bg = compute_binary_metrics(1 - pred_mask, 1 - gt_mask)
    return {
        "fg_IoU": fg["iou"],
        "fg_Dice": fg["dice"],
        "fg_Precision": fg["precision"],
        "fg_Recall": fg["recall"],
        "bg_IoU": bg["iou"],
        "bg_Dice": bg["dice"],
        "mIoU_macro": 0.5 * (fg["iou"] + bg["iou"]),
        "mDice_macro": 0.5 * (fg["dice"] + bg["dice"]),
    }


def main():
    if not os.path.exists(BACKUP_PATH):
        shutil.copy2(CSV_PATH, BACKUP_PATH)
        print(f"[Backup] Criado em {BACKUP_PATH}")

    with open(os.path.join(DATA_DIR, "manifest.json")) as f:
        manifest = json.load(f)

    val_traj_lens = manifest["splits"]["valid"]["trajectory_lengths"]
    test_traj_lens = manifest["splits"]["test"]["trajectory_lengths"]
    test_files = manifest["splits"]["test"]["files"]

    train_x = np.load(os.path.join(DATA_DIR, "train_x.npy"))
    val_x = np.load(os.path.join(DATA_DIR, "valid_x.npy"))
    val_y = np.load(os.path.join(DATA_DIR, "valid_y.npy"))
    test_y = np.load(os.path.join(DATA_DIR, "test_y.npy"))

    df = pd.read_csv(CSV_PATH)
    df["preprocessing_params"] = df["preprocessing_params"].astype(object)
    df["postprocessing_params"] = df["postprocessing_params"].astype(object)
    df["notes"] = df["notes"].astype(object)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    preps = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10"]
    archs = ["unet", "segformer", "mask2former"]

    for prep_id in preps:
        print(f"[Prep {prep_id}] Materializando validação...", flush=True)
        prep_fn = PREPROCESSORS[prep_id](train_x)
        val_x_p = prep_fn(val_x)
        prep_params_str = str(PREPROCESSOR_PARAMS[prep_id])

        for arch in archs:
            batch_size = 2 if arch == "mask2former" else 4
            note_str = (
                f"Protocolo completo viscoelastic_instability ~25GB "
                f"(batch_size={batch_size}, lr=1e-4, grad_clip=1.0, EMA/temporal isolado por trajetoria)"
            )
            prob_path = os.path.join(EXP_DIR, f"probs_viscoelastic_instability_{prep_id}_{arch}_s{SEED}.npz")
            test_probs = np.load(prob_path)["probs"].astype(np.float32)

            val_probs = infer_val_probs(val_x_p, val_y, prep_id, arch, device)
            calibrated = PostprocessingGridEvaluator.calibrate_on_validation(
                val_probs, val_y, trajectory_lengths=val_traj_lens
            )
            evaluator = PostprocessingGridEvaluator(
                prob_maps=test_probs,
                ground_truth=test_y,
                calibrated_params=calibrated,
                trajectory_lengths=test_traj_lens,
            )

            for q_id in ["BASELINE", "Q1", "Q2", "Q3", "Q4", "Q5"]:
                mask_row = (
                    (df["preprocessing_id"] == prep_id)
                    & (df["architecture"] == arch)
                    & (df["postprocessing_id"] == q_id)
                )
                assert mask_row.sum() == 1, f"Esperada 1 linha para {prep_id}/{arch}/{q_id}"
                idx = df.index[mask_row][0]

                masks, used_params = evaluator.apply_single_method(q_id)
                t_metrics = compute_temporal_stability_metrics(
                    masks, trajectory_lengths=test_traj_lens
                )

                df.at[idx, "preprocessing_params"] = prep_params_str
                df.at[idx, "notes"] = note_str
                df.at[idx, "temporal_iou"] = t_metrics["temporal_iou_consistency"]
                df.at[idx, "area_variation"] = t_metrics["mean_area_variation"]
                df.at[idx, "centroid_disp"] = t_metrics["mean_centroid_displacement"]

                if q_id == "Q5":
                    m = compute_binary_metrics(masks, test_y)
                    df.at[idx, "postprocessing_params"] = str(used_params)
                    df.at[idx, "IoU"] = m["iou"]
                    df.at[idx, "Dice"] = m["dice"]
                    df.at[idx, "Precision"] = m["precision"]
                    df.at[idx, "Recall"] = m["recall"]

            print(f"  -> {prep_id} x {arch}: temporal_iou(BASELINE)={df.loc[(df['preprocessing_id']==prep_id)&(df['architecture']==arch)&(df['postprocessing_id']=='BASELINE'), 'temporal_iou'].values[0]:.4f}", flush=True)

    df.to_csv(CSV_PATH, index=False)
    print(f"[OK] {CSV_PATH} atualizado com sucesso ({len(df)} linhas).")

    # Métricas por classe (fundo vs foreground) e por regime físico (7 regimes no teste)
    best_configs = [
        ("unet", "P4", "Q1"),
        ("segformer", "P4", "Q4"),
        ("mask2former", "P9", "Q2"),
    ]
    regime_rows = []
    for arch, prep_id, q_id in best_configs:
        prob_path = os.path.join(EXP_DIR, f"probs_viscoelastic_instability_{prep_id}_{arch}_s{SEED}.npz")
        test_probs = np.load(prob_path)["probs"].astype(np.float32)

        prep_fn = PREPROCESSORS[prep_id](train_x)
        val_x_p = prep_fn(val_x)
        val_probs = infer_val_probs(val_x_p, val_y, prep_id, arch, device)
        calibrated = PostprocessingGridEvaluator.calibrate_on_validation(
            val_probs, val_y, trajectory_lengths=val_traj_lens
        )
        evaluator = PostprocessingGridEvaluator(
            prob_maps=test_probs,
            ground_truth=test_y,
            calibrated_params=calibrated,
            trajectory_lengths=test_traj_lens,
        )
        full_masks, _ = evaluator.apply_single_method(q_id)

        # Global (ALL)
        g = compute_binary_and_background_metrics(full_masks, test_y)
        regime_rows.append({"architecture": arch, "prep_id": prep_id, "post_id": q_id, "regime": "ALL", "n_frames": len(test_y), **g})

        # Por regime
        offset = 0
        for fmeta in test_files:
            n_f = fmeta["total_frames"]
            sl = slice(offset, offset + n_f)
            r = compute_binary_and_background_metrics(full_masks[sl], test_y[sl])
            regime_rows.append({"architecture": arch, "prep_id": prep_id, "post_id": q_id, "regime": fmeta["regime"], "n_frames": n_f, **r})
            offset += n_f

    df_reg = pd.DataFrame(regime_rows)
    df_reg.to_csv(PER_REGIME_CSV, index=False)
    print(f"[OK] Métricas por regime e classe salvas em {PER_REGIME_CSV}")
    print(df_reg[df_reg["architecture"] == "unet"].to_string(index=False))


if __name__ == "__main__":
    main()

