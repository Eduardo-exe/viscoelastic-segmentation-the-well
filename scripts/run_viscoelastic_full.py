"""
Executa o protocolo completo no subconjunto representativo (~23 GB -> 128x128)
de viscoelastic_instability:
- 10 pré-processamentos (P1..P10)
- 3 arquiteturas (unet, segformer, mask2former)
- BASELINE + Q1..Q5 calibrados na validação e avaliados no teste
- 20 épocas fixas, best_model.pt na validação, seed=42
Com retomada automática (pula pares já concluídos no CSV).
"""
import json
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import torch

from src.runner.run_experiment import run_single_experiment

DATA_DIR = "data/processed/viscoelastic_instability_128"
OUTPUT_DIR = "experiments/viscoelastic_25gb"
SEED = 42
EPOCHS = 20
BATCH_SIZE = 4
LR = 1e-4

PREP_IDS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10"]
ARCHITECTURES = ["unet", "segformer", "mask2former"]


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("[1/3] Carregando cache 128x128...")
    train_x = np.load(os.path.join(DATA_DIR, "train_x.npy"))
    train_y = np.load(os.path.join(DATA_DIR, "train_y.npy"))
    val_x = np.load(os.path.join(DATA_DIR, "valid_x.npy"))
    val_y = np.load(os.path.join(DATA_DIR, "valid_y.npy"))
    test_x = np.load(os.path.join(DATA_DIR, "test_x.npy"))
    test_y = np.load(os.path.join(DATA_DIR, "test_y.npy"))
    manifest_path = os.path.join(DATA_DIR, "manifest.json")
    val_traj_lens, test_traj_lens = None, None
    if os.path.exists(manifest_path):
        with open(manifest_path) as mf:
            manifest = json.load(mf)
        val_traj_lens = manifest["splits"]["valid"]["trajectory_lengths"]
        test_traj_lens = manifest["splits"]["test"]["trajectory_lengths"]
    print(f"  Train: {train_x.shape} | Val: {val_x.shape} | Test: {test_x.shape}")

    master_csv = os.path.join(OUTPUT_DIR, "master_results.csv")
    done_pairs = set()
    if os.path.exists(master_csv):
        existing = pd.read_csv(master_csv)
        for _, row in existing.iterrows():
            done_pairs.add((row["preprocessing_id"], row["architecture"]))
        print(f"  [Retomada] {len(done_pairs)} pares (prep, arch) já concluídos.")

    total = len(PREP_IDS) * len(ARCHITECTURES)
    idx = 0
    for prep_id in PREP_IDS:
        for arch in ARCHITECTURES:
            idx += 1
            if (prep_id, arch) in done_pairs:
                print(f"[{idx}/{total}] Pulando {prep_id} x {arch} (já concluído)")
                continue

            print(f"\n[2/3] Treino {idx}/{total}: {prep_id} x {arch}", flush=True)
            batch_size = 2 if arch == "mask2former" else BATCH_SIZE
            meta = {
                "dataset_variant": "multi-regime (AH, CAR, EIT, transtochaos, transtononchaos)",
                "trajectory_split": "official train/valid/test (23.0 GB subset)",
                "resolution_original": "512x512",
                "resolution_used": f"{train_x.shape[1]}x{train_x.shape[2]}",
                "sample_budget_gb": 23.0,
                "notes": f"Protocolo completo viscoelastic_instability ~25GB (batch_size={batch_size}, lr={LR}, grad_clip=1.0, EMA/temporal isolado por trajetoria)",
            }
            df = run_single_experiment(
                train_x=train_x, train_y=train_y,
                val_x=val_x, val_y=val_y,
                test_x=test_x, test_y=test_y,
                dataset_name="viscoelastic_instability",
                prep_id=prep_id,
                arch_name=arch,
                epochs=EPOCHS,
                batch_size=batch_size,
                lr=LR,
                seed=SEED,
                output_dir=OUTPUT_DIR,
                extra_metadata=meta,
                val_trajectory_lengths=val_traj_lens,
                test_trajectory_lengths=test_traj_lens,
            )
            print(df[["preprocessing_id", "architecture", "postprocessing_id", "IoU", "Dice"]].to_string(index=False))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"\n[3/3] Execução finalizada. Resultados em {master_csv}")


if __name__ == "__main__":
    main()
