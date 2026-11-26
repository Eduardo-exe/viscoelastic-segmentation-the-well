"""
Piloto: viscoelastic_instability (1 dataset, P1 × 3 archs × BASELINE+Q1-Q5).
Segue o protocolo padrão: 20 épocas, 128px, train/val/test por trajetórias.

Dados disponíveis: 2 trajetórias × 20 steps = 40 amostras totais.
Split: traj0[0:14]=train, traj0[14:20]=val, traj1=test.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import h5py
import numpy as np
import pandas as pd
import torch

from src.data.well_loader import downsample_to_max_dim
from src.data.ground_truth.viscoelastic import generate_polymer_stretch_ground_truth
from src.runner.run_experiment import run_single_experiment

HDF5_PATH = "data/raw/viscoelastic_instability/data/valid/viscoelastic_instability_AH.hdf5"
OUTPUT_DIR = "experiments/pilot_viscoelastic"
SEED = 42
EPOCHS = 20
BATCH_SIZE = 2  # RTX 2060 6GB
LR = 1e-4


def load_viscoelastic_data():
    """Carrega campos e gera GT para viscoelastic_instability."""
    with h5py.File(HDF5_PATH, "r") as f:
        # Tensor de conformação C: (n_traj, n_steps, H, W, 2, 2)
        C = f["t2_fields/C"][:]        # (2, 20, 512, 512, 2, 2)
        pressure = f["t0_fields/pressure"][:]  # (2, 20, 512, 512)
        velocity = f["t1_fields/velocity"][:]  # (2, 20, 512, 512, 2)

    n_traj, n_steps, H, W = pressure.shape

    all_frames = []
    all_masks = []
    for t in range(n_traj):
        for s in range(n_steps):
            # C_xx e C_yy
            c_xx = C[t, s, :, :, 0, 0]
            c_yy = C[t, s, :, :, 1, 1]

            # Campos de entrada: pressure, vx, vy, c_xx, c_yy  (5 canais)
            vx = velocity[t, s, :, :, 0]
            vy = velocity[t, s, :, :, 1]
            p = pressure[t, s]

            frame = np.stack([p, vx, vy, c_xx, c_yy], axis=-1)  # (H, W, 5)
            mask = generate_polymer_stretch_ground_truth(c_xx, c_yy, stretch_percentile=75.0)
            all_frames.append(frame)
            all_masks.append(mask)

    frames = np.array(all_frames, dtype=np.float32)  # (40, 512, 512, 5)
    masks = np.array(all_masks, dtype=np.uint8)       # (40, 512, 512)

    # Downsample para max_dim=128
    frames_ds, masks_ds = downsample_to_max_dim(frames, masks, max_dim=128)
    print(f"[INFO] Resolução: {frames.shape[1]}x{frames.shape[2]} -> {frames_ds.shape[1]}x{frames_ds.shape[2]}")

    return frames_ds, masks_ds, n_traj, n_steps


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("[1/3] Carregando dados...")
    frames, masks, n_traj, n_steps = load_viscoelastic_data()

    # Split por trajetórias: traj0 = 20 amostras, traj1 = 20 amostras
    traj0 = frames[:n_steps]
    traj0_m = masks[:n_steps]
    traj1 = frames[n_steps:]
    traj1_m = masks[n_steps:]

    # traj0 -> train (14) + val (6), traj1 -> test (20)
    train_x, train_y = traj0[:14], traj0_m[:14]
    val_x, val_y = traj0[14:], traj0_m[14:]
    test_x, test_y = traj1, traj1_m

    print(f"[INFO] Train={len(train_x)}, Val={len(val_x)}, Test={len(test_x)}")
    print(f"[INFO] Resolução: {train_x.shape[1]}x{train_x.shape[2]}, Canais={train_x.shape[3]}")

    # Configuração do piloto: P1 × 3 arquiteturas
    prep_ids = ["P1"]
    architectures = ["unet", "segformer", "mask2former"]

    all_results = []
    total = len(prep_ids) * len(architectures)
    idx = 0

    for prep_id in prep_ids:
        for arch in architectures:
            idx += 1
            print(f"\n[2/3] Experimento {idx}/{total}: {prep_id} × {arch}")
            try:
                meta = {
                    "dataset_variant": "AH",
                    "trajectory_split": "traj0[0:14]/traj0[14:20]/traj1",
                    "resolution_original": "512x512",
                    "resolution_used": f"{train_x.shape[1]}x{train_x.shape[2]}",
                    "notes": "Piloto P1 × 3 arquiteturas",
                }
                df = run_single_experiment(
                    train_x=train_x, train_y=train_y,
                    val_x=val_x, val_y=val_y,
                    test_x=test_x, test_y=test_y,
                    dataset_name="viscoelastic_instability",
                    prep_id=prep_id,
                    arch_name=arch,
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    lr=LR,
                    seed=SEED,
                    output_dir=OUTPUT_DIR,
                    extra_metadata=meta,
                )
                all_results.append(df)
                print(df[["architecture", "postprocessing_id", "IoU", "Dice"]].to_string(index=False))
            except Exception as e:
                print(f"[ERRO] {prep_id} × {arch}: {e}")
                import traceback
                traceback.print_exc()

    if all_results:
        final = pd.concat(all_results, ignore_index=True)
        csv_path = os.path.join(OUTPUT_DIR, "pilot_results.csv")
        final.to_csv(csv_path, index=False)
        print(f"\n[3/3] Resultados salvos em {csv_path}")
        print(final[["architecture", "postprocessing_id", "IoU", "Dice", "latency_ms"]].to_string(index=False))
    else:
        print("[ERRO] Nenhum resultado gerado.")


if __name__ == "__main__":
    main()
