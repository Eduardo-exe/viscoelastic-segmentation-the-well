"""
Converte os arquivos HDF5 baixados (~23 GB) de viscoelastic_instability (512x512)
para o cache espacial 128x128 (sem upscaling, antialiasing nos campos, nearest nas máscaras),
preservando rigorosamente os splits oficiais train / valid / test.
"""
import glob
import json
import os
import h5py
import numpy as np
import torch

from src.data.well_loader import downsample_to_max_dim
from src.data.ground_truth.viscoelastic import generate_polymer_stretch_ground_truth

RAW_ROOT = "data/raw/viscoelastic_instability/data"
OUT_DIR = "data/processed/viscoelastic_instability_128"


def process_split(split_name: str, out_dir: str, force: bool = False):
    out_x = os.path.join(out_dir, f"{split_name}_x.npy")
    out_y = os.path.join(out_dir, f"{split_name}_y.npy")
    if not force and os.path.exists(out_x) and os.path.exists(out_y):
        print(f"  [{split_name}] Já existe em {out_dir}, pulando.", flush=True)
        return

    files = sorted(glob.glob(os.path.join(RAW_ROOT, split_name, "*.hdf5")))
    assert files, f"Nenhum arquivo encontrado em {RAW_ROOT}/{split_name}"

    x_list = []
    y_list = []
    meta_records = []

    for fpath in files:
        fname = os.path.basename(fpath)
        print(f"  [{split_name}] Processando {fname}...", flush=True)
        with h5py.File(fpath, "r") as f:
            ds_C = f["t2_fields/C"]
            ds_p = f["t0_fields/pressure"]
            ds_v = f["t1_fields/velocity"]
            n_traj, n_steps, H, W = ds_p.shape

            total_frames = 0
            for t in range(n_traj):
                C_t = ds_C[t]            # (n_steps, H, W, 2, 2)
                p_t = ds_p[t]            # (n_steps, H, W)
                v_t = ds_v[t]            # (n_steps, H, W, 2)

                c_xx = C_t[:, :, :, 0, 0]
                c_yy = C_t[:, :, :, 1, 1]
                vx = v_t[:, :, :, 0]
                vy = v_t[:, :, :, 1]

                frames_t = np.stack([p_t, vx, vy, c_xx, c_yy], axis=-1).astype(np.float32)
                masks_t = np.stack(
                    [
                        generate_polymer_stretch_ground_truth(
                            c_xx[s], c_yy[s], stretch_percentile=75.0
                        )
                        for s in range(n_steps)
                    ],
                    axis=0,
                ).astype(np.uint8)

                frames_ds, masks_ds = downsample_to_max_dim(frames_t, masks_t, max_dim=128)
                x_list.append(frames_ds)
                y_list.append(masks_ds)
                total_frames += len(frames_ds)

                del C_t, p_t, v_t, c_xx, c_yy, vx, vy, frames_t, masks_t

        meta_records.append(f"{fname}: {n_traj} traj x {n_steps} steps = {total_frames} frames")

    x_all = np.concatenate(x_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)

    os.makedirs(out_dir, exist_ok=True)
    np.save(out_x, x_all)
    np.save(out_y, y_all)

    print(f"  -> Salvo {split_name}: x={x_all.shape}, y={y_all.shape}")
    for r in meta_records:
        print(f"     {r}")


def write_manifest(out_dir: str):
    manifest = {
        "dataset": "viscoelastic_instability",
        "source_repo": "polymathic-ai/viscoelastic_instability",
        "group": "Grupo 11 (Eduardo, Gabriel e Herick)",
        "resolution_original": "512x512",
        "resolution_used": "128x128",
        "resampling": {"fields": "bilinear_antialias", "masks": "nearest_neighbor", "upscaling": False},
        "ground_truth": {"criterion": "tr(C) = C_xx + C_yy > P75 per frame", "positive_ratio_nominal": 0.25},
        "channels": ["pressure", "velocity_x", "velocity_y", "C_xx", "C_yy"],
        "sampling_strategy": "Official train/valid/test splits preserved; valid & test cover all 7 regimes; train uses 3 representative regimes (~12.09 GB) keeping total <= 25 GB.",
        "seed": 42,
        "splits": {},
    }
    total_bytes = 0
    for split in ["train", "valid", "test"]:
        files = sorted(glob.glob(os.path.join(RAW_ROOT, split, "*.hdf5")))
        records, traj_lens, split_bytes = [], [], 0
        for fp in files:
            sz = os.path.getsize(fp)
            split_bytes += sz
            total_bytes += sz
            with h5py.File(fp, "r") as f:
                n_traj, n_steps, _, _ = f["t0_fields/pressure"].shape
            fname = os.path.basename(fp)
            records.append({
                "file": fname,
                "regime": fname.replace("viscoelastic_instability_", "").replace(".hdf5", ""),
                "size_gb": round(sz / (1024 ** 3), 4),
                "n_trajectories": int(n_traj),
                "trajectory_ids": list(range(int(n_traj))),
                "steps_per_trajectory": int(n_steps),
                "frame_ids_per_trajectory": list(range(int(n_steps))),
                "total_frames": int(n_traj * n_steps),
            })
            traj_lens.extend([int(n_steps)] * int(n_traj))
        manifest["splits"][split] = {
            "total_size_gb": round(split_bytes / (1024 ** 3), 4),
            "total_trajectories": len(traj_lens),
            "total_frames": sum(traj_lens),
            "trajectory_lengths": traj_lens,
            "files": records,
        }
    manifest["total_raw_size_gb"] = round(total_bytes / (1024 ** 3), 4)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "manifest.json"), "w") as out:
        json.dump(manifest, out, indent=2, ensure_ascii=False)


def main():
    for split in ["valid", "test", "train"]:
        process_split(split, OUT_DIR)
    write_manifest(OUT_DIR)
    print(f"[OK] Cache 128x128 e manifest.json gerados em {OUT_DIR}")


if __name__ == "__main__":
    main()
