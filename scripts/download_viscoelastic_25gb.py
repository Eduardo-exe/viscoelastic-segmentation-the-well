"""
Baixa o subconjunto representativo (~23 GB, dentro do teto de 25 GB do protocolo)
de polymathic-ai/viscoelastic_instability preservando os splits oficiais train/valid/test.
"""
import os
from huggingface_hub import hf_hub_download

REPO_ID = "polymathic-ai/viscoelastic_instability"
LOCAL_DIR = "data/raw/viscoelastic_instability"

FILES_TO_DOWNLOAD = [
    # Valid (todos os 7 regimes = 5.45 GB)
    "data/valid/viscoelastic_instability_AH.hdf5",
    "data/valid/viscoelastic_instability_CAR.hdf5",
    "data/valid/viscoelastic_instability_EIT.hdf5",
    "data/valid/viscoelastic_instability_transtochaos_EIT_L.hdf5",
    "data/valid/viscoelastic_instability_transtochaos_EIT_SAR.hdf5",
    "data/valid/viscoelastic_instability_transtononchaos_EIT_L.hdf5",
    "data/valid/viscoelastic_instability_transtononchaos_EIT_SAR.hdf5",
    # Test (todos os 7 regimes = 5.45 GB)
    "data/test/viscoelastic_instability_AH.hdf5",
    "data/test/viscoelastic_instability_CAR.hdf5",
    "data/test/viscoelastic_instability_EIT.hdf5",
    "data/test/viscoelastic_instability_transtochaos_EIT_L.hdf5",
    "data/test/viscoelastic_instability_transtochaos_EIT_SAR.hdf5",
    "data/test/viscoelastic_instability_transtononchaos_EIT_L.hdf5",
    "data/test/viscoelastic_instability_transtononchaos_EIT_SAR.hdf5",
    # Train (AH + transtochaos_EIT_SAR + transtononchaos_EIT_L = 12.09 GB -> Total ~22.99 GB <= 25 GB)
    "data/train/viscoelastic_instability_AH.hdf5",
    "data/train/viscoelastic_instability_transtochaos_EIT_SAR.hdf5",
    "data/train/viscoelastic_instability_transtononchaos_EIT_L.hdf5",
]


def main():
    os.makedirs(LOCAL_DIR, exist_ok=True)
    for i, path in enumerate(FILES_TO_DOWNLOAD, 1):
        dest = os.path.join(LOCAL_DIR, path)
        if os.path.exists(dest) and os.path.getsize(dest) > 1000:
            sz = os.path.getsize(dest) / (1024 ** 3)
            print(f"[{i}/{len(FILES_TO_DOWNLOAD)}] Já existe: {path} ({sz:.2f} GB)")
            continue
        print(f"[{i}/{len(FILES_TO_DOWNLOAD)}] Baixando {path}...", flush=True)
        hf_hub_download(
            repo_id=REPO_ID,
            filename=path,
            repo_type="dataset",
            local_dir=LOCAL_DIR,
        )
        sz = os.path.getsize(dest) / (1024 ** 3)
        print(f"    -> Concluído: {sz:.2f} GB", flush=True)

    total_bytes = sum(
        os.path.getsize(os.path.join(LOCAL_DIR, p))
        for p in FILES_TO_DOWNLOAD
        if os.path.exists(os.path.join(LOCAL_DIR, p))
    )
    print(f"\n[OK] Total baixado: {total_bytes / (1024 ** 3):.2f} GB")


if __name__ == "__main__":
    main()
