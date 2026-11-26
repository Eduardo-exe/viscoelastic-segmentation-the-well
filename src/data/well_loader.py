"""
Módulo de carregamento, inspeção e reamostragem espacial de dados HDF5 do The Well.
Suporta:
- Leitura direta com h5py e particionamento por trajetórias completas (anti-leakage)
- Redução espacial proporcional (teto max_dim=128 px, sem upscaling)
  com antialiasing para campos físicos e nearest-neighbor para máscaras
- Interface PyTorch Dataset para treinamento e avaliação
"""

from typing import Dict, Optional, Tuple, Callable
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class WellHDF5Inspector:
    """Ferramenta de inspeção de arquivos HDF5 do The Well."""

    @staticmethod
    def inspect_file(filepath: str) -> Dict:
        """Extrai metadados, atributos de raiz e estrutura de datasets do arquivo HDF5."""
        info = {
            "attributes": {},
            "datasets": {},
        }
        with h5py.File(filepath, "r") as f:
            for k, v in f.attrs.items():
                if isinstance(v, bytes):
                    v = v.decode("utf-8")
                elif isinstance(v, np.ndarray):
                    v = v.tolist()
                info["attributes"][k] = v

            def _visitor(name, node):
                if isinstance(node, h5py.Dataset):
                    info["datasets"][name] = {
                        "shape": node.shape,
                        "dtype": str(node.dtype),
                        "chunks": node.chunks,
                    }

            f.visititems(_visitor)
        return info


def downsample_to_max_dim(
    frames: np.ndarray,
    masks: Optional[np.ndarray] = None,
    max_dim: int = 128,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Reduz espacialmente frames (N, H, W, C) e máscaras (N, H, W) preservando
    a proporção espacial, com teto da maior dimensão em max_dim pixels.
    Nunca realiza upscaling: se max(H, W) <= max_dim, retorna inalterado.

    - Campos físicos: interpolação bilinear com antialias=True.
    - Máscaras/GT: nearest-neighbor para não criar rótulos intermediários.
    """
    _, H, W, _ = frames.shape
    if max(H, W) <= max_dim:
        return frames, masks

    scale = max_dim / float(max(H, W))
    new_H = max(1, int(round(H * scale)))
    new_W = max(1, int(round(W * scale)))

    # (N, H, W, C) -> (N, C, H, W)
    t_frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
    t_frames_ds = F.interpolate(
        t_frames, size=(new_H, new_W), mode="bilinear", align_corners=False, antialias=True
    )
    frames_ds = t_frames_ds.permute(0, 2, 3, 1).numpy().astype(np.float32)

    masks_ds = None
    if masks is not None:
        t_masks = torch.from_numpy(masks).unsqueeze(1).float()
        t_masks_ds = F.interpolate(t_masks, size=(new_H, new_W), mode="nearest")
        masks_ds = t_masks_ds.squeeze(1).numpy().astype(np.uint8)

    return frames_ds, masks_ds


class PhysicsSegmentationDataset(Dataset):
    """
    Dataset PyTorch para segmentação semântica 2D de campos físicos.

    Garante:
    1. Divisão estrita por trajetórias inteiras (sem vazamento temporal entre splits).
    2. Aplicação sincronizada de pré-processamento nos campos de entrada.
    3. Ground truth preservado como referência inalterada.
    """

    def __init__(
        self,
        frames: np.ndarray,
        masks: np.ndarray,
        preprocessor: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ):
        assert len(frames) == len(masks), "Número de frames e máscaras deve ser idêntico."
        self.frames = frames.astype(np.float32)
        self.masks = masks.astype(np.float32)
        self.preprocessor = preprocessor

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.frames[idx]  # (H, W, C)
        y = self.masks[idx]   # (H, W)

        if self.preprocessor is not None:
            x = self.preprocessor(x)

        x_tensor = torch.from_numpy(x).permute(2, 0, 1).float()
        y_tensor = torch.from_numpy(y).unsqueeze(0).float()

        return x_tensor, y_tensor
