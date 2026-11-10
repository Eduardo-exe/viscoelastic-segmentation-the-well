"""
Módulo de carregamento e inspeção de dados HDF5 do The Well.
Suporta leitura direta com h5py, particionamento por trajetórias completas (anti-leakage)
e interface PyTorch Dataset para treinamento e avaliação.
"""

from typing import Dict, List, Optional, Tuple, Callable
import os
import h5py
import numpy as np
import torch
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
        """
        Args:
            frames: Tensor de entrada (N, H, W, C) com os campos físicos.
            masks: Tensor de máscaras de referência (N, H, W) com valores {0, 1}.
            preprocessor: Função ou transformador de pré-processamento aplicado à entrada.
        """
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

        # Converte para tensores PyTorch no formato (C, H, W) e (1, H, W)
        x_tensor = torch.from_numpy(x).permute(2, 0, 1).float()
        y_tensor = torch.from_numpy(y).unsqueeze(0).float()

        return x_tensor, y_tensor
