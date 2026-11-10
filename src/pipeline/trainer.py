"""
Pipeline de treinamento e inferência com otimização para GPU de 6GB (RTX 2060).
Suporta Mixed Precision (AMP FP16), perda combinada BCE + Dice e salvamento desacoplado
dos mapas de probabilidade contínuos para avaliação rápida do grid Q1 a Q10.
"""

from typing import Dict, Optional, Tuple
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from src.metrics.segmentation import compute_binary_metrics


class DiceLoss(nn.Module):
    """Perda Dice diferenciável para segmentação binária."""

    def __init__(self, eps: float = 1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)

        intersection = (probs_flat * targets_flat).sum()
        dice = (2.0 * intersection + self.eps) / (probs_flat.sum() + targets_flat.sum() + self.eps)
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """Combinação linear de BCEWithLogitsLoss e DiceLoss."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce_weight * self.bce(logits, targets) + self.dice_weight * self.dice(logits, targets)


class ModelTrainer:
    """Orquestrador de treino e validação com checkpointing e extração de predições."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        optimizer: torch.optim.Optimizer,
        criterion: Optional[nn.Module] = None,
        use_amp: bool = True,
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = optimizer
        self.criterion = criterion or BCEDiceLoss()
        self.use_amp = use_amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def train_epoch(self, dataloader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0

        for x, y in dataloader:
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(x)
                loss = self.criterion(logits, y)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()

        return total_loss / max(len(dataloader), 1)

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Tuple[float, Dict[str, float]]:
        self.model.eval()
        total_loss = 0.0
        all_metrics = {"iou": [], "dice": [], "precision": [], "recall": []}

        for x, y in dataloader:
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(x)
                loss = self.criterion(logits, y)

            total_loss += loss.item()
            probs = torch.sigmoid(logits)

            # Extrai métricas no batch
            m = compute_binary_metrics(probs > 0.5, y > 0.5)
            for k in all_metrics:
                all_metrics[k].append(m[k])

        mean_metrics = {k: float(np.mean(v)) for k, v in all_metrics.items()}
        mean_loss = total_loss / max(len(dataloader), 1)
        return mean_loss, mean_metrics

    @torch.no_grad()
    def predict_probabilities(self, dataloader: DataLoader) -> np.ndarray:
        """
        Gera e acumula os mapas de probabilidade sigmoid(logits) contínuos em [0, 1].
        Salva formato (N, H, W) em float32 / float16 para desacoplar a avaliação do grid Q1-Q10.
        """
        self.model.eval()
        prob_list = []

        for x, _ in dataloader:
            x = x.to(self.device, non_blocking=True)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(x)
                probs = torch.sigmoid(logits)
            prob_list.append(probs.squeeze(1).cpu().numpy())

        return np.concatenate(prob_list, axis=0)
