"""
Pipeline de treinamento e inferência com otimização para GPU (RTX 2060 6GB).
Segue o protocolo padrão:
- Número fixo de 20 épocas
- Seleção do melhor modelo (best_model.pt) via métrica de validação (Dice/IoU)
- Mixed Precision (AMP FP16) + Gradient Clipping para estabilidade numérica
- Medição de latência de inferência (ms/frame) e memória de pico (MB)
"""

from typing import Dict, Optional, Tuple
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

from src.metrics.segmentation import compute_binary_metrics


class DiceLoss(nn.Module):
    """Perda Dice diferenciável para segmentação binária."""

    def __init__(self, eps: float = 1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits.float())
        probs_flat = probs.view(-1)
        targets_flat = targets.float().view(-1)

        intersection = (probs_flat * targets_flat).sum()
        dice = (2.0 * intersection + self.eps) / (probs_flat.sum() + targets_flat.sum() + self.eps)
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """Combinação linear de BCEWithLogitsLoss e DiceLoss em FP32 para estabilidade."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.float()
        return self.bce_weight * self.bce(logits_f, targets_f) + self.dice_weight * self.dice(logits_f, targets_f)


class ModelTrainer:
    """Orquestrador de treino e validação com checkpointing (best_model.pt) e métricas de custo."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        optimizer: torch.optim.Optimizer,
        criterion: Optional[nn.Module] = None,
        use_amp: bool = True,
        grad_clip: Optional[float] = 1.0,
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = optimizer
        self.criterion = criterion or BCEDiceLoss()
        self.use_amp = use_amp and device.type == "cuda"
        self.grad_clip = grad_clip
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
            if self.grad_clip is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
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
            probs = torch.sigmoid(logits.float())
            m = compute_binary_metrics(probs > 0.5, y > 0.5)
            for k in all_metrics:
                all_metrics[k].append(m[k])

        mean_metrics = {k: float(np.mean(v)) for k, v in all_metrics.items()}
        mean_loss = total_loss / max(len(dataloader), 1)
        return mean_loss, mean_metrics

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 20,
        checkpoint_path: Optional[str] = None,
        metric_key: str = "dice",
        verbose: bool = True,
    ) -> Dict:
        """
        Treina por `epochs` épocas (padrão 20), avalia na validação a cada época
        e salva/restaura o melhor checkpoint (`best_model.pt`) segundo `metric_key`.
        """
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        best_score = -1.0
        best_epoch = 1
        best_state = None
        history = []

        t0 = time.time()
        for ep in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_loss, val_metrics = self.evaluate(val_loader)
            score = val_metrics[metric_key]

            if score > best_score:
                best_score = score
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                if checkpoint_path is not None:
                    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
                    torch.save(best_state, checkpoint_path)

            history.append({
                "epoch": ep,
                "train_loss": train_loss,
                "val_loss": val_loss,
                **{f"val_{k}": v for k, v in val_metrics.items()},
            })
            if verbose and (ep == 1 or ep % 5 == 0 or ep == epochs):
                print(
                    f"  Epoch {ep:2d}/{epochs} | train_loss={train_loss:.4f} | "
                    f"val_loss={val_loss:.4f} | val_iou={val_metrics['iou']:.4f} | "
                    f"val_dice={val_metrics['dice']:.4f}"
                )

        train_time_sec = time.time() - t0
        peak_memory_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 2)
            if self.device.type == "cuda"
            else 0.0
        )

        # Restaura os pesos do melhor checkpoint de validação
        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        return {
            "best_epoch": best_epoch,
            "best_val_score": best_score,
            "train_time_sec": train_time_sec,
            "peak_memory_mb": peak_memory_mb,
            "history": history,
        }

    @torch.no_grad()
    def predict_probabilities(self, dataloader: DataLoader) -> Tuple[np.ndarray, float]:
        """
        Gera mapas de probabilidade contínuos [0, 1] no formato (N, H, W).
        Retorna também a latência média de inferência em ms/frame.
        """
        self.model.eval()
        prob_list = []
        n_frames = 0

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.time()

        for x, _ in dataloader:
            n_frames += x.shape[0]
            x = x.to(self.device, non_blocking=True)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(x)
                probs = torch.sigmoid(logits.float())
            prob_list.append(probs.squeeze(1).cpu().numpy())

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.time() - t0) * 1000.0
        latency_ms = elapsed_ms / max(n_frames, 1)

        return np.concatenate(prob_list, axis=0), latency_ms
