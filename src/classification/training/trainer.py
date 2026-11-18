"""
Classification Trainer Module.
Handles:
- Weighted Cross-Entropy loss with label smoothing.
- AdamW optimizer & CosineAnnealingLR scheduling.
- Epoch training, validation, and comprehensive metrics tracking.
- Early stopping based on Validation Matthews Correlation Coefficient (MCC).
- Checkpoint saving and loading with minimal disk footprint.
"""

from typing import Dict, Any, Tuple, Optional, List
from pathlib import Path
import time
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np

from src.classification.evaluation.metrics import compute_classification_metrics, find_optimal_threshold


class ClassificationTrainer:
    """
    Standardized trainer for ResNet50 pneumonia classification experiments.
    """
    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        label_smoothing: float = 0.05,
        class_weights: Optional[torch.Tensor] = None,
        checkpoint_dir: str = "checkpoints"
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Loss function with balanced weights and label smoothing
        weights = class_weights.to(self.device) if class_weights is not None else None
        self.criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)

        # Trainable parameters optimizer
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim.AdamW(trainable_params, lr=learning_rate, weight_decay=weight_decay)

        self.history: List[Dict[str, Any]] = []
        self.best_model_weights = None
        self.best_val_mcc = -1.0
        self.best_epoch = 0

    def train_epoch(self, dataloader: DataLoader) -> Tuple[float, float]:
        """Train for a single epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total_samples = 0

        for batch_idx, (images, targets, _) in enumerate(dataloader):
            images = images.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, targets)
            loss.backward()

            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item() * len(targets)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == targets).sum().item()
            total_samples += len(targets)

        epoch_loss = total_loss / max(1, total_samples)
        epoch_acc = correct / max(1, total_samples)
        return epoch_loss, epoch_acc

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader, threshold: float = 0.5) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, List[str]]:
        """
        Evaluate model on validation or test DataLoader.
        Returns:
            metrics: Computed metric dictionary
            all_targets: Ground truth labels array
            all_probs: Positive class (Pneumonia) probabilities array
            all_filenames: List of image filenames
        """
        self.model.eval()
        total_loss = 0.0
        all_targets = []
        all_probs = []
        all_filenames = []

        for images, targets, fnames in dataloader:
            images = images.to(self.device)
            targets = targets.to(self.device)

            logits = self.model(images)
            loss = self.criterion(logits, targets)
            total_loss += loss.item() * len(targets)

            probs = torch.softmax(logits, dim=1)[:, 1]  # P(Pneumonia)

            all_targets.extend(targets.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
            all_filenames.extend(fnames)

        y_true = np.array(all_targets)
        y_prob = np.array(all_probs)

        metrics = compute_classification_metrics(y_true, y_prob, threshold=threshold)
        metrics["loss"] = round(total_loss / max(1, len(y_true)), 4)

        return metrics, y_true, y_prob, all_filenames

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 10,
        patience: int = 5,
        save_name: str = "resnet50_best.pt"
    ) -> List[Dict[str, Any]]:
        """
        Execute full training loop with learning rate scheduling and early stopping on Validation MCC.
        """
        scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-6)
        epochs_no_improve = 0

        print(f"Starting training for {epochs} epochs (Early stopping patience = {patience})...", flush=True)

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_loss, train_acc = self.train_epoch(train_loader)
            val_metrics, val_true, val_prob, _ = self.evaluate(val_loader, threshold=0.5)
            scheduler.step()
            elapsed = time.time() - t0

            val_mcc = val_metrics["mcc"]
            val_acc = val_metrics["accuracy"]
            val_f1 = val_metrics["f1_score"]
            val_loss = val_metrics["loss"]

            rec = {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_mcc": val_mcc,
                "val_f1": val_f1,
                "val_auc": val_metrics["roc_auc"],
                "lr": round(self.optimizer.param_groups[0]["lr"], 6),
                "time_sec": round(elapsed, 1)
            }
            self.history.append(rec)

            print(
                f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] - "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.3f} | "
                f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.3f}, MCC: {val_mcc:.4f}, AUC: {val_metrics['roc_auc']:.3f}",
                flush=True
            )


            # Check if validation MCC improved
            if val_mcc > self.best_val_mcc:
                self.best_val_mcc = val_mcc
                self.best_epoch = epoch
                self.best_model_weights = copy.deepcopy(self.model.state_dict())
                epochs_no_improve = 0

                # Save compact half-precision checkpoint to conserve disk space (~49 MB)
                checkpoint_path = self.checkpoint_dir / save_name
                compact_state = {
                    k: v.half() if v.is_floating_point() else v
                    for k, v in self.model.state_dict().items()
                }
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": compact_state,
                    "best_val_mcc": val_mcc,
                    "val_metrics": val_metrics
                }, checkpoint_path)

            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"Early stopping triggered at epoch {epoch} (No MCC improvement for {patience} epochs).", flush=True)
                    break

        # Restore best weights
        if self.best_model_weights is not None:
            self.model.load_state_dict(self.best_model_weights)
            print(f"Restored best model from epoch {self.best_epoch} with Val MCC = {self.best_val_mcc:.4f}", flush=True)


        return self.history
