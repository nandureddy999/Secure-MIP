"""
Focal Loss Implementation for Binary / Multiclass Classification.

Formulation (Lin et al., RetinaNet):
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

Where:
    p_t is the model's estimated probability for the true class.
    gamma >= 0 is the focusing parameter.
    alpha_t is the class weighting factor (scalar or per-class vector).
"""

from typing import Optional, Union, List
import numpy as np

# Conditional imports for PyTorch if available
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:
    class FocalLoss(nn.Module):
        """
        Numerically stable PyTorch Focal Loss module.
        """
        def __init__(
            self,
            alpha: Optional[Union[float, List[float], torch.Tensor]] = None,
            gamma: float = 2.0,
            reduction: str = "mean"
        ):
            super().__init__()
            self.gamma = float(gamma)
            self.reduction = reduction

            if alpha is not None:
                if isinstance(alpha, (list, tuple)):
                    self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
                elif isinstance(alpha, torch.Tensor):
                    self.register_buffer("alpha", alpha.float())
                elif isinstance(alpha, (int, float)):
                    # Binary alpha: [1 - alpha, alpha]
                    self.register_buffer("alpha", torch.tensor([1.0 - float(alpha), float(alpha)], dtype=torch.float32))
                else:
                    self.alpha = None
            else:
                self.alpha = None

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            """
            Args:
                logits: (B, C) unnormalized raw scores
                targets: (B,) ground truth class indices in [0, C-1]
            """
            num_classes = logits.size(-1)
            # Log-softmax for numerical stability
            log_p = F.log_softmax(logits, dim=-1)
            p = torch.exp(log_p)

            # Gather target probabilities
            # targets shape: (B, 1)
            targets_unsqueezed = targets.view(-1, 1)
            log_pt = log_p.gather(dim=-1, index=targets_unsqueezed).squeeze(-1)
            pt = p.gather(dim=-1, index=targets_unsqueezed).squeeze(-1)

            # Focal modulation term: (1 - p_t)^gamma
            focal_term = torch.pow(1.0 - pt, self.gamma)

            # Compute unweighted focal loss
            loss = -focal_term * log_pt

            # Apply alpha weighting if specified
            if self.alpha is not None:
                if self.alpha.device != logits.device:
                    self.alpha = self.alpha.to(logits.device)
                alpha_t = self.alpha.gather(dim=0, index=targets)
                loss = alpha_t * loss

            if self.reduction == "mean":
                return loss.mean()
            elif self.reduction == "sum":
                return loss.sum()
            else:
                return loss


def focal_loss_numpy(
    logits: np.ndarray,
    targets: np.ndarray,
    alpha: Optional[Union[float, np.ndarray, List[float]]] = None,
    gamma: float = 2.0,
    reduction: str = "mean"
) -> float:
    """
    Pure NumPy implementation of Focal Loss for verification and standalone tests.
    """
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)

    # Softmax with max subtraction for numerical stability
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

    # Gather pt
    N = len(targets)
    pt = probs[np.arange(N), targets]
    pt = np.clip(pt, 1e-15, 1.0 - 1e-15)

    log_pt = np.log(pt)
    focal_term = np.power(1.0 - pt, gamma)
    loss = -focal_term * log_pt

    if alpha is not None:
        if isinstance(alpha, (int, float)):
            alpha_vec = np.array([1.0 - float(alpha), float(alpha)], dtype=np.float64)
        else:
            alpha_vec = np.asarray(alpha, dtype=np.float64)
        alpha_t = alpha_vec[targets]
        loss = alpha_t * loss

    if reduction == "mean":
        return float(np.mean(loss))
    elif reduction == "sum":
        return float(np.sum(loss))
    else:
        return loss
