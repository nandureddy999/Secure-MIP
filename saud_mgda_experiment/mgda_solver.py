"""
Multi-Gradient Descent Algorithm (MGDA) Hybrid Optimizer.

Implements dynamic Pareto gradient balancing between two loss functions:
  L(theta) = lambda * L_WCE(theta) + (1 - lambda) * L_Focal(theta)

Where lambda is dynamically calculated per batch to minimize the norm of the combined gradient:
  min_{0 <= lambda <= 1} || lambda * g1 + (1 - lambda) * g2 ||^2

Analytical solution:
  lambda* = ( ||g2||^2 - <g1, g2> ) / ||g1 - g2||^2
  lambda  = min(1.0, max(0.0, lambda*))
  g_combined = lambda * g1 + (1 - lambda) * g2
"""

from typing import List, Tuple, Optional, Dict, Any
import numpy as np


def compute_optimal_lambda_vectors(g1: np.ndarray, g2: np.ndarray, eps: float = 1e-12) -> float:
    """
    Computes the optimal lambda for two flat gradient vectors g1 and g2 in double precision.
    Handles identical gradients, zero gradients, orthogonal gradients, and numerical limits.
    """
    g1 = np.asarray(g1, dtype=np.float64)
    g2 = np.asarray(g2, dtype=np.float64)

    # Replace any non-finite values safely
    if not np.all(np.isfinite(g1)) or not np.all(np.isfinite(g2)):
        return 0.5

    norm_sq_g1 = float(np.dot(g1, g1))
    norm_sq_g2 = float(np.dot(g2, g2))
    dot_g1_g2  = float(np.dot(g1, g2))

    # ||g1 - g2||^2 = ||g1||^2 + ||g2||^2 - 2 * <g1, g2>
    diff_norm_sq = norm_sq_g1 + norm_sq_g2 - 2.0 * dot_g1_g2

    # Safe handling of zero denominator or identical gradients
    if diff_norm_sq < eps or np.isnan(diff_norm_sq):
        return 0.5

    # Optimal lambda before projection onto [0, 1]
    lambda_star = (norm_sq_g2 - dot_g1_g2) / diff_norm_sq

    # Numerical safety check
    if np.isnan(lambda_star) or np.isinf(lambda_star):
        return 0.5

    # Constrain lambda to [0, 1]
    lambda_clamped = min(1.0, max(0.0, lambda_star))
    return float(lambda_clamped)


class MGDAStepHandler:
    """
    Manages the two-loss backward pass, MGDA lambda calculation,
    gradient combination, and optimizer step for PyTorch models.
    """
    def __init__(self, model, optimizer, eps: float = 1e-12):
        self.model = model
        self.optimizer = optimizer
        self.eps = eps
        self.last_lambda: float = 0.5
        self.batch_lambdas: List[float] = []

    def step(self, loss_wce, loss_focal) -> Dict[str, Any]:
        """
        Executes one MGDA update step:
        1. Computes g1 = grad(L_WCE)
        2. Computes g2 = grad(L_Focal)
        3. Solves for optimal lambda
        4. Injects g_combined into model parameters
        5. Calls optimizer.step()
        """
        # Step 1: Backward on Loss 1 (WCE)
        self.optimizer.zero_grad()
        loss_wce.backward(retain_graph=True)

        # Collect and clone g1
        g1_tensors = []
        for p in self.model.parameters():
            if p.grad is not None:
                g1_tensors.append(p.grad.detach().clone())
            else:
                g1_tensors.append(None)

        # Step 2: Backward on Loss 2 (Focal Loss)
        self.optimizer.zero_grad()
        loss_focal.backward()

        # Collect and clone g2
        g2_tensors = []
        for p in self.model.parameters():
            if p.grad is not None:
                g2_tensors.append(p.grad.detach().clone())
            else:
                g2_tensors.append(None)

        # Step 3: Compute inner products and norms in float64 for stability
        g1_norm_sq = 0.0
        g2_norm_sq = 0.0
        g1_dot_g2  = 0.0

        for t1, t2 in zip(g1_tensors, g2_tensors):
            if t1 is not None and t2 is not None:
                t1_f64 = t1.to(dtype=np.float64 if not hasattr(t1, 'double') else None)
                if hasattr(t1, 'double'):
                    v1 = t1.double().view(-1)
                    v2 = t2.double().view(-1)
                    g1_norm_sq += float((v1 * v1).sum().item())
                    g2_norm_sq += float((v2 * v2).sum().item())
                    g1_dot_g2  += float((v1 * v2).sum().item())
            elif t1 is not None:
                if hasattr(t1, 'double'):
                    v1 = t1.double().view(-1)
                    g1_norm_sq += float((v1 * v1).sum().item())
            elif t2 is not None:
                if hasattr(t2, 'double'):
                    v2 = t2.double().view(-1)
                    g2_norm_sq += float((v2 * v2).sum().item())

        diff_norm_sq = g1_norm_sq + g2_norm_sq - 2.0 * g1_dot_g2

        if diff_norm_sq < self.eps or np.isnan(diff_norm_sq):
            lam = 0.5
        else:
            lam_star = (g2_norm_sq - g1_dot_g2) / diff_norm_sq
            lam = min(1.0, max(0.0, lam_star))

        if np.isnan(lam) or np.isinf(lam):
            lam = 0.5

        self.last_lambda = float(lam)
        self.batch_lambdas.append(self.last_lambda)

        # Step 4: Inject combined gradients into model parameter .grad
        for p, t1, t2 in zip(self.model.parameters(), g1_tensors, g2_tensors):
            if not p.requires_grad:
                continue
            if t1 is not None and t2 is not None:
                p.grad = (lam * t1 + (1.0 - lam) * t2).to(dtype=p.dtype)
            elif t1 is not None:
                p.grad = (lam * t1).to(dtype=p.dtype)
            elif t2 is not None:
                p.grad = ((1.0 - lam) * t2).to(dtype=p.dtype)
            else:
                p.grad = None

        # Step 5: Single optimizer update per batch using the combined gradient
        self.optimizer.step()

        return {
            "lambda": self.last_lambda,
            "g1_norm_sq": g1_norm_sq,
            "g2_norm_sq": g2_norm_sq,
            "g1_dot_g2": g1_dot_g2
        }

    def reset_epoch_metrics(self):
        self.batch_lambdas = []

    def get_epoch_lambda_stats(self) -> Dict[str, float]:
        if not self.batch_lambdas:
            return {"mean": 0.5, "min": 0.5, "max": 0.5}
        return {
            "mean": float(np.mean(self.batch_lambdas)),
            "min": float(np.min(self.batch_lambdas)),
            "max": float(np.max(self.batch_lambdas)),
            "count": len(self.batch_lambdas)
        }
