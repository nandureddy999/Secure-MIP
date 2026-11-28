"""
Commensurate Running-EMA Normalized MGDA Solver.
Solves the Multi-Gradient Descent Algorithm minimum-norm problem on scale-normalized gradient vectors.
Prevents gradient starvation caused by disparate loss magnitudes.
"""

import numpy as np


class CommensurateMGDASolver:
    def __init__(self, momentum=0.90, eps=1e-12):
        self.momentum = momentum
        self.eps = eps
        self.s1_ema = None
        self.s2_ema = None

    def update_and_solve(self, g1_flat, g2_flat):
        """
        g1_flat: 1D numpy array of flattened WCE parameter gradients
        g2_flat: 1D numpy array of flattened Focal Loss parameter gradients
        Returns:
            lambda_weight: float in [0.0, 1.0]
            g_combined: 1D numpy array scaled to commensurate WCE update scale
            metrics: dict with telemetry (norms, cos_sim, raw_lambda)
        """
        norm1 = float(np.linalg.norm(g1_flat))
        norm2 = float(np.linalg.norm(g2_flat))

        # Update Exponential Moving Average of gradient magnitudes
        if self.s1_ema is None:
            self.s1_ema = max(norm1, self.eps)
            self.s2_ema = max(norm2, self.eps)
        else:
            self.s1_ema = self.momentum * self.s1_ema + (1.0 - self.momentum) * norm1
            self.s2_ema = self.momentum * self.s2_ema + (1.0 - self.momentum) * norm2

        # Scale gradients to commensurate unit-scale
        g1_tilde = g1_flat / (self.s1_ema + self.eps)
        g2_tilde = g2_flat / (self.s2_ema + self.eps)

        norm1_tilde = float(np.linalg.norm(g1_tilde))
        norm2_tilde = float(np.linalg.norm(g2_tilde))
        dot_tilde = float(np.dot(g1_tilde, g2_tilde))
        cos_sim = dot_tilde / (norm1_tilde * norm2_tilde + self.eps)

        denom = float(np.sum((g1_tilde - g2_tilde) ** 2))
        if denom < self.eps:
            lam = 0.50
        else:
            lam_star = (norm2_tilde ** 2 - dot_tilde) / denom
            lam = float(np.clip(lam_star, 0.0, 1.0))

        # Combined normalized vector
        g_tilde_comb = lam * g1_tilde + (1.0 - lam) * g2_tilde

        # Scale back to reference gradient magnitude (s1_ema)
        # g_final = s1_ema * (lam * (g1/s1) + (1-lam) * (g2/s2)) = lam * g1 + (1-lam) * (s1/s2) * g2
        scale_ratio = self.s1_ema / (self.s2_ema + self.eps)
        g_combined = lam * g1_flat + (1.0 - lam) * (scale_ratio * g2_flat)

        telemetry = {
            "norm_wce": norm1,
            "norm_focal": norm2,
            "norm_ratio": norm1 / (norm2 + self.eps),
            "cos_sim": cos_sim,
            "lambda": lam,
            "scale_ratio": scale_ratio
        }

        return lam, g_combined, telemetry
