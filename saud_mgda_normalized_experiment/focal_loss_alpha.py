"""
Alpha-Balanced Focal Loss for Binary Classification.
Computes analytical forward loss and exact backward gradients w.r.t logits.
Formula: L_Focal = - alpha_t * (1 - p_t)^gamma * log(p_t)
"""

import numpy as np


def focal_loss_alpha_numpy(logits, targets, alpha=None, gamma=2.0, eps=1e-12):
    """
    Computes alpha-balanced focal loss on numpy arrays.
    logits: shape (B, 2)
    targets: shape (B,) with class indices (0 or 1)
    alpha: array-like of shape (2,) e.g. [1.83, 0.69], or None
    """
    B = logits.shape[0]
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

    pt = probs[np.arange(B), targets]
    pt_clipped = np.clip(pt, eps, 1.0 - eps)

    focal_weight = (1.0 - pt_clipped) ** gamma
    if alpha is not None:
        alpha_t = alpha[targets]
        focal_weight = alpha_t * focal_weight

    loss_per_sample = - focal_weight * np.log(pt_clipped)
    return float(np.mean(loss_per_sample))


def focal_loss_alpha_backward(probs, targets, alpha=None, gamma=2.0, eps=1e-12):
    """
    Computes exact gradient d(L_Focal) / d(logits) of shape (B, 2).
    """
    B = probs.shape[0]
    pt = probs[np.arange(B), targets]
    pt_clipped = np.clip(pt, eps, 1.0 - eps)
    log_pt = np.log(pt_clipped)

    grad_logits = np.zeros_like(probs)
    for i in range(B):
        p_ti = pt_clipped[i]
        y_i = targets[i]
        log_p_ti = log_pt[i]
        a_i = alpha[y_i] if alpha is not None else 1.0

        focal_factor = a_i * ((1.0 - p_ti) ** gamma)
        deriv_factor = a_i * gamma * ((1.0 - p_ti) ** (gamma - 1.0)) * log_p_ti

        for c in range(2):
            if c == y_i:
                grad_logits[i, c] = focal_factor * (p_ti - 1.0) - deriv_factor * p_ti * (1.0 - p_ti)
            else:
                grad_logits[i, c] = focal_factor * probs[i, c] + deriv_factor * probs[i, c] * p_ti

    return grad_logits / B
