"""
Comprehensive Evaluation Metrics Module for Binary Pneumonia Classification.
Computes:
- Accuracy & Balanced Accuracy
- Sensitivity (Recall / TPR) & Specificity (TNR)
- Precision (PPV) & F1-score
- Matthews Correlation Coefficient (MCC)
- ROC-AUC & PR-AUC
- Brier Score (probability calibration loss)
- Confusion Matrix (TN, FP, FN, TP)
- Optimal decision threshold search
"""

from typing import Dict, Any, Tuple, Optional, List
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    precision_recall_curve,
    auc,
    brier_score_loss,
    confusion_matrix
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Compute comprehensive clinical and statistical classification metrics.
    Args:
        y_true: Array of ground-truth binary labels {0, 1}
        y_prob: Array of predicted positive class probabilities in [0.0, 1.0]
        threshold: Decision threshold for positive prediction (default: 0.5)
    Returns:
        Dictionary of computed performance metrics
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    # Confusion matrix elements: tn, fp, fn, tp
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Sensitivity (Recall / TPR) & Specificity (TNR)
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    # Accuracy & Balanced Accuracy
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    # Precision & F1
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    # Matthews Correlation Coefficient
    mcc = float(matthews_corrcoef(y_true, y_pred))

    # ROC-AUC
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        roc_auc = 0.5

    # PR-AUC
    try:
        precisions, recalls, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = float(auc(recalls, precisions))
    except Exception:
        pr_auc = 0.0

    # Brier Score: Mean squared difference between predicted probability and actual label
    brier = float(brier_score_loss(y_true, y_prob))

    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "precision": round(precision, 4),
        "f1_score": round(f1, 4),
        "mcc": round(mcc, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        }
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_metric: str = "mcc",
    num_thresholds: int = 81
) -> Tuple[float, float]:
    """
    Search for threshold in [0.10, 0.90] that maximizes target metric (default: MCC).
    Returns:
        (optimal_threshold, best_score)
    """
    thresholds = np.linspace(0.10, 0.90, num_thresholds)
    best_thresh = 0.5
    best_score = -1.0

    for thresh in thresholds:
        metrics = compute_classification_metrics(y_true, y_prob, threshold=thresh)
        score = metrics.get(target_metric, -1.0)
        if score > best_score:
            best_score = score
            best_thresh = float(thresh)

    return best_thresh, best_score
