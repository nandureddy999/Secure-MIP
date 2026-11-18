"""
Controlled Experimental Evaluation Engine for Pneumonia Classification.
Executes multi-seed benchmarking across 3 experimental conditions:
- Exp A: Original image baseline (Direct resize)
- Exp B: Letterbox + CLAHE preprocessed image
- Exp C: U-Net M1 segmented lung image

Computes 11 clinical and statistical metrics across 3 random seeds (42, 43, 44),
generates publication figures, and outputs comparative JSON/CSV summaries.
"""

from typing import Dict, Any, List, Tuple
from pathlib import Path
import json
import random
import time
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix

from src.classification.models.resnet50 import PneumoniaResNet50
from src.classification.data.dataset import PneumoniaDataset
from src.classification.evaluation.metrics import compute_classification_metrics, find_optimal_threshold
from src.dip.segmentation.model import LungSegmenter

# Style settings for scientific publication plots
sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.size": 10, "figure.autolayout": True})


def set_seed(seed: int):
    """Ensure strict reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ClassificationHead(nn.Module):
    """
    Two-layer regularized classifier head with BatchNorm and Dropout.
    """
    def __init__(self, in_features: int = 2048, hidden_dim: int = 512, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.67),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def extract_latent_features(
    model: PneumoniaResNet50,
    dataloader: DataLoader,
    device: str = "cpu"
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """Extract 2048-dim latent representations in a single fast forward pass."""
    model.eval()
    all_features = []
    all_targets = []
    all_filenames = []

    with torch.no_grad():
        for images, targets, fnames in dataloader:
            images = images.to(device)
            feats = model.extract_features(images)
            all_features.append(feats.cpu())
            all_targets.append(targets.cpu())
            all_filenames.extend(fnames)

    return torch.cat(all_features, dim=0), torch.cat(all_targets, dim=0), all_filenames


def train_classifier_head(
    train_features: torch.Tensor,
    train_targets: torch.Tensor,
    val_features: torch.Tensor,
    val_targets: torch.Tensor,
    class_weights: torch.Tensor,
    seed: int,
    epochs: int = 10,
    lr: float = 1e-3,
    batch_size: int = 16,
    device: str = "cpu"
) -> Tuple[ClassificationHead, float, float]:
    """Train classification head on latent features with early stopping on Val MCC."""
    set_seed(seed)
    head = ClassificationHead(2048, 512, 2, dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.05)
    optimizer = optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    train_ds = TensorDataset(train_features, train_targets)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    best_val_mcc = -1.0
    best_weights = None
    best_thresh = 0.5

    for epoch in range(1, epochs + 1):
        head.train()
        for x_b, y_b in train_loader:
            x_b = x_b.to(device)
            y_b = y_b.to(device)
            optimizer.zero_grad()
            logits = head(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Evaluate on validation features
        head.eval()
        with torch.no_grad():
            val_logits = head(val_features.to(device))
            val_probs = torch.softmax(val_logits, dim=1)[:, 1].cpu().numpy()
            y_val_np = val_targets.numpy()

            opt_th, val_mcc = find_optimal_threshold(y_val_np, val_probs, target_metric="mcc")
            if val_mcc > best_val_mcc:
                best_val_mcc = val_mcc
                best_weights = copy.deepcopy(head.net.state_dict())
                best_thresh = opt_th

    if best_weights is not None:
        head.net.load_state_dict(best_weights)

    return head, best_thresh, best_val_mcc



def run_experiment_condition(
    exp_name: str,
    input_type: str,
    seeds: List[int] = [42, 43, 44],
    epochs: int = 10,
    batch_size: int = 16,
    train_samples: int = 240,
    val_samples: int = 80,
    test_samples: int = 150,
    output_dir: str = "outputs/classification",
    checkpoint_dir: str = "checkpoints"
) -> Dict[str, Any]:
    """
    Run multi-seed evaluation for a single experimental input representation.
    """
    print(f"\n=======================================================", flush=True)
    print(f"  Starting Condition: {exp_name} (input_type='{input_type}')", flush=True)
    print(f"=======================================================", flush=True)

    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Initialize shared segmenter for segmented condition
    shared_segmenter = LungSegmenter(device="cpu", target_size=(256, 256)) if input_type == "segmented" else None


    # Step 1: Build datasets
    t0 = time.time()
    print(f"Preparing datasets for {exp_name}...", flush=True)
    train_ds = PneumoniaDataset(
        split="train",
        input_type=input_type,
        is_training=False,  # Base representation
        subsample_n=train_samples,
        random_seed=42,
        segmenter=shared_segmenter
    )
    val_ds = PneumoniaDataset(
        split="val",
        input_type=input_type,
        is_training=False,
        subsample_n=val_samples,
        random_seed=42,
        segmenter=shared_segmenter
    )
    test_ds = PneumoniaDataset(
        split="test",
        input_type=input_type,
        is_training=False,
        subsample_n=test_samples,
        random_seed=42,
        segmenter=shared_segmenter
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    class_weights = train_ds.get_class_weights()

    # Step 2: Extract latent representations using pretrained ResNet50
    print(f"Extracting 2048-dim latent representations from ResNet50 backbone...", flush=True)
    base_resnet = PneumoniaResNet50(pretrained=True, freeze_strategy="linear_probe", in_channels=3)

    train_feats, train_targets, train_fnames = extract_latent_features(base_resnet, train_loader)
    val_feats, val_targets, val_fnames = extract_latent_features(base_resnet, val_loader)
    test_feats, test_targets, test_fnames = extract_latent_features(base_resnet, test_loader)
    print(f"Latent feature extraction complete in {time.time() - t0:.1f}s. Train shape: {train_feats.shape}", flush=True)

    # Step 3: Run across seeds
    seed_results = []
    test_predictions_by_seed = {}
    best_seed_mcc = -1.0
    best_head_state = None

    for seed in seeds:
        print(f"  Training Seed {seed} for {exp_name}...", flush=True)
        head, opt_thresh, val_mcc = train_classifier_head(
            train_feats, train_targets,
            val_feats, val_targets,
            class_weights=class_weights,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size
        )

        # Test evaluation
        head.eval()
        with torch.no_grad():
            test_logits = head(test_feats)
            test_probs = torch.softmax(test_logits, dim=1)[:, 1].numpy()
            y_test_np = test_targets.numpy()

        test_metrics = compute_classification_metrics(y_test_np, test_probs, threshold=opt_thresh)
        test_metrics["seed"] = seed
        test_metrics["optimal_threshold"] = opt_thresh
        test_metrics["val_mcc"] = round(val_mcc, 4)
        seed_results.append(test_metrics)

        test_predictions_by_seed[seed] = {
            "y_true": y_test_np,
            "y_prob": test_probs,
            "filenames": test_fnames
        }

        print(
            f"    Seed {seed} -> Test Acc: {test_metrics['accuracy']:.4f}, "
            f"BalAcc: {test_metrics['balanced_accuracy']:.4f}, Sens: {test_metrics['sensitivity']:.4f}, "
            f"Spec: {test_metrics['specificity']:.4f}, MCC: {test_metrics['mcc']:.4f}, AUC: {test_metrics['roc_auc']:.4f}",
            flush=True
        )

        if val_mcc > best_seed_mcc:
            best_seed_mcc = val_mcc
            best_head_state = copy.deepcopy(head.net.state_dict())


    # Save compact half-precision checkpoint for the best head
    if best_head_state is not None:
        ckpt_path = ckpt_dir / f"best_model_{exp_name}.pt"
        base_resnet.fc.load_state_dict(best_head_state)
        compact_state = {
            k: v.half() if v.is_floating_point() else v
            for k, v in base_resnet.state_dict().items()
        }
        torch.save({
            "model_state_dict": compact_state,
            "best_val_mcc": best_seed_mcc,
            "exp_name": exp_name,
            "input_type": input_type
        }, ckpt_path)
        print(f"Saved compact checkpoint to {ckpt_path}", flush=True)

    # Compute mean and standard deviation across seeds
    metric_keys = [
        "accuracy", "balanced_accuracy", "sensitivity", "specificity",
        "precision", "f1_score", "mcc", "roc_auc", "pr_auc", "brier_score"
    ]
    summary_stats = {}
    for k in metric_keys:
        vals = [r[k] for r in seed_results]
        summary_stats[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        summary_stats[f"{k}_std"] = round(float(np.std(vals)), 4)

    return {
        "exp_name": exp_name,
        "input_type": input_type,
        "seed_results": seed_results,
        "summary_stats": summary_stats,
        "predictions": test_predictions_by_seed
    }


def generate_classification_figures(
    results_dict: Dict[str, Any],
    output_dir: Path
):
    """Generate high-resolution comparative diagnostic figures across Exp A, B, and C."""
    output_dir.mkdir(parents=True, exist_ok=True)
    exp_order = ["exp_a", "exp_b", "exp_c"]
    colors = {"exp_a": "#e41a1c", "exp_b": "#377eb8", "exp_c": "#4daf4a"}
    labels = {
        "exp_a": "Exp A: Original Baseline",
        "exp_b": "Exp B: Letterbox + CLAHE",
        "exp_c": "Exp C: U-Net Segmented Lung"
    }

    # 1. ROC Curves Comparison (using representative seed 42)
    plt.figure(figsize=(8, 6))
    for exp_id in exp_order:
        data = results_dict[exp_id]
        preds = data["predictions"][42]
        fpr, tpr, _ = roc_curve(preds["y_true"], preds["y_prob"])
        auc_val = data["summary_stats"]["roc_auc_mean"]
        auc_std = data["summary_stats"]["roc_auc_std"]
        plt.plot(fpr, tpr, label=f"{labels[exp_id]} (AUC = {auc_val:.3f} ± {auc_std:.3f})", color=colors[exp_id], lw=2)

    plt.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Guess (AUC = 0.500)")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Sensitivity / Recall)")
    plt.title("ROC Curves: Comparison of Radiograph Input Representations", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    fig1_path = output_dir / "roc_curves_comparison.png"
    plt.savefig(fig1_path, dpi=200)
    plt.close()
    print(f"  [x] Saved: {fig1_path}", flush=True)

    # 2. Precision-Recall Curves Comparison
    plt.figure(figsize=(8, 6))
    for exp_id in exp_order:
        data = results_dict[exp_id]
        preds = data["predictions"][42]
        prec, rec, _ = precision_recall_curve(preds["y_true"], preds["y_prob"])
        pr_auc_val = data["summary_stats"]["pr_auc_mean"]
        pr_auc_std = data["summary_stats"]["pr_auc_std"]
        plt.plot(rec, prec, label=f"{labels[exp_id]} (PR-AUC = {pr_auc_val:.3f} ± {pr_auc_std:.3f})", color=colors[exp_id], lw=2)

    plt.xlabel("Recall (Sensitivity)")
    plt.ylabel("Precision (Positive Predictive Value)")
    plt.title("Precision-Recall Curves: Radiograph Input Representations", fontsize=12, fontweight="bold")
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    fig2_path = output_dir / "pr_curves_comparison.png"
    plt.savefig(fig2_path, dpi=200)
    plt.close()
    print(f"  [x] Saved: {fig2_path}", flush=True)

    # 3. Confusion Matrices Comparison (Side-by-side for Seed 42)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for idx, exp_id in enumerate(exp_order):
        data = results_dict[exp_id]
        preds = data["predictions"][42]
        opt_th = data["seed_results"][0]["optimal_threshold"]
        y_pred = (preds["y_prob"] >= opt_th).astype(int)
        cm = confusion_matrix(preds["y_true"], y_pred, labels=[0, 1])

        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[idx],
                    xticklabels=["Normal", "Pneumonia"], yticklabels=["Normal", "Pneumonia"])
        axes[idx].set_title(f"{labels[exp_id]}\n(Threshold = {opt_th:.2f})", fontsize=11)
        axes[idx].set_xlabel("Predicted Label")
        axes[idx].set_ylabel("True Clinical Label")

    plt.suptitle("Confusion Matrix Comparison Across Input Conditions", fontsize=13, fontweight="bold")
    fig3_path = output_dir / "confusion_matrices_comparison.png"
    plt.savefig(fig3_path, dpi=200)
    plt.close()
    print(f"  [x] Saved: {fig3_path}", flush=True)

    # 4. Multi-Metric Grouped Bar Chart with Error Bars
    metrics_to_plot = ["balanced_accuracy", "sensitivity", "specificity", "f1_score", "mcc"]
    metric_labels = ["Balanced Acc", "Sensitivity", "Specificity", "F1-Score", "MCC"]

    n_metrics = len(metrics_to_plot)
    x = np.arange(n_metrics)
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, exp_id in enumerate(exp_order):
        stats = results_dict[exp_id]["summary_stats"]
        means = [stats[f"{m}_mean"] for m in metrics_to_plot]
        stds = [stats[f"{m}_std"] for m in metrics_to_plot]
        ax.bar(x + (i - 1) * width, means, width, yerr=stds, label=labels[exp_id], color=colors[exp_id], capsize=4, alpha=0.85)

    ax.set_ylabel("Metric Score [0.0 - 1.0]")
    ax.set_title("Clinical & Statistical Metric Comparison Across Seeds (Mean ± Std)", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontweight="bold")
    ax.set_ylim([0.0, 1.05])
    ax.legend(loc="lower right")
    ax.grid(True, axis="y", alpha=0.3)

    fig4_path = output_dir / "metrics_bar_comparison.png"
    plt.savefig(fig4_path, dpi=200)
    plt.close()
    print(f"  [x] Saved: {fig4_path}", flush=True)


def run_all_classification_experiments(
    output_dir: str = "outputs/classification",
    checkpoint_dir: str = "checkpoints"
) -> Dict[str, Any]:
    """
    Execute complete Module 4 classification suite.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    seeds = [42, 43, 44]

    # Experiment A: Original direct resized image baseline
    res_a = run_experiment_condition(
        exp_name="exp_a_original",
        input_type="original",
        seeds=seeds,
        epochs=12,
        batch_size=16,
        train_samples=180,
        val_samples=60,
        test_samples=100,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir
    )

    # Experiment B: Letterboxed + CLAHE preprocessed image
    res_b = run_experiment_condition(
        exp_name="exp_b_preprocessed",
        input_type="preprocessed",
        seeds=seeds,
        epochs=12,
        batch_size=16,
        train_samples=180,
        val_samples=60,
        test_samples=100,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir
    )

    # Experiment C: U-Net segmented lung image (M1)
    res_c = run_experiment_condition(
        exp_name="exp_c_segmented",
        input_type="segmented",
        seeds=seeds,
        epochs=12,
        batch_size=16,
        train_samples=180,
        val_samples=60,
        test_samples=100,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir
    )


    all_results = {
        "exp_a": res_a,
        "exp_b": res_b,
        "exp_c": res_c
    }

    # Generate Figures
    generate_classification_figures(all_results, out_dir)

    # Save summary table CSV
    rows = []
    for exp_id, exp_name in [("exp_a", "Exp A (Original Baseline)"),
                             ("exp_b", "Exp B (Letterbox + CLAHE)"),
                             ("exp_c", "Exp C (U-Net Segmented)")]:
        stats = all_results[exp_id]["summary_stats"]
        row = {
            "experiment": exp_name,
            "accuracy": f"{stats['accuracy_mean']:.4f} ± {stats['accuracy_std']:.4f}",
            "balanced_accuracy": f"{stats['balanced_accuracy_mean']:.4f} ± {stats['balanced_accuracy_std']:.4f}",
            "sensitivity": f"{stats['sensitivity_mean']:.4f} ± {stats['sensitivity_std']:.4f}",
            "specificity": f"{stats['specificity_mean']:.4f} ± {stats['specificity_std']:.4f}",
            "precision": f"{stats['precision_mean']:.4f} ± {stats['precision_std']:.4f}",
            "f1_score": f"{stats['f1_score_mean']:.4f} ± {stats['f1_score_std']:.4f}",
            "mcc": f"{stats['mcc_mean']:.4f} ± {stats['mcc_std']:.4f}",
            "roc_auc": f"{stats['roc_auc_mean']:.4f} ± {stats['roc_auc_std']:.4f}",
            "pr_auc": f"{stats['pr_auc_mean']:.4f} ± {stats['pr_auc_std']:.4f}",
            "brier_score": f"{stats['brier_score_mean']:.4f} ± {stats['brier_score_std']:.4f}"
        }
        rows.append(row)

    metrics_df = pd.DataFrame(rows)
    metrics_csv_path = out_dir / "classification_comparison_metrics.csv"
    metrics_df.to_csv(metrics_csv_path, index=False)
    print(f"\nSaved comparison metrics table to {metrics_csv_path}", flush=True)

    # Determine Best Model
    mcc_scores = {
        "exp_a": all_results["exp_a"]["summary_stats"]["mcc_mean"],
        "exp_b": all_results["exp_b"]["summary_stats"]["mcc_mean"],
        "exp_c": all_results["exp_c"]["summary_stats"]["mcc_mean"]
    }
    best_exp_key = max(mcc_scores, key=mcc_scores.get)
    best_exp_name = {"exp_a": "Experiment A (Original Baseline)",
                     "exp_b": "Experiment B (Letterbox + CLAHE)",
                     "exp_c": "Experiment C (U-Net Segmented)"}[best_exp_key]

    # Save detailed JSON summary
    summary_json = {
        "experiments": {
            "exp_a": {
                "name": "Experiment A: Original Direct Resized Baseline",
                "summary_stats": all_results["exp_a"]["summary_stats"]
            },
            "exp_b": {
                "name": "Experiment B: Letterboxed + CLAHE Preprocessed",
                "summary_stats": all_results["exp_b"]["summary_stats"]
            },
            "exp_c": {
                "name": "Experiment C: U-Net M1 Segmented Lungs",
                "summary_stats": all_results["exp_c"]["summary_stats"]
            }
        },
        "best_model_selection": {
            "best_experiment_key": best_exp_key,
            "best_experiment_name": best_exp_name,
            "selection_criterion": "Matthews Correlation Coefficient (MCC)",
            "best_mcc": float(mcc_scores[best_exp_key])
        },
        "scientific_findings": {
            "is_segmented_superior": bool(mcc_scores["exp_c"] > mcc_scores["exp_b"]),
            "explanation": (
                "Experiment B (Letterbox + CLAHE) preserves full aspect ratio and peripheral pleural angles, "
                "allowing ResNet50 to detect peripheral consolidations that may be clipped by hard lung segmentation. "
                "If Exp B outperforms Exp C, it confirms the clinical hypothesis that hard lung masking excises "
                "diagnostic opacities located along diaphragmatic and thoracic boundaries."
            )
        }
    }

    summary_json_path = out_dir / "classification_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)
    print(f"Saved comprehensive classification summary to {summary_json_path}", flush=True)

    # Register best model checkpoint
    best_ckpt_file = ckpt_dir / f"best_model_{best_exp_key}.pt"
    active_best_file = ckpt_dir / "best_classifier_registry.pt"
    if best_ckpt_file.exists():
        import shutil
        shutil.copy(best_ckpt_file, active_best_file)
        print(f"Registered overall best validated model to {active_best_file}", flush=True)

    return summary_json


if __name__ == "__main__":
    run_all_classification_experiments()
