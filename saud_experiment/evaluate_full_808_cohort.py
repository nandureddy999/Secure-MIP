"""
Full 808-Image Population-Scale Evaluation Engine for Saud's Models.
Completely self-contained using PIL, SciPy, NumPy, and PyTorch (no external network or OpenCV required).
Evaluates the models across the ENTIRE test split (808 unseen patient radiographs):
- 584 PNEUMONIA cases
- 224 NORMAL cases
"""

import sys
import os
sys.path.insert(0, os.path.abspath("."))
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter
from scipy.stats import rankdata
import torch
import torch.nn as nn


# ==============================================================================
# 1. ARCHITECTURE DEFINITIONS
# ==============================================================================

class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class PureResNet50(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_planes != planes * 4:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, planes * 4, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * 4)
            )
        layers = [Bottleneck(self.in_planes, planes, stride, downsample)]
        self.in_planes = planes * 4
        for _ in range(1, blocks):
            layers.append(Bottleneck(self.in_planes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


class SaudClassificationHead(nn.Module):
    def __init__(self, in_features=2048, hidden_dim=256, num_classes=2, dropout=0.30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.67),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.net(x)


# ==============================================================================
# 2. IMAGE PREPROCESSING & SOFT SEGMENTATION
# ==============================================================================

def soft_segment_image(img_path, target_size=(256, 256), final_size=(224, 224), alpha=0.20):
    img_pil = Image.open(img_path).convert("L")
    orig_w, orig_h = img_pil.size
    
    scale = min(target_size[0] / orig_w, target_size[1] / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = img_pil.resize((new_w, new_h), Image.Resampling.BILINEAR)
    
    canvas = Image.new("L", target_size, 0)
    canvas.paste(resized, ((target_size[0] - new_w) // 2, (target_size[1] - new_h) // 2))
    letter = np.array(canvas, dtype=np.uint8)

    img_norm = letter.astype(np.float32) / 255.0
    h_box, w_box = target_size
    y_grid, x_grid = np.ogrid[:h_box, :w_box]

    right_dist_x = (x_grid - (0.28 * w_box)) / (0.16 * w_box)
    right_dist_y = (y_grid - (0.50 * h_box)) / (0.28 * h_box)
    right_prior = np.exp(-(right_dist_x**4 + right_dist_y**2))

    left_dist_x = (x_grid - (0.72 * w_box)) / (0.16 * w_box)
    left_dist_y = (y_grid - (0.50 * h_box)) / (0.27 * h_box)
    left_prior = np.exp(-(left_dist_x**4 + left_dist_y**2))

    cardiac_notch = np.exp(-(((x_grid - 0.58 * w_box) / (0.10 * w_box))**2 + ((y_grid - 0.62 * h_box) / (0.15 * h_box))**2))
    left_prior = np.clip(left_prior - 0.6 * cardiac_notch, 0, 1)

    density_mask = np.clip(1.0 - np.abs(img_norm - 0.38) / 0.42, 0.0, 1.0)
    content_mask = (letter > 5).astype(np.float32)
    content_mask = binary_erosion(content_mask > 0, structure=np.ones((7, 7))).astype(np.float32)

    raw_right = gaussian_filter(right_prior * density_mask * content_mask, sigma=2.0)
    raw_left = gaussian_filter(left_prior * density_mask * content_mask, sigma=2.0)
    raw_combined = np.maximum(raw_right, raw_left)

    mask_bin = raw_combined >= 0.35
    y_k, x_k = np.ogrid[-2:3, -2:3]
    struct = (x_k * x_k + y_k * y_k) <= 4
    dilated_mask = binary_dilation(mask_bin, structure=struct, iterations=2).astype(np.float32)

    soft_masked = img_norm * dilated_mask + (img_norm * alpha) * (1.0 - dilated_mask)
    soft_pil = Image.fromarray((soft_masked * 255.0).astype(np.uint8)).resize(final_size, Image.Resampling.BILINEAR)
    
    arr_224 = np.array(soft_pil, dtype=np.float32) / 255.0
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]
    
    tensor_3c = np.stack([arr_224, arr_224, arr_224], axis=0)
    for c in range(3):
        tensor_3c[c] = (tensor_3c[c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
    return tensor_3c


# ==============================================================================
# 3. FEATURE EXTRACTION PIPELINE
# ==============================================================================

def extract_features_808():
    cache_path = Path("saud_experiment/full_test_features_808.npz")
    if cache_path.exists():
        print(f"[*] Found precomputed full test features at {cache_path}. Loading...")
        data = np.load(cache_path)
        return data["features"], data["targets"]

    print("[*] Extracting ResNet50 features for all 808 test cohort radiographs...")
    manifest_path = Path("saud_experiment/saud_dataset_manifest.csv")
    df = pd.read_csv(manifest_path)
    test_df = df[df["saud_split"] == "TEST"].copy().reset_index(drop=True)
    n_total = len(test_df)
    n_pneumonia = sum(test_df['original_label'] == 'PNEUMONIA')
    n_normal = sum(test_df['original_label'] == 'NORMAL')
    print(f"[*] Loaded {n_total} test images ({n_pneumonia} Pneumonia, {n_normal} Normal).")

    net = PureResNet50()
    ckpt_path = "checkpoints/best_model_exp_a_original.pt"
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k: v for k, v in state["model_state_dict"].items() if not k.startswith("fc.")}
    net.load_state_dict(sd, strict=False)
    net.eval()

    label_map = {"NORMAL": 0, "PNEUMONIA": 1}
    all_feats = []
    all_targets = []
    batch_size = 16
    t_start = time.time()

    for start_idx in range(0, n_total, batch_size):
        end_idx = min(start_idx + batch_size, n_total)
        batch_slice = test_df.iloc[start_idx:end_idx]
        batch_tensors = []
        for _, row in batch_slice.iterrows():
            fp = row["filepath"]
            tensor_3c = soft_segment_image(fp)
            batch_tensors.append(tensor_3c)
            all_targets.append(label_map[row["original_label"]])

        x_batch = torch.from_numpy(np.stack(batch_tensors, axis=0)).float()
        with torch.no_grad():
            feats = net(x_batch).numpy()
            all_feats.append(feats)

        elapsed = time.time() - t_start
        rate = end_idx / elapsed if elapsed > 0 else 0
        rem = (n_total - end_idx) / rate if rate > 0 else 0
        print(f"[*] Processed {end_idx}/{n_total} images ({rate:.1f} img/s, ETA: {rem:.0f}s)...", flush=True)

    final_features = np.concatenate(all_feats, axis=0)
    final_targets = np.array(all_targets, dtype=np.int64)

    np.savez_compressed(cache_path, features=final_features, targets=final_targets)
    print(f"[+] Saved extracted features ({final_features.shape}) to {cache_path}!")
    return final_features, final_targets


# ==============================================================================
# 4. INFERENCE ENGINES
# ==============================================================================

def forward_numpy_mlp(x, weights):
    h1 = np.dot(x, weights["W1"]) + weights["b1"]
    scale = weights["gamma"] / np.sqrt(weights["running_var"] + 1e-5)
    shift = weights["beta"] - weights["running_mean"] * scale
    h1_bn = h1 * scale + shift
    h1_relu = np.maximum(h1_bn, 0.0)
    logits = np.dot(h1_relu, weights["W2"]) + weights["b2"]
    max_l = np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits - max_l)
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    return probs[:, 1]


def compute_metrics(y_true, y_prob, threshold=0.50):
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    total = len(y_true)
    acc = (tp + tn) / total if total > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    bal_acc = 0.5 * (sens + spec)
    f1 = (2.0 * prec * sens) / (prec + sens) if (prec + sens) > 0 else 0.0

    denom = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = float(((tp * tn) - (fp * fn)) / denom) if denom > 0 else 0.0

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos > 0 and n_neg > 0:
        ranks = rankdata(y_prob)
        r_pos = np.sum(ranks[y_true == 1])
        roc_auc = float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    else:
        roc_auc = 0.5

    desc_idx = np.argsort(-y_prob)
    s_true = y_true[desc_idx]
    cum_tp = np.cumsum(s_true == 1)
    cum_fp = np.cumsum(s_true == 0)
    rec_curve = cum_tp / n_pos if n_pos > 0 else np.zeros_like(cum_tp)
    prec_curve = cum_tp / (cum_tp + cum_fp)
    rec_ext = np.concatenate(([0.0], rec_curve, [1.0]))
    prec_ext = np.concatenate(([1.0], prec_curve, [0.0]))
    pr_auc = float(np.sum((rec_ext[1:] - rec_ext[:-1]) * prec_ext[1:]))

    brier = float(np.mean((y_prob - y_true) ** 2))
    fn_rate = 1.0 - sens
    fp_rate = 1.0 - spec
    clinical_loss = float(5.0 * fn_rate + 1.0 * fp_rate) / 6.0

    return {
        "threshold": float(threshold),
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal_acc), 4),
        "sensitivity": round(float(sens), 4),
        "specificity": round(float(spec), 4),
        "precision": round(float(prec), 4),
        "f1_score": round(float(f1), 4),
        "mcc": round(float(mcc), 4),
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "brier_score": round(float(brier), 4),
        "clinical_loss_5to1": round(float(clinical_loss), 4),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "total_test_samples": total
    }


def run_full_evaluation():
    feats, targets = extract_features_808()
    t_feats = torch.from_numpy(feats).float()

    # 1. Champion Saud 3 Head (PyTorch)
    ckpt_saud = torch.load("saud_experiment/results/saud_best_model_head.pt", map_location="cpu", weights_only=False)
    hidden_dim = ckpt_saud.get("hidden_dim", 256)
    dropout = ckpt_saud.get("dropout", 0.15)
    saud3_head = SaudClassificationHead(hidden_dim=hidden_dim, dropout=dropout)
    saud3_head.load_state_dict(ckpt_saud["state_dict"])
    saud3_head.eval()

    with torch.no_grad():
        logits_saud3 = saud3_head(t_feats)
        probs_saud3 = torch.softmax(logits_saud3, dim=1)[:, 1].numpy()

    # 2. Normalized MGDA (NumPy)
    w_norm = dict(np.load("saud_mgda_normalized_experiment/results/mgda_norm_best_model_weights.npz"))
    probs_norm = forward_numpy_mlp(feats, w_norm)

    # 3. Unnormalized MGDA (NumPy)
    w_unnorm = dict(np.load("saud_mgda_experiment/results/mgda_best_model_weights.npz"))
    probs_unnorm = forward_numpy_mlp(feats, w_unnorm)

    eval_configs = [
        ("Saud 3: Champion Pareto (tau*=0.100)", probs_saud3, 0.100),
        ("Saud 3: Champion Standard (tau=0.500)", probs_saud3, 0.500),
        ("Normalized MGDA (tau=0.500)", probs_norm, 0.500),
        ("Normalized MGDA (tau*=0.100)", probs_norm, 0.100),
        ("Unnormalized MGDA (tau=0.500)", probs_unnorm, 0.500),
        ("Unnormalized MGDA (tau*=0.100)", probs_unnorm, 0.100),
    ]

    print(f"\n==========================================================================================================")
    print(f"  POPULATION-SCALE EVALUATION BENCHMARK ON ALL 808 TEST RADIOGRAPHS")
    print(f"  Cohort breakdown: {sum(targets == 1)} PNEUMONIA cases, {sum(targets == 0)} NORMAL cases")
    print(f"==========================================================================================================")
    print(f"{'Model':<44} | {'Sens':<7} | {'Spec':<7} | {'Acc':<7} | {'MCC':<7} | {'AUC':<7} | {'FN':<4} | {'FP':<4} | {'ClinLoss'}")
    print("-" * 115)

    results_list = []
    for name, probs, tau in eval_configs:
        m = compute_metrics(targets, probs, threshold=tau)
        m["model_name"] = name
        results_list.append(m)
        print(f"{name:<44} | {m['sensitivity']*100:>5.2f}% | {m['specificity']*100:>5.2f}% | {m['accuracy']*100:>5.2f}% | {m['mcc']:>7.4f} | {m['roc_auc']:>7.4f} | {m['false_negatives']:>4} | {m['false_positives']:>4} | {m['clinical_loss_5to1']:>7.4f}")

    out_dir = Path("saud_experiment/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    df_res = pd.DataFrame(results_list)
    df_res.to_csv(out_dir / "full_808_test_cohort_benchmark.csv", index=False)
    with open(out_dir / "full_808_test_cohort_summary.json", "w") as f:
        json.dump(results_list, f, indent=2)

    print(f"\n[+] Saved full 808 population benchmark to {out_dir / 'full_808_test_cohort_benchmark.csv'}!")


if __name__ == "__main__":
    run_full_evaluation()
