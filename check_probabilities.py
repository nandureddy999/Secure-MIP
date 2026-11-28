import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import torch
import cv2
import numpy as np

# Load head checkpoint
ckpt = torch.load("saud_experiment/results/saud_best_model_head.pt", weights_only=False)
print("Ckpt operating threshold:", ckpt["operating_threshold"])

# Load cached features
cache = torch.load("saud_experiment/saud_features_cache.pt", weights_only=False)
x_te = cache["x_test"]
y_te = cache["y_test"]

from saud_experiment.optimize_saud_pipeline import DynamicHead
head = DynamicHead(2048, 256, 2, dropout=0.15)
head.load_state_dict(ckpt["state_dict"])
head.half()
head.eval()

with torch.no_grad():
    logits = head(x_te.half())
    probs = torch.softmax(logits.float(), dim=1)[:, 1].numpy()

norm_indices = np.where(y_te.numpy() == 0)[0]
pneu_indices = np.where(y_te.numpy() == 1)[0]

print(f"Total test samples: {len(y_te)} (Normal: {len(norm_indices)}, Pneumonia: {len(pneu_indices)})")
print(f"Normal samples probs: min={probs[norm_indices].min():.4f}, max={probs[norm_indices].max():.4f}, mean={probs[norm_indices].mean():.4f}")
print(f"Pneumonia samples probs: min={probs[pneu_indices].min():.4f}, max={probs[pneu_indices].max():.4f}, mean={probs[pneu_indices].mean():.4f}")

tau = ckpt["operating_threshold"]
pred_norm = (probs[norm_indices] >= tau).astype(int)
pred_pneu = (probs[pneu_indices] >= tau).astype(int)

fp = np.sum(pred_norm == 1)
tn = np.sum(pred_norm == 0)
tp = np.sum(pred_pneu == 1)
fn = np.sum(pred_pneu == 0)

print(f"At tau = {tau:.3f}:")
print(f"  TN = {tn}/{len(norm_indices)} ({tn/len(norm_indices)*100:.1f}% Specificity)")
print(f"  FP = {fp}/{len(norm_indices)} False Positives")
print(f"  TP = {tp}/{len(pneu_indices)} ({tp/len(pneu_indices)*100:.1f}% Sensitivity)")
print(f"  FN = {fn}/{len(pneu_indices)} False Negatives")

# Check at tau = 0.50
pred_norm_50 = (probs[norm_indices] >= 0.50).astype(int)
print(f"At tau = 0.500:")
print(f"  TN = {np.sum(pred_norm_50 == 0)}/{len(norm_indices)} ({np.sum(pred_norm_50 == 0)/len(norm_indices)*100:.1f}% Specificity)")
print(f"  FP = {np.sum(pred_norm_50 == 1)}/{len(norm_indices)} False Positives")
