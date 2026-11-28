import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import cv2
import torch
import gc

from saud_experiment.soft_segmenter import SaudSoftSegmenter
from src.classification.models.resnet50 import PneumoniaResNet50
from saud_experiment.optimize_saud_pipeline import DynamicHead

seg = SaudSoftSegmenter(device="cpu", dilation_iterations=2, alpha=0.20)
backbone = PneumoniaResNet50(pretrained=True, num_classes=2)
backbone.eval()

ckpt = torch.load("saud_experiment/results/saud_best_model_head.pt", weights_only=False)
head = DynamicHead(2048, 256, 2, dropout=0.15)
head.load_state_dict(ckpt["state_dict"])
head.half()
head.eval()

img = cv2.imread("data/raw/chest_xray/test/NORMAL/IM-0001-0001.jpeg", cv2.IMREAD_GRAYSCALE)
soft = seg.process_image(img)

# Format tensor
norm = soft.astype("float32") / 255.0
t3c = np = [norm, norm, norm]
import numpy as np
t3c = np.stack(t3c, axis=0)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
for c in range(3):
    t3c[c] = (t3c[c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
xb = torch.from_numpy(t3c).unsqueeze(0).float()

with torch.no_grad():
    feat = backbone.extract_features(xb)
    logits = head(feat.half())
    prob = torch.softmax(logits.float(), dim=1)[0, 1].item()

tau = ckpt["operating_threshold"]
print(f"File: IM-0001-0001.jpeg | Pneumonia Prob: {prob:.4f} | tau*: {tau:.3f} | Pred: {'PNEUMONIA' if prob >= tau else 'NORMAL'}")
