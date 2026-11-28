import os
import cv2
from src.integration.model_registry import ModelRegistry

reg = ModelRegistry()

print("--- TESTING NORMAL IMAGES ---")
for f in os.listdir("data/raw/chest_xray/test/NORMAL")[:6]:
    img = cv2.imread(os.path.join("data/raw/chest_xray/test/NORMAL", f), cv2.IMREAD_GRAYSCALE)
    r = reg.predict_radiograph(img, use_asymmetric=True)
    print(f"NORMAL | {f:25s} -> {r['prediction']:10s} (prob: {r['pneumonia_probability']:.4f})")

print("\n--- TESTING PNEUMONIA IMAGES ---")
for f in os.listdir("data/raw/chest_xray/test/PNEUMONIA")[:6]:
    img = cv2.imread(os.path.join("data/raw/chest_xray/test/PNEUMONIA", f), cv2.IMREAD_GRAYSCALE)
    r = reg.predict_radiograph(img, use_asymmetric=True)
    print(f"PNEU   | {f:25s} -> {r['prediction']:10s} (prob: {r['pneumonia_probability']:.4f})")
