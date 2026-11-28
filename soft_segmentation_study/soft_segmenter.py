"""
Soft Masking & Morphological Dilation Lung Segmenter for Saud's Pipeline:
1. Predicts lung mask using U-Net.
2. Applies morphological dilation (+15px margin expansion) to preserve peripheral pneumonia opacities.
3. Applies soft masking (alpha = 0.20) to dim the background without creating harsh black edge gradients.
"""

import sys
import os
from pathlib import Path
import cv2
import numpy as np
import torch

from src.dip.segmentation.model import LungSegmenter
from src.dip.preprocessing.transforms import letterbox_resize

class SaudSoftSegmenter:
    def __init__(self, device="cpu", target_size=(224, 224), dilation_iterations=2, alpha=0.20):
        self.target_size = target_size
        self.dilation_iterations = dilation_iterations
        self.alpha = alpha
        self.segmenter = LungSegmenter(device=device, target_size=(256, 256))

    def process_image(self, img_gray: np.ndarray) -> np.ndarray:
        # Step 1: Letterbox to 256x256
        letter, _ = letterbox_resize(img_gray, target_size=(256, 256))

        # Step 2: Predict U-Net lung probability
        preds = self.segmenter.predict(letter)
        raw_mask = (preds["raw_combined"] >= 0.50).astype(np.uint8) * 255

        # Step 3: Morphological dilation (kernel 5x5) to prevent peripheral clipping
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dilated_mask = cv2.dilate(raw_mask, kernel, iterations=self.dilation_iterations)

        # Step 4: Soft background masking (alpha = 0.20)
        norm_mask = (dilated_mask > 0).astype(np.float32)
        img_float = letter.astype(np.float32)

        # Inside lungs: 100% intensity; Outside lungs: alpha * 100% intensity
        soft_masked = img_float * norm_mask + (img_float * self.alpha) * (1.0 - norm_mask)
        soft_masked = np.clip(soft_masked, 0, 255).astype(np.uint8)

        # Step 5: Resize to target CNN input (224, 224)
        final_img = cv2.resize(soft_masked, self.target_size, interpolation=cv2.INTER_AREA)
        return final_img
