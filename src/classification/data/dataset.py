"""
Pneumonia Dataset and On-The-Fly DIP Transformation Pipeline.
Supports controlled experimental conditions:
1. 'original': Direct resize to (224, 224) without aspect preservation or CLAHE.
2. 'preprocessed': Letterbox (512, 512) -> CLAHE -> Normalize -> (224, 224).
3. 'segmented': Letterbox (512, 512) -> U-Net lung mask (M1) -> Masked radiograph -> (224, 224).
4. 'soft_segmented': Letterbox -> U-Net soft mask (alpha=0.20) -> (224, 224).
"""

from typing import Tuple, Dict, Any, Optional, List
from pathlib import Path
import random

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

from src.dip.preprocessing.transforms import letterbox_resize, apply_clahe, apply_normalization
from src.dip.segmentation.model import LungSegmenter
from src.dip.segmentation.refinement import refine_mask_pipeline, create_masked_image


# Standard ImageNet normalization parameters
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class PneumoniaDataset(Dataset):
    """
    PyTorch Dataset for Chest Radiograph Pneumonia Classification.
    Performs on-the-fly DIP transformations and augmentation with zero disk duplication.
    """
    def __init__(
        self,
        manifest_path: str = "data/manifests/corrected_dataset_manifest.csv",
        split: str = "train",
        input_type: str = "preprocessed",
        target_size: Tuple[int, int] = (224, 224),
        is_training: bool = False,
        subsample_n: Optional[int] = None,
        random_seed: int = 42,
        segmenter: Optional[LungSegmenter] = None
    ):
        super().__init__()
        self.split = split
        self.input_type = input_type.lower()
        self.target_size = target_size
        self.is_training = is_training
        self.segmenter = segmenter

        # Load manifest
        df = pd.read_csv(manifest_path)
        split_col = "corrected_split" if "corrected_split" in df.columns else "split"
        label_col = "corrected_label" if "corrected_label" in df.columns else "label"
        split_df = df[df[split_col].str.upper() == split.upper()].copy()


        # Optional balanced subsampling for rapid CPU training if requested
        if subsample_n and subsample_n < len(split_df):
            norm_cases = split_df[split_df["corrected_label"] == "NORMAL"]
            pneu_cases = split_df[split_df["corrected_label"] == "PNEUMONIA"]
            # Preserve ratio
            n_norm = int(subsample_n * (len(norm_cases) / len(split_df)))
            n_pneu = subsample_n - n_norm
            sampled_norm = norm_cases.sample(min(len(norm_cases), n_norm), random_state=random_seed)
            sampled_pneu = pneu_cases.sample(min(len(pneu_cases), n_pneu), random_state=random_seed)
            split_df = pd.concat([sampled_norm, sampled_pneu], ignore_index=True)

        self.records = split_df.to_dict("records")

        # Class mapping: NORMAL = 0, PNEUMONIA = 1
        self.label_map = {"NORMAL": 0, "PNEUMONIA": 1}

        # Preload and process all images into RAM for lightning-fast training
        self._cached_images: List[np.ndarray] = [
            self._load_and_process_image(r["filepath"]) for r in self.records
        ]

    def __len__(self) -> int:
        return len(self.records)

    def _apply_augmentation(self, img: np.ndarray) -> np.ndarray:
        """Apply light, medically valid data augmentations on training radiographs."""
        h, w = img.shape[:2]

        # 1. Random horizontal flip (p=0.5)
        if random.random() > 0.5:
            img = cv2.flip(img, 1)

        # 2. Random slight rotation (-7 to +7 deg) and scaling (0.95 to 1.05)
        angle = random.uniform(-7.0, 7.0)
        scale = random.uniform(0.95, 1.05)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        # 3. Random contrast and brightness jitter (+/- 10%)
        alpha = random.uniform(0.90, 1.10)
        beta = random.uniform(-10, 10)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        return img

    def _load_and_process_image(self, filepath: str) -> np.ndarray:
        """Process raw radiograph into specified input representation."""
        img_gray = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            # Fallback zero image if read fails
            img_gray = np.zeros(self.target_size, dtype=np.uint8)

        if self.input_type == "original":
            # Condition 1: Direct resize without aspect preservation or CLAHE
            processed = cv2.resize(img_gray, self.target_size, interpolation=cv2.INTER_AREA)

        elif self.input_type == "preprocessed":
            # Condition 2: Letterbox (512x512) -> CLAHE -> (224, 224)
            letter, _ = letterbox_resize(img_gray, target_size=(512, 512))
            enhanced = apply_clahe(letter, clip_limit=2.0, tile_grid_size=(8, 8))
            processed = cv2.resize(enhanced, self.target_size, interpolation=cv2.INTER_AREA)

        elif self.input_type in ["segmented", "soft_segmented"]:
            # Condition 3: Efficient 256x256 U-Net mask extraction -> (224, 224)
            letter, _ = letterbox_resize(img_gray, target_size=(256, 256))
            if self.segmenter is None:
                self.segmenter = LungSegmenter(device="cpu", target_size=(256, 256))
            preds = self.segmenter.predict(letter)
            ref = refine_mask_pipeline(preds["raw_combined"], variant="m1")

            soft_mask = (self.input_type == "soft_segmented")
            alpha = 0.20 if soft_mask else 0.0
            masked = create_masked_image(letter, ref["combined_mask"], soft_mask=soft_mask, outside_alpha=alpha)
            processed = cv2.resize(masked, self.target_size, interpolation=cv2.INTER_AREA)


        else:
            processed = cv2.resize(img_gray, self.target_size, interpolation=cv2.INTER_AREA)

        return processed

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        row = self.records[idx]
        img_np = self._cached_images[idx]

        # Augmentation during training
        if self.is_training:
            img_np = self._apply_augmentation(img_np.copy())
        else:
            img_np = img_np.copy()


        # Convert to 3-channel normalized tensor for ResNet50
        img_norm = img_np.astype(np.float32) / 255.0
        # Replicate 1 channel to 3 channels (RGB ImageNet format)
        tensor_3c = np.stack([img_norm, img_norm, img_norm], axis=0)  # Shape (3, H, W)

        # Apply ImageNet normalization: (x - mean) / std
        for c in range(3):
            tensor_3c[c] = (tensor_3c[c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c]

        tensor = torch.from_numpy(tensor_3c).float()
        label = self.label_map[row["corrected_label"]]
        filename = row["filename"]

        return tensor, label, filename

    def get_class_weights(self) -> torch.Tensor:
        """Compute balanced class weights: N / (2 * N_c)."""
        labels = [self.label_map[r["corrected_label"]] for r in self.records]
        count_0 = max(1, labels.count(0))
        count_1 = max(1, labels.count(1))
        total = len(labels)
        w0 = total / (2.0 * count_0)
        w1 = total / (2.0 * count_1)
        return torch.tensor([w0, w1], dtype=torch.float32)
