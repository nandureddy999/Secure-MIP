"""
Dynamic Model Registry and High-Performance Inference Engine.
Features:
- Automatic checkpoint discovery and metadata inspection.
- Priority loading of top-performing COMA-tuned model with fallback resilience.
- Dynamic classification head architecture adaptation.
- Precision conversion (half-precision float16 to float32 for CPU inference).
- Preprocessing integration (Letterbox + CLAHE) and clinical risk evaluation.
"""

from typing import Dict, Any, Tuple, Optional, List
from pathlib import Path
import json
import numpy as np
import cv2
import torch
import torch.nn as nn

from src.classification.models.resnet50 import PneumoniaResNet50
from src.dip.preprocessing.transforms import letterbox_resize, apply_clahe, apply_normalization


class ClassificationHead(nn.Module):
    """Classification head matching trained checkpoint architecture."""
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


class ModelRegistry:
    """
    Central Model Registry for discovering, loading, and querying validated classifiers.
    """
    def __init__(self, checkpoint_dir: str = "checkpoints"):
        self.checkpoint_dir = Path(checkpoint_dir)
        self._cached_model: Optional[nn.Module] = None
        self._cached_metadata: Optional[Dict[str, Any]] = None

    def list_available_checkpoints(self) -> List[Dict[str, Any]]:
        """List all discoverable model checkpoints with metadata."""
        if not self.checkpoint_dir.exists():
            return []

        checkpoints = []
        for pt_file in sorted(self.checkpoint_dir.glob("*.pt")):
            try:
                ckpt_data = torch.load(pt_file, map_location="cpu")
                checkpoints.append({
                    "filename": pt_file.name,
                    "filepath": str(pt_file.resolve()),
                    "size_mb": round(pt_file.stat().st_size / (1024 * 1024), 2),
                    "exp_name": ckpt_data.get("exp_name", "unknown"),
                    "val_mcc": ckpt_data.get("best_val_mcc", None),
                    "best_threshold": ckpt_data.get("best_threshold", 0.50),
                    "asymmetric_threshold": ckpt_data.get("asymmetric_threshold", 0.57),
                    "input_type": ckpt_data.get("input_type", "original")
                })
            except Exception as e:
                checkpoints.append({
                    "filename": pt_file.name,
                    "filepath": str(pt_file.resolve()),
                    "error": str(e)
                })
        return checkpoints

    def load_best_classifier(
        self,
        checkpoint_path: Optional[str] = None,
        device: str = "cpu"
    ) -> Tuple[nn.Module, Dict[str, Any]]:
        """
        Load the top-performing validated model checkpoint with automatic fallback.
        Priority:
        1. Explicit checkpoint_path (if provided)
        2. checkpoints/best_model_exp_d_optimized.pt (COMA Bayesian Tuned)
        3. checkpoints/best_classifier_registry.pt
        4. checkpoints/best_model_exp_b_preprocessed.pt
        5. checkpoints/best_model_exp_a_original.pt
        """
        # Resolve target checkpoint file
        target_path: Optional[Path] = None
        if checkpoint_path:
            p = Path(checkpoint_path)
            if p.exists():
                target_path = p
        if target_path is None:
            candidates = [
                self.checkpoint_dir / "best_model_exp_d_optimized.pt",
                self.checkpoint_dir / "best_classifier_registry.pt",
                self.checkpoint_dir / "best_model_exp_b_preprocessed.pt",
                self.checkpoint_dir / "best_model_exp_a_original.pt"
            ]
            for c in candidates:
                if c.exists():
                    target_path = c
                    break

        if target_path is None:
            raise FileNotFoundError(f"No valid model checkpoints discovered in '{self.checkpoint_dir}'")

        ckpt = torch.load(target_path, map_location="cpu")
        state_dict = ckpt.get("model_state_dict", ckpt)

        # Infer classification head hidden dimension from state dict
        hidden_dim = 512
        for k, v in state_dict.items():
            if "fc.net.1.weight" in k or "fc.1.weight" in k:
                hidden_dim = v.shape[0]
                break

        # Build model architecture matching state dict head
        model = PneumoniaResNet50(pretrained=False, freeze_strategy="linear_probe")
        if any("fc.net." in k for k in state_dict.keys()):
            model.fc = ClassificationHead(2048, hidden_dim, 2)
        elif hidden_dim != 512:
            model.fc = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(2048, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.2),
                nn.Linear(hidden_dim, 2)
            )

        # Convert float16 weights back to float32 for CPU numerical stability
        clean_state = {}
        for k, v in state_dict.items():
            # Strip 'module.' prefix if wrapped in DataParallel
            clean_k = k[7:] if k.startswith("module.") else k
            if isinstance(v, torch.Tensor):
                clean_state[clean_k] = v.float() if v.is_floating_point() else v
            else:
                clean_state[clean_k] = v

        # Load weights
        model.load_state_dict(clean_state, strict=False)
        model.to(device)
        model.eval()

        metadata = {
            "checkpoint_file": target_path.name,
            "checkpoint_path": str(target_path.resolve()),
            "exp_name": ckpt.get("exp_name", "exp_d_optimized"),
            "val_mcc": ckpt.get("best_val_mcc", 0.80),
            "best_threshold": ckpt.get("best_threshold", 0.24),
            "asymmetric_threshold": ckpt.get("asymmetric_threshold", 0.57),
            "input_type": ckpt.get("input_type", "preprocessed"),
            "hidden_dim": hidden_dim,
            "device": device
        }

        self._cached_model = model
        self._cached_metadata = metadata
        return model, metadata

    def predict_radiograph(
        self,
        image_np: np.ndarray,
        model: Optional[nn.Module] = None,
        metadata: Optional[Dict[str, Any]] = None,
        threshold: Optional[float] = None,
        use_asymmetric: bool = True,
        device: str = "cpu"
    ) -> Dict[str, Any]:
        """
        Execute end-to-end inference on a single 2D radiograph:
        1. Preprocessing: Letterbox resize to 224x224, CLAHE enhancement, ImageNet normalization.
        2. Forward pass through ResNet50 backbone and regularized head.
        3. Clinical decision thresholding and risk scoring.
        """
        if model is None or metadata is None:
            if self._cached_model is None or self._cached_metadata is None:
                model, metadata = self.load_best_classifier(device=device)
            else:
                model = self._cached_model
                metadata = self._cached_metadata

        # 1. Preprocessing Pipeline
        if image_np.ndim == 3:
            gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY) if image_np.shape[2] == 3 else image_np[:, :, 0]
        else:
            gray = image_np

        # Letterbox resize to 224x224
        letterboxed, pad_info = letterbox_resize(gray, target_size=(224, 224), pad_value=0)
        # Apply CLAHE
        enhanced = apply_clahe(letterboxed, clip_limit=2.0, tile_grid_size=(8, 8))
        # Min-Max normalize
        normalized = apply_normalization(enhanced, method="min_max")

        # Convert to 3-channel tensor and apply standard ImageNet standardization
        tensor_1ch = torch.from_numpy(normalized).float().unsqueeze(0).unsqueeze(0)  # (1, 1, 224, 224)
        tensor_3ch = tensor_1ch.repeat(1, 3, 1, 1)  # (1, 3, 224, 224)

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        standardized_tensor = (tensor_3ch - mean) / std
        standardized_tensor = standardized_tensor.to(device)

        # 2. Forward Inference
        model.eval()
        with torch.no_grad():
            logits = model(standardized_tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        p_normal = float(probs[0])
        p_pneumonia = float(probs[1])

        # 3. Determine Operating Decision Threshold
        if threshold is not None:
            active_thresh = float(threshold)
            mode = "custom_threshold"
        elif use_asymmetric:
            active_thresh = float(metadata.get("asymmetric_threshold", 0.57))
            mode = "asymmetric_clinical_cost"
        else:
            active_thresh = float(metadata.get("best_threshold", 0.50))
            mode = "standard_optimal"

        # 4. Classify and Evaluate Clinical Risk
        is_pneumonia = (p_pneumonia >= active_thresh)
        prediction = "PNEUMONIA" if is_pneumonia else "NORMAL"
        confidence = p_pneumonia if is_pneumonia else p_normal

        if p_pneumonia >= 0.75:
            risk = "HIGH_RISK"
        elif p_pneumonia >= 0.40:
            risk = "MODERATE_RISK"
        else:
            risk = "LOW_RISK"

        return {
            "prediction": prediction,
            "pneumonia_probability": round(p_pneumonia, 4),
            "normal_probability": round(p_normal, 4),
            "confidence": round(confidence, 4),
            "decision_threshold": round(active_thresh, 4),
            "operating_mode": mode,
            "clinical_risk": risk,
            "model_used": metadata["checkpoint_file"],
            "model_val_mcc": metadata["val_mcc"]
        }
