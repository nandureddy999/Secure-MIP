"""
Digital Image Processing (DIP) Preprocessing Transforms.
Provides aspect-ratio preserving letterboxing, direct resizing, CLAHE contrast enhancement,
intensity normalization, and bilateral edge-preserving denoising.
"""

from typing import Tuple, Dict, Any, Union
import cv2
import numpy as np


def direct_resize(
    image: np.ndarray,
    target_size: Tuple[int, int] = (512, 512),
    interpolation: int = cv2.INTER_LINEAR
) -> np.ndarray:
    """
    Directly resize an image to target_size (width, height) without preserving aspect ratio.
    Introduces anisotropic spatial distortion if the original aspect ratio != target aspect ratio.
    """
    target_w, target_h = target_size
    return cv2.resize(image, (target_w, target_h), interpolation=interpolation)


def letterbox_resize(
    image: np.ndarray,
    target_size: Tuple[int, int] = (512, 512),
    pad_value: int = 0,
    interpolation: int = cv2.INTER_LINEAR
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Resize image to fit within target_size (width, height) while strictly preserving
    the original anatomical aspect ratio, adding symmetric padding to reach target dimensions.

    Returns:
        padded_image: ndarray of shape (target_h, target_w)
        meta: dictionary containing scaling and padding parameters for exact inverse mapping.
    """
    orig_h, orig_w = image.shape[:2]
    target_w, target_h = target_size

    # Calculate uniform isotropic scale factor
    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    # Bilinear interpolation for proportional down/upscaling
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    # Calculate symmetric padding
    pad_w = target_w - new_w
    pad_h = target_h - new_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    # Apply padding
    if len(image.shape) == 2:
        padded = cv2.copyMakeBorder(
            resized, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=pad_value
        )
    else:
        padded = cv2.copyMakeBorder(
            resized, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=[pad_value] * image.shape[2]
        )

    meta = {
        "orig_width": orig_w,
        "orig_height": orig_h,
        "orig_aspect_ratio": orig_w / max(1, orig_h),
        "target_width": target_w,
        "target_height": target_h,
        "scale": scale,
        "new_width": new_w,
        "new_height": new_h,
        "pad_left": pad_left,
        "pad_right": pad_right,
        "pad_top": pad_top,
        "pad_bottom": pad_bottom,
        "pad_value": pad_value
    }

    return padded, meta


def inverse_letterbox(
    letterboxed_image: np.ndarray,
    meta: Dict[str, Any],
    interpolation: int = cv2.INTER_LINEAR
) -> np.ndarray:
    """
    Invert the letterbox transformation using metadata.
    Crops out the synthetic padding and restores the image to its original dimensions.
    """
    pad_top = meta["pad_top"]
    pad_bottom = meta["pad_bottom"]
    pad_left = meta["pad_left"]
    pad_right = meta["pad_right"]
    orig_w = meta["orig_width"]
    orig_h = meta["orig_height"]
    target_h, target_w = letterboxed_image.shape[:2]

    # Crop out padding
    bottom_idx = target_h - pad_bottom if pad_bottom > 0 else target_h
    right_idx = target_w - pad_right if pad_right > 0 else target_w
    cropped = letterboxed_image[pad_top:bottom_idx, pad_left:right_idx]

    # Resize back to exact original dimensions
    restored = cv2.resize(cropped, (orig_w, orig_h), interpolation=interpolation)
    return restored


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) to amplify local
    pulmonary texture and focal consolidation contrast without saturating global highlights.
    """
    if image.dtype != np.uint8:
        # Normalize to uint8 if float
        norm_img = ((image - image.min()) / (image.max() - image.min() + 1e-7) * 255.0).astype(np.uint8)
    else:
        norm_img = image

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    if len(norm_img.shape) == 2:
        return clahe.apply(norm_img)
    elif norm_img.shape[2] == 3:
        # Apply to Luminance (L) channel in LAB color space
        lab = cv2.cvtColor(norm_img, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return norm_img


def apply_normalization(
    image: np.ndarray,
    method: str = "min_max"
) -> np.ndarray:
    """
    Apply intensity normalization:
    - 'min_max': scales intensities linearly to [0.0, 1.0]
    - 'z_score': standardizes intensities to mean=0.0, std=1.0
    - 'imagenet': standardizes RGB channels using standard ImageNet mean and std
    """
    img_float = image.astype(np.float32)

    if method == "min_max":
        min_v = img_float.min()
        max_v = img_float.max()
        return (img_float - min_v) / (max_v - min_v + 1e-7)

    elif method == "z_score":
        mean_v = img_float.mean()
        std_v = img_float.std()
        return (img_float - mean_v) / (std_v + 1e-7)

    elif method == "imagenet":
        # Expects [0, 1] range first
        norm = (img_float - img_float.min()) / (img_float.max() - img_float.min() + 1e-7)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        if len(norm.shape) == 2:
            norm = np.stack([norm] * 3, axis=-1)
        return (norm - mean) / std

    else:
        raise ValueError(f"Unknown normalization method: {method}")


def apply_denoising(
    image: np.ndarray,
    d: int = 5,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0
) -> np.ndarray:
    """
    Apply Bilateral Filtering for edge-preserving radiographic noise reduction.
    Smooths uniform soft tissue noise while strictly preserving sharp rib boundaries and diaphragmatic contours.
    """
    if image.dtype != np.uint8:
        uint8_img = np.clip(image * 255.0 if image.max() <= 1.0 else image, 0, 255).astype(np.uint8)
    else:
        uint8_img = image
    return cv2.bilateralFilter(uint8_img, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)


class DIPPipeline:
    """
    Reproducible Digital Image Processing pipeline encapsulating sequential transformations.
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (512, 512),
        use_letterbox: bool = True,
        use_clahe: bool = True,
        clahe_clip_limit: float = 2.0,
        use_denoising: bool = False,
        normalization: str = "min_max"
    ):
        self.target_size = target_size
        self.use_letterbox = use_letterbox
        self.use_clahe = use_clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.use_denoising = use_denoising
        self.normalization = normalization

    def process(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Execute full preprocessing on input grayscale or RGB radiograph.
        Returns a dictionary containing each intermediate stage and metadata.
        """
        results = {"original": image}

        # Step 1: Spatial Resizing (Direct vs Letterbox)
        if self.use_letterbox:
            resized, meta = letterbox_resize(image, target_size=self.target_size)
            results["resized"] = resized
            results["letterbox_meta"] = meta
        else:
            resized = direct_resize(image, target_size=self.target_size)
            results["resized"] = resized
            results["letterbox_meta"] = None

        current = resized

        # Step 2: Denoising (if enabled)
        if self.use_denoising:
            current = apply_denoising(current)
            results["denoised"] = current

        # Step 3: Contrast Enhancement (CLAHE)
        if self.use_clahe:
            current = apply_clahe(current, clip_limit=self.clahe_clip_limit)
            results["clahe"] = current

        # Step 4: Intensity Normalization
        if self.normalization:
            normalized = apply_normalization(current, method=self.normalization)
            results["normalized"] = normalized
            results["final"] = normalized
        else:
            results["final"] = current

        return results
