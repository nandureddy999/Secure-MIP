"""
U-Net Lung Segmentation Mask Post-Processing and Refinement Module.
Implements:
- M0: Raw predicted mask thresholded at 0.5.
- M1: Binary hole filling + two largest connected components extraction.
- M2: M1 refined with morphological closing.
- Soft masking, convex hull, and anatomical bounding-box cropping.
- Quality-aware fallback to original image when segmentation fails.
"""

from typing import Tuple, Dict, Any, Optional
import cv2
import numpy as np
from scipy import ndimage


def threshold_raw_mask(raw_prob: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    Generate M0 raw binary mask by thresholding continuous probability map.
    """
    return (raw_prob >= threshold).astype(np.uint8) * 255


def fill_holes(binary_mask: np.ndarray) -> np.ndarray:
    """
    Fill internal holes in binary lung mask using morphological reconstruction / binary fill.
    """
    bool_mask = binary_mask > 0
    filled = ndimage.binary_fill_holes(bool_mask)
    return filled.astype(np.uint8) * 255


def extract_largest_components(binary_mask: np.ndarray, max_components: int = 2, min_size_ratio: float = 0.05) -> Tuple[np.ndarray, int]:
    """
    Extract the dominant anatomical components (left and right hemithorax).
    Filters out spurious isolated background noise and rib artifacts.
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels <= 1:
        return binary_mask, 0

    # Ignore background label 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    sorted_indices = np.argsort(areas)[::-1] + 1  # 1-indexed

    largest_area = stats[sorted_indices[0], cv2.CC_STAT_AREA] if len(sorted_indices) > 0 else 0
    min_area_thresh = max(16, int(largest_area * min_size_ratio))

    refined = np.zeros_like(binary_mask)
    retained_count = 0

    for idx in sorted_indices[:max_components]:
        area = stats[idx, cv2.CC_STAT_AREA]
        if area >= min_area_thresh:
            refined[labels == idx] = 255
            retained_count += 1

    return refined, retained_count


def apply_morphological_closing(binary_mask: np.ndarray, radius: int = 5) -> np.ndarray:
    """
    Apply morphological closing with an elliptical structuring element to bridge
    broken costophrenic angles and smooth diaphragmatic contours.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    return cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)


def separate_hemithoraces(combined_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Separate combined lung mask into Left and Right hemithoraces based on centroid x-coordinates.
    (Note: In radiographic convention, patient's Right lung is on the image Left, and Left lung is on the image Right).
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(combined_mask, connectivity=8)
    h, w = combined_mask.shape[:2]
    right_mask = np.zeros_like(combined_mask)
    left_mask = np.zeros_like(combined_mask)

    if num_labels <= 1:
        return right_mask, left_mask

    # Sort components by area (largest first)
    comp_indices = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1

    if len(comp_indices) == 1:
        # Single component: split by image midline if it bridges both sides
        idx = comp_indices[0]
        c_x = centroids[idx][0]
        comp_img = (labels == idx).astype(np.uint8) * 255
        mid_x = w // 2
        right_mask = comp_img.copy()
        right_mask[:, mid_x:] = 0
        left_mask = comp_img.copy()
        left_mask[:, :mid_x] = 0
        return right_mask, left_mask

    # Two or more components: assign based on horizontal centroid position
    valid_comps = []
    for idx in comp_indices[:2]:
        valid_comps.append((centroids[idx][0], idx))

    valid_comps.sort(key=lambda item: item[0])  # Sort left-to-right on image

    # Component on image left (patient's anatomical right lung)
    idx_right = valid_comps[0][1]
    right_mask[labels == idx_right] = 255

    # Component on image right (patient's anatomical left lung)
    idx_left = valid_comps[1][1]
    left_mask[labels == idx_left] = 255

    return right_mask, left_mask


def refine_mask_pipeline(
    raw_prob: np.ndarray,
    variant: str = "m1",
    threshold: float = 0.5,
    closing_radius: int = 5
) -> Dict[str, np.ndarray]:
    """
    Execute full lung mask refinement pipeline.
    Returns M0, M1, M2, separate Left/Right masks, and the selected active mask.
    """
    # M0: Raw thresholded
    m0 = threshold_raw_mask(raw_prob, threshold=threshold)

    # M1: Separate hemithoraces, fill holes, retain 2 largest components
    m0_filled = fill_holes(m0)
    m1, num_retained = extract_largest_components(m0_filled, max_components=2)
    right_lung, left_lung = separate_hemithoraces(m1)

    # M2: M1 + morphological closing
    m2 = apply_morphological_closing(m1, radius=closing_radius)

    selected = m0 if variant.lower() == "m0" else (m2 if variant.lower() == "m2" else m1)

    return {
        "m0_raw": m0,
        "m1_refined": m1,
        "m2_closed": m2,
        "right_lung": right_lung,
        "left_lung": left_lung,
        "combined_mask": selected,
        "num_retained_components": num_retained
    }


def create_masked_image(
    image: np.ndarray,
    mask: np.ndarray,
    soft_mask: bool = False,
    outside_alpha: float = 0.0,
    outside_intensity: float = 0.0
) -> np.ndarray:
    """
    Apply binary or soft mask to radiographic image.
    If soft_mask is True or outside_alpha > 0, blends outside thoracic background
    to prevent artificial edge gradients from confusing CNN filters.
    """
    norm_mask = (mask > 0).astype(np.float32)

    if len(image.shape) == 3 and len(norm_mask.shape) == 2:
        norm_mask = np.stack([norm_mask] * image.shape[2], axis=-1)

    img_float = image.astype(np.float32)

    if soft_mask or outside_alpha > 0.0:
        alpha = max(0.0, min(1.0, outside_alpha if outside_alpha > 0.0 else 0.20))
        # Inside lungs: 100% intensity; Outside lungs: alpha * original intensity
        masked = img_float * norm_mask + (img_float * alpha + outside_intensity * (1.0 - alpha)) * (1.0 - norm_mask)
    else:
        masked = img_float * norm_mask + outside_intensity * (1.0 - norm_mask)

    return np.clip(masked, 0, 255).astype(image.dtype)


def create_mask_overlay(image: np.ndarray, mask: np.ndarray, alpha: float = 0.4, color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """
    Generate an RGB mask overlay visualization for clinical inspection.
    """
    if len(image.shape) == 2:
        base_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        base_rgb = image.copy()

    colored_mask = np.zeros_like(base_rgb)
    colored_mask[mask > 0] = color

    overlay = cv2.addWeighted(base_rgb, 1.0, colored_mask, alpha, 0)
    # Add green boundary contours for crisp visual review
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, color, 2)
    return overlay


def compute_convex_hull_mask(mask: np.ndarray) -> np.ndarray:
    """
    Compute convex hull enclosing the lung components to ensure inclusion
    of paracardiac and hilar pathology without sharp boundary cutoffs.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_mask = np.zeros_like(mask)
    for c in contours:
        hull = cv2.convexHull(c)
        cv2.drawContours(hull_mask, [hull], -1, 255, -1)
    return hull_mask


def crop_lung_fields(image: np.ndarray, mask: np.ndarray, padding: int = 10) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Crop bounding box surrounding the segmented lung fields with optional padding.
    Returns:
        cropped_img: ndarray cropped to bounding box
        bbox: (x_min, y_min, x_max, y_max)
    """
    x, y, w, h = cv2.boundingRect(mask)
    if w == 0 or h == 0:
        return image.copy(), (0, 0, image.shape[1], image.shape[0])

    img_h, img_w = image.shape[:2]
    x_min = max(0, x - padding)
    y_min = max(0, y - padding)
    x_max = min(img_w, x + w + padding)
    y_max = min(img_h, y + h + padding)

    cropped = image[y_min:y_max, x_min:x_max]
    return cropped, (x_min, y_min, x_max, y_max)

