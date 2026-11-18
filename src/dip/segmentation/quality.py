"""
Segmentation Quality Assessment and Failure Diagnostics Module.
Computes objective geometric and anatomical telemetry when ground-truth masks are unavailable:
- Mask coverage fraction
- Left/Right hemithorax balance
- Connected component count and fragmentation index
- Boundary irregularity (isoperimetric quotient)
- Failure detection (empty, exploded, or severely asymmetric masks)
- Class-dependent opacification exclusion detection
"""

from typing import Dict, Any, Tuple
import cv2
import numpy as np


def analyze_mask_quality(
    mask: np.ndarray,
    right_mask: np.ndarray,
    left_mask: np.ndarray,
    min_coverage: float = 0.08,
    max_coverage: float = 0.60,
    min_balance: float = 0.25
) -> Dict[str, Any]:
    """
    Compute comprehensive quality telemetry on predicted lung mask.
    Does NOT fabricate Dice or IoU against non-existent ground truth.
    """
    total_pixels = mask.shape[0] * mask.shape[1]
    lung_pixels = int(np.sum(mask > 0))
    coverage = lung_pixels / max(1, total_pixels)

    right_pixels = int(np.sum(right_mask > 0))
    left_pixels = int(np.sum(left_mask > 0))

    # Left / Right symmetry balance
    if max(right_pixels, left_pixels) > 0:
        balance = min(right_pixels, left_pixels) / max(right_pixels, left_pixels)
    else:
        balance = 0.0

    # Connected component topology
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    num_components = max(0, num_labels - 1)

    # Fragmentation ratio: proportion of lung area in non-primary components
    if num_components >= 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        sorted_areas = np.sort(areas)[::-1]
        primary_two = sorted_areas[:2].sum()
        fragmentation = float((lung_pixels - primary_two) / max(1, lung_pixels))
    else:
        fragmentation = 0.0

    # Boundary irregularity (Isoperimetric Quotient: P^2 / (4 * pi * A))
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    if lung_pixels > 0:
        boundary_irregularity = (perimeter ** 2) / (4 * np.pi * lung_pixels)
    else:
        boundary_irregularity = 0.0

    # Failure criteria
    is_empty = coverage < min_coverage
    is_exploded = coverage > max_coverage
    is_asymmetric = balance < min_balance and lung_pixels > 500
    is_failed = is_empty or is_exploded or is_asymmetric or num_components > 5

    failure_reasons = []
    if is_empty:
        failure_reasons.append("EMPTY_MASK")
    if is_exploded:
        failure_reasons.append("EXPLODED_MASK")
    if is_asymmetric:
        failure_reasons.append("SEVERE_HEMITHORAX_ASYMMETRY")
    if num_components > 5:
        failure_reasons.append("EXCESSIVE_FRAGMENTATION")

    return {
        "lung_pixels": lung_pixels,
        "mask_coverage": round(coverage, 4),
        "right_lung_pixels": right_pixels,
        "left_lung_pixels": left_pixels,
        "left_right_balance": round(balance, 4),
        "num_connected_components": num_components,
        "fragmentation_ratio": round(fragmentation, 4),
        "boundary_irregularity": round(boundary_irregularity, 3),
        "is_empty": is_empty,
        "is_exploded": is_exploded,
        "is_asymmetric": is_asymmetric,
        "is_failure": is_failed,
        "failure_reason": ";".join(failure_reasons) if failure_reasons else "NONE"
    }
