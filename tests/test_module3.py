"""
Unit test suite for Module 3: U-Net Lung Segmentation and Mask Refinement.
Tests:
1. U-Net model forward pass and output dimensions
2. LungSegmenter probability maps
3. Refinement stages (M0, M1, M2)
4. Left/Right hemithorax anatomical separation
5. Refinement pipeline, convex hull, soft masking, and cropping
6. Mask quality telemetry and failure detection (empty, exploded, asymmetric)
"""

import unittest
import numpy as np
import torch
import cv2

from src.dip.segmentation.model import ChestXRayUNet, LungSegmenter
from src.dip.segmentation.refinement import (
    threshold_raw_mask,
    fill_holes,
    extract_largest_components,
    apply_morphological_closing,
    separate_hemithoraces,
    refine_mask_pipeline,
    create_masked_image,
    create_mask_overlay,
    compute_convex_hull_mask,
    crop_lung_fields
)
from src.dip.segmentation.quality import analyze_mask_quality


class TestModule3Segmentation(unittest.TestCase):
    """Test suite for U-Net segmentation, refinement, and quality telemetry."""

    def setUp(self):
        self.device = "cpu"
        self.img_size = (512, 512)
        # Create a synthetic letterboxed chest radiograph
        self.synthetic_cxr = np.zeros(self.img_size, dtype=np.uint8)
        # Thorax body
        cv2.ellipse(self.synthetic_cxr, (256, 256), (180, 220), 0, 0, 360, 180, -1)
        # Right lung field (lower intensity/air density on image left)
        cv2.ellipse(self.synthetic_cxr, (160, 240), (60, 120), 0, 0, 360, 80, -1)
        # Left lung field (on image right)
        cv2.ellipse(self.synthetic_cxr, (350, 240), (55, 110), 0, 0, 360, 80, -1)

    def test_01_unet_architecture_forward(self):
        """Test that ChestXRayUNet processes input tensor and returns dual channel output."""
        model = ChestXRayUNet(in_channels=1, out_channels=2, base_features=16)
        model.eval()
        dummy_input = torch.randn(2, 1, 256, 256)
        with torch.no_grad():
            output = model(dummy_input)

        self.assertEqual(output.shape, (2, 2, 256, 256))
        # Sigmoid output must be bounded in [0, 1]
        self.assertTrue(torch.all(output >= 0.0))
        self.assertTrue(torch.all(output <= 1.0))

    def test_02_lung_segmenter_predict(self):
        """Test LungSegmenter inference outputs valid probability maps."""
        segmenter = LungSegmenter(device=self.device, target_size=self.img_size)
        probs = segmenter.predict(self.synthetic_cxr)

        self.assertIn("raw_right", probs)
        self.assertIn("raw_left", probs)
        self.assertIn("raw_combined", probs)

        self.assertEqual(probs["raw_right"].shape, self.img_size)
        self.assertEqual(probs["raw_left"].shape, self.img_size)
        self.assertEqual(probs["raw_combined"].shape, self.img_size)

        self.assertTrue(np.all(probs["raw_combined"] >= 0.0))
        self.assertTrue(np.all(probs["raw_combined"] <= 1.0))

    def test_03_refinement_stages_m0_m1_m2(self):
        """Test M0, M1, and M2 refinement stages on synthetic prob map with holes and artifacts."""
        prob_map = np.zeros(self.img_size, dtype=np.float32)
        # Primary lung component with internal hole
        cv2.circle(prob_map, (180, 256), 60, 0.9, -1)
        cv2.circle(prob_map, (180, 256), 15, 0.1, -1)  # Internal hole
        # Second component
        cv2.circle(prob_map, (330, 256), 60, 0.9, -1)
        # Small noise speck
        cv2.circle(prob_map, (50, 50), 5, 0.8, -1)

        # M0: Raw thresholding
        m0 = threshold_raw_mask(prob_map, threshold=0.5)
        self.assertEqual(set(np.unique(m0)), {0, 255})
        self.assertEqual(m0[256, 180], 0, "Hole should be 0 in M0")
        self.assertEqual(m0[50, 50], 255, "Noise speck should be 255 in M0")

        # M1: Fill holes and extract 2 largest components
        filled = fill_holes(m0)
        self.assertEqual(filled[256, 180], 255, "M1 should fill internal holes")

        filtered, count = extract_largest_components(filled, max_components=2)
        self.assertEqual(filtered[50, 50], 0, "M1 should filter small noise specks")
        self.assertEqual(count, 2)

        # M2: Morphological closing
        m2 = apply_morphological_closing(filtered, radius=5)
        self.assertEqual(m2.shape, self.img_size)
        self.assertGreaterEqual(np.sum(m2 > 0), np.sum(filtered > 0))

    def test_04_hemithorax_separation(self):
        """Test separate_hemithoraces splits combined mask into right and left lung components."""
        combined = np.zeros(self.img_size, dtype=np.uint8)
        # Right lung (image left, x < 256)
        cv2.rectangle(combined, (100, 150), (200, 380), 255, -1)
        # Left lung (image right, x > 256)
        cv2.rectangle(combined, (300, 150), (400, 380), 255, -1)

        r_mask, l_mask = separate_hemithoraces(combined)
        self.assertGreater(np.sum(r_mask > 0), 0)
        self.assertGreater(np.sum(l_mask > 0), 0)

        # Right mask should be entirely on image left (x < 256)
        self.assertEqual(np.sum(r_mask[:, 256:]), 0)
        # Left mask should be entirely on image right (x > 256)
        self.assertEqual(np.sum(l_mask[:, :256]), 0)

    def test_05_refine_mask_pipeline_and_variants(self):
        """Test refine_mask_pipeline, soft masking, and convex hull generation."""
        prob_map = np.zeros(self.img_size, dtype=np.float32)
        cv2.circle(prob_map, (180, 256), 60, 0.8, -1)
        cv2.circle(prob_map, (330, 256), 60, 0.8, -1)

        for variant in ["m0", "m1", "m2"]:
            res = refine_mask_pipeline(prob_map, variant=variant)
            self.assertIn("combined_mask", res)
            self.assertIn("right_lung", res)
            self.assertIn("left_lung", res)
            self.assertEqual(res["combined_mask"].shape, self.img_size)
            self.assertEqual(set(np.unique(res["combined_mask"])), {0, 255})

        # Soft masking
        mask = refine_mask_pipeline(prob_map, variant="m1")["combined_mask"]
        soft_img = create_masked_image(self.synthetic_cxr, mask, soft_mask=True, outside_alpha=0.20)
        self.assertEqual(soft_img.shape, self.img_size)

        # Convex hull
        hull_mask = compute_convex_hull_mask(mask)
        self.assertEqual(hull_mask.shape, self.img_size)
        self.assertGreaterEqual(np.sum(hull_mask > 0), np.sum(mask > 0))

    def test_06_cropping_and_overlay(self):
        """Test lung field bounding box crop and 3-channel overlay."""
        mask = np.zeros(self.img_size, dtype=np.uint8)
        cv2.rectangle(mask, (100, 120), (400, 420), 255, -1)

        cropped, bbox = crop_lung_fields(self.synthetic_cxr, mask, padding=10)
        self.assertEqual(len(bbox), 4)
        x_min, y_min, x_max, y_max = bbox
        self.assertLess(x_min, x_max)
        self.assertLess(y_min, y_max)
        self.assertEqual(cropped.shape, (y_max - y_min, x_max - x_min))

        overlay = create_mask_overlay(self.synthetic_cxr, mask, alpha=0.35, color=(0, 255, 0))
        self.assertEqual(overlay.shape, (512, 512, 3))
        self.assertEqual(overlay.dtype, np.uint8)

    def test_07_quality_metrics_and_failure_detection(self):
        """Test mask quality assessment telemetry and automated failure diagnosis."""
        # 1. Plausible mask
        good_mask = np.zeros(self.img_size, dtype=np.uint8)
        cv2.rectangle(good_mask, (120, 150), (220, 380), 255, -1)
        cv2.rectangle(good_mask, (290, 150), (390, 380), 255, -1)
        r_mask, l_mask = separate_hemithoraces(good_mask)
        q_good = analyze_mask_quality(good_mask, r_mask, l_mask)
        self.assertFalse(q_good["is_failure"])
        self.assertGreater(q_good["mask_coverage"], 0.10)
        self.assertLess(q_good["mask_coverage"], 0.40)

        # 2. Empty mask failure
        empty_mask = np.zeros(self.img_size, dtype=np.uint8)
        q_empty = analyze_mask_quality(empty_mask, empty_mask, empty_mask)
        self.assertTrue(q_empty["is_failure"])
        self.assertTrue(q_empty["is_empty"])
        self.assertIn("EMPTY_MASK", q_empty["failure_reason"])

        # 3. Exploded mask failure (> 60% of image area)
        exploded_mask = np.full(self.img_size, 255, dtype=np.uint8)
        q_exploded = analyze_mask_quality(exploded_mask, exploded_mask, exploded_mask)
        self.assertTrue(q_exploded["is_failure"])
        self.assertTrue(q_exploded["is_exploded"])
        self.assertIn("EXPLODED_MASK", q_exploded["failure_reason"])

        # 4. Severe asymmetry failure
        asym_mask = np.zeros(self.img_size, dtype=np.uint8)
        cv2.rectangle(asym_mask, (100, 100), (240, 400), 255, -1)  # Only one lung
        r_mask, l_mask = separate_hemithoraces(asym_mask)
        q_asym = analyze_mask_quality(asym_mask, r_mask, l_mask)
        self.assertTrue(q_asym["is_failure"])
        self.assertTrue(q_asym["is_asymmetric"])
        self.assertIn("SEVERE_HEMITHORAX_ASYMMETRY", q_asym["failure_reason"])


if __name__ == "__main__":
    unittest.main()
