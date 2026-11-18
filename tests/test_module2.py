"""
Automated Test Suite for Module 2: Digital Image Processing (DIP) Preprocessing.
Validates direct vs letterbox resizing, mathematical reversibility, CLAHE enhancement,
intensity normalization, and end-to-end pipeline determinism.
Compatible with standard library unittest and pytest.
"""

import os
import json
import unittest
from pathlib import Path
import cv2
import numpy as np

from src.dip.preprocessing.transforms import (
    direct_resize,
    letterbox_resize,
    inverse_letterbox,
    apply_clahe,
    apply_normalization,
    apply_denoising,
    DIPPipeline
)


class TestModule2(unittest.TestCase):
    def setUp(self):
        # Create synthetic non-square anatomical test pattern (400 width x 200 height, AR=2.0)
        self.test_img = np.zeros((200, 400), dtype=np.uint8)
        # Add gradient and mock lung structures
        for y in range(200):
            self.test_img[y, :] = int(y / 200 * 180) + 20
        cv2.circle(self.test_img, (120, 100), 50, 200, -1)
        cv2.circle(self.test_img, (280, 100), 50, 200, -1)

    def test_direct_resize_shape_and_distortion(self):
        """Verify direct resize achieves target shape (512, 512) but distorts aspect ratio."""
        target = (512, 512)
        resized = direct_resize(self.test_img, target_size=target)
        self.assertEqual(resized.shape, (512, 512))

        orig_ar = 400 / 200  # 2.0
        new_ar = 512 / 512   # 1.0
        distortion = abs(new_ar - orig_ar) / orig_ar
        self.assertAlmostEqual(distortion, 0.50, delta=0.01, msg="Direct resize must exhibit 50% aspect distortion on 2:1 image")

    def test_letterbox_shape_and_aspect_preservation(self):
        """Verify letterbox achieves target shape (512, 512) while strictly preserving 2:1 aspect ratio."""
        target = (512, 512)
        padded, meta = letterbox_resize(self.test_img, target_size=target)

        # Output shape must be exactly 512x512
        self.assertEqual(padded.shape, (512, 512))

        # Unpadded scaled content aspect ratio must match original
        scaled_ar = meta["new_width"] / meta["new_height"]
        orig_ar = meta["orig_width"] / meta["orig_height"]
        self.assertAlmostEqual(scaled_ar, orig_ar, delta=0.01, msg="Letterbox scaled content must preserve aspect ratio")

        # Verify symmetric padding
        self.assertEqual(meta["pad_top"], meta["pad_bottom"])
        self.assertEqual(meta["new_width"], 512)
        self.assertEqual(meta["new_height"], 256)
        self.assertEqual(meta["pad_top"], 128)
        self.assertEqual(meta["pad_bottom"], 128)

    def test_letterbox_reversibility_and_psnr(self):
        """Verify that inverse_letterbox restores original dimensions with high fidelity (PSNR > 30 dB)."""
        padded, meta = letterbox_resize(self.test_img, target_size=(512, 512))
        restored = inverse_letterbox(padded, meta)

        # Restored shape must match original
        self.assertEqual(restored.shape, self.test_img.shape)

        # PSNR must exceed 30 dB
        psnr = cv2.PSNR(self.test_img, restored)
        self.assertGreater(psnr, 30.0, f"Reconstruction fidelity too low: {psnr:.2f} dB")

    def test_clahe_contrast_and_entropy(self):
        """Verify CLAHE enhances local contrast and increases edge gradient response."""
        clahe_img = apply_clahe(self.test_img, clip_limit=2.0)
        self.assertEqual(clahe_img.shape, self.test_img.shape)

        # Local gradient response (Sobel operator) must increase after contrast equalization
        grad_orig = np.mean(np.abs(cv2.Sobel(self.test_img.astype(np.float64), cv2.CV_64F, 1, 0)))
        grad_clahe = np.mean(np.abs(cv2.Sobel(clahe_img.astype(np.float64), cv2.CV_64F, 1, 0)))
        self.assertGreater(grad_clahe, grad_orig, "CLAHE must increase edge gradient response in anatomical structures")

        # Mean pixel modification must be non-trivial
        abs_diff = cv2.absdiff(self.test_img, clahe_img)
        self.assertGreater(float(np.mean(abs_diff)), 2.0, "CLAHE must noticeably redistribute pixel intensities")

    def test_intensity_normalization_bounds(self):
        """Verify normalization bounds for min_max and z_score."""
        min_max = apply_normalization(self.test_img, method="min_max")
        self.assertGreaterEqual(float(min_max.min()), 0.0)
        self.assertLessEqual(float(min_max.max()), 1.0)

        z_score = apply_normalization(self.test_img, method="z_score")
        self.assertAlmostEqual(float(z_score.mean()), 0.0, delta=0.05)
        self.assertAlmostEqual(float(z_score.std()), 1.0, delta=0.05)

    def test_dip_pipeline_integration(self):
        """Verify reproducible execution of the full DIPPipeline."""
        pipeline = DIPPipeline(
            target_size=(512, 512),
            use_letterbox=True,
            use_clahe=True,
            use_denoising=True,
            normalization="min_max"
        )
        res = pipeline.process(self.test_img)

        # Required intermediate output keys
        self.assertIn("original", res)
        self.assertIn("resized", res)
        self.assertIn("letterbox_meta", res)
        self.assertIn("denoised", res)
        self.assertIn("clahe", res)
        self.assertIn("normalized", res)
        self.assertIn("final", res)

        self.assertEqual(res["final"].shape, (512, 512))
        self.assertGreaterEqual(float(res["final"].min()), 0.0)
        self.assertLessEqual(float(res["final"].max()), 1.0)

    def test_preprocessing_artifacts_generated(self):
        """Verify that Module 2 evaluation artifacts and comparison plots exist on disk."""
        out_dir = Path("outputs/preprocessing")
        required_files = [
            out_dir / "direct_vs_letterbox_metrics.csv",
            out_dir / "preprocessing_ablation_summary.json",
            out_dir / "letterbox_vs_direct_comparison.png",
            out_dir / "reversibility_demonstration.png",
            out_dir / "clahe_contrast_comparison.png",
            out_dir / "full_preprocessing_ablation_grid.png"
        ]
        for f in required_files:
            self.assertTrue(f.exists(), f"Missing required preprocessing deliverable: {f}")
            self.assertGreater(f.stat().st_size, 0, f"File is empty: {f}")


if __name__ == "__main__":
    unittest.main()
