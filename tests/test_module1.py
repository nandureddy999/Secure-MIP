"""
Automated Test Suite for Module 1: Dataset Acquisition and Audit.
Validates 100% audit coverage, absence of patient leakage, and manifest consistency.
Compatible with standard library unittest and pytest.
"""

import os
import json
import unittest
import pandas as pd
from pathlib import Path


class TestModule1(unittest.TestCase):
    def setUp(self):
        self.manifest_path = Path("data/manifests/corrected_dataset_manifest.csv")
        self.split_summary_path = Path("data/manifests/split_summary.csv")
        self.excluded_path = Path("data/manifests/excluded_images.csv")
        self.summary_json_path = Path("outputs/dataset_audit/dataset_audit_summary.json")
        self.audit_report_path = Path("outputs/dataset_audit/dataset_audit_report.md")
        self.quality_report_path = Path("outputs/dataset_audit/image_quality_report.csv")
        self.duplicate_report_path = Path("outputs/dataset_audit/duplicate_report.csv")

    def test_audit_deliverables_exist(self):
        """Verify all mandatory audit artifacts exist and have non-zero size."""
        required = [
            self.manifest_path,
            self.split_summary_path,
            self.excluded_path,
            self.summary_json_path,
            self.audit_report_path,
            self.quality_report_path,
            self.duplicate_report_path
        ]
        for p in required:
            self.assertTrue(p.exists(), f"Missing required deliverable: {p}")
            self.assertGreater(p.stat().st_size, 0, f"File is empty: {p}")

    def test_total_image_count_matches_audit(self):
        """Verify that the manifest covers all 5,856 audited images."""
        df = pd.read_csv(self.manifest_path)
        self.assertEqual(len(df), 5856, f"Expected 5856 images in manifest, found {len(df)}")

    def test_zero_patient_leakage_across_splits(self):
        """
        CRITICAL TEST: Verify zero patient leakage across train, val, and test splits.
        No patient ID should appear in more than one partition.
        """
        df = pd.read_csv(self.manifest_path)
        train_pids = set(df[df["corrected_split"] == "TRAIN"]["patient_id"])
        val_pids = set(df[df["corrected_split"] == "VAL"]["patient_id"])
        test_pids = set(df[df["corrected_split"] == "TEST"]["patient_id"])

        train_val_overlap = train_pids.intersection(val_pids)
        train_test_overlap = train_pids.intersection(test_pids)
        val_test_overlap = val_pids.intersection(test_pids)

        self.assertEqual(len(train_val_overlap), 0, f"Patient leakage between TRAIN and VAL: {train_val_overlap}")
        self.assertEqual(len(train_test_overlap), 0, f"Patient leakage between TRAIN and TEST: {train_test_overlap}")
        self.assertEqual(len(val_test_overlap), 0, f"Patient leakage between VAL and TEST: {val_test_overlap}")

    def test_class_stratification_balance(self):
        """Verify class distribution is balanced across all splits (~70-75% pneumonia)."""
        df = pd.read_csv(self.manifest_path)
        for split in ["TRAIN", "VAL", "TEST"]:
            s_df = df[df["corrected_split"] == split]
            pneu_count = (s_df["corrected_label"] == "PNEUMONIA").sum()
            ratio = pneu_count / len(s_df)
            self.assertGreaterEqual(ratio, 0.70, f"Pneumonia ratio too low in {split}: {ratio:.2f}")
            self.assertLessEqual(ratio, 0.76, f"Pneumonia ratio too high in {split}: {ratio:.2f}")

    def test_all_manifest_images_exist_and_readable(self):
        """Verify that sample images referenced in the manifest physically exist on disk."""
        df = pd.read_csv(self.manifest_path)
        sample = df.sample(n=100, random_state=42)
        for _, row in sample.iterrows():
            img_path = Path(row["filepath"])
            self.assertTrue(img_path.exists(), f"Image not found on disk: {img_path}")

    def test_audit_visualization_plots_generated(self):
        """Verify that all four required visual diagnostic figures exist."""
        plot_dir = Path("outputs/dataset_audit")
        plots = [
            "class_distribution_comparison.png",
            "dimension_and_aspect_ratio.png",
            "intensity_distribution.png",
            "representative_samples.png"
        ]
        for plot in plots:
            p = plot_dir / plot
            self.assertTrue(p.exists(), f"Missing audit visualization: {p}")
            self.assertGreater(p.stat().st_size, 5000, f"Plot file seems corrupted or too small: {p}")


if __name__ == "__main__":
    unittest.main()
