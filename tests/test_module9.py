"""
Unit and Integration Test Suite for Module 9: GUI & Research Workstation.
Tests:
1. Workstation initialization and theme configuration.
2. Assembly of all 7 modular research tabs in ttk.Notebook.
3. Dataset Explorer filtering, search, and selection.
4. DIP Preprocessing interactive parameter updates and metrics.
5. U-Net Segmentation refinement stages (M0, M1, M2) and telemetry.
6. COMA Optimization plot switching and asymmetric cost slider recalculation.
7. CN Security attack simulation and Quarantine Inspector vault refresh.
"""

import unittest
from pathlib import Path
import tkinter as tk
from tkinter import ttk
import numpy as np
import cv2
import gc

from app.gui.main_window import SecureMIPWorkstation
from app.gui.tabs.dataset_tab import DatasetExplorerTab
from app.gui.tabs.dip_tab import DIPInspectorTab
from app.gui.tabs.segmentation_tab import SegmentationSuiteTab
from app.gui.tabs.models_tab import ModelPerformanceTab
from app.gui.tabs.coma_tab import COMAOptimizationTab
from app.gui.tabs.cn_security_tab import CNSecureConsoleTab
from app.gui.tabs.quarantine_tab import QuarantineInspectorTab


class TestModule9GUI(unittest.TestCase):
    """Module 9 GUI Workstation Test Suite."""

    @classmethod
    def setUpClass(cls):
        """Initialize workstation in test environment."""
        cls.app = SecureMIPWorkstation(width=1000, height=700)
        cls.app.update_idletasks()

    @classmethod
    def tearDownClass(cls):
        """Destroy workstation window cleanly."""
        if hasattr(cls, "app") and cls.app:
            cls.app.destroy()
        import matplotlib.pyplot as plt
        plt.close("all")
        gc.collect()

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close("all")
        gc.collect()

    def test_01_workstation_initialization(self):
        """Verify workstation window, title, and geometry initialization."""
        self.assertIn("Secure_MIP", self.app.title())
        self.assertIsNotNone(self.app.style)
        self.assertIsNotNone(self.app.notebook)

    def test_02_notebook_tabs_presence(self):
        """Verify all 7 research tabs are mounted and instantiated."""
        tabs = self.app.notebook.tabs()
        self.assertEqual(len(tabs), 7)

        self.assertIsInstance(self.app.tab_dataset, DatasetExplorerTab)
        self.assertIsInstance(self.app.tab_dip, DIPInspectorTab)
        self.assertIsInstance(self.app.tab_seg, SegmentationSuiteTab)
        self.assertIsInstance(self.app.tab_models, ModelPerformanceTab)
        self.assertIsInstance(self.app.tab_coma, COMAOptimizationTab)
        self.assertIsInstance(self.app.tab_cn, CNSecureConsoleTab)
        self.assertIsInstance(self.app.tab_quarantine, QuarantineInspectorTab)

    def test_03_dataset_explorer_filtering(self):
        """Verify Dataset Explorer filtering by split and label."""
        tab = self.app.tab_dataset
        self.assertIsNotNone(tab.df)
        initial_count = len(tab.df)
        self.assertGreater(initial_count, 5000)

        # Filter to TEST split
        tab.split_var.set("TEST")
        tab._apply_filters()
        test_count = len(tab.filtered_df)
        self.assertGreater(test_count, 500)
        self.assertLess(test_count, initial_count)

        # Filter to NORMAL label
        tab.label_var.set("NORMAL")
        tab._apply_filters()
        norm_count = len(tab.filtered_df)
        self.assertGreater(norm_count, 100)
        self.assertLess(norm_count, test_count)

        # Reset
        tab.split_var.set("ALL")
        tab.label_var.set("ALL")
        tab._apply_filters()

    def test_04_dip_inspector_controls(self):
        """Verify DIP Inspector parameter updates and distortion calculation."""
        tab = self.app.tab_dip
        self.assertIsNotNone(tab.raw_image)

        # Test Letterbox mode
        tab.method_var.set("Letterbox")
        tab.update_pipeline()
        self.assertEqual(tab.card_distortion.lbl_value.cget("text"), "0.0%")

        # Test Direct Resize mode
        tab.method_var.set("Direct Resize")
        tab.update_pipeline()
        self.assertNotEqual(tab.card_distortion.lbl_value.cget("text"), "0.0%")

        # Restore
        tab.method_var.set("Letterbox")
        tab.update_pipeline()

    def test_05_segmentation_refinement_stages(self):
        """Verify U-Net segmentation refinement stage updates."""
        tab = self.app.tab_seg
        self.assertIsNotNone(tab.raw_image)

        # Set synthetic probability map for fast GUI testing
        syn_prob = np.zeros((512, 512), dtype=np.float32)
        cv2.circle(syn_prob, (180, 250), 90, 0.85, -1)
        cv2.circle(syn_prob, (330, 250), 85, 0.85, -1)
        tab.cached_prob_map = syn_prob

        # M0 Raw
        tab.stage_var.set("M0 (Raw)")
        tab.update_refinement()
        self.assertIn("M0", tab.lbl_mask_title.cget("text"))

        # M2 Closed
        tab.stage_var.set("M2 (Closed)")
        tab.update_refinement()
        self.assertIn("M2", tab.lbl_mask_title.cget("text"))
        self.assertGreater(int(tab.card_area.lbl_value.cget("text").split()[0].replace(",", "")), 0)

    def test_06_coma_optimization_recalculation(self):
        """Verify COMA asymmetric clinical cost threshold recalculation."""
        tab = self.app.tab_coma
        # Set cost ratio to 2.0x
        tab._on_cost_ratio_change(2.0)
        self.assertIn("0.620", tab.lbl_rec_thresh.cget("text"))

        # Set cost ratio to 5.0x
        tab._on_cost_ratio_change(5.0)
        self.assertIn("0.570", tab.lbl_rec_thresh.cget("text"))

        # Set cost ratio to 8.0x
        tab._on_cost_ratio_change(8.0)
        self.assertIn("0.520", tab.lbl_rec_thresh.cget("text"))

    def test_07_cn_security_attack_and_quarantine(self):
        """Verify CN Security attack execution and Quarantine Inspector refresh."""
        tab_cn = self.app.tab_cn
        tab_quarantine = self.app.tab_quarantine

        # Execute authentic transmission
        tab_cn._attack_authentic()
        self.assertIn("ACCEPTED", tab_cn.lbl_trans_status.cget("text"))

        # Execute ciphertext tamper attack
        tab_cn._attack_ciphertext_tamper()
        self.assertIn("QUARANTINED", tab_cn.lbl_trans_status.cget("text"))

        # Refresh Quarantine vault
        tab_quarantine.refresh_incidents()
        self.assertGreater(len(tab_quarantine.tree.get_children()), 0)


if __name__ == "__main__":
    unittest.main()
