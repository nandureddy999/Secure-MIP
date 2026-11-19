"""
Main Unified Desktop Application Window for Secure_MIP Research Workstation.
Assembles the 7 interactive research modules into a unified desktop application:
1. Dataset Explorer & Audit Visualizer
2. DIP Preprocessing & Letterbox Inspector
3. U-Net Segmentation & Refinement Suite
4. Model Performance & Training Curves
5. COMA Optimization & Pareto Frontier Dashboard
6. CN Secure Transfer Console & Attack Simulator
7. Quarantine Inspector & Tamper Heatmap Viewer
"""

from typing import Optional
import tkinter as tk
from tkinter import ttk
import sys

from app.gui.theme import (
    apply_dark_theme, BG_DARK, BG_CARD, BG_CARD_LIGHT,
    FG_LIGHT, FG_MUTED, FG_WHITE, ACCENT_BLUE, ACCENT_CYAN,
    ACCENT_GREEN, ACCENT_RED, FONT_TITLE, FONT_HEADING, FONT_BODY, FONT_SMALL
)
from app.gui.tabs.dataset_tab import DatasetExplorerTab
from app.gui.tabs.dip_tab import DIPInspectorTab
from app.gui.tabs.segmentation_tab import SegmentationSuiteTab
from app.gui.tabs.models_tab import ModelPerformanceTab
from app.gui.tabs.coma_tab import COMAOptimizationTab
from app.gui.tabs.cn_security_tab import CNSecureConsoleTab
from app.gui.tabs.quarantine_tab import QuarantineInspectorTab


class SecureMIPWorkstation(tk.Tk):
    """Unified Research Workstation Desktop Application."""
    def __init__(self, title: str = "Secure_MIP Medical Imaging & Security Workstation", width: int = 1200, height: int = 800):
        super().__init__()
        self.title(title)
        self.geometry(f"{width}x{height}")
        self.minsize(980, 650)

        # Apply dark theme styling
        self.style = apply_dark_theme(self)

        self._build_header()
        self._build_notebook()
        self._build_footer()

    def _build_header(self):
        """Construct top workstation status header."""
        header_frame = tk.Frame(self, bg=BG_CARD, padx=12, pady=8)
        header_frame.pack(fill="x", side="top")

        # Left Branding
        branding = tk.Frame(header_frame, bg=BG_CARD)
        branding.pack(side="left")

        tk.Label(
            branding, text="Secure_MIP", bg=BG_CARD, fg=ACCENT_BLUE,
            font=(FONT_TITLE[0], 15, "bold")
        ).pack(side="left")

        tk.Label(
            branding, text="  |  Research Workstation v1.0", bg=BG_CARD,
            fg=FG_MUTED, font=FONT_BODY
        ).pack(side="left")

        # Right Telemetry Badges
        badges = tk.Frame(header_frame, bg=BG_CARD)
        badges.pack(side="right")

        self._create_badge(badges, "MODEL:", "ResNet50 (COMA Optimized)", ACCENT_CYAN)
        self._create_badge(badges, "OPERATING THRESHOLD:", "tau* = 0.570", ACCENT_GREEN)
        self._create_badge(badges, "PROTOCOL:", "MIP-SEC-v1.0", ACCENT_BLUE)
        self._create_badge(badges, "DEVICE:", "CPU (Multi-Thread)", FG_LIGHT)

    def _create_badge(self, parent, label: str, value: str, color: str):
        """Helper to create header badge."""
        b = tk.Frame(parent, bg=BG_CARD_LIGHT, padx=6, pady=3)
        b.pack(side="left", padx=4)
        tk.Label(b, text=label, bg=BG_CARD_LIGHT, fg=FG_MUTED, font=FONT_SMALL).pack(side="left", padx=(0, 2))
        tk.Label(b, text=value, bg=BG_CARD_LIGHT, fg=color, font=(FONT_SMALL[0], 8, "bold")).pack(side="left")

    def _build_notebook(self):
        """Assemble all 7 modular tabs into ttk.Notebook."""
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=(4, 4))

        # 1. Dataset Explorer
        self.tab_dataset = DatasetExplorerTab(self.notebook, on_select_image=self._on_image_selected_globally)
        self.notebook.add(self.tab_dataset, text="  1. Dataset Explorer  ")

        # 2. DIP Preprocessing Inspector
        self.tab_dip = DIPInspectorTab(self.notebook)
        self.notebook.add(self.tab_dip, text="  2. DIP Preprocessing  ")

        # 3. U-Net Segmentation Suite
        self.tab_seg = SegmentationSuiteTab(self.notebook)
        self.notebook.add(self.tab_seg, text="  3. U-Net Segmentation  ")

        # 4. Model Performance Curves
        self.tab_models = ModelPerformanceTab(self.notebook)
        self.notebook.add(self.tab_models, text="  4. Model Performance  ")

        # 5. COMA Optimization & Pareto Dashboard
        self.tab_coma = COMAOptimizationTab(self.notebook)
        self.notebook.add(self.tab_coma, text="  5. COMA Optimization  ")

        # 6. CN Security Transfer Console
        self.tab_cn = CNSecureConsoleTab(self.notebook)
        self.notebook.add(self.tab_cn, text="  6. CN Security Console  ")

        # 7. Quarantine Inspector & Tamper Heatmap Viewer
        self.tab_quarantine = QuarantineInspectorTab(self.notebook)
        self.notebook.add(self.tab_quarantine, text="  7. Quarantine Vault  ")

    def _build_footer(self):
        """Construct bottom status bar."""
        footer_frame = tk.Frame(self, bg=BG_CARD, padx=10, pady=4)
        footer_frame.pack(fill="x", side="bottom")

        self.lbl_status = tk.Label(
            footer_frame, text="Ready. All 7 research subsystems initialized and operational.",
            bg=BG_CARD, fg=FG_MUTED, font=FONT_SMALL
        )
        self.lbl_status.pack(side="left")

        tk.Label(
            footer_frame, text="Secure_MIP  •  DIP + COMA + CN Integration  •  Kaggle Chest X-Ray",
            bg=BG_CARD, fg=FG_MUTED, font=FONT_SMALL
        ).pack(side="right")

    def _on_image_selected_globally(self, filepath: str):
        """Cross-tab communication: Loading image selected in Tab 1 into Tab 2 & 3."""
        try:
            self.tab_dip.load_image(filepath)
            self.tab_seg.load_image(filepath)
            self.lbl_status.config(text=f"Loaded radiograph: {filepath}")
        except Exception as e:
            self.lbl_status.config(text=f"Image routing error: {e}")

    def select_tab(self, index: int):
        """Programmatically switch active tab by index."""
        if 0 <= index < len(self.notebook.tabs()):
            self.notebook.select(index)
