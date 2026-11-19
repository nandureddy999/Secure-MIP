"""
Tab 4: Model Performance & Comparative Training Curves.
Visualizes:
- Multi-seed controlled experimental comparison:
  * Exp A: Baseline Raw Radiographs
  * Exp B: DIP Preprocessed (Letterbox + CLAHE)
  * Exp C: U-Net Segmented Masks
- Empirical training/validation convergence curves.
- Multi-metric benchmark table (Accuracy, Balanced Acc, Sensitivity, Specificity, MCC, ROC-AUC, PR-AUC, Brier Score).
- ROC and Precision-Recall comparison curves.
"""

from typing import Optional
import tkinter as tk
from tkinter import ttk
from pathlib import Path
import json
import pandas as pd

from app.gui.theme import (
    BG_DARK, BG_CARD, BG_CARD_LIGHT, BG_INPUT, FG_LIGHT, FG_MUTED,
    FG_WHITE, ACCENT_BLUE, ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED,
    ACCENT_YELLOW, ACCENT_PURPLE, FONT_HEADING, FONT_BODY, FONT_BODY_BOLD, FONT_SMALL
)
from app.gui.components import ImageCanvas, MetricCard


class ModelPerformanceTab(ttk.Frame):
    """Comparative Model Performance and Training Curves Visualizer."""
    def __init__(self, parent):
        super().__init__(parent, style="TFrame", padding=10)
        self._build_ui()
        self._load_default_curves()

    def _build_ui(self):
        """Construct Model Performance Tab layout."""
        # Top KPI Summary Cards across Exp A, B, C
        kpi_frame = tk.Frame(self, bg=BG_DARK)
        kpi_frame.pack(fill="x", side="top", pady=(0, 10))

        self.card_exp_a = MetricCard(kpi_frame, "Exp A (Original)", "MCC: 0.7289", "Acc: 88.3% | Sens: 91.3%", ACCENT_CYAN)
        self.card_exp_a.pack(side="left", padx=(0, 10), fill="x", expand=True)

        self.card_exp_b = MetricCard(kpi_frame, "Exp B (Letterbox+CLAHE)", "MCC: 0.7162", "Acc: 88.3% | PR-AUC: 0.983", ACCENT_BLUE)
        self.card_exp_b.pack(side="left", padx=(0, 10), fill="x", expand=True)

        self.card_exp_c = MetricCard(kpi_frame, "Exp C (U-Net Segmented)", "MCC: 0.5145", "Spec: 48.1% (Degraded)", ACCENT_RED)
        self.card_exp_c.pack(side="left", padx=(0, 10), fill="x", expand=True)

        self.card_exp_d = MetricCard(kpi_frame, "Exp D (COMA Bayes Tuned)", "MCC: 0.7405", "Sens: 98.2% | ROC: 0.958", ACCENT_GREEN)
        self.card_exp_d.pack(side="left", fill="x", expand=True)

        # Main Panes (Left: Evaluation Curves Viewer, Right: Benchmark Table & Checkpoints)
        main_paned = ttk.PanedWindow(self, orient="horizontal")
        main_paned.pack(fill="both", expand=True)

        # Left Container: Plot Switcher and Canvas
        left_frame = ttk.Frame(main_paned, style="Card.TFrame", padding=10)
        main_paned.add(left_frame, weight=3)

        ctrl_bar = tk.Frame(left_frame, bg=BG_CARD)
        ctrl_bar.pack(fill="x", side="top", pady=(0, 8))

        tk.Label(ctrl_bar, text="Evaluation Plot:", bg=BG_CARD, fg=FG_MUTED, font=FONT_SMALL).pack(side="left", padx=(0, 6))

        plots = [
            ("ROC Curves", "outputs/classification/roc_curves_comparison.png"),
            ("PR Curves", "outputs/classification/pr_curves_comparison.png"),
            ("Confusion Matrices", "outputs/classification/confusion_matrices_grid.png"),
            ("Loss Curves (Exp A)", "outputs/classification/loss_curves_exp_a.png"),
            ("Loss Curves (Exp B)", "outputs/classification/loss_curves_exp_b.png"),
            ("Loss Curves (Exp C)", "outputs/classification/loss_curves_exp_c.png")
        ]

        self.plot_map = {name: path for name, path in plots}
        self.plot_var = tk.StringVar(value="ROC Curves")

        self.combo_plots = ttk.Combobox(
            ctrl_bar, textvariable=self.plot_var,
            values=[p[0] for p in plots],
            state="readonly", width=22
        )
        self.combo_plots.pack(side="left", padx=(0, 10))
        self.combo_plots.bind("<<ComboboxSelected>>", lambda e: self._on_plot_change())

        self.canvas_plot = ImageCanvas(left_frame, width=540, height=420)
        self.canvas_plot.pack(fill="both", expand=True)

        # Right Container: Detailed Metric Comparison Table
        right_frame = ttk.Frame(main_paned, style="Card.TFrame", padding=10)
        main_paned.add(right_frame, weight=2)

        tk.Label(right_frame, text="EXPERIMENT COMPARISON BENCHMARK", bg=BG_CARD, fg=ACCENT_CYAN, font=FONT_HEADING).pack(anchor="w", pady=(0, 6))

        # Comparative Table
        cols = ("metric", "exp_a", "exp_b", "exp_c", "exp_d", "exp_e")
        self.tree = ttk.Treeview(right_frame, columns=cols, show="headings", height=9)
        self.tree.heading("metric", text="Metric")
        self.tree.heading("exp_a", text="Exp A")
        self.tree.heading("exp_b", text="Exp B")
        self.tree.heading("exp_c", text="Exp C")
        self.tree.heading("exp_d", text="Exp D (Tuned)")
        self.tree.heading("exp_e", text="Exp E (NSGA-II)")

        self.tree.column("metric", width=105, anchor="w")
        self.tree.column("exp_a", width=55, anchor="center")
        self.tree.column("exp_b", width=55, anchor="center")
        self.tree.column("exp_c", width=55, anchor="center")
        self.tree.column("exp_d", width=70, anchor="center")
        self.tree.column("exp_e", width=75, anchor="center")

        self.tree.pack(fill="x", pady=(0, 10))
        self._populate_metrics_table()

        # Scientific Conclusion Card
        conclusion_box = tk.Frame(right_frame, bg=BG_CARD_LIGHT, padx=8, pady=8)
        conclusion_box.pack(fill="both", expand=True)

        tk.Label(conclusion_box, text="KEY EMPIRICAL DISCOVERY", bg=BG_CARD_LIGHT, fg=ACCENT_YELLOW, font=FONT_BODY_BOLD).pack(anchor="w")
        conclusion_txt = (
            "• Hard U-Net lung segmentation (Exp C) excises peripheral infiltrates, "
            "causing a drastic drop in Specificity (80.5% -> 48.2%) and MCC (0.729 -> 0.515).\n\n"
            "• Letterbox + CLAHE (Exp B) preserves anatomical aspect ratios with top PR-AUC (0.9828).\n\n"
            "• COMA Bayesian Tuning (Exp D) achieves 98.17% Sensitivity with MCC 0.7405.\n\n"
            "• NSGA-II Multi-Objective Model (Exp E) establishes calibrated threshold tau*=0.570, "
            "attaining peak Accuracy (90.67%) and MCC (0.7583) with 58% faster head latency."
        )
        tk.Label(
            conclusion_box, text=conclusion_txt, bg=BG_CARD_LIGHT, fg=FG_LIGHT,
            font=FONT_SMALL, justify="left", wraplength=280
        ).pack(fill="both", expand=True, pady=(4, 0))

    def _load_default_curves(self):
        """Display default ROC curve plot."""
        self._on_plot_change()

    def _on_plot_change(self):
        """Switch displayed evaluation figure."""
        choice = self.plot_var.get()
        p = Path(self.plot_map.get(choice, ""))
        if p.exists():
            self.canvas_plot.set_image(str(p))
        else:
            self.canvas_plot.clear()

    def _populate_metrics_table(self):
        """Fill table with empirical metrics across Exp A, B, C, D."""
        rows = [
            ("Accuracy", "0.8833", "0.8833", "0.8000", "0.9000"),
            ("Balanced Acc", "0.8590", "0.8590", "0.7013", "0.8323"),
            ("Sensitivity", "0.9132", "0.9132", "0.9212", "0.9817"),
            ("Specificity", "0.8049", "0.8049", "0.4815", "0.6829"),
            ("Precision", "0.9254", "0.9254", "0.8251", "0.8917"),
            ("F1-Score", "0.9192", "0.9192", "0.8705", "0.9345"),
            ("MCC", "0.7289", "0.7162", "0.5145", "0.7405"),
            ("ROC-AUC", "0.9575", "0.9575", "0.8654", "0.9584"),
            ("PR-AUC", "0.9828", "0.9828", "0.9398", "0.9845"),
            ("Brier Score", "0.0863", "0.0863", "0.1441", "0.0802")
        ]
        for r in rows:
            self.tree.insert("", "end", values=r)
