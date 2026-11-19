"""
Tab 3: U-Net Segmentation & Morphological Refinement Suite.
Interactive workstation for:
- Dual-channel U-Net lung field segmentation.
- M0 (Raw Threshold), M1 (Component Filtering + Hole Filling), M2 (Closing) refinement.
- Hemithorax separation (Right vs Left lung telemetry).
- Anatomical opacity-loss and boundary retraction analysis.
"""

from typing import Optional
import tkinter as tk
from tkinter import ttk, filedialog
from pathlib import Path
import time
import cv2
import numpy as np

from app.gui.theme import (
    BG_DARK, BG_CARD, BG_CARD_LIGHT, BG_INPUT, FG_LIGHT, FG_MUTED,
    FG_WHITE, ACCENT_BLUE, ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED,
    ACCENT_YELLOW, FONT_HEADING, FONT_BODY, FONT_BODY_BOLD, FONT_SMALL
)
from app.gui.components import ImageCanvas, MetricCard
from src.dip.segmentation.model import LungSegmenter
from src.dip.segmentation.refinement import (
    refine_mask_pipeline,
    create_masked_image
)


class SegmentationSuiteTab(ttk.Frame):
    """Interactive U-Net Segmentation & Refinement Suite."""
    def __init__(self, parent, default_image_path: Optional[str] = None):
        super().__init__(parent, style="TFrame", padding=10)
        self.current_image_path = default_image_path
        self.raw_image: Optional[np.ndarray] = None
        self.segmenter: Optional[LungSegmenter] = None
        self.cached_prob_map: Optional[np.ndarray] = None

        self._build_ui()
        if self.current_image_path and Path(self.current_image_path).exists():
            self.load_image(self.current_image_path, auto_segment=False)
        else:
            self._load_fallback_sample(auto_segment=False)

    def _build_ui(self):
        """Construct Segmentation Tab layout."""
        # Top Controls Bar
        ctrl_bar = tk.Frame(self, bg=BG_CARD, padx=8, pady=8)
        ctrl_bar.pack(fill="x", side="top", pady=(0, 10))

        btn_browse = ttk.Button(ctrl_bar, text="Open Radiograph...", command=self._browse_image)
        btn_browse.pack(side="left", padx=(0, 10))

        tk.Label(ctrl_bar, text="Refinement Stage:", bg=BG_CARD, fg=FG_MUTED, font=FONT_SMALL).pack(side="left", padx=(0, 4))
        self.stage_var = tk.StringVar(value="M2 (Closed)")
        self.combo_stage = ttk.Combobox(
            ctrl_bar, textvariable=self.stage_var,
            values=["M0 (Raw)", "M1 (Filtered)", "M2 (Closed)"],
            state="readonly", width=13
        )
        self.combo_stage.pack(side="left", padx=(0, 10))
        self.combo_stage.bind("<<ComboboxSelected>>", lambda e: self.update_refinement())

        tk.Label(ctrl_bar, text="Threshold:", bg=BG_CARD, fg=FG_MUTED, font=FONT_SMALL).pack(side="left")
        self.thresh_scale = tk.Scale(
            ctrl_bar, from_=0.2, to=0.8, resolution=0.05, orient="horizontal",
            bg=BG_CARD, fg=FG_LIGHT, highlightthickness=0, bd=0, length=70,
            command=lambda v: self.update_refinement()
        )
        self.thresh_scale.set(0.50)
        self.thresh_scale.pack(side="left", padx=(2, 10))

        tk.Label(ctrl_bar, text="Closing Radius:", bg=BG_CARD, fg=FG_MUTED, font=FONT_SMALL).pack(side="left")
        self.radius_scale = tk.Scale(
            ctrl_bar, from_=1, to=15, resolution=1, orient="horizontal",
            bg=BG_CARD, fg=FG_LIGHT, highlightthickness=0, bd=0, length=60,
            command=lambda v: self.update_refinement()
        )
        self.radius_scale.set(5)
        self.radius_scale.pack(side="left", padx=(2, 10))

        btn_reseg = ttk.Button(ctrl_bar, text="Run Segmentation", command=self.run_segmentation)
        btn_reseg.pack(side="left", padx=(6, 10))

        btn_view_report = ttk.Button(ctrl_bar, text="Boundary Retraction Study", command=self._show_retraction_plot)
        btn_view_report.pack(side="right")

        # Telemetry KPI Bar
        kpi_frame = tk.Frame(self, bg=BG_DARK)
        kpi_frame.pack(fill="x", side="top", pady=(0, 10))

        self.card_area = MetricCard(kpi_frame, "Total Lung Area", "-- px", "Field Density", ACCENT_CYAN)
        self.card_area.pack(side="left", padx=(0, 10), fill="x", expand=True)

        self.card_coverage = MetricCard(kpi_frame, "Thoracic Coverage", "-- %", "Ratio", ACCENT_GREEN)
        self.card_coverage.pack(side="left", padx=(0, 10), fill="x", expand=True)

        self.card_hemithorax = MetricCard(kpi_frame, "Hemithorax Ratio", "--", "Right / Left", ACCENT_YELLOW)
        self.card_hemithorax.pack(side="left", padx=(0, 10), fill="x", expand=True)

        self.card_status = MetricCard(kpi_frame, "Segmentation Quality", "Valid", "2 Components", ACCENT_BLUE)
        self.card_status.pack(side="left", fill="x", expand=True)

        # 3-Panel Visual Display (Original, Mask Heatmap, Contour Overlay)
        display_paned = ttk.PanedWindow(self, orient="horizontal")
        display_paned.pack(fill="both", expand=True)

        # Panel 1: Original
        p1 = ttk.Frame(display_paned, style="Card.TFrame", padding=8)
        display_paned.add(p1, weight=1)
        tk.Label(p1, text="1. INPUT RADIOGRAPH", bg=BG_CARD, fg=FG_WHITE, font=FONT_HEADING).pack(anchor="w", pady=(0, 4))
        self.canvas_input = ImageCanvas(p1)
        self.canvas_input.pack(fill="both", expand=True)

        # Panel 2: Mask / Probability
        p2 = ttk.Frame(display_paned, style="Card.TFrame", padding=8)
        display_paned.add(p2, weight=1)
        self.lbl_mask_title = tk.Label(p2, text="2. REFINED MASK", bg=BG_CARD, fg=ACCENT_CYAN, font=FONT_HEADING)
        self.lbl_mask_title.pack(anchor="w", pady=(0, 4))
        self.canvas_mask = ImageCanvas(p2)
        self.canvas_mask.pack(fill="both", expand=True)

        # Panel 3: Contour Overlay
        p3 = ttk.Frame(display_paned, style="Card.TFrame", padding=8)
        display_paned.add(p3, weight=1)
        tk.Label(p3, text="3. ANATOMICAL OVERLAY", bg=BG_CARD, fg=ACCENT_GREEN, font=FONT_HEADING).pack(anchor="w", pady=(0, 4))
        self.canvas_overlay = ImageCanvas(p3)
        self.canvas_overlay.pack(fill="both", expand=True)

    def load_image(self, file_path: str, auto_segment: bool = False):
        """Load radiograph from disk."""
        p = Path(file_path)
        if not p.exists():
            return

        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return

        if img.shape != (512, 512):
            img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)

        self.current_image_path = str(p)
        self.raw_image = img
        self.canvas_input.set_image(img)
        if auto_segment:
            self.run_segmentation()

    def run_segmentation(self):
        """Execute U-Net neural inference pass on the active image with lazy model loading."""
        if self.raw_image is None:
            return

        if self.segmenter is None:
            self.segmenter = LungSegmenter(device="cpu", target_size=(256, 256))

        t0 = time.perf_counter()
        preds = self.segmenter.predict(self.raw_image)
        self.cached_prob_map = preds["raw_combined"]
        self.update_refinement()

    def update_refinement(self):
        """Update morphological mask post-processing with slider values."""
        if self.cached_prob_map is None or self.raw_image is None:
            return

        stage_str = self.stage_var.get()
        variant = "m0" if "M0" in stage_str else ("m1" if "M1" in stage_str else "m2")
        thresh = float(self.thresh_scale.get())
        radius = int(self.radius_scale.get())

        ref = refine_mask_pipeline(
            self.cached_prob_map,
            variant=variant,
            threshold=thresh,
            closing_radius=radius
        )
        active_mask = ref["combined_mask"]

        # Display refined mask
        self.canvas_mask.set_image(active_mask)
        self.lbl_mask_title.config(text=f"2. {stage_str.upper()} MASK")

        # Create cyan contour overlay
        overlay_rgb = cv2.cvtColor(self.raw_image, cv2.COLOR_GRAY2RGB)
        contours, _ = cv2.findContours(active_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay_rgb, contours, -1, (0, 255, 200), 2)
        self.canvas_overlay.set_image(overlay_rgb)

        # Update Telemetry KPI Cards
        area_px = int(np.sum(active_mask > 0))
        total_px = float(active_mask.size)
        cov_pct = (area_px / total_px) * 100.0

        r_area = float(np.sum(ref["right_lung"] > 0) + 1e-5)
        l_area = float(np.sum(ref["left_lung"] > 0) + 1e-5)
        ratio = r_area / l_area

        self.card_area.update_value(f"{area_px:,} px", "Segmented Lung Area")
        self.card_coverage.update_value(f"{cov_pct:.1f}%", "Thoracic Ratio")
        self.card_hemithorax.update_value(f"{ratio:.2f}", "Right/Left Area Balance")

        if len(contours) == 2:
            self.card_status.update_value("Optimal", "Dual Hemithorax Intact", ACCENT_GREEN)
        elif len(contours) > 2:
            self.card_status.update_value("Fragmented", f"{len(contours)} Components", ACCENT_YELLOW)
        else:
            self.card_status.update_value("Consolidation", "Severe Retraction", ACCENT_RED)

    def _browse_image(self):
        """Open native file dialog to choose radiograph."""
        f = filedialog.askopenfilename(
            title="Select Chest Radiograph for U-Net",
            filetypes=[("Image Files", "*.jpeg;*.jpg;*.png;*.bmp")]
        )
        if f:
            self.load_image(f)

    def _load_fallback_sample(self, auto_segment: bool = False):
        """Load test image fallback."""
        sample_path = Path("data/raw/chest_xray/test/PNEUMONIA/person100_bacteria_475.jpeg")
        if sample_path.exists():
            self.load_image(str(sample_path), auto_segment=auto_segment)

    def _show_retraction_plot(self):
        """Display opacity boundary retraction evaluation figure in pop-up."""
        p = Path("outputs/segmentation/opacity_loss_evaluation.png")
        if not p.exists():
            p = Path("outputs/segmentation/m0_m1_m2_refinement_stages.png")

        if p.exists():
            win = tk.Toplevel(self)
            win.title("U-Net Lung Segmentation Boundary Retraction Study")
            win.geometry("920x620")
            win.configure(bg=BG_DARK)
            canvas = ImageCanvas(win, width=900, height=600)
            canvas.pack(fill="both", expand=True, padx=10, pady=10)
            canvas.set_image(str(p))
