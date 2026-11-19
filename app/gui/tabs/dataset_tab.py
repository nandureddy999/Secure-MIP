"""
Tab 1: Dataset Explorer & Forensic Audit Visualizer.
Allows exploring the frozen Kaggle dataset manifest (5,824 unique radiographs),
filtering by split/label/subtype, previewing full-resolution radiographs, and
inspecting forensic audit figures.
"""

from typing import Optional, Callable
import tkinter as tk
from tkinter import ttk
from pathlib import Path
import pandas as pd
import cv2

from app.gui.theme import (
    BG_DARK, BG_CARD, BG_CARD_LIGHT, BG_INPUT, FG_LIGHT, FG_MUTED,
    FG_WHITE, ACCENT_BLUE, ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED,
    FONT_HEADING, FONT_BODY, FONT_BODY_BOLD, FONT_SMALL
)
from app.gui.components import ImageCanvas, MetricCard


class DatasetExplorerTab(ttk.Frame):
    """Dataset Explorer and Audit Visualizer."""
    def __init__(
        self,
        parent,
        manifest_path: str = "data/manifests/corrected_dataset_manifest.csv",
        on_select_image: Optional[Callable[[str], None]] = None
    ):
        super().__init__(parent, style="TFrame", padding=10)
        self.manifest_path = Path(manifest_path)
        self.on_select_image_callback = on_select_image
        self.df: Optional[pd.DataFrame] = None
        self.filtered_df: Optional[pd.DataFrame] = None
        self.selected_row: Optional[pd.Series] = None

        self._build_ui()
        self._load_manifest()

    def _build_ui(self):
        """Construct tab layout."""
        # Top KPI Bar
        kpi_frame = tk.Frame(self, bg=BG_DARK)
        kpi_frame.pack(fill="x", side="top", pady=(0, 10))

        self.card_total = MetricCard(kpi_frame, "Audited Radiographs", "5,856", "Raw Ingested", ACCENT_BLUE)
        self.card_total.pack(side="left", padx=(0, 10), fill="x", expand=True)

        self.card_unique = MetricCard(kpi_frame, "Frozen Manifest", "5,824", "Unique Radiographs", ACCENT_GREEN)
        self.card_unique.pack(side="left", padx=(0, 10), fill="x", expand=True)

        self.card_dups = MetricCard(kpi_frame, "Exact Duplicates", "32", "Excluded / Isolated", ACCENT_RED)
        self.card_dups.pack(side="left", padx=(0, 10), fill="x", expand=True)

        self.card_leakage = MetricCard(kpi_frame, "Patient Leakage", "0.0%", "Strict Split Integrity", ACCENT_CYAN)
        self.card_leakage.pack(side="left", fill="x", expand=True)

        # Main Content Panes (Left: Table & Filters, Right: Preview & Telemetry)
        content_paned = ttk.PanedWindow(self, orient="horizontal")
        content_paned.pack(fill="both", expand=True)

        # Left Container: Filter Bar + Table
        left_frame = ttk.Frame(content_paned, style="Card.TFrame", padding=8)
        content_paned.add(left_frame, weight=3)

        # Filters row
        filter_bar = tk.Frame(left_frame, bg=BG_CARD)
        filter_bar.pack(fill="x", side="top", pady=(0, 8))

        tk.Label(filter_bar, text="Split:", bg=BG_CARD, fg=FG_MUTED, font=FONT_SMALL).pack(side="left", padx=(0, 4))
        self.split_var = tk.StringVar(value="ALL")
        self.combo_split = ttk.Combobox(filter_bar, textvariable=self.split_var, values=["ALL", "TRAIN", "VAL", "TEST"], state="readonly", width=8)
        self.combo_split.pack(side="left", padx=(0, 10))
        self.combo_split.bind("<<ComboboxSelected>>", lambda e: self._apply_filters())

        tk.Label(filter_bar, text="Label:", bg=BG_CARD, fg=FG_MUTED, font=FONT_SMALL).pack(side="left", padx=(0, 4))
        self.label_var = tk.StringVar(value="ALL")
        self.combo_label = ttk.Combobox(filter_bar, textvariable=self.label_var, values=["ALL", "NORMAL", "PNEUMONIA"], state="readonly", width=12)
        self.combo_label.pack(side="left", padx=(0, 10))
        self.combo_label.bind("<<ComboboxSelected>>", lambda e: self._apply_filters())

        tk.Label(filter_bar, text="Search ID:", bg=BG_CARD, fg=FG_MUTED, font=FONT_SMALL).pack(side="left", padx=(0, 4))
        self.search_var = tk.StringVar()
        self.entry_search = tk.Entry(filter_bar, textvariable=self.search_var, bg=BG_INPUT, fg=FG_WHITE, insertbackground=FG_WHITE, relief="flat", bd=0, width=12)
        self.entry_search.pack(side="left", padx=(0, 6), ipady=2)
        self.entry_search.bind("<KeyRelease>", lambda e: self._apply_filters())

        self.lbl_count = tk.Label(filter_bar, text="Showing: 0", bg=BG_CARD, fg=ACCENT_BLUE, font=FONT_SMALL)
        self.lbl_count.pack(side="right")

        # Treeview Table
        table_frame = tk.Frame(left_frame, bg=BG_CARD)
        table_frame.pack(fill="both", expand=True)

        cols = ("filename", "split", "label", "subtype", "dimensions", "patient_id")
        self.tree = ttk.Treeview(table_frame, columns=cols, show="headings", selectmode="browse")
        self.tree.heading("filename", text="File Name")
        self.tree.heading("split", text="Split")
        self.tree.heading("label", text="Class")
        self.tree.heading("subtype", text="Subtype")
        self.tree.heading("dimensions", text="Resolution")
        self.tree.heading("patient_id", text="Patient ID")

        self.tree.column("filename", width=180, anchor="w")
        self.tree.column("split", width=70, anchor="center")
        self.tree.column("label", width=90, anchor="center")
        self.tree.column("subtype", width=90, anchor="center")
        self.tree.column("dimensions", width=100, anchor="center")
        self.tree.column("patient_id", width=110, anchor="w")

        tree_scroll_y = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scroll_y.set)
        self.tree.pack(side="left", fill="both", expand=True)
        tree_scroll_y.pack(side="right", fill="y")

        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        # Right Container: Preview Canvas & Metadata Card
        right_frame = ttk.Frame(content_paned, style="Card.TFrame", padding=10)
        content_paned.add(right_frame, weight=2)

        tk.Label(right_frame, text="RADIOGRAPH PREVIEW", bg=BG_CARD, fg=ACCENT_CYAN, font=FONT_HEADING).pack(anchor="w", pady=(0, 6))

        self.canvas_preview = ImageCanvas(right_frame, width=320, height=320, placeholder="Select an image from the manifest")
        self.canvas_preview.pack(fill="both", expand=True, pady=(0, 10))

        # Metadata Card
        self.meta_frame = tk.Frame(right_frame, bg=BG_CARD_LIGHT, padx=8, pady=8)
        self.meta_frame.pack(fill="x", pady=(0, 10))

        self.lbl_meta_name = tk.Label(self.meta_frame, text="File: None Selected", bg=BG_CARD_LIGHT, fg=FG_WHITE, font=FONT_BODY_BOLD, anchor="w")
        self.lbl_meta_name.pack(fill="x")

        self.lbl_meta_dims = tk.Label(self.meta_frame, text="Dimensions: --", bg=BG_CARD_LIGHT, fg=FG_LIGHT, font=FONT_SMALL, anchor="w")
        self.lbl_meta_dims.pack(fill="x")

        self.lbl_meta_aspect = tk.Label(self.meta_frame, text="Aspect Ratio: --", bg=BG_CARD_LIGHT, fg=FG_LIGHT, font=FONT_SMALL, anchor="w")
        self.lbl_meta_aspect.pack(fill="x")

        self.lbl_meta_intensity = tk.Label(self.meta_frame, text="Mean Intensity: --", bg=BG_CARD_LIGHT, fg=FG_LIGHT, font=FONT_SMALL, anchor="w")
        self.lbl_meta_intensity.pack(fill="x")

        # Action Buttons
        btn_bar = tk.Frame(right_frame, bg=BG_CARD)
        btn_bar.pack(fill="x")

        btn_view_audit = ttk.Button(
            btn_bar, text="View Forensic Audit Plots",
            command=self._show_audit_plot
        )
        btn_view_audit.pack(side="left", fill="x", expand=True, padx=(0, 4))

    def _load_manifest(self):
        """Load manifest CSV from disk."""
        if not self.manifest_path.exists():
            return

        try:
            cols = [
                "filename", "filepath", "corrected_split", "corrected_label",
                "pathogen_subtype", "width", "height", "aspect_ratio",
                "mean_intensity", "std_intensity", "patient_id"
            ]
            self.df = pd.read_csv(self.manifest_path, usecols=cols)
            # Update KPI values
            self.card_unique.update_value(f"{len(self.df):,}", "Unique Radiographs")
            self._apply_filters()
        except Exception as e:
            print(f"[DatasetTab] Error loading manifest: {e}")

    def _apply_filters(self):
        """Filter table rows based on selection."""
        if self.df is None:
            return

        split = self.split_var.get()
        label = self.label_var.get()
        search_txt = self.search_var.get().strip().lower()

        filtered = self.df.copy()
        if split != "ALL":
            filtered = filtered[filtered["corrected_split"] == split]
        if label != "ALL":
            filtered = filtered[filtered["corrected_label"] == label]
        if search_txt:
            filtered = filtered[
                filtered["patient_id"].astype(str).str.lower().str.contains(search_txt) |
                filtered["filename"].str.lower().str.contains(search_txt)
            ]

        self.filtered_df = filtered
        self.lbl_count.config(text=f"Showing: {len(filtered):,} / {len(self.df):,}")

        # Populate treeview (limit to first 100 rows for UI responsiveness)
        self.tree.delete(*self.tree.get_children())
        for idx, row in filtered.head(100).iterrows():
            dims = f"{int(row.get('width', 0))}x{int(row.get('height', 0))}"
            subtype = str(row.get("pathogen_subtype", "N/A"))
            self.tree.insert(
                "", "end", iid=str(idx),
                values=(
                    row.get("filename", ""),
                    row.get("corrected_split", ""),
                    row.get("corrected_label", ""),
                    subtype,
                    dims,
                    row.get("patient_id", "")
                )
            )

    def _on_tree_select(self, event):
        """Handle treeview row selection."""
        selected = self.tree.selection()
        if not selected or self.filtered_df is None:
            return

        idx = int(selected[0])
        row = self.filtered_df.loc[idx]
        self.selected_row = row

        filepath = row.get("filepath", "")
        if filepath and Path(filepath).exists():
            self.canvas_preview.set_image(filepath)
            self.lbl_meta_name.config(text=f"File: {row.get('filename')}")
            self.lbl_meta_dims.config(text=f"Resolution: {row.get('width')} x {row.get('height')} px")
            self.lbl_meta_aspect.config(text=f"Aspect Ratio: {row.get('aspect_ratio', 0.0):.3f}")
            self.lbl_meta_intensity.config(text=f"Intensity: {row.get('mean_intensity', 0.0):.1f} ± {row.get('std_intensity', 0.0):.1f}")

            if self.on_select_image_callback:
                self.on_select_image_callback(filepath)

    def _show_audit_plot(self):
        """Display generated dataset audit visualization figure in a pop-up window."""
        plot_path = Path("outputs/dataset_audit/split_stratification.png")
        if not plot_path.exists():
            plot_path = Path("outputs/dataset_audit/representative_samples.png")

        if plot_path.exists():
            win = tk.Toplevel(self)
            win.title("Forensic Dataset Audit Visualizer")
            win.geometry("900x600")
            win.configure(bg=BG_DARK)
            canvas = ImageCanvas(win, width=880, height=580)
            canvas.pack(fill="both", expand=True, padx=10, pady=10)
            canvas.set_image(str(plot_path))
