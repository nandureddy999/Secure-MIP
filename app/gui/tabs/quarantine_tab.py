"""
Tab 7: Forensic Quarantine Inspector & Spatial Tamper Heatmap Viewer.
Allows inspecting isolated malicious transmissions in data/quarantine/:
- Browsing all forensic security incidents.
- Viewing intercepted tampered radiographs.
- High-resolution spatial 8x8 LSB-HMAC tamper localization heatmaps.
- Raw binary wire frame hexadecimal inspection.
- Complete forensic metadata JSON provenance.
"""

from typing import Optional
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
import json
import datetime
import cv2
import numpy as np

from app.gui.theme import (
    BG_DARK, BG_CARD, BG_CARD_LIGHT, BG_INPUT, FG_LIGHT, FG_MUTED,
    FG_WHITE, ACCENT_BLUE, ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED,
    ACCENT_YELLOW, ACCENT_PURPLE, FONT_HEADING, FONT_BODY, FONT_BODY_BOLD, FONT_SMALL, FONT_MONO
)
from app.gui.components import ImageCanvas, MetricCard


class QuarantineInspectorTab(ttk.Frame):
    """Forensic Quarantine Inspector and Tamper Heatmap Viewer."""
    def __init__(self, parent, quarantine_dir: str = "data/quarantine"):
        super().__init__(parent, style="TFrame", padding=10)
        self.quarantine_dir = Path(quarantine_dir)
        self.selected_incident_dir: Optional[Path] = None

        self._build_ui()
        self.refresh_incidents()

    def _build_ui(self):
        """Construct Quarantine Tab layout."""
        # Top KPI Cards
        kpi_frame = tk.Frame(self, bg=BG_DARK)
        kpi_frame.pack(fill="x", side="top", pady=(0, 10))

        self.card_total = MetricCard(kpi_frame, "Quarantined Incidents", "0", "Isolated Evidence", ACCENT_RED)
        self.card_total.pack(side="left", padx=(0, 10), fill="x", expand=True)

        self.card_top_attack = MetricCard(kpi_frame, "Primary Threat Vector", "--", "Attack Type", ACCENT_YELLOW)
        self.card_top_attack.pack(side="left", padx=(0, 10), fill="x", expand=True)

        self.card_vault = MetricCard(kpi_frame, "Forensic Vault Status", "SECURE", "data/quarantine/", ACCENT_GREEN)
        self.card_vault.pack(side="left", padx=(0, 10), fill="x", expand=True)

        self.card_log_count = MetricCard(kpi_frame, "Audit Log Records", "--", "logs/security_audit.log", ACCENT_CYAN)
        self.card_log_count.pack(side="left", fill="x", expand=True)

        # Main Panes (Left: Incidents Treeview, Right: Evidence Viewers)
        main_paned = ttk.PanedWindow(self, orient="horizontal")
        main_paned.pack(fill="both", expand=True)

        # Left Container: Incidents List
        left_frame = ttk.Frame(main_paned, style="Card.TFrame", padding=8)
        main_paned.add(left_frame, weight=2)

        header_row = tk.Frame(left_frame, bg=BG_CARD)
        header_row.pack(fill="x", side="top", pady=(0, 6))

        tk.Label(header_row, text="ISOLATED INCIDENTS", bg=BG_CARD, fg=ACCENT_RED, font=FONT_HEADING).pack(side="left")
        btn_refresh = ttk.Button(header_row, text="Refresh Vault", command=self.refresh_incidents)
        btn_refresh.pack(side="right")

        # Incidents Table
        table_frame = tk.Frame(left_frame, bg=BG_CARD)
        table_frame.pack(fill="both", expand=True)

        cols = ("incident_id", "category", "time")
        self.tree = ttk.Treeview(table_frame, columns=cols, show="headings", selectmode="browse")
        self.tree.heading("incident_id", text="Incident ID")
        self.tree.heading("category", text="Attack Category")
        self.tree.heading("time", text="Timestamp")

        self.tree.column("incident_id", width=180, anchor="w")
        self.tree.column("category", width=120, anchor="center")
        self.tree.column("time", width=110, anchor="center")

        scroll_y = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll_y.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll_y.pack(side="right", fill="y")

        self.tree.bind("<<TreeviewSelect>>", self._on_select_incident)

        # Right Container: Multi-part Evidence Inspector
        right_frame = ttk.Frame(main_paned, style="Card.TFrame", padding=10)
        main_paned.add(right_frame, weight=3)

        tk.Label(right_frame, text="FORENSIC EVIDENCE INSPECTOR", bg=BG_CARD, fg=ACCENT_CYAN, font=FONT_HEADING).pack(anchor="w", pady=(0, 6))

        # Visual Split: Image / Tamper Heatmap
        vis_paned = ttk.PanedWindow(right_frame, orient="horizontal")
        vis_paned.pack(fill="both", expand=True, pady=(0, 8))

        c1 = ttk.Frame(vis_paned, style="CardLight.TFrame", padding=4)
        vis_paned.add(c1, weight=1)
        tk.Label(c1, text="Quarantined Radiograph", bg=BG_CARD_LIGHT, fg=FG_LIGHT, font=FONT_SMALL).pack(anchor="w")
        self.canvas_img = ImageCanvas(c1, placeholder="No incident selected")
        self.canvas_img.pack(fill="both", expand=True)

        c2 = ttk.Frame(vis_paned, style="CardLight.TFrame", padding=4)
        vis_paned.add(c2, weight=1)
        tk.Label(c2, text="Spatial LSB-HMAC Tamper Heatmap", bg=BG_CARD_LIGHT, fg=ACCENT_RED, font=FONT_SMALL).pack(anchor="w")
        self.canvas_heatmap = ImageCanvas(c2, placeholder="Tamper heatmap")
        self.canvas_heatmap.pack(fill="both", expand=True)

        # Bottom Inspector: Forensic JSON Metadata + Hex Dump
        bottom_notebook = ttk.Notebook(right_frame)
        bottom_notebook.pack(fill="both", expand=True, pady=(4, 0))

        # Tab 1: JSON Metadata
        tab_json = ttk.Frame(bottom_notebook, style="Card.TFrame", padding=4)
        bottom_notebook.add(tab_json, text="Forensic Metadata (JSON)")

        self.text_json = tk.Text(tab_json, height=6, bg=BG_DARK, fg=FG_LIGHT, font=FONT_MONO, relief="flat", bd=0)
        self.text_json.pack(fill="both", expand=True)

        # Tab 2: Hex Wire Dump
        tab_hex = ttk.Frame(bottom_notebook, style="Card.TFrame", padding=4)
        bottom_notebook.add(tab_hex, text="Raw Binary Framing Hex Dump")

        self.text_hex = tk.Text(tab_hex, height=6, bg=BG_DARK, fg=ACCENT_CYAN, font=FONT_MONO, relief="flat", bd=0)
        self.text_hex.pack(fill="both", expand=True)

    def refresh_incidents(self):
        """Scan data/quarantine for incident folders and populate treeview."""
        self.tree.delete(*self.tree.get_children())
        if not self.quarantine_dir.exists():
            return

        incident_dirs = [d for d in self.quarantine_dir.iterdir() if d.is_dir() and d.name.startswith("SEC_INCIDENT_")]
        incident_dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)

        cat_counts = {}
        for d in incident_dirs:
            meta_path = d / "incident_evidence.json"
            cat = "unknown"
            t_str = datetime.datetime.fromtimestamp(d.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            if meta_path.exists():
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    cat = meta.get("attack_category", "anomaly")
                except Exception:
                    pass

            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            self.tree.insert("", "end", iid=str(d), values=(d.name, cat, t_str))

        # Update KPI values
        total_count = len(incident_dirs)
        self.card_total.update_value(f"{total_count:,}", "Vault Isolated")
        top_cat = max(cat_counts.items(), key=lambda x: x[1])[0] if cat_counts else "None"
        self.card_top_attack.update_value(top_cat.upper(), f"{cat_counts.get(top_cat, 0)} Incidents")

        # Check audit log line count
        log_path = Path("logs/security_audit.log")
        if log_path.exists():
            try:
                with open(log_path, "r", encoding="utf-8") as f:
                    lines = len(f.readlines())
                self.card_log_count.update_value(f"{lines:,} Events", "Append-Only Log")
            except Exception:
                pass

        # Select first item if available
        children = self.tree.get_children()
        if children:
            self.tree.selection_set(children[0])
            self._on_select_incident(None)

    def _on_select_incident(self, event):
        """Handle selection of an incident row in treeview."""
        sel = self.tree.selection()
        if not sel:
            return

        incident_dir = Path(sel[0])
        self.selected_incident_dir = incident_dir

        # 1. Load image and heatmap
        img_path = incident_dir / "tampered_image.png"
        heatmap_path = incident_dir / "tamper_heatmap.png"

        if img_path.exists():
            self.canvas_img.set_image(str(img_path))
        else:
            self.canvas_img.clear()

        if heatmap_path.exists():
            self.canvas_heatmap.set_image(str(heatmap_path))
        else:
            self.canvas_heatmap.clear()

        # 2. Load JSON Metadata
        json_path = incident_dir / "incident_evidence.json"
        self.text_json.delete("1.0", "end")
        if json_path.exists():
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.text_json.insert("end", json.dumps(data, indent=2))
            except Exception as e:
                self.text_json.insert("end", f"Error loading JSON: {e}")

        # 3. Load Hex Dump from raw_frame.bin
        bin_path = incident_dir / "raw_frame.bin"
        self.text_hex.delete("1.0", "end")
        if bin_path.exists():
            try:
                with open(bin_path, "rb") as f:
                    chunk = f.read(256)
                hex_lines = []
                for i in range(0, len(chunk), 16):
                    row = chunk[i:i+16]
                    hex_str = " ".join(f"{b:02X}" for b in row)
                    ascii_str = "".join(chr(b) if 32 <= b <= 126 else "." for b in row)
                    hex_lines.append(f"{i:04X}  {hex_str:<48}  |{ascii_str}|")
                self.text_hex.insert("end", "\n".join(hex_lines))
            except Exception as e:
                self.text_hex.insert("end", f"Error reading raw frame: {e}")
