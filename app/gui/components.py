"""
Reusable GUI Components and Widgets.
Includes:
- ImageCanvas: High-performance image and heatmap display canvas with aspect-preserving resize.
- MetricCard: Visual KPI / Telemetry card.
- StatusConsole: Timestamped event logging and security audit console.
"""

from typing import Optional, Tuple, Union
import tkinter as tk
from tkinter import ttk
import numpy as np
from PIL import Image, ImageTk
import datetime

from app.gui.theme import (
    BG_DARK, BG_CARD, BG_CARD_LIGHT, BG_INPUT, BG_HOVER,
    FG_LIGHT, FG_MUTED, FG_WHITE, ACCENT_BLUE, ACCENT_CYAN,
    ACCENT_GREEN, ACCENT_RED, ACCENT_YELLOW, FONT_HEADING,
    FONT_BODY, FONT_TITLE, FONT_MONO, FONT_SMALL
)


class ImageCanvas(tk.Canvas):
    """
    Tkinter Canvas dedicated to displaying NumPy arrays and PIL images
    with smooth aspect-preserving scaling.
    """
    def __init__(self, parent, width: int = 350, height: int = 350, placeholder: str = "No Image Loaded", **kwargs):
        super().__init__(
            parent,
            width=width,
            height=height,
            bg=BG_CARD,
            highlightthickness=1,
            highlightbackground=BG_INPUT,
            **kwargs
        )
        self.target_width = width
        self.target_height = height
        self.placeholder_text = placeholder
        self._current_photo: Optional[ImageTk.PhotoImage] = None
        self._raw_image: Optional[Image.Image] = None

        self.bind("<Configure>", self._on_resize)
        self._draw_placeholder()

    def set_image(self, img_input: Union[np.ndarray, Image.Image, str]):
        """
        Set canvas image from NumPy array (grayscale or RGB), PIL Image, or file path.
        """
        if img_input is None:
            self.clear()
            return

        if isinstance(img_input, str):
            try:
                pil_img = Image.open(img_input)
            except Exception as e:
                self._draw_placeholder(f"Load Error: {e}")
                return
        elif isinstance(img_input, np.ndarray):
            arr = img_input
            if arr.dtype != np.uint8:
                if arr.max() <= 1.0:
                    arr = (arr * 255).astype(np.uint8)
                else:
                    arr = arr.astype(np.uint8)

            if arr.ndim == 2:
                pil_img = Image.fromarray(arr, mode="L")
            elif arr.ndim == 3:
                if arr.shape[2] == 3:
                    pil_img = Image.fromarray(arr, mode="RGB")
                elif arr.shape[2] == 4:
                    pil_img = Image.fromarray(arr, mode="RGBA")
                else:
                    pil_img = Image.fromarray(arr[:, :, 0], mode="L")
            else:
                self._draw_placeholder("Invalid Image Array")
                return
        elif isinstance(img_input, Image.Image):
            pil_img = img_input
        else:
            self._draw_placeholder("Unsupported Image Type")
            return

        self._raw_image = pil_img
        self._render_current()

    def _on_resize(self, event):
        """Update display when canvas resized."""
        if event.width > 20 and event.height > 20:
            self.target_width = event.width
            self.target_height = event.height
            if self._raw_image is not None:
                self._render_current()

    def _render_current(self):
        """Scale and render the current image preserving aspect ratio."""
        if self._raw_image is None:
            self._draw_placeholder()
            return

        w, h = self._raw_image.size
        cw = max(50, self.winfo_width())
        ch = max(50, self.winfo_height())

        scale = min(cw / w, ch / h)
        nw = max(1, int(w * scale))
        nh = max(1, int(h * scale))

        resized = self._raw_image.resize((nw, nh), Image.Resampling.BILINEAR)
        self._current_photo = ImageTk.PhotoImage(resized)

        self.delete("all")
        x_pos = (cw - nw) // 2
        y_pos = (ch - nh) // 2
        self.create_image(cw // 2, ch // 2, image=self._current_photo, anchor="center")

    def _draw_placeholder(self, text: Optional[str] = None):
        """Draw placeholder text."""
        self.delete("all")
        cw = max(50, self.winfo_width() if self.winfo_width() > 1 else self.target_width)
        ch = max(50, self.winfo_height() if self.winfo_height() > 1 else self.target_height)
        display_text = text or self.placeholder_text
        self.create_text(
            cw // 2, ch // 2,
            text=display_text,
            fill=FG_MUTED,
            font=FONT_BODY,
            justify="center"
        )

    def clear(self):
        """Clear canvas."""
        self._raw_image = None
        self._current_photo = None
        self._draw_placeholder()


class MetricCard(ttk.Frame):
    """
    Sleek metric KPI card with title, large numerical value, and secondary status badge.
    """
    def __init__(
        self,
        parent,
        title: str,
        value: str = "--",
        status: str = "",
        accent_color: str = ACCENT_BLUE,
        width: int = 160
    ):
        super().__init__(parent, style="Card.TFrame", padding=10)
        self.accent_color = accent_color

        self.lbl_title = tk.Label(
            self, text=title.upper(), bg=BG_CARD, fg=FG_MUTED,
            font=FONT_SMALL, anchor="w"
        )
        self.lbl_title.pack(fill="x", anchor="w")

        self.lbl_value = tk.Label(
            self, text=value, bg=BG_CARD, fg=self.accent_color,
            font=FONT_TITLE, anchor="w"
        )
        self.lbl_value.pack(fill="x", anchor="w", pady=(2, 2))

        self.lbl_status = tk.Label(
            self, text=status, bg=BG_CARD, fg=FG_LIGHT,
            font=FONT_SMALL, anchor="w"
        )
        self.lbl_status.pack(fill="x", anchor="w")

    def update_value(self, value: str, status: Optional[str] = None, accent_color: Optional[str] = None):
        """Update displayed metric."""
        self.lbl_value.config(text=value)
        if status is not None:
            self.lbl_status.config(text=status)
        if accent_color is not None:
            self.lbl_value.config(fg=accent_color)


class StatusConsole(ttk.Frame):
    """
    Timestamped interactive log console with color-coded tags.
    """
    def __init__(self, parent, height: int = 8):
        super().__init__(parent, style="Card.TFrame", padding=6)

        # Header bar
        header_bar = tk.Frame(self, bg=BG_CARD)
        header_bar.pack(fill="x", side="top", pady=(0, 4))

        tk.Label(
            header_bar, text="SYSTEM STATUS & SECURITY AUDIT CONSOLE",
            bg=BG_CARD, fg=ACCENT_CYAN, font=FONT_SMALL, anchor="w"
        ).pack(side="left")

        btn_clear = tk.Button(
            header_bar, text="Clear", bg=BG_INPUT, fg=FG_LIGHT,
            activebackground=BG_HOVER, activeforeground=FG_WHITE,
            font=FONT_SMALL, relief="flat", bd=0, padx=6, pady=1,
            command=self.clear
        )
        btn_clear.pack(side="right")

        # Text area with scrollbar
        text_frame = tk.Frame(self, bg=BG_DARK)
        text_frame.pack(fill="both", expand=True)

        self.scrollbar = ttk.Scrollbar(text_frame, orient="vertical")
        self.scrollbar.pack(side="right", fill="y")

        self.text_widget = tk.Text(
            text_frame,
            height=height,
            bg=BG_DARK,
            fg=FG_LIGHT,
            font=FONT_MONO,
            relief="flat",
            bd=0,
            yscrollcommand=self.scrollbar.set,
            state="disabled"
        )
        self.text_widget.pack(side="left", fill="both", expand=True)
        self.scrollbar.config(command=self.text_widget.yview)

        # Tag styles
        self.text_widget.tag_config("INFO", foreground=ACCENT_BLUE)
        self.text_widget.tag_config("SUCCESS", foreground=ACCENT_GREEN)
        self.text_widget.tag_config("WARN", foreground=ACCENT_YELLOW)
        self.text_widget.tag_config("ERROR", foreground=ACCENT_RED)
        self.text_widget.tag_config("SEC_ALERT", foreground="#ff0055", font=("Consolas", 9, "bold"))
        self.text_widget.tag_config("TIME", foreground=FG_MUTED)

    def log(self, message: str, level: str = "INFO"):
        """Append log message with current UTC timestamp and color level."""
        now = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self.text_widget.config(state="normal")
        self.text_widget.insert("end", f"[{now}] ", "TIME")
        self.text_widget.insert("end", f"[{level.upper()}] ", level.upper())
        self.text_widget.insert("end", f"{message}\n")
        self.text_widget.see("end")
        self.text_widget.config(state="disabled")

    def clear(self):
        """Clear all messages from the console."""
        self.text_widget.config(state="normal")
        self.text_widget.delete("1.0", "end")
        self.text_widget.config(state="disabled")
