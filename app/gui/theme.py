"""
Workstation Visual Theme and Styling Configuration.
Provides a modern dark theme inspired by Catppuccin / VS Code medical dark palettes,
with custom ttk styling, color constants, and font configurations.
"""

import tkinter as tk
from tkinter import ttk

# Palette Constants
BG_DARK = "#181825"
BG_CARD = "#1e1e2e"
BG_CARD_LIGHT = "#28283d"
BG_INPUT = "#313244"
BG_HOVER = "#45475a"
FG_LIGHT = "#cdd6f4"
FG_MUTED = "#a6adc8"
FG_WHITE = "#ffffff"

# Functional Accents
ACCENT_BLUE = "#89b4fa"
ACCENT_CYAN = "#89dceb"
ACCENT_GREEN = "#a6e3a1"   # Normal / Verified / High Sensitivity
ACCENT_RED = "#f38ba8"     # Pneumonia / Tamper / Quarantine Alert
ACCENT_YELLOW = "#f9e2af"  # Moderate Risk / Warnings
ACCENT_PURPLE = "#cba6f7"  # Optimization / Pareto
BORDER_COLOR = "#45475a"

# Typography
FONT_FAMILY = "Segoe UI" if tk.TkVersion >= 8.6 else "Helvetica"
FONT_TITLE = (FONT_FAMILY, 14, "bold")
FONT_HEADING = (FONT_FAMILY, 11, "bold")
FONT_BODY = (FONT_FAMILY, 9)
FONT_BODY_BOLD = (FONT_FAMILY, 9, "bold")
FONT_SMALL = (FONT_FAMILY, 8)
FONT_MONO = ("Consolas", 9)


def apply_dark_theme(root: tk.Tk) -> ttk.Style:
    """
    Apply modern dark styling across all ttk and standard Tk widgets.
    """
    root.configure(bg=BG_DARK)
    style = ttk.Style(root)

    # Use 'clam' engine as base for deep color customization
    available_themes = style.theme_names()
    if "clam" in available_themes:
        style.theme_use("clam")

    # Global Frame Styling
    style.configure("TFrame", background=BG_DARK)
    style.configure("Card.TFrame", background=BG_CARD, relief="flat", borderwidth=1)
    style.configure("CardLight.TFrame", background=BG_CARD_LIGHT, relief="flat")

    # Global Label Styling
    style.configure("TLabel", background=BG_DARK, foreground=FG_LIGHT, font=FONT_BODY)
    style.configure("Card.TLabel", background=BG_CARD, foreground=FG_LIGHT, font=FONT_BODY)
    style.configure("Title.TLabel", background=BG_CARD, foreground=FG_WHITE, font=FONT_TITLE)
    style.configure("Heading.TLabel", background=BG_CARD, foreground=ACCENT_BLUE, font=FONT_HEADING)
    style.configure("Muted.TLabel", background=BG_CARD, foreground=FG_MUTED, font=FONT_SMALL)
    style.configure("Success.TLabel", background=BG_CARD, foreground=ACCENT_GREEN, font=FONT_BODY_BOLD)
    style.configure("Alert.TLabel", background=BG_CARD, foreground=ACCENT_RED, font=FONT_BODY_BOLD)
    style.configure("Warning.TLabel", background=BG_CARD, foreground=ACCENT_YELLOW, font=FONT_BODY_BOLD)

    # Button Styling
    style.configure(
        "TButton",
        background=BG_INPUT,
        foreground=FG_WHITE,
        font=FONT_BODY_BOLD,
        borderwidth=0,
        focuscolor="none",
        padding=(10, 6)
    )
    style.map(
        "TButton",
        background=[("active", BG_HOVER), ("disabled", BG_CARD)],
        foreground=[("disabled", FG_MUTED)]
    )

    style.configure(
        "Accent.TButton",
        background=ACCENT_BLUE,
        foreground="#11111b",
        font=FONT_BODY_BOLD,
        borderwidth=0,
        padding=(12, 6)
    )
    style.map(
        "Accent.TButton",
        background=[("active", ACCENT_CYAN)]
    )

    style.configure(
        "Alert.TButton",
        background=ACCENT_RED,
        foreground="#11111b",
        font=FONT_BODY_BOLD,
        borderwidth=0,
        padding=(12, 6)
    )
    style.map(
        "Alert.TButton",
        background=[("active", "#eba0ac")]
    )

    # Notebook (Tab Bar) Styling
    style.configure(
        "TNotebook",
        background=BG_DARK,
        borderwidth=0,
        tabmargins=[4, 4, 4, 0]
    )
    style.configure(
        "TNotebook.Tab",
        background=BG_CARD,
        foreground=FG_MUTED,
        font=FONT_BODY_BOLD,
        padding=[14, 8],
        borderwidth=0
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", BG_CARD_LIGHT), ("active", BG_INPUT)],
        foreground=[("selected", ACCENT_BLUE), ("active", FG_WHITE)],
        expand=[("selected", [0, 2, 0, 0])]
    )

    # Treeview Styling
    style.configure(
        "Treeview",
        background=BG_CARD,
        foreground=FG_LIGHT,
        fieldbackground=BG_CARD,
        font=FONT_BODY,
        rowheight=24,
        borderwidth=0
    )
    style.map(
        "Treeview",
        background=[("selected", BG_HOVER)],
        foreground=[("selected", FG_WHITE)]
    )
    style.configure(
        "Treeview.Heading",
        background=BG_INPUT,
        foreground=ACCENT_CYAN,
        font=FONT_BODY_BOLD,
        borderwidth=0,
        padding=4
    )
    style.map(
        "Treeview.Heading",
        background=[("active", BG_HOVER)]
    )

    # Combobox Styling
    style.configure(
        "TCombobox",
        background=BG_INPUT,
        fieldbackground=BG_INPUT,
        foreground=FG_WHITE,
        arrowcolor=ACCENT_BLUE,
        borderwidth=0,
        font=FONT_BODY
    )

    # Progressbar Styling
    style.configure(
        "TProgressbar",
        background=ACCENT_BLUE,
        troughcolor=BG_INPUT,
        borderwidth=0,
        thickness=6
    )

    # Scrollbar Styling
    style.configure(
        "TScrollbar",
        background=BG_INPUT,
        troughcolor=BG_DARK,
        borderwidth=0,
        arrowcolor=FG_MUTED
    )

    return style
