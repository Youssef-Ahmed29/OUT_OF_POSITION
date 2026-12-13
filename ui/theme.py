"""Design tokens: colours, spacing, typography, DPI scaling.

Every size in the UI is written in *logical* pixels and passed through px(),
so the layout keeps its proportions on 100 %, 125 %, 150 % ... displays.
Fonts are given in points, which Tk already scales with the screen DPI.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont

# ---- colours (deep navy + emerald) -------------------------------------------
BG = "#070d16"             # window background
SIDEBAR_BG = "#0b1320"     # navigation rail
SURFACE = "#0f1928"        # cards / panels
SURFACE_HOVER = "#15233a"  # hovered rows, nav items
INPUT = "#16243a"          # inputs, empty bar tracks
BORDER = "#1c2d42"
TEXT = "#f8fafc"
MUTED = "#8a9bb3"
SUBTLE = "#5d6f88"         # tertiary text (axis labels, hints)
ACCENT = "#10b981"         # emerald: active states, highlights, primary buttons
ACCENT_HOVER = "#34d399"
BRIGHT = "#22c55e"         # the top prediction
ACCENT_DARK = "#0b3a2c"
ON_ACCENT = "#03241a"
ERROR = "#f87171"
WARNING = "#fbbf24"        # stale / outdated states

# ---- spacing scale (logical px, 4-px grid) -----------------------------------
XS, SM, MD, LG, XL, XXL = 4, 8, 12, 16, 24, 32
RADIUS = 10
SIDEBAR_WIDTH = 220
CONTENT_MAX_WIDTH = 1440   # wide screens centre the content instead of stretching it

# ---- typography (role -> size in pt, weight) ---------------------------------
TYPE = {
    "h1": (18, "bold"),
    "h2": (12, "bold"),
    "stat": (20, "bold"),
    "result": (24, "bold"),
    "body": (10, "normal"),
    "body_bold": (10, "bold"),
    "small": (9, "normal"),
    "small_bold": (9, "bold"),
    "eyebrow": (8, "bold"),    # small caps-style labels above values
    "button": (10, "bold"),
}

FAMILY = "Segoe UI"
_scale = 1.0
_fonts: dict[tuple[int, str], tkfont.Font] = {}


def init(root: tk.Tk) -> None:
    """Measure the DPI and choose the font family."""
    global FAMILY, _scale
    _fonts.clear()                      # Font objects belong to one Tk root
    _scale = max(root.winfo_fpixels("1i") / 96.0, 1.0)
    available = set(tkfont.families(root))
    FAMILY = next(
        (f for f in ("Segoe UI", "Inter", "SF Pro Text", "Helvetica Neue", "Noto Sans",
                     "Cantarell", "DejaVu Sans") if f in available),
        "Helvetica",
    )


def px(value: float) -> int:
    """Logical pixels -> physical pixels for the current DPI."""
    return int(round(value * _scale))


def font(role: str) -> tkfont.Font:
    """Shared Font object for a type role (see TYPE)."""
    return sized_font(*TYPE[role])


def sized_font(size: int, weight: str = "normal") -> tkfont.Font:
    key = (size, weight)
    if key not in _fonts:
        _fonts[key] = tkfont.Font(family=FAMILY, size=size, weight=weight)
    return _fonts[key]


def mix(c1: str, c2: str, t: float) -> str:
    """Blend hex colour c1 towards c2 by t (0..1)."""
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(a, b))
