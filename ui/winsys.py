"""Windows-only integration: DPI awareness, taskbar identity, dark title bar.

Every function is a silent no-op on other platforms or older Windows versions.
"""
from __future__ import annotations

import ctypes
import sys
import tkinter as tk

APP_ID = "OutOfPosition.PlayerClassificationSystem.1"
IS_WINDOWS = sys.platform == "win32"


def enable_dpi_awareness() -> None:
    """Sharp text on scaled displays. Must run before the first Tk window."""
    if not IS_WINDOWS:
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # system-DPI aware
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


def enable_precise_timers() -> None:
    """1 ms timer resolution, so animation frames land every ~16 ms instead of 16 or 31 ms."""
    if IS_WINDOWS:
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)   # released automatically when the process exits
        except (AttributeError, OSError):
            pass


def set_app_id() -> None:
    """Own taskbar group, so Windows shows our icon instead of python.exe's."""
    if IS_WINDOWS:
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except (AttributeError, OSError):
            pass


def _colorref(hex_color: str) -> ctypes.c_int:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return ctypes.c_int(r | g << 8 | b << 16)


def style_title_bar(window: tk.Misc, caption: str, text: str, border: str) -> None:
    """Dark title bar (Windows 10 1809+), and our own colours on Windows 11."""
    if not IS_WINDOWS:
        return
    try:
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        set_attr = ctypes.windll.dwmapi.DwmSetWindowAttribute
        for attribute, value in (
            (20, ctypes.c_int(1)),         # DWMWA_USE_IMMERSIVE_DARK_MODE
            (19, ctypes.c_int(1)),         # same, pre-20H1 builds
            (35, _colorref(caption)),      # DWMWA_CAPTION_COLOR (Win 11)
            (36, _colorref(text)),         # DWMWA_TEXT_COLOR
            (34, _colorref(border)),       # DWMWA_BORDER_COLOR
        ):
            set_attr(hwnd, attribute, ctypes.byref(value), ctypes.sizeof(value))
    except (AttributeError, OSError):
        pass
