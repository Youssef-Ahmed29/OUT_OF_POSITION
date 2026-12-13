"""Canvas charts that resize with their container and animate in."""
from __future__ import annotations

import math
import tkinter as tk
from typing import Sequence

from . import animations as anim
from . import theme as T
from .theme import px
from .widgets import capsule, round_rect


class BarChart(tk.Canvas):
    """Horizontal bars. rows = [(label, value, value text)]; bars grow from zero on animate()."""

    ROW_H = 30

    def __init__(self, parent: tk.Misc, rows: Sequence[tuple[str, float, str]], *,
                 max_value: float = 100.0, highlight: int | None = 0) -> None:
        super().__init__(parent, height=len(rows) * px(self.ROW_H), bg=parent.cget("bg"),
                         highlightthickness=0, bd=0)
        self.rows, self.max_value, self.highlight = list(rows), max_value, highlight
        self.progress = [1.0] * len(self.rows)
        self.bind("<Configure>", lambda _e: self._redraw())

    def animate(self, group: str, duration: int = 600, stagger: int = 60, delay: int = 0) -> None:
        self.progress = [0.0] * len(self.rows)
        self._redraw()
        for i in range(len(self.rows)):
            anim.tween(duration, lambda t, i=i: self._set(i, t), group=group, delay=delay + i * stagger)

    def _set(self, i: int, t: float) -> None:
        self.progress[i] = t
        self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        w = self.winfo_width()
        name_font, value_font = T.font("body"), T.font("small")
        left = max((name_font.measure(r[0]) for r in self.rows), default=0) + px(T.LG)
        right = max((value_font.measure(r[2]) for r in self.rows), default=0) + px(T.MD)
        track = max(w - left - right, px(20))
        half = px(5)
        for i, (name, value, text) in enumerate(self.rows):
            y = i * px(self.ROW_H) + px(self.ROW_H) / 2
            self.create_text(0, y, text=name, anchor="w", fill=T.TEXT, font=name_font)
            capsule(self, left, y - half, left + track, y + half, T.INPUT)
            frac = max(min(value / self.max_value, 1.0), 0.0) if self.max_value else 0.0
            length = track * frac * self.progress[i]
            if length >= 1:
                color = T.ACCENT if i == self.highlight else T.mix(T.ACCENT, T.SURFACE, 0.45)
                capsule(self, left, y - half, left + max(length, 2 * half), y + half, color)
            self.create_text(w, y, text=text, anchor="e", fill=T.MUTED, font=value_font)


class LineChart(tk.Canvas):
    """Mean CV accuracy against a hyperparameter; the selected value is highlighted."""

    def __init__(self, parent: tk.Misc, labels: Sequence[str], values: Sequence[float], best_index: int,
                 x_title: str = "", y_title: str = "Mean accuracy (%)", height: int = 260) -> None:
        super().__init__(parent, height=px(height), bg=parent.cget("bg"), highlightthickness=0, bd=0)
        self.labels, self.values, self.best_index = list(labels), list(values), best_index
        self.x_title, self.y_title = x_title, y_title
        self.progress = 1.0
        self.bind("<Configure>", lambda _e: self._redraw())

    def animate(self, group: str, duration: int = 600, delay: int = 0) -> None:
        self.progress = 0.0
        self._redraw()
        anim.tween(duration, self._set, group=group, delay=delay, ease=anim.ease_in_out_cubic)

    def _set(self, t: float) -> None:
        self.progress = t
        self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        n = len(self.values)
        if w < px(120) or not n:
            return
        small, bold = T.font("small"), T.font("small_bold")
        left, right, top, bottom = px(64), px(T.LG), px(30), px(52)
        plot_w, plot_h = w - left - right, h - top - bottom
        lo, hi = min(self.values), max(self.values)
        pad = max((hi - lo) * 0.12, 0.5)
        lo, hi = lo - pad, hi + pad

        def x_of(i: float) -> float:
            return left + (plot_w * i / (n - 1) if n > 1 else plot_w / 2)

        def y_of(v: float) -> float:
            return top + plot_h * (1 - (v - lo) / (hi - lo))

        for k in range(5):                                      # grid + y ticks
            v = lo + (hi - lo) * k / 4
            self.create_line(left, y_of(v), w - right, y_of(v), fill=T.BORDER)
            self.create_text(left - px(T.SM), y_of(v), text=f"{v:.1f}", anchor="e", fill=T.SUBTLE, font=small)
        step = max(1, math.ceil(n / max(plot_w // px(30), 1)))  # x ticks that fit
        for i, text in enumerate(self.labels):
            if i % step == 0 or i == self.best_index:
                self.create_text(x_of(i), h - bottom + px(14), text=text, font=small,
                                 fill=T.ACCENT if i == self.best_index else T.SUBTLE)
        self.create_text((left + w - right) / 2, h - px(12), text=self.x_title, fill=T.MUTED, font=small)
        self.create_text(px(12), top + plot_h / 2, text=self.y_title, fill=T.MUTED, font=small, angle=90)

        reveal = self.progress * (n - 1)                        # progressive draw
        whole = int(reveal)
        pts = [(x_of(i), y_of(self.values[i])) for i in range(whole + 1)]
        if whole < n - 1:
            f = reveal - whole
            v = self.values[whole] + (self.values[whole + 1] - self.values[whole]) * f
            pts.append((x_of(whole + f), y_of(v)))
        if len(pts) > 1:
            area = [(left + 0.0, top + plot_h)] + pts + [(pts[-1][0], top + plot_h)]
            self.create_polygon(*[c for p in area for c in p], fill=T.mix(T.SURFACE, T.ACCENT, 0.08), outline="")
            self.create_line(*[c for p in pts for c in p], fill=T.ACCENT, width=px(2),
                             joinstyle="round", capstyle="round")
        r = px(3)
        for i in range(whole + 1):
            if i != self.best_index:
                x, y = x_of(i), y_of(self.values[i])
                self.create_oval(x - r, y - r, x + r, y + r, fill=T.ACCENT, outline=T.ACCENT)
        if self.best_index <= reveal + 1e-9:
            bx, by = x_of(self.best_index), y_of(self.values[self.best_index])
            self.create_line(bx, top, bx, top + plot_h, fill=T.ACCENT, dash=(3, 3))
            R = px(7)
            self.create_oval(bx - R, by - R, bx + R, by + R, fill=T.TEXT, outline=T.ACCENT, width=px(3))
            text = f"Selected {self.labels[self.best_index]}  ·  {self.values[self.best_index]:.2f}%"
            half = bold.measure(text) / 2 + px(4)
            tx = min(max(bx, left + half), w - right - half)
            self.create_text(tx, top - px(14), text=text, fill=T.ACCENT, font=bold)


class Heatmap(tk.Canvas):
    """Confusion matrix (rows = actual, columns = predicted) that fills its width."""

    def __init__(self, parent: tk.Misc, classes: Sequence[str], matrix: Sequence[Sequence[int]]) -> None:
        super().__init__(parent, height=px(300), bg=parent.cget("bg"), highlightthickness=0, bd=0)
        self.classes, self.matrix = list(classes), [list(r) for r in matrix]
        self.progress = 1.0
        self.bind("<Configure>", lambda _e: self._redraw())

    def animate(self, group: str, duration: int = 500, delay: int = 0) -> None:
        self.progress = 0.0
        self._redraw()
        anim.tween(duration, self._set, group=group, delay=delay)

    def _set(self, t: float) -> None:
        self.progress = t
        self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        w, n = self.winfo_width(), len(self.classes)
        if w < px(100) or not n:
            return
        name, small, value_font = T.font("small_bold"), T.font("small"), T.font("body_bold")
        left = max(name.measure(c) for c in self.classes) + px(T.LG)
        head = px(44)
        gap = px(4)
        cell_w = (w - left) / n
        cell_h = min(max(cell_w * 0.5, px(52)), px(68))
        height = int(head + n * cell_h)
        if abs(int(self.cget("height")) - height) > 1:
            self.configure(height=height)

        self.create_text(left + (w - left) / 2, px(8), text="PREDICTED  →", fill=T.SUBTLE,
                         font=T.font("eyebrow"), anchor="n")
        self.create_text(0, px(8), text="ACTUAL  ↓", fill=T.SUBTLE, font=T.font("eyebrow"), anchor="nw")
        peak = max(max(r) for r in self.matrix) or 1
        for j, cls in enumerate(self.classes):
            self.create_text(left + cell_w * (j + 0.5), head - px(10), text=cls, fill=T.MUTED, font=name)
        for i, cls in enumerate(self.classes):
            y1 = head + i * cell_h
            self.create_text(left - px(T.MD), y1 + cell_h / 2, text=cls, fill=T.MUTED, font=name, anchor="e")
            total = sum(self.matrix[i]) or 1
            for j in range(n):
                value = self.matrix[i][j]
                strength = value / peak
                target = T.mix(T.INPUT, T.ACCENT, 0.15 + 0.85 * strength) if value else T.INPUT
                fill = T.mix(T.INPUT, target, self.progress)
                x1 = left + j * cell_w
                round_rect(self, x1 + gap / 2, y1 + gap / 2, x1 + cell_w - gap / 2, y1 + cell_h - gap / 2,
                           px(6), fill=fill, outline=fill)
                dark = strength > 0.55 and self.progress > 0.6
                cx, cy = x1 + cell_w / 2, y1 + cell_h / 2
                self.create_text(cx, cy - px(7), text=str(value), font=value_font,
                                 fill=T.ON_ACCENT if dark else T.TEXT)
                self.create_text(cx, cy + px(11), text=f"{value / total * 100:.0f}%", font=small,
                                 fill=T.ACCENT_DARK if dark else T.MUTED)


class ProbabilityBars(tk.Canvas):
    """One row per class (fixed order): name and % above a bar. The top class gets a bright green,
    glowing bar and its % in a pill; lower rows get a small dot at the end of their bar.
    set() glides from the old values to the new ones."""

    def __init__(self, parent: tk.Misc, names: Sequence[str], row_h: int = 46) -> None:
        self.row_h = px(row_h)
        super().__init__(parent, height=len(names) * self.row_h, bg=parent.cget("bg"),
                         highlightthickness=0, bd=0)
        self.names = list(names)
        self.values = [0.0] * len(self.names)
        self.empty = True
        self.bind("<Configure>", lambda _e: self._redraw())

    def set(self, probabilities: dict[str, float] | None, group: str) -> None:
        """Show probabilities in % (None: empty state)."""
        anim.cancel(group)
        if probabilities is None:
            self.empty, self.values = True, [0.0] * len(self.names)
            self._redraw()
            return
        start = list(self.values)
        target = [float(probabilities.get(n, 0.0)) for n in self.names]
        self.empty = False

        def step(t: float) -> None:
            self.values = [a + (b - a) * t for a, b in zip(start, target)]
            self._redraw()

        anim.tween(420, step, group=group)

    def _redraw(self) -> None:
        self.delete("all")
        w, bg = self.winfo_width(), self.cget("bg")
        if w < 20:
            return
        top = max(range(len(self.values)), key=self.values.__getitem__) if not self.empty else None
        name_font, value_font = T.font("body"), T.font("small_bold")
        track = T.mix(bg, T.TEXT, 0.08)
        for i, (name, value) in enumerate(zip(self.names, self.values)):
            y0 = i * self.row_h
            text_y, bar_y = y0 + px(10), y0 + px(31)
            lead = i == top
            self.create_text(0, text_y, text=name, anchor="w", font=name_font, fill=T.TEXT)
            text = "—" if self.empty else f"{value:.1f}%"
            if lead:   # the winner's % in a green pill
                tw, ph = value_font.measure(text) + px(14), px(20)
                round_rect(self, w - tw, text_y - ph / 2, w, text_y + ph / 2, ph / 2, fill=T.BRIGHT, outline=T.BRIGHT)
                self.create_text(w - tw / 2, text_y, text=text, font=value_font, fill=T.ON_ACCENT)
            else:
                self.create_text(w, text_y, text=text, anchor="e", font=value_font,
                                 fill=T.MUTED if self.empty else T.TEXT)
            half = px(4) if lead else px(3)
            capsule(self, 0, bar_y - half, w, bar_y + half, track)
            length = w * min(max(value / 100, 0.0), 1.0)
            color = T.BRIGHT if lead else T.mix(bg, T.ACCENT, 0.75)
            if length >= 2 * half:
                if lead:
                    capsule(self, 0, bar_y - half - px(2), length, bar_y + half + px(2), T.mix(bg, T.BRIGHT, 0.25))
                capsule(self, 0, bar_y - half, length, bar_y + half, color)
            if not lead and not self.empty:   # indicator dot on the bar's end, visible even at 0.1 %
                x, r = max(length - half, half), half + px(1)
                self.create_oval(x - r, bar_y - r, x + r, bar_y + r, fill=T.mix(color, T.TEXT, 0.25), outline="")
