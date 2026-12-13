"""Football pitch in perspective (FIFA 105 x 68 m) with the predicted position's zone glowing.

The pitch is drawn once per size or prediction; the highlight animation only recolours the
items that change (itemconfigure), which keeps every frame cheap.
"""
from __future__ import annotations

import math
import tkinter as tk

from . import animations as anim
from . import theme as T
from .theme import px

LENGTH, WIDTH = 105.0, 68.0
BOX, SIX = (16.5, 40.32), (5.5, 18.32)      # penalty / goal area: depth, width
GOAL, SPOT, R = 7.32, 11.0, 9.15
TILT = 0.34          # the far touchline is 1 / (1 + TILT) as wide as the near one
DEPTH = 0.22         # on-screen depth of the pitch as a share of its near width
GOAL_UP = 2.44 * 2.2  # goal height in metres, exaggerated so the goals read at this size


class Pitch(tk.Canvas):
    # zone (x1, y1, x2, y2) in metres (x along the pitch from our goal, y from the far touchline)
    ZONES = {
        "Goalkeeper": (0.0, 13.84, 16.5, 54.16),
        "Defender": (0.0, 0.0, 35.0, 68.0),
        "Midfielder": (35.0, 0.0, 70.0, 68.0),
        "Attacker": (70.0, 0.0, 105.0, 68.0),
    }
    LABELS = {"Goalkeeper": ("GK", 6.0), "Defender": ("DEF", 26.0), "Midfielder": ("MID", 52.5),
              "Attacker": ("ATT", 87.5)}
    PLAYERS = {"Goalkeeper": [(5.5, 34.0)],
               "Defender": [(23.0, 11.0), (20.0, 34.0), (23.0, 57.0)],
               "Midfielder": [(47.0, 16.0), (52.5, 34.0), (47.0, 52.0)],
               "Attacker": [(79.0, 23.0), (81.0, 45.0)]}
    STRIPES = 14

    def __init__(self, parent: tk.Misc, height: int = 170) -> None:
        super().__init__(parent, height=px(height), bg=parent.cget("bg"), highlightthickness=0, bd=0)
        self.position: str | None = None
        self.t = 0.0
        self._fx: list[tuple[int, str, str, str]] = []   # (item, option, colour off, colour on)
        bg = self.cget("bg")
        self.grass = (T.mix(bg, T.ACCENT, 0.10), T.mix(bg, T.ACCENT, 0.14))
        self.line = T.mix(bg, T.TEXT, 0.42)
        self.grid = T.mix(bg, T.ACCENT, 0.07)
        self.bind("<Configure>", lambda _e: self._build())

    def show(self, position: str | None, group: str) -> None:
        """Highlight the zone of `position` (None: plain pitch), fading it in if it changed."""
        if position == self.position:
            return
        self.position = position
        anim.cancel(group)
        self.t = 0.0
        self._build()
        if position is not None:
            anim.tween(480, self._set, group=group)

    def _set(self, t: float) -> None:
        self.t = t
        for item, option, off, on in self._fx:
            self.itemconfigure(item, **{option: T.mix(off, on, t)})

    def _fx_item(self, item: int, option: str, off: str, on: str) -> None:
        self._fx.append((item, option, off, on))
        self.itemconfigure(item, **{option: T.mix(off, on, self.t)})

    # ---- projection -------------------------------------------------------------------
    def P(self, x: float, y: float) -> tuple[float, float]:
        """Pitch metres -> canvas pixels (a true perspective map: straight lines stay straight)."""
        cx, near_y, far_y, scale = self._view
        d = 1 + TILT * (1 - y / WIDTH)
        k = (1 - 1 / d) / (1 - 1 / (1 + TILT))
        return cx + (x - LENGTH / 2) * scale / d, near_y - (near_y - far_y) * k

    def _scale_at(self, y: float) -> float:
        return self._view[3] / (1 + TILT * (1 - y / WIDTH))

    def _poly(self, pts: list[tuple[float, float]], **kw) -> int:
        return self.create_polygon(*[c for x, y in pts for c in self.P(x, y)], **kw)

    def _quad(self, x1: float, y1: float, x2: float, y2: float, **kw) -> int:
        return self._poly([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], **kw)

    def _arc(self, cx: float, cy: float, r: float, a0: float, a1: float, n: int = 36) -> list[float]:
        pts = []
        for i in range(n + 1):
            a = math.radians(a0 + (a1 - a0) * i / n)
            pts += self.P(cx + r * math.cos(a), cy + r * math.sin(a))
        return pts

    # ---- drawing ----------------------------------------------------------------------
    def _build(self) -> None:
        self.delete("all")
        self._fx = []
        w, h = self.winfo_width(), self.winfo_height()
        if w < 60 or h < 60:
            return
        label_h, slab, top = px(18), px(6), px(22)
        near_y = h - label_h - slab - px(2)
        near_w = min(w - 2 * px(34), (near_y - top) / DEPTH)
        self._view = (w / 2, near_y, top, near_w / LENGTH)
        bg = self.cget("bg")
        zone = self.ZONES.get(self.position)
        on_glow = T.BRIGHT

        for gy in range(-22, 78, 11):                         # faint floor grid around the pitch
            self.create_line(*self.P(-40, gy), *self.P(145, gy), fill=self.grid)
        for gx in range(-40, 150, 15):
            self.create_line(*self.P(gx, -22), *self.P(gx, 76), fill=self.grid)

        (x1, y1), (x2, _y) = self.P(0, WIDTH), self.P(LENGTH, WIDTH)   # front edge of the pitch slab
        self.create_polygon(x1, y1, x2, y1, x2, y1 + slab, x1, y1 + slab, fill=T.mix(bg, T.ACCENT, 0.2), outline="")
        self.create_line(x1, y1 + slab, x2, y1 + slab, fill=T.mix(bg, T.ACCENT, 0.35))

        step = LENGTH / self.STRIPES
        for i in range(self.STRIPES):
            a, b = i * step, (i + 1) * step
            grass = self.grass[i % 2]
            self._quad(a, 0, b, WIDTH, fill=grass, outline=grass)
            if zone and max(a, zone[0]) < min(b, zone[2]):
                tint = self._quad(max(a, zone[0]), zone[1], min(b, zone[2]), zone[3], outline="")
                self._fx_item(tint, "fill", grass, T.mix(grass, T.BRIGHT, 0.38))
        if zone:
            glow = self._quad(*zone, fill="", width=px(6))
            self._fx_item(glow, "outline", self.grass[0], T.mix(self.grass[0], on_glow, 0.35))
            edge = self._quad(*zone, fill="", width=px(1.6))
            self._fx_item(edge, "outline", self.line, on_glow)

        line = {"fill": "", "outline": self.line, "width": px(1.2)}
        self._quad(0, 0, LENGTH, WIDTH, **line)
        self.create_line(*self.P(LENGTH / 2, 0), *self.P(LENGTH / 2, WIDTH), fill=self.line, width=px(1.2))
        self.create_line(*self._arc(LENGTH / 2, WIDTH / 2, R, 0, 360, 60), fill=self.line, width=px(1.2))
        self._spot(LENGTH / 2, WIDTH / 2)
        half = math.degrees(math.acos((BOX[0] - SPOT) / R))
        for left in (True, False):
            def gx(m: float) -> float:            # metres from this end's goal line -> pitch x
                return m if left else LENGTH - m
            for depth, width in (BOX, SIX):
                self._quad(gx(0), WIDTH / 2 - width / 2, gx(depth), WIDTH / 2 + width / 2, **line)
            self._spot(gx(SPOT), WIDTH / 2)
            centre = 0 if left else 180
            self.create_line(*self._arc(gx(SPOT), WIDTH / 2, R, centre - half, centre + half, 16),
                             fill=self.line, width=px(1.2))
        for cx, cy, a0 in ((0, 0, 0), (LENGTH, 0, 90), (LENGTH, WIDTH, 180), (0, WIDTH, 270)):
            self.create_line(*self._arc(cx, cy, 1.4, a0, a0 + 90, 6), fill=self.line, width=px(1))

        self._goal(0.0, -2.0)
        self._goal(LENGTH, LENGTH + 2.0)

        for name, spots in self.PLAYERS.items():     # a simple formation; the predicted line glows
            for x, y in spots:
                px_, py_ = self.P(x, y)
                r = px(3.4) * self._scale_at(y) / self._view[3]
                if name == self.position:
                    ring = self.create_oval(px_ - 3 * r, py_ - 3 * r, px_ + 3 * r, py_ + 3 * r, outline="")
                    self._fx_item(ring, "fill", self.grass[0], T.mix(self.grass[0], on_glow, 0.3))
                    dot = self.create_oval(px_ - r * 1.3, py_ - r * 1.3, px_ + r * 1.3, py_ + r * 1.3, outline="")
                    self._fx_item(dot, "fill", T.mix(self.grass[0], T.ACCENT, 0.6), T.mix(on_glow, T.TEXT, 0.3))
                else:
                    self.create_oval(px_ - r, py_ - r, px_ + r, py_ + r, outline="",
                                     fill=T.mix(self.grass[0], T.ACCENT, 0.6))

        font = T.font("small_bold")
        for name, (text, lx) in self.LABELS.items():
            item = self.create_text(self.P(lx, WIDTH)[0], h - label_h / 2, text=text, font=font, fill=T.SUBTLE)
            if name == self.position:
                self._fx_item(item, "fill", T.SUBTLE, T.BRIGHT)

    def _spot(self, x: float, y: float) -> None:
        cx, cy = self.P(x, y)
        r = max(px(1.5), 1.5)
        self.create_oval(cx - r, cy - r, cx + r, cy + r, fill=self.line, outline="")

    def _goal(self, x_line: float, x_back: float) -> None:
        """Goal frame standing on the goal line, with a net box behind it."""
        def up(x: float, y: float, metres: float) -> tuple[float, float]:
            sx, sy = self.P(x, y)
            return sx, sy - metres * self._scale_at(y)

        y1, y2 = WIDTH / 2 - GOAL / 2, WIDTH / 2 + GOAL / 2
        g1, g2, b1, b2 = self.P(x_line, y1), self.P(x_line, y2), self.P(x_back, y1), self.P(x_back, y2)
        t1, t2 = up(x_line, y1, GOAL_UP), up(x_line, y2, GOAL_UP)
        bt1, bt2 = up(x_back, y1, GOAL_UP * 0.8), up(x_back, y2, GOAL_UP * 0.8)
        net = T.mix(self.cget("bg"), T.TEXT, 0.16)
        for face in ((b1, bt1, bt2, b2), (t1, t2, bt2, bt1), (g1, t1, bt1, b1), (g2, t2, bt2, b2)):
            self.create_polygon(*[c for p in face for c in p], fill=net, outline=T.mix(net, T.TEXT, 0.25))
        frame = T.mix(self.line, T.TEXT, 0.5)
        self.create_line(*g1, *t1, *t2, *g2, fill=frame, width=px(1.8), joinstyle="round")
