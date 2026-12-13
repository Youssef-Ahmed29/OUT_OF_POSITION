"""Left navigation: logo, page links with hover fades and a sliding active indicator."""
from __future__ import annotations

import tkinter as tk
from typing import Callable, Sequence

from . import animations as anim
from . import assets
from . import theme as T
from .theme import px
from .widgets import bind_hover, label, round_rect

ACTIVE_BG = T.mix(T.SIDEBAR_BG, T.ACCENT, 0.08)


class NavIcon(tk.Canvas):
    """Line icons drawn on a 32x32 grid."""

    def __init__(self, parent: tk.Misc, kind: str) -> None:
        super().__init__(parent, width=px(26), height=px(26), bg=parent.cget("bg"), highlightthickness=0, bd=0)
        self.kind = kind

    def draw(self, color: str, bg: str) -> None:
        self.configure(bg=bg)
        self.delete("all")
        k = px(26) / 32
        w = max(px(1.6), 1)

        def s(*coords: float) -> list[float]:
            return [c * k for c in coords]

        if self.kind == "dashboard":
            for x, y in ((7, 7), (18, 7), (7, 18), (18, 18)):
                round_rect(self, *s(x, y, x + 7, y + 7), 2 * k, fill="", outline=color, width=w)
        elif self.kind == "predict":
            self.create_oval(*s(8, 8, 24, 24), outline=color, width=w)
            self.create_oval(*s(14.5, 14.5, 17.5, 17.5), fill=color, outline=color)
            for line in ((16, 3, 16, 10), (16, 22, 16, 29), (3, 16, 10, 16), (22, 16, 29, 16)):
                self.create_line(*s(*line), fill=color, width=w, capstyle="round")
        elif self.kind == "explore":
            self.create_oval(*s(6, 6, 20, 20), outline=color, width=w)
            self.create_line(*s(18.5, 18.5, 26, 26), fill=color, width=w * 1.5, capstyle="round")
        elif self.kind == "tuning":
            for y, x in ((9, 12), (16, 21), (23, 14)):
                self.create_line(*s(5, y, 27, y), fill=color, width=w, capstyle="round")
                self.create_oval(*s(x - 3, y - 3, x + 3, y + 3), outline=color, fill=bg, width=w)
        else:  # evaluation
            for x, top in ((9, 17), (16, 8), (23, 13)):
                self.create_line(*s(x, 25, x, top), fill=color, width=w * 1.8, capstyle="round")


class NavItem(tk.Frame):
    def __init__(self, parent: tk.Misc, kind: str, text: str, command: Callable[[], None]) -> None:
        super().__init__(parent, bg=T.SIDEBAR_BG, cursor="hand2")
        self.active = False
        self.icon = NavIcon(self, kind)
        self.icon.pack(side="left", padx=(px(T.MD), px(T.SM)), pady=px(T.SM + 1))
        self.text = label(self, text, "body", T.MUTED)
        self.text.pack(side="left", fill="x")
        for w in (self, self.icon, self.text):
            w.bind("<Button-1>", lambda _e: command())
            w.configure(cursor="hand2")
        self._group = f"hover:nav{id(self)}"
        bind_hover(self, lambda: self._fade(T.SURFACE_HOVER), lambda: self._fade(self._rest_bg()))
        self.paint(T.SIDEBAR_BG)

    def _rest_bg(self) -> str:
        return ACTIVE_BG if self.active else T.SIDEBAR_BG

    def _fade(self, target: str) -> None:
        anim.fade_color(self.paint, self.cget("bg"), target, 160, self._group)

    def paint(self, bg: str) -> None:
        self.configure(bg=bg)
        self.text.configure(bg=bg)
        self.icon.draw(T.ACCENT if self.active else T.MUTED, bg)

    def set_active(self, active: bool) -> None:
        self.active = active
        self.text.configure(fg=T.TEXT if active else T.MUTED, font=T.font("body_bold" if active else "body"))
        self._fade(self._rest_bg())


class Sidebar(tk.Frame):
    def __init__(self, parent: tk.Misc, items: Sequence[tuple[str, str, str]],
                 on_select: Callable[[str], None]) -> None:
        super().__init__(parent, bg=T.SIDEBAR_BG, width=px(T.SIDEBAR_WIDTH))
        self.pack_propagate(False)

        brand = tk.Frame(self, bg=T.SIDEBAR_BG)
        brand.pack(fill="x", padx=px(T.LG), pady=(px(T.XL), px(T.LG + 2)))
        self.logo_image = assets.logo(px(38), T.SIDEBAR_BG)
        if self.logo_image:
            tk.Label(brand, image=self.logo_image, bg=T.SIDEBAR_BG, bd=0).pack(side="left", padx=(0, px(T.MD - 2)))
        texts = tk.Frame(brand, bg=T.SIDEBAR_BG)
        texts.pack(side="left", fill="x")
        label(texts, "OUT OF POSITION", "body_bold").pack(anchor="w")
        label(texts, "Player Classification\nSystem v3.0", "small", T.MUTED, justify="left").pack(anchor="w")

        tk.Frame(self, bg=T.BORDER, height=1).pack(fill="x", padx=px(T.LG))
        label(self, "MENU", "eyebrow", T.SUBTLE).pack(anchor="w", padx=px(T.LG + 4), pady=(px(T.LG + 2), px(T.SM)))

        self.nav = tk.Frame(self, bg=T.SIDEBAR_BG)
        self.nav.pack(fill="x", padx=px(T.SM))
        self.items: dict[str, NavItem] = {}
        for key, kind, text in items:
            item = NavItem(self.nav, kind, text, lambda k=key: on_select(k))
            item.pack(fill="x", pady=px(2))
            self.items[key] = item
        self.indicator = tk.Frame(self.nav, bg=T.ACCENT, width=px(3))
        self.footer = label(self, "", "small", T.SUBTLE, justify="left")
        self.footer.pack(side="bottom", anchor="w", padx=px(T.LG + 4), pady=px(T.LG + 2))
        self._indicator_y: float | None = None

    def set_footer(self, text: str) -> None:
        self.footer.configure(text=text)

    def set_active(self, key: str) -> None:
        for k, item in self.items.items():
            item.set_active(k == key)
        self._slide_indicator(key)

    def _slide_indicator(self, key: str) -> None:
        item = self.items[key]
        if item.winfo_height() <= 1:          # window not mapped yet: measure once it is
            self.after(30, self._slide_indicator, key)
            return
        height = item.winfo_height() - px(16)
        target = item.winfo_y() + px(8)
        start = target if self._indicator_y is None else self._indicator_y

        def move(t: float) -> None:
            self._indicator_y = start + (target - start) * t
            self.indicator.place(x=0, y=self._indicator_y, width=px(3), height=height)
            self.indicator.lift()

        anim.cancel("nav-indicator")
        anim.tween(300, move, group="nav-indicator", ease=anim.ease_in_out_cubic)
