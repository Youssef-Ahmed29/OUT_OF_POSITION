"""Reusable themed widgets: cards, labels, inputs, buttons, tables and scrolling pages."""
from __future__ import annotations

import math
import tkinter as tk
from typing import Callable, Sequence

from . import animations as anim
from . import theme as T
from .theme import px


# ---- helpers -------------------------------------------------------------------

def round_rect(canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float, r: float, **kw) -> int:
    r = max(0, min(r, (x2 - x1) / 2, (y2 - y1) / 2))
    # doubled points keep the straight edges straight when Tk smooths the polygon
    pts = [x1 + r, y1, x1 + r, y1, x2 - r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y1 + r,
           x2, y2 - r, x2, y2 - r, x2, y2, x2 - r, y2, x2 - r, y2, x1 + r, y2, x1 + r, y2,
           x1, y2, x1, y2 - r, x1, y2 - r, x1, y1 + r, x1, y1 + r, x1, y1]
    return canvas.create_polygon(pts, smooth=True, **kw)


def capsule(canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float, color: str, **kw) -> int:
    """Pill shape (horizontal if wider than tall): a round-capped line, cleaner than a polygon."""
    if min(x2 - x1, y2 - y1) < 1:              # not laid out yet
        return canvas.create_line(x1, y1, x1, y1, state="hidden", **kw)
    if x2 - x1 >= y2 - y1:
        t = y2 - y1
        a, b, ym = x1 + t / 2, max(x2 - t / 2, x1 + t / 2 + 0.1), (y1 + y2) / 2
        return canvas.create_line(a, ym, b, ym, width=t, capstyle="round", fill=color, **kw)
    t = x2 - x1
    a, b, xm = y1 + t / 2, max(y2 - t / 2, y1 + t / 2 + 0.1), (x1 + x2) / 2
    return canvas.create_line(xm, a, xm, b, width=t, capstyle="round", fill=color, **kw)


def pointer_inside(widget: tk.Misc) -> bool:
    """True if the mouse is over the widget or one of its descendants."""
    try:
        under = widget.winfo_containing(*widget.winfo_pointerxy())
    except (tk.TclError, KeyError):
        return False
    name = str(widget)
    return under is not None and (str(under) == name or str(under).startswith(name + "."))


def bind_hover(widget: tk.Misc, on_enter: Callable[[], None], on_leave: Callable[[], None]) -> None:
    """Enter/leave for a whole widget tree (moving onto a child is not a 'leave')."""
    state = {"inside": False}

    def enter(_e: tk.Event) -> None:
        if not state["inside"]:
            state["inside"] = True
            on_enter()

    def leave(_e: tk.Event) -> None:
        if state["inside"] and not pointer_inside(widget):
            state["inside"] = False
            on_leave()

    widget.bind("<Enter>", enter, add="+")
    widget.bind("<Leave>", leave, add="+")


def label(parent: tk.Misc, text: str = "", role: str = "body", color: str = T.TEXT, **kw) -> tk.Label:
    kw.setdefault("bg", parent.cget("bg"))
    kw.setdefault("padx", 0)
    kw.setdefault("pady", 0)
    return tk.Label(parent, text=text, font=T.font(role), fg=color, bd=0, highlightthickness=0, **kw)


class WrapLabel(tk.Label):
    """Multi-line label whose wrap width follows its real width (use fill='x' / sticky='ew')."""

    def __init__(self, parent: tk.Misc, text: str, role: str = "body", color: str = T.TEXT, **kw) -> None:
        bg = kw.pop("bg", parent.cget("bg"))
        super().__init__(parent, text=text, font=T.font(role), fg=color, bg=bg, bd=0, padx=0, pady=0,
                         justify="left", anchor="w", wraplength=px(280), **kw)
        self.bind("<Configure>", self._rewrap)

    def _rewrap(self, event: tk.Event) -> None:
        width = max(event.width - 2, px(80))
        if abs(int(str(self.cget("wraplength"))) - width) > 2:
            self.configure(wraplength=width)


class FitLabel(tk.Label):
    """One-line label whose font shrinks (never below min_size) so `reference` fits its width."""

    def __init__(self, parent: tk.Misc, text: str, size: int, color: str, *, min_size: int = 11,
                 weight: str = "bold", reference: str | None = None, **kw) -> None:
        bg = kw.pop("bg", parent.cget("bg"))
        # width=1: the requested width must not follow the font, or resizing the font to fit
        # the given width can change that width again (endless <Configure> loop in grids)
        super().__init__(parent, text=text, font=T.sized_font(size, weight), fg=color, bg=bg,
                         bd=0, padx=0, pady=0, anchor="w", width=1, **kw)
        self.size, self.min_size, self.weight = size, min_size, weight
        self.reference = reference or text
        self.bind("<Configure>", self._fit)

    def _fit(self, event: tk.Event) -> None:
        size = self.size
        while size > self.min_size and T.sized_font(size, self.weight).measure(self.reference) > event.width:
            size -= 1
        if self.cget("font") != str(T.sized_font(size, self.weight)):
            self.configure(font=T.sized_font(size, self.weight))


def page_header(parent: tk.Misc, title: str, subtitle: str) -> None:
    label(parent, title, "h1").pack(anchor="w")
    WrapLabel(parent, subtitle, "body", T.MUTED).pack(fill="x", pady=(px(T.XS), px(T.XL)))


def section_title(parent: tk.Misc, text: str, top: int = T.XL) -> tk.Label:
    title = label(parent, text, "h2")
    title.pack(anchor="w", pady=(px(top), px(T.SM + 2)))
    return title


def eyebrow(parent: tk.Misc, text: str, **kw) -> tk.Label:
    return label(parent, text.upper(), "eyebrow", T.MUTED, **kw)


def card_title(parent: tk.Misc, title: str, subtitle: str = "") -> None:
    """Heading at the top of a card."""
    label(parent, title, "h2").pack(anchor="w")
    if subtitle:
        WrapLabel(parent, subtitle, "small", T.MUTED).pack(fill="x", pady=(px(2), 0))
    tk.Frame(parent, bg=parent.cget("bg"), height=px(T.MD)).pack(fill="x")


def divider(parent: tk.Misc, pady: tuple[int, int] = (T.MD, T.MD)) -> None:
    tk.Frame(parent, bg=T.BORDER, height=1).pack(fill="x", pady=(px(pady[0]), px(pady[1])))


# ---- containers --------------------------------------------------------------------

class Card(tk.Frame):
    """Raised panel with a 1-px border. Put content in `card.body`."""

    HOVER_BORDER = T.mix(T.BORDER, T.ACCENT, 0.45)

    def __init__(self, parent: tk.Misc, *, padding: tuple[int, int] = (T.LG, T.LG), hover: bool = False) -> None:
        super().__init__(parent, bg=T.SURFACE, bd=0, highlightthickness=1,
                         highlightbackground=T.BORDER, highlightcolor=T.BORDER)
        self.body = tk.Frame(self, bg=T.SURFACE)
        self.body.pack(fill="both", expand=True, padx=px(padding[0]), pady=px(padding[1]))
        if hover:
            group = f"hover:card{id(self)}"
            bind_hover(self,
                       lambda: anim.fade_color(self._border, self.cget("highlightbackground"),
                                               self.HOVER_BORDER, group=group),
                       lambda: anim.fade_color(self._border, self.cget("highlightbackground"),
                                               T.BORDER, 220, group=group))

    def _border(self, color: str) -> None:
        self.configure(highlightbackground=color, highlightcolor=color)


class StatCard(Card):
    """Eyebrow title, big value and a muted note. Numeric values count up on animate()."""

    def __init__(self, parent: tk.Misc, title: str, value: float | str, note: str = "", *,
                 fmt: Callable[[float], str] = lambda v: f"{round(v):,}", accent: bool = False,
                 size: int = 20) -> None:
        super().__init__(parent, padding=(T.LG, T.MD + 2), hover=True)
        self.value, self.fmt = value, fmt
        text = value if isinstance(value, str) else fmt(value)
        eyebrow(self.body, title).pack(anchor="w")
        self.value_label = FitLabel(self.body, text, size, T.ACCENT if accent else T.TEXT, reference=text)
        self.value_label.pack(fill="x", pady=(px(T.XS), px(2)))
        if note:
            label(self.body, note, "small", T.MUTED).pack(anchor="w")

    def animate(self, group: str, delay: int = 0) -> None:
        if not isinstance(self.value, str):
            anim.count_up(self.value_label, self.value, self.fmt, group, delay=delay)


class ResponsiveGrid(tk.Frame):
    """Columns as many as fit (each >= min_width logical px), at most max_cols.

    Columns are equal width unless `weights` gives their proportions (used when all columns fit).
    """

    def __init__(self, parent: tk.Misc, min_width: int, max_cols: int, gap: int = T.MD,
                 weights: Sequence[int] | None = None) -> None:
        super().__init__(parent, bg=parent.cget("bg"))
        self.min_width, self.max_cols, self.gap = px(min_width), max_cols, px(gap)
        self.weights = weights
        self.items: list[tk.Widget] = []
        self.cols = 0
        self.bind("<Configure>", lambda e: self._reflow(e.width))

    def add(self, widget: tk.Widget) -> tk.Widget:
        self.items.append(widget)
        self._reflow(self.winfo_width(), force=True)
        return widget

    def _reflow(self, width: int, force: bool = False) -> None:
        cols = max(1, min(self.max_cols, (width + self.gap) // (self.min_width + self.gap)))
        if cols == self.cols and not force:
            return
        self.cols = cols
        # item columns are 0, 2, 4 ...; odd columns are fixed-width gaps
        for c in range(2 * self.max_cols):
            used = c < 2 * cols - 1
            if c % 2 == 0:
                weight = self.weights[c // 2] if self.weights and cols == self.max_cols else 1
                self.columnconfigure(c, weight=weight if used else 0, uniform="item" if used else "", minsize=0)
            else:
                self.columnconfigure(c, weight=0, uniform="", minsize=self.gap if used else 0)
        for i, widget in enumerate(self.items):
            row, col = divmod(i, cols)
            widget.grid(row=row, column=2 * col, sticky="nsew", pady=(self.gap if row else 0, 0))


# ---- scrolling page ----------------------------------------------------------------

class DarkScrollbar(tk.Canvas):
    """Slim rounded scrollbar that hides itself when everything fits."""

    def __init__(self, parent: tk.Misc, command: Callable[..., object]) -> None:
        super().__init__(parent, width=px(10), bg=T.BG, highlightthickness=0, bd=0)
        self.command = command
        self.first, self.last = 0.0, 1.0
        self.color = T.BORDER
        self._drag: tuple[int, float] | None = None
        self.bind("<Configure>", lambda _e: self._redraw())
        group = f"hover:sb{id(self)}"
        bind_hover(self, lambda: anim.fade_color(self._recolor, self.color, T.SUBTLE, group=group),
                   lambda: anim.fade_color(self._recolor, self.color, T.BORDER, group=group))
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._motion)
        self.bind("<ButtonRelease-1>", lambda _e: setattr(self, "_drag", None))

    def set(self, first: str | float, last: str | float) -> None:
        self.first, self.last = float(first), float(last)
        self._redraw()

    def _recolor(self, color: str) -> None:
        self.color = color
        self._redraw()

    def _thumb(self) -> tuple[float, float]:
        h = self.winfo_height()
        size = max((self.last - self.first) * h, px(36))
        top = self.first / max(1 - (self.last - self.first), 1e-9) * (h - size)
        return top, top + size

    def _redraw(self) -> None:
        self.delete("all")
        if self.last - self.first >= 0.999:
            return
        y1, y2 = self._thumb()
        capsule(self, px(2), y1, self.winfo_width() - px(2), y2, self.color)

    def _press(self, event: tk.Event) -> None:
        y1, y2 = self._thumb()
        if not y1 <= event.y <= y2:            # click on the track: jump there
            span = self.last - self.first
            self.command("moveto", event.y / max(self.winfo_height(), 1) - span / 2)
        self._drag = (event.y, self.first)

    def _motion(self, event: tk.Event) -> None:
        if self._drag:
            y0, first0 = self._drag
            y1, y2 = self._thumb()
            track = max(self.winfo_height() - (y2 - y1), 1)
            self.command("moveto", first0 + (event.y - y0) / track * (1 - (self.last - self.first)))


class ScrollPage(tk.Frame):
    """A page: centred content column (max width) with smooth wheel scrolling.

    Subclasses fill `self.body` and may override on_show() (intro animations,
    run in the animation group `self.key`) and on_return() (Enter key).
    """

    PAD_X, PAD_Y = T.XXL, 28

    def __init__(self, parent: tk.Misc, key: str) -> None:
        super().__init__(parent, bg=T.BG)
        self.key = key
        self.canvas = tk.Canvas(self, bg=T.BG, highlightthickness=0, bd=0, yscrollincrement=1)
        self.scrollbar = DarkScrollbar(self, self._scrollbar_command)
        self.scrollbar.pack(side="right", fill="y", padx=(0, px(3)), pady=px(4))
        self.canvas.pack(side="left", fill="both", expand=True)
        self.holder = tk.Frame(self.canvas, bg=T.BG)
        self.body = tk.Frame(self.holder, bg=T.BG)
        self.body.pack(fill="both", expand=True, padx=px(self.PAD_X), pady=px(self.PAD_Y))
        self._window = self.canvas.create_window(0, 0, window=self.holder, anchor="n")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.bind("<Configure>", self._on_resize)
        self.holder.bind("<Configure>", lambda _e: self._update_region())
        self._target = 0.0
        self._job: str | None = None

    # layout
    def _on_resize(self, event: tk.Event) -> None:
        width = min(event.width, px(T.CONTENT_MAX_WIDTH + 2 * self.PAD_X))
        self.canvas.coords(self._window, event.width / 2, 0)
        self.canvas.itemconfigure(self._window, width=width)
        self._update_region()

    def _content_height(self) -> int:
        return max(self.holder.winfo_height(), self.canvas.winfo_height())

    def _update_region(self) -> None:
        self.canvas.configure(scrollregion=(0, 0, self.canvas.winfo_width(), self._content_height()))

    # scrolling
    def _scrollbar_command(self, *args: object) -> None:
        self._stop_smooth()
        self.canvas.yview(*args)

    def _stop_smooth(self) -> None:
        if self._job:
            self.after_cancel(self._job)
            self._job = None

    def on_wheel(self, notches: float) -> None:
        """Scroll by mouse-wheel notches (positive = down), eased."""
        max_top = self._content_height() - self.canvas.winfo_height()
        if max_top <= 0:
            return
        if self._job is None:
            self._target = self.canvas.canvasy(0)
        self._target = min(max(self._target + notches * px(110), 0), max_top)
        if self._job is None:
            self._smooth_step()

    def scroll_into_view(self, widget: tk.Widget, margin: int = T.XL) -> None:
        """Smoothly scroll so the whole widget (or as much as fits) is visible."""
        self.update_idletasks()
        top = widget.winfo_rooty() - self.holder.winfo_rooty()
        bottom = top + widget.winfo_height()
        view_top, view_h = self.canvas.canvasy(0), self.canvas.winfo_height()
        max_top = max(self._content_height() - view_h, 0)
        if bottom + px(margin) > view_top + view_h:
            target = min(bottom + px(margin) - view_h, top - px(margin))
        elif top < view_top:
            target = top - px(margin)
        else:
            return
        self._target = min(max(target, 0), max_top)
        if self._job is None:
            self._smooth_step()

    def _smooth_step(self) -> None:
        current = self.canvas.canvasy(0)
        diff = self._target - current
        if abs(diff) < 1:
            self.canvas.yview_moveto(self._target / self._content_height())
            self._job = None
            return
        step = diff * 0.2 if abs(diff * 0.2) >= 1 else (1 if diff > 0 else -1)
        self.canvas.yview_moveto((current + step) / self._content_height())
        self._job = self.after(anim.FRAME_MS, self._smooth_step)

    # hooks
    def on_show(self) -> None:
        """Start the page's intro animations (group = self.key)."""

    def on_return(self) -> None:
        """Enter key pressed while this page is visible."""


# ---- inputs & buttons -------------------------------------------------------------

class Button(tk.Canvas):
    """Rounded button with an animated hover.

    variant: 'primary' (emerald), 'secondary' (filled dark) or 'outline' (border only).
    icon: optional 'upload' or 'ball' drawn before the text. glow: soft emerald halo (primary).
    """

    ICON_W = 14

    def __init__(self, parent: tk.Misc, text: str, command: Callable[[], object], *,
                 variant: str = "primary", height: int = 44, pad_x: int | None = None,
                 role: str = "button", icon: str | None = None, glow: bool = False) -> None:
        self.font = T.font(role)
        bg = parent.cget("bg")
        self.margin = px(5) if glow else 0
        content = self.font.measure(text) + (px(self.ICON_W + 8) if icon else 0)
        width = content + 2 * px(pad_x) + 2 * self.margin if pad_x is not None else 0
        super().__init__(parent, height=px(height) + 2 * self.margin, width=width, bg=bg,
                         highlightthickness=0, bd=0, cursor="hand2")
        self.text, self.command, self.icon, self.glow, self.bg = text, command, icon, glow, bg
        self.variant = variant
        if variant == "primary":
            self.idle, self.hover, self.fg_idle, self.fg_hover = T.ACCENT, T.ACCENT_HOVER, T.ON_ACCENT, T.ON_ACCENT
        elif variant == "outline":
            self.idle, self.hover, self.fg_idle, self.fg_hover = bg, T.mix(bg, T.ACCENT, 0.1), T.TEXT, T.TEXT
        else:
            self.idle, self.hover = T.INPUT, T.mix(T.INPUT, T.ACCENT, 0.2)
            self.fg_idle, self.fg_hover = T.TEXT, T.ACCENT
        self.fill, self.hovering = self.idle, False
        self._group = f"hover:btn{id(self)}"
        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Enter>", lambda _e: self._hover(True))
        self.bind("<Leave>", lambda _e: self._hover(False))
        self.bind("<ButtonPress-1>", lambda _e: self._set(T.mix(self.hover, T.BG, 0.25)))
        self.bind("<ButtonRelease-1>", self._release)

    def _hover(self, on: bool) -> None:
        self.hovering = on
        anim.fade_color(self._set, self.fill, self.hover if on else self.idle, 140 if on else 200, self._group)

    def _release(self, event: tk.Event) -> None:
        inside = 0 <= event.x <= self.winfo_width() and 0 <= event.y <= self.winfo_height()
        self._set(self.hover if inside else self.idle)
        if inside:
            self.command()

    def _set(self, fill: str) -> None:
        self.fill = fill
        self._redraw()

    def _redraw(self) -> None:
        w, h, m = self.winfo_width(), self.winfo_height(), self.margin
        self.delete("all")
        r = px(T.RADIUS - 2)
        if self.glow:   # halo: rings fading into the background
            for k, strength in ((5, 0.10), (3, 0.2), (1.5, 0.35)):
                g = px(k)
                round_rect(self, m - g, m - g, w - m + g, h - m + g, r + g, outline="",
                           fill=T.mix(self.bg, self.fill, strength))
        outline = self.fill
        if self.variant == "outline":
            outline = T.mix(T.BORDER, T.ACCENT, 0.6) if self.hovering else T.mix(T.BORDER, T.MUTED, 0.25)
        round_rect(self, m, m, w - m - 1, h - m - 1, r, fill=self.fill, outline=outline, width=px(1))  # -1: keep the stroke inside the canvas
        fg = self.fg_hover if self.hovering else self.fg_idle
        text_w = self.font.measure(self.text)
        if not self.icon:
            self.create_text(w / 2, h / 2, text=self.text, font=self.font, fill=fg)
            return
        icon_w = px(self.ICON_W)
        left = (w - text_w - icon_w - px(8)) / 2
        self._draw_icon(left, h / 2, fg)
        self.create_text(left + icon_w + px(8), h / 2, text=self.text, font=self.font, fill=fg, anchor="w")

    def _draw_icon(self, x: float, y: float, color: str) -> None:
        s = px(self.ICON_W) / 14
        line = {"fill": color, "width": max(px(1.5), 1), "capstyle": "round", "joinstyle": "round"}

        def p(*pts: float) -> list[float]:
            return [x + pts[i] * s if i % 2 == 0 else y + (pts[i] - 7) * s for i in range(len(pts))]

        if self.icon == "upload":
            self.create_line(*p(1, 9, 1, 13, 13, 13, 13, 9), **line)
            self.create_line(*p(7, 10, 7, 1.5), **line)
            self.create_line(*p(3.5, 5, 7, 1.5, 10.5, 5), **line)
        elif self.icon == "ball":
            self.create_oval(*p(0.5, 0.5, 13.5, 13.5), outline=color, width=max(px(1.5), 1))
            pts = []
            for i, a in enumerate(range(0, 360, 72)):
                pts += [7 + 2.6 * math.sin(math.radians(a)), 7 - 2.6 * math.cos(math.radians(a))]
            self.create_polygon(*p(*pts), fill=color, outline=color)
            for a in range(0, 360, 72):
                c, d = math.sin(math.radians(a)), -math.cos(math.radians(a))
                self.create_line(*p(7 + 2.6 * c, 7 + 2.6 * d, 7 + 6.3 * c, 7 + 6.3 * d), **line)


class Badge(tk.Canvas):
    """Small rounded pill: 'BEST', '✓ Ground Truth: Defender' ... set() changes it in place."""

    def __init__(self, parent: tk.Misc, text: str = "", fg: str = T.ACCENT_HOVER, fill: str = T.ACCENT_DARK,
                 border: str | None = None, role: str = "eyebrow", pad: tuple[int, int] = (7, 3)) -> None:
        self.font, self.pad = T.font(role), pad
        super().__init__(parent, bg=parent.cget("bg"), highlightthickness=0, bd=0,
                         height=self.font.metrics("linespace") + 2 * px(pad[1]))
        self.text = ""
        self.set(text, fg, fill, border)

    def set(self, text: str, fg: str, fill: str, border: str | None = None) -> None:
        self.text = text
        w = self.font.measure(text) + 2 * px(self.pad[0])
        h = int(self.cget("height"))
        self.configure(width=w)
        self.delete("all")
        round_rect(self, 0, 0, w - 1, h - 1, h / 2, fill=fill, outline=border or fill, width=px(1))
        self.create_text(w / 2, h / 2, text=text, font=self.font, fill=fg)


class LinkButton(tk.Label):
    """Text-only action (e.g. 'Clear') that brightens on hover."""

    def __init__(self, parent: tk.Misc, text: str, command: Callable[[], object], *,
                 color: str = T.MUTED, hover: str = T.TEXT) -> None:
        super().__init__(parent, text=text, font=T.font("small_bold"), fg=color,
                         bg=parent.cget("bg"), bd=0, padx=px(T.SM), pady=px(T.XS), cursor="hand2")
        group = f"hover:link{id(self)}"
        self.bind("<Enter>", lambda _e: anim.fade_color(lambda c: self.configure(fg=c),
                                                         self.cget("fg"), hover, 140, group))
        self.bind("<Leave>", lambda _e: anim.fade_color(lambda c: self.configure(fg=c),
                                                         self.cget("fg"), color, 200, group))
        self.bind("<Button-1>", lambda _e: command())


class RoundedEntry(tk.Canvas):
    """Dark rounded text input with a placeholder and an error state."""

    def __init__(self, parent: tk.Misc, placeholder: str = "", height: int = 40,
                 on_change: Callable[[], None] | None = None,
                 on_blur: Callable[[], None] | None = None) -> None:
        super().__init__(parent, height=px(height), bg=parent.cget("bg"), highlightthickness=0,
                         bd=0, cursor="xterm")
        self.placeholder = placeholder
        self.placeholder_on = True
        self.focused = self.hovered = self.error = False
        self.entry = tk.Entry(self, bd=0, relief="flat", bg=T.INPUT, fg=T.SUBTLE,
                              insertbackground=T.TEXT, highlightthickness=0, font=T.font("body"),
                              disabledbackground=T.INPUT, selectbackground=T.ACCENT_DARK,
                              selectforeground=T.TEXT)
        self.entry.insert(0, placeholder)
        self._window = self.create_window(px(T.MD), px(height) // 2, window=self.entry, anchor="w")
        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Button-1>", lambda _e: self.entry.focus_set())
        self.entry.bind("<FocusIn>", self._focus_in)
        self.entry.bind("<FocusOut>", self._focus_out)
        bind_hover(self, lambda: self._hover(True), lambda: self._hover(False))
        if on_change:
            self.entry.bind("<KeyRelease>", lambda e: on_change() if e.keysym != "Return" else None)
        self.on_blur = on_blur

    def _hover(self, value: bool) -> None:
        self.hovered = value
        self._redraw()

    def _redraw(self) -> None:
        w, h = self.winfo_width(), self.winfo_height()
        self.delete("shape")
        if self.error:
            outline = T.ERROR
        elif self.focused:
            outline = T.ACCENT
        elif self.hovered:
            outline = T.mix(T.INPUT, T.ACCENT, 0.35)
        else:
            outline = T.INPUT
        round_rect(self, 1, 1, w - 1, h - 1, px(9), fill=T.INPUT, outline=outline, width=px(1.5),
                   tags="shape")
        self.tag_lower("shape")
        self.itemconfigure(self._window, width=max(w - 2 * px(T.MD), 10))

    def _focus_in(self, _e: tk.Event) -> None:
        self.focused = True
        if self.placeholder_on:
            self.entry.delete(0, "end")
            self.entry.configure(fg=T.TEXT)
            self.placeholder_on = False
        self._redraw()

    def _focus_out(self, _e: tk.Event) -> None:
        self.focused = False
        if not self.entry.get().strip():
            self._show_placeholder()
        self._redraw()
        if self.on_blur:
            self.on_blur()

    def _show_placeholder(self) -> None:
        self.entry.delete(0, "end")
        self.entry.insert(0, self.placeholder)
        self.entry.configure(fg=T.SUBTLE)
        self.placeholder_on = True

    def get(self) -> str:
        return "" if self.placeholder_on else self.entry.get().strip()

    def set(self, value: str) -> None:
        self.entry.delete(0, "end")
        self.entry.insert(0, value)
        self.entry.configure(fg=T.TEXT)
        self.placeholder_on = False

    def clear(self) -> None:
        self._show_placeholder()
        self.set_error(False)

    def set_error(self, error: bool) -> None:
        if error != self.error:
            self.error = error
            self._redraw()

    def focus(self) -> None:
        self.entry.focus_set()


class MetricSlider(tk.Frame):
    """One statistic: name, valid range, an editable readout with its unit, and a slider.

    Dragging the slider or typing in the readout both call on_change(). A readout that is
    empty, not a number or out of range shows its message in place of the range hint.
    """

    def __init__(self, parent: tk.Misc, name: str, unit: str, bounds: tuple[float, float], *,
                 decimals: int = 2, value: float | None = None,
                 on_change: Callable[[], None] | None = None) -> None:
        bg = parent.cget("bg")
        super().__init__(parent, bg=bg)
        self.lo, self.hi = float(bounds[0]), float(bounds[1])
        self.decimals, self.on_change = decimals, on_change
        self.error = False
        self._bg, self._message = bg, ""
        self.hint_text = f"Valid {self.lo:g}–{self.hi:g}"
        self._frac = 0.0
        self._dragging = self._hovered = False

        # name ............ [value] unit       (the value is an entry: click it to type)
        head = tk.Frame(self, bg=bg)
        head.pack(fill="x")
        label(head, name, "small").pack(side="left")
        label(head, unit, "small", T.MUTED).pack(side="right", padx=(px(3), 0))
        self.entry = tk.Entry(head, width=7, justify="right", bd=0, relief="flat", bg=bg, fg=T.TEXT,
                              insertbackground=T.TEXT, font=T.font("body_bold"), highlightthickness=1,
                              highlightbackground=bg, highlightcolor=T.ACCENT,
                              selectbackground=T.ACCENT_DARK, selectforeground=T.TEXT)
        self.entry.pack(side="right")
        self.entry.bind("<KeyRelease>", self._typed)
        self.entry.bind("<FocusOut>", lambda _e: self._tidy())
        self.entry.bind("<Up>", lambda _e: self._nudge(1))
        self.entry.bind("<Down>", lambda _e: self._nudge(-1))
        self.entry.bind("<Enter>", lambda _e: self._entry_border(True))
        self.entry.bind("<Leave>", lambda _e: self._entry_border(False))

        # slider ...................... Valid lo–hi   (the hint shows the error when there is one)
        row = tk.Frame(self, bg=bg)
        row.pack(fill="x")
        # fixed width: the longest message ("Must be 140–220") must not resize the slider
        self.hint = label(row, self.hint_text, "small", T.SUBTLE, width=15, anchor="e")
        self.hint.pack(side="right")
        self.track = tk.Canvas(row, height=px(20), bg=bg, highlightthickness=0, bd=0, cursor="hand2",
                               takefocus=0)
        self.track.pack(side="left", fill="x", expand=True, padx=(0, px(T.SM)))
        self.track.bind("<Configure>", lambda _e: self._draw())
        self.track.bind("<ButtonPress-1>", self._drag)
        self.track.bind("<B1-Motion>", self._drag)
        self.track.bind("<ButtonRelease-1>", lambda _e: self._end_drag())
        bind_hover(self.track, lambda: self._hover(True), lambda: self._hover(False))
        if value is not None:
            self.set(value)

    # ---- value ------------------------------------------------------------------
    def fmt(self, value: float) -> str:
        return f"{value:.{self.decimals}f}"

    def set(self, value: float, notify: bool = False) -> None:
        """Show a value (rounded to this metric's decimals) on the readout and the slider."""
        self.set_text(self.fmt(value), notify)

    def set_text(self, text: str, notify: bool = False) -> None:
        self.entry.delete(0, "end")
        self.entry.insert(0, text)
        self._sync(show_errors=True)
        if notify and self.on_change:
            self.on_change()

    def raw(self) -> str:
        return self.entry.get().strip()

    def value(self, show_errors: bool = True) -> float | None:
        """The validated number, or None (the reason is shown when show_errors)."""
        raw = self.raw()
        if not raw:
            return self._fail("Required", show_errors)
        try:
            number = float(raw.replace(",", "."))
        except ValueError:
            number = math.nan
        if not math.isfinite(number):
            return self._fail("Enter a number", show_errors)
        if not self.lo <= number <= self.hi:
            return self._fail(f"Must be {self.lo:g}–{self.hi:g}", show_errors)
        if show_errors:
            self.set_error("")
        return number

    def _fail(self, message: str, show: bool) -> None:
        if show:
            self.set_error(message)
        return None

    def set_error(self, message: str) -> None:
        if message == self._message:       # called on every drag step: skip needless re-layouts
            return
        self._message, self.error = message, bool(message)
        self.hint.configure(text=message or self.hint_text, fg=T.ERROR if message else T.SUBTLE)
        self.entry.configure(highlightbackground=T.ERROR if message else self._bg,
                             highlightcolor=T.ERROR if message else T.ACCENT)
        self._draw()

    def _entry_border(self, hover: bool) -> None:
        if not self.error:
            self.entry.configure(highlightbackground=T.mix(self._bg, T.ACCENT, 0.4) if hover else self._bg)

    def focus(self) -> None:
        self.entry.focus_set()
        self.entry.select_range(0, "end")

    # ---- events -----------------------------------------------------------------
    def _sync(self, show_errors: bool) -> None:
        number = self.value(show_errors)
        if number is not None:
            self._frac = (number - self.lo) / (self.hi - self.lo) if self.hi > self.lo else 0.0
        self._draw()

    def _typed(self, event: tk.Event) -> None:
        if event.keysym in ("Return", "KP_Enter", "Tab", "Up", "Down", "Shift_L", "Shift_R"):
            return
        self._sync(show_errors=True)
        if self.on_change:
            self.on_change()

    def _tidy(self) -> None:
        number = self.value(show_errors=True)
        if number is not None and self.raw() != self.fmt(number):
            self.set(number)

    def _nudge(self, direction: int) -> str:
        number = self.value(show_errors=False)
        start = number if number is not None else self.lo
        step = 10 ** -self.decimals
        self.set(min(max(start + direction * step, self.lo), self.hi), notify=True)
        return "break"

    def _drag(self, event: tk.Event) -> None:
        self._dragging = True
        left, right = self._ends()
        frac = min(max((event.x - left) / max(right - left, 1), 0.0), 1.0)
        value = round(self.lo + frac * (self.hi - self.lo), self.decimals)
        if self.fmt(value) != self.raw():
            self.set(value, notify=True)
        self._frac = frac if self.hi == self.lo else (value - self.lo) / (self.hi - self.lo)
        self._draw()

    def _end_drag(self) -> None:
        self._dragging = False
        self._draw()

    def _hover(self, on: bool) -> None:
        self._hovered = on
        self._draw()

    # ---- drawing ----------------------------------------------------------------
    def _ends(self) -> tuple[float, float]:
        knob = px(10)              # room for the knob's glow ring at both ends
        return knob, self.track.winfo_width() - knob

    def _draw(self) -> None:
        c = self.track
        c.delete("all")
        left, right = self._ends()
        if right <= left:
            return
        bg = self._bg
        y, half = c.winfo_height() / 2, px(2)
        x = left + (right - left) * self._frac
        fill = T.ERROR if self.error else T.ACCENT
        capsule(c, left, y - half, right, y + half, T.mix(bg, T.TEXT, 0.09))
        if x - left >= 1:
            capsule(c, left, y - half - px(1.5), x, y + half + px(1.5), T.mix(bg, fill, 0.22))   # glow
            capsule(c, left, y - half, x, y + half, fill)
        active = self._hovered or self._dragging
        r = px(7 if active else 6)
        ring = r + px(3 if active else 2)
        c.create_oval(x - ring, y - ring, x + ring, y + ring, outline="",
                      fill=T.mix(bg, fill, 0.32 if active else 0.2))
        c.create_oval(x - r, y - r, x + r, y + r, fill=T.mix(fill, T.TEXT, 0.45), outline=fill, width=px(2))


class Dropdown(tk.Canvas):
    """Rounded select field with a themed pop-up list (replaces ttk.Combobox).

    `variable` holds the chosen value; `badges` puts a small pill (e.g. BEST) after an item.
    Keys: Space / Down open the list; Up / Down move, Enter picks, Esc closes.
    """

    ROW_H, PAD, HEIGHT = 34, 5, 40

    def __init__(self, parent: tk.Misc, values: Sequence[str], variable: tk.StringVar, *,
                 command: Callable[[str], None] | None = None, badges: dict[str, str] | None = None,
                 width: int | None = None, height: int = HEIGHT) -> None:
        self.values, self.variable, self.command = list(values), variable, command
        self.badges = badges or {}
        self.font, self.badge_font = T.font("body"), T.font("eyebrow")
        natural = max(self.font.measure(v) + self._badge_w(v) for v in self.values) + px(2 * T.MD + 36)
        super().__init__(parent, height=px(height), width=px(width) if width else natural,
                         bg=parent.cget("bg"), highlightthickness=0, bd=0, cursor="hand2", takefocus=1)
        self.hovered = self.focused = False
        self.menu: tk.Canvas | None = None
        self.active = 0
        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Button-1>", lambda _e: self.toggle())
        self.bind("<FocusIn>", lambda _e: self._state(focused=True))
        self.bind("<FocusOut>", lambda _e: self._state(focused=False))
        for key in ("<space>", "<Down>", "<Alt-Down>"):
            self.bind(key, lambda _e: (self.open(), "break")[1])
        bind_hover(self, lambda: self._state(hovered=True), lambda: self._state(hovered=False))
        variable.trace_add("write", lambda *_: self._redraw())

    # ---- closed field -----------------------------------------------------------
    def _badge_w(self, value: str) -> int:
        text = self.badges.get(value)
        return self.badge_font.measure(text) + px(T.SM + 2 * 6) if text else 0

    def _state(self, **kw: bool) -> None:
        for name, value in kw.items():
            setattr(self, name, value)
        self._redraw()

    def _draw_badge(self, canvas: tk.Canvas, x: float, y: float, text: str) -> None:
        w = self.badge_font.measure(text) + px(12)
        h = px(18)
        round_rect(canvas, x, y - h / 2, x + w, y + h / 2, h / 2, fill=T.ACCENT_DARK, outline=T.ACCENT_DARK)
        canvas.create_text(x + w / 2, y, text=text, font=self.badge_font, fill=T.ACCENT_HOVER)

    def _chevron(self, canvas: tk.Canvas, x: float, y: float, up: bool, color: str) -> None:
        d = px(4)
        dy = -d / 2 if up else d / 2
        canvas.create_line(x - d, y - dy, x, y + dy, x + d, y - dy, fill=color, width=px(1.6),
                           capstyle="round", joinstyle="round")

    def _redraw(self) -> None:
        w, h = self.winfo_width(), self.winfo_height()
        self.delete("all")
        is_open = self.menu is not None
        if is_open or self.focused:
            outline = T.ACCENT
        elif self.hovered:
            outline = T.mix(T.INPUT, T.ACCENT, 0.35)
        else:
            outline = T.mix(T.BORDER, T.MUTED, 0.25)
        fill = T.mix(self.cget("bg"), T.ACCENT, 0.05) if self.hovered or is_open else self.cget("bg")
        round_rect(self, 1, 1, w - 1, h - 1, px(9), fill=fill, outline=outline, width=px(1.2))
        value = self.variable.get()
        x = px(T.MD + 2)
        self.create_text(x, h / 2, text=value, font=self.font, fill=T.TEXT, anchor="w")
        if value in self.badges:
            self._draw_badge(self, x + self.font.measure(value) + px(T.SM), h / 2, self.badges[value])
        self._chevron(self, w - px(T.MD + 6), h / 2, is_open, T.TEXT if self.hovered or is_open else T.MUTED)

    # ---- pop-up list ------------------------------------------------------------
    def toggle(self) -> None:
        if self.menu:
            self.close()
        else:
            self.open()

    def open(self) -> None:
        if self.menu or not self.values:
            return
        top = self.winfo_toplevel()
        self.active = self.values.index(self.variable.get()) if self.variable.get() in self.values else 0
        height = len(self.values) * px(self.ROW_H) + 2 * px(self.PAD)
        below = top.winfo_rooty() + top.winfo_height() - (self.winfo_rooty() + self.winfo_height())
        above = self.winfo_rooty() - top.winfo_rooty()
        down = below >= height + px(T.SM) or below >= above
        # a child of the toplevel placed relative to this field: drawn above every page, follows resizes
        self.menu = menu = tk.Canvas(top, bg=self.cget("bg"), highlightthickness=0, bd=0, takefocus=1,
                                     height=height)
        gap = px(T.XS + 2)
        if down:
            menu.place(in_=self, x=0, rely=1.0, y=gap, relwidth=1.0, height=1)
        else:
            menu.place(in_=self, x=0, rely=0.0, y=-gap, relwidth=1.0, height=1, anchor="sw")
        tk.Misc.lift(menu)          # Canvas.lift would raise canvas items, not the widget
        menu.bind("<Configure>", lambda _e: self._draw_menu())
        menu.bind("<Motion>", self._menu_motion)
        menu.bind("<ButtonPress-1>", self._menu_click)
        for key in ("<MouseWheel>", "<Button-4>", "<Button-5>"):   # the page would scroll away from it
            menu.bind(key, lambda _e: (self.close(), "break")[1])
        menu.bind("<Up>", lambda _e: (self._move(-1), "break")[1])
        menu.bind("<Down>", lambda _e: (self._move(1), "break")[1])
        for key in ("<Return>", "<KP_Enter>", "<space>"):
            menu.bind(key, lambda _e: (self.pick(self.active), "break")[1])
        menu.bind("<Escape>", lambda _e: (self.close(), "break")[1])
        menu.bind("<Tab>", lambda _e: (self.close(), "break")[1])
        menu.focus_set()
        try:
            menu.grab_set()          # an outside click closes the list instead of reaching other widgets
        except tk.TclError:
            pass
        anim.tween(140, lambda t: menu.winfo_exists() and menu.place_configure(height=max(1, round(height * t))),
                   group=f"dropdown{id(self)}")
        self._redraw()

    def close(self, refocus: bool = True) -> None:
        if not self.menu:
            return
        anim.cancel(f"dropdown{id(self)}")
        menu, self.menu = self.menu, None
        menu.grab_release()
        menu.destroy()
        if refocus:
            self.focus_set()
        self._redraw()

    def pick(self, index: int) -> None:
        value = self.values[index]
        changed = value != self.variable.get()
        self.close()
        if changed:
            self.variable.set(value)
            if self.command:
                self.command(value)

    def _row_at(self, y: float) -> int | None:
        i = int((y - px(self.PAD)) // px(self.ROW_H))
        return i if 0 <= i < len(self.values) and y >= px(self.PAD) else None

    def _menu_motion(self, event: tk.Event) -> None:
        inside = 0 <= event.x < self.menu.winfo_width()
        i = self._row_at(event.y) if inside else None
        if i is not None and i != self.active:
            self.active = i
            self._draw_menu()

    def _menu_click(self, event: tk.Event) -> str:
        menu = self.menu
        inside = 0 <= event.x < menu.winfo_width() and 0 <= event.y < menu.winfo_height()
        i = self._row_at(event.y) if inside else None
        if i is not None:
            self.pick(i)
        elif not inside:
            self.close(refocus=False)
        return "break"

    def _move(self, step: int) -> None:
        self.active = (self.active + step) % len(self.values)
        self._draw_menu()

    def _draw_menu(self) -> None:
        menu = self.menu
        if menu is None:
            return
        w, h = menu.winfo_width(), int(menu.cget("height"))
        menu.delete("all")
        fill = T.mix(T.INPUT, T.BG, 0.15)
        round_rect(menu, 1, 1, w - 1, h - 1, px(10), fill=fill, outline=T.mix(T.INPUT, T.MUTED, 0.3),
                   width=px(1))
        current = self.variable.get()
        for i, value in enumerate(self.values):
            top = px(self.PAD) + i * px(self.ROW_H)
            mid = top + px(self.ROW_H) / 2
            if i == self.active:
                round_rect(menu, px(self.PAD), top + 1, w - px(self.PAD), top + px(self.ROW_H) - 1, px(7),
                           fill=T.mix(fill, T.ACCENT, 0.16), outline="")
            selected = value == current
            x = px(T.MD + 2)
            menu.create_text(x, mid, text=value, anchor="w", fill=T.ACCENT if selected else T.TEXT,
                             font=T.font("body_bold") if selected else self.font)
            text_w = (T.font("body_bold") if selected else self.font).measure(value)
            if value in self.badges:
                self._draw_badge(menu, x + text_w + px(T.SM), mid, self.badges[value])
            if selected:   # check mark
                cx = w - px(T.MD + 6)
                d = px(4)
                menu.create_line(cx - d, mid, cx - d / 3, mid + d * 0.7, cx + d, mid - d * 0.7, fill=T.ACCENT,
                                 width=px(1.8), capstyle="round", joinstyle="round")


# ---- table ---------------------------------------------------------------------

class Table(tk.Frame):
    """Header + rows of text. Optional hover highlight, click-to-select and an accent column."""

    SELECTED_BG = T.mix(T.SURFACE, T.ACCENT, 0.12)

    def __init__(self, parent: tk.Misc, columns: Sequence[str], rows: Sequence[Sequence[str]], *,
                 weights: Sequence[int] | None = None, on_click: Callable[[int], None] | None = None,
                 accent_col: int | None = None, role: str = "body", row_pad: int = 6,
                 bold_first: bool = True, cell_pad: int = T.MD) -> None:
        super().__init__(parent, bg=T.SURFACE)
        self.on_click, self.accent_col, self.role, self.bold_first = on_click, accent_col, role, bold_first
        self.selected: int | None = None
        self.hovered: int | None = None
        self.cells: list[list[tk.Label]] = []
        weights = weights or [1] * len(columns)
        for c, title in enumerate(columns):
            self.columnconfigure(c, weight=weights[c])
            label(self, title, "small_bold", T.MUTED, anchor="w" if c == 0 else "e", padx=px(cell_pad)).grid(
                row=0, column=c, sticky="ew", pady=(0, px(T.XS)))
        for r, values in enumerate(rows):
            row_cells = []
            for c, text in enumerate(values):
                cell = label(self, text, role, T.TEXT, anchor="w" if c == 0 else "e",
                             padx=px(cell_pad), pady=px(row_pad),
                             cursor="hand2" if on_click else "")
                cell.grid(row=r + 1, column=c, sticky="nsew")
                row_cells.append(cell)
                if on_click:
                    cell.bind("<Button-1>", lambda _e, i=r: on_click(i))
                    cell.bind("<Enter>", lambda _e, i=r: self._hover(i))
                    cell.bind("<Leave>", lambda _e, i=r: self._unhover(i))
            self.cells.append(row_cells)
        self._restyle_all()

    def _bg(self, i: int) -> str:
        if i == self.selected:
            return self.SELECTED_BG
        return T.SURFACE_HOVER if i == self.hovered else T.SURFACE

    def _paint(self, i: int, bg: str) -> None:
        for cell in self.cells[i]:
            cell.configure(bg=bg)

    def _style(self, i: int) -> None:
        selected = i == self.selected
        for c, cell in enumerate(self.cells[i]):
            bold = selected or (self.bold_first and c == 0)
            size, _ = T.TYPE[self.role]
            cell.configure(font=T.sized_font(size, "bold" if bold else "normal"),
                           fg=T.ACCENT if selected and c == self.accent_col else T.TEXT)
        self._paint(i, self._bg(i))

    def _restyle_all(self) -> None:
        for i in range(len(self.cells)):
            self._style(i)

    def _hover(self, i: int) -> None:
        self.hovered = i
        anim.fade_color(lambda col: self._paint(i, col), self.cells[i][0].cget("bg"), self._bg(i), 120,
                        group=f"hover:row{id(self)}:{i}")

    def _unhover(self, i: int) -> None:
        if pointer_inside_any(self.cells[i]):
            return
        if self.hovered == i:
            self.hovered = None
        anim.fade_color(lambda col: self._paint(i, col), self.cells[i][0].cget("bg"), self._bg(i), 200,
                        group=f"hover:row{id(self)}:{i}")

    def select(self, i: int | None) -> None:
        self.selected = i
        self._restyle_all()


def pointer_inside_any(widgets: Sequence[tk.Misc]) -> bool:
    return any(pointer_inside(w) for w in widgets)
