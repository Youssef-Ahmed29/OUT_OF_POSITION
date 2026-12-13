"""Borderless splash screen with a real progress bar, fades and an error state."""
from __future__ import annotations

import tkinter as tk
from typing import Callable

from PIL import Image, ImageDraw, ImageTk

from . import animations as anim
from . import assets
from . import theme as T
from .theme import px
from .widgets import Button, capsule, round_rect

KEY = "#010203"  # transparent colour outside the rounded corners (near-black, so edges stay clean)


class Splash(tk.Toplevel):
    WIDTH, FOOTER, RADIUS = 440, 74, 24

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master, bg=KEY)
        self.overrideredirect(True)
        self.attributes("-topmost", True)
        for option, value in (("-alpha", 0.0), ("-transparentcolor", KEY)):
            try:
                self.attributes(option, value)
            except tk.TclError:      # not supported on this platform: plain square splash
                pass

        w = px(self.WIDTH)
        card = assets.splash_card()
        art = assets.fit(card, w, 10 * w) if card else None
        self.art_h = art.height if art else px(220)
        self.w, self.h = w, self.art_h + px(self.FOOTER)
        self.panel = "#%02x%02x%02x" % art.getpixel((w // 2, art.height - 3)) if art else T.SURFACE

        base = Image.new("RGB", (self.w, self.h), self.panel)
        if art:  # the card's own rounded bottom corners would show the page behind it: mask them out
            base.paste(art, (0, 0), assets.rounded_mask(art.size, round(art.width * 0.075)))
        else:
            ImageDraw.Draw(base).text((px(28), px(90)), "OUT OF POSITION", fill=T.TEXT)
        framed = Image.new("RGB", (self.w, self.h), KEY)
        framed.paste(base, (0, 0), assets.rounded_mask((self.w, self.h), px(self.RADIUS)))
        self._photo = ImageTk.PhotoImage(framed)

        self.canvas = tk.Canvas(self, width=self.w, height=self.h, bg=KEY, highlightthickness=0, bd=0)
        self.canvas.pack()
        self.canvas.create_image(0, 0, image=self._photo, anchor="nw")
        x0, x1, y = px(28), self.w - px(28), self.art_h + px(10)
        self.status = self.canvas.create_text(x0, y, text="Starting…", anchor="nw", fill=T.MUTED,
                                              font=T.font("small"), tags="footer")
        self.percent = self.canvas.create_text(x1, y, text="0%", anchor="ne", fill=T.ACCENT,
                                               font=T.font("small_bold"), tags="footer")
        bar_y = y + px(30)
        self.bar = (x0, bar_y, x1, bar_y + px(4))
        capsule(self.canvas, *self.bar, T.INPUT, tags="footer")
        self.fill = capsule(self.canvas, *self.bar, T.ACCENT, tags=("footer", "fill"), state="hidden")

        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{self.w}x{self.h}+{(sw - self.w) // 2}+{(sh - self.h) // 2}")
        self.shown = self.target = 0.0
        self._job: str | None = None
        anim.tween(300, lambda t: self._alpha(t), group="splash")
        self._tick()

    def _alpha(self, value: float) -> None:
        try:
            self.attributes("-alpha", value)
        except tk.TclError:
            pass

    def set_progress(self, fraction: float, text: str) -> None:
        """Move the bar towards fraction (0..1); it eases there on its own."""
        self.target = max(self.target, min(fraction, 1.0))
        self.canvas.itemconfigure(self.status, text=text + "…")

    def _tick(self) -> None:
        self.shown += (self.target - self.shown) * 0.12
        if self.target - self.shown < 0.002:
            self.shown = self.target
        x0, y0, x1, y1 = self.bar
        half = (y1 - y0) / 2
        right = x0 + (x1 - x0) * self.shown
        if right - x0 >= 1:
            ym = (y0 + y1) / 2
            self.canvas.coords(self.fill, x0 + half, ym, max(right - half, x0 + half + 0.1), ym)
            self.canvas.itemconfigure(self.fill, state="normal")
        self.canvas.itemconfigure(self.percent, text=f"{round(self.shown * 100)}%")
        self._job = self.after(anim.FRAME_MS, self._tick)

    @property
    def done(self) -> bool:
        return self.shown >= 0.999

    def close(self, then: Callable[[], None]) -> None:
        """Fade out, destroy, then call `then`."""
        def finish() -> None:
            self._stop()
            self.destroy()
            then()
        anim.cancel("splash")
        anim.tween(250, lambda t: self._alpha(1 - t), group="splash", done=finish)

    def fail(self, title: str, detail: str, on_close: Callable[[], None]) -> None:
        """Replace the progress footer with a readable error and a Close button."""
        self._stop()
        anim.cancel("splash")
        self._alpha(1.0)
        self.attributes("-topmost", False)
        c = self.canvas
        c.delete("footer")
        top = int(self.art_h * 0.40)
        round_rect(c, px(18), top, self.w - px(18), self.h - px(18), px(14), fill=T.SURFACE, outline=T.ERROR)
        c.create_text(px(34), top + px(18), text=title, anchor="nw", fill=T.ERROR, font=T.font("h2"))
        c.create_text(px(34), top + px(48), text=detail, anchor="nw", fill=T.TEXT, font=T.font("small"),
                      width=self.w - px(68))
        button = Button(c, "Close", on_close, height=38)
        button.configure(bg=T.SURFACE)
        c.create_window(self.w / 2, self.h - px(40), window=button, width=self.w - px(68), height=px(38))

    def _stop(self) -> None:
        if self._job:
            self.after_cancel(self._job)
            self._job = None
