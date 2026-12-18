"""Application shell: splash, background loading, sidebar navigation and page transitions."""
from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
import traceback

from . import animations as anim
from . import assets, winsys
from . import theme as T
from .models import ModelHub
from .pages import PAGES
from .sidebar import Sidebar
from .splash import Splash
from .theme import px
from .widgets import ScrollPage

TITLE = "Out of Position - Player Classification System"
FIRST_PAGE = "predict"
MIN_SPLASH_SECONDS = 2.0
TRAIN_SHARE = 0.85   # part of the progress bar for loading/training; the rest is building pages


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__(className="OutOfPosition")
        self.withdraw()                       # shown after the splash
        T.init(self)
        anim.init(self)
        self.title(TITLE)
        self.configure(bg=T.BG)
        self._icons = assets.window_icons()
        if self._icons:
            self.iconphoto(True, *self._icons)
        self._size_window()

        self.sidebar = Sidebar(self, [(key, icon, title) for key, icon, title, _ in PAGES], self.show)
        self.sidebar.pack(side="left", fill="y")
        tk.Frame(self, bg=T.BORDER, width=1).pack(side="left", fill="y")
        self.content = tk.Frame(self, bg=T.BG)
        self.content.pack(side="left", fill="both", expand=True)

        self.hub: ModelHub | None = None
        self.pages: dict[str, ScrollPage] = {}
        self.current: str | None = None
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.bind_all(sequence, self._on_wheel)
        self.bind("<Return>", self._on_return)
        self.bind("<KP_Enter>", self._on_return)

        self.splash = Splash(self)
        self._queue: queue.Queue = queue.Queue()
        self._started = time.perf_counter()
        threading.Thread(target=self._load, daemon=True).start()
        self.after(30, self._poll)

    def _size_window(self) -> None:
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(px(1280), int(sw * 0.9)), min(px(840), int(sh * 0.86))
        self.minsize(min(px(960), w), min(px(620), h))
        self.geometry(f"{w}x{h}+{(sw - w) // 2}+{max((sh - h) // 2 - px(20), 0)}")

    # ---- loading (heavy work in a thread, UI only on the main thread) ---------------
    def _load(self) -> None:
        try:
            hub = ModelHub(progress=lambda text, fraction: self._queue.put(("progress", text, fraction)))
            self._queue.put(("done", hub))
        except Exception as exc:  # noqa: BLE001 - shown on the splash
            traceback.print_exc()
            self._queue.put(("error", exc))

    def _poll(self) -> None:
        try:
            while True:
                kind, *payload = self._queue.get_nowait()
                if kind == "progress":
                    self.splash.set_progress(payload[1] * TRAIN_SHARE, payload[0])
                elif kind == "done":
                    self.hub = payload[0]
                    self._build_page(0)
                    return
                else:
                    self._fail(payload[0])
                    return
        except queue.Empty:
            pass
        self.after(30, self._poll)

    def _build_page(self, index: int) -> None:
        """Build one page per event-loop turn so the splash keeps animating."""
        if index == len(PAGES):
            self.splash.set_progress(1.0, "Ready")
            self._reveal_when_ready()
            return
        key, _icon, title, page_class = PAGES[index]
        self.splash.set_progress(TRAIN_SHARE + (1 - TRAIN_SHARE) * index / len(PAGES), f"Building {title}")

        def build() -> None:
            try:
                self.pages[key] = page_class(self.content, self.hub)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                self._fail(exc)
                return
            self._build_page(index + 1)

        self.after(25, build)

    def _reveal_when_ready(self) -> None:
        if time.perf_counter() - self._started < MIN_SPLASH_SECONDS or not self.splash.done:
            self.after(50, self._reveal_when_ready)
            return
        self.splash.close(then=self._reveal)

    def _reveal(self) -> None:
        hub = self.hub
        self.sidebar.set_footer(f"{len(hub.model_names)} Models Trained • {hub.n_players:,} Players\n"
                                f"Best: {hub.best} ({hub.metrics[hub.best]['accuracy']:.2f}%)")
        self._set_alpha(0.0)
        self.deiconify()
        winsys.style_title_bar(self, T.BG, T.TEXT, T.BORDER)
        self.show(FIRST_PAGE)
        anim.tween(250, self._set_alpha, group="window")

    def _set_alpha(self, value: float) -> None:
        try:
            self.attributes("-alpha", value)
        except tk.TclError:
            pass

    def _fail(self, exc: BaseException) -> None:
        message = str(exc).strip() or type(exc).__name__
        if len(message) > 220:
            message = message[:220] + "…"
        self.splash.fail(
            "Could not load the models",
            f"{message}\n\nsetup.py, positions.py, the supervised/ folder (knn.py, Logistic.py, tree.py, "
            f"random_forest.py, gradient_boost.py, naive_bayes.py) and the 'dataset' file must be in:\n"
            f"{assets.PROJECT_DIR}",
            on_close=self.destroy,
        )

    # ---- navigation ----------------------------------------------------------------
    def show(self, key: str) -> None:
        """Switch page: cancel the old page's animations and show the new one, which runs its intro.

        No sliding: moving a whole page re-lays out every widget on it each frame (10-100 ms on
        Tk), which made the switch stutter. The page's own intro animations give the motion.
        """
        if key not in self.pages or key == self.current:
            return
        if self.current:
            anim.cancel(self.current)
            self.pages[self.current].place_forget()
        self.current = key
        page = self.pages[key]
        page.place(x=0, y=0, relwidth=1, relheight=1)
        page.lift()
        self.sidebar.set_active(key)
        page.on_show()

    def _on_wheel(self, event: tk.Event) -> None:
        widget = event.widget
        if not isinstance(widget, tk.Misc) or widget.winfo_toplevel() is not self or not self.current:
            return                     # e.g. the combobox drop-down list scrolls itself
        if event.num in (4, 5):        # X11
            notches = -1.0 if event.num == 4 else 1.0
        else:
            notches = -event.delta / 120
        self.pages[self.current].on_wheel(notches)

    def _on_return(self, _event: tk.Event) -> None:
        if self.current:
            self.pages[self.current].on_return()


def main() -> None:
    winsys.enable_dpi_awareness()
    winsys.enable_precise_timers()
    winsys.set_app_id()
    App().mainloop()
