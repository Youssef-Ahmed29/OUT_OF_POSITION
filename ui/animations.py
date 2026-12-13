"""Small non-blocking tween engine on top of Tk's event loop.

Every tween belongs to a *group*. Switching pages cancels the old page's group,
so no animation keeps touching widgets that are hidden or destroyed.
"""
from __future__ import annotations

import time
import tkinter as tk
from typing import Callable

from . import theme

FRAME_MS = 16          # ~60 fps (Windows timer precision is raised in winsys.enable_precise_timers)
Step = Callable[[float], None]

_root: tk.Misc | None = None
_groups: dict[str, set["Tween"]] = {}
_running: set["Tween"] = set()
_clock: str | None = None   # one shared frame timer: every tween steps in the same frame, Tk redraws once


def init(root: tk.Misc) -> None:
    global _root, _clock
    _root, _clock = root, None
    _running.clear()
    _groups.clear()


def ease_out_cubic(t: float) -> float:
    return 1 - (1 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def _frame() -> None:
    global _clock
    _clock = None
    now = time.perf_counter()
    for tw in list(_running):
        tw._tick(now)
    _wake()


def _wake() -> None:
    global _clock
    if _clock is None and _running:
        _clock = _root.after(FRAME_MS, _frame)


class Tween:
    """Calls step(eased t) every frame from 0 to 1 over `duration` ms (time-based, so a slow frame
    never stretches the animation)."""

    def __init__(self, duration: int, step: Step, group: str, ease: Callable[[float], float],
                 delay: int, done: Callable[[], None] | None) -> None:
        self.duration, self.step, self.group = max(duration, 1), step, group
        self.ease, self.done = ease, done
        self._start = 0.0
        self._delay_job: str | None = _root.after(delay, self._begin) if delay else None
        _groups.setdefault(group, set()).add(self)
        if not delay:
            self._begin()

    def _begin(self) -> None:
        self._delay_job = None
        self._start = time.perf_counter()
        if self._tick(self._start):
            _running.add(self)
            _wake()

    def _tick(self, now: float) -> bool:
        """One frame. Returns True while the tween still runs."""
        t = min((now - self._start) * 1000 / self.duration, 1.0)
        try:
            self.step(self.ease(t))
        except tk.TclError:       # widget destroyed mid-animation
            self.cancel()
            return False
        if t < 1:
            return True
        self._finish()
        if self.done:
            try:
                self.done()
            except tk.TclError:
                pass
        return False

    def _finish(self) -> None:
        _running.discard(self)
        _groups.get(self.group, set()).discard(self)

    def cancel(self) -> None:
        if self._delay_job:
            _root.after_cancel(self._delay_job)
            self._delay_job = None
        self._finish()


def tween(duration: int, step: Step, *, group: str = "app", ease: Callable[[float], float] = ease_out_cubic,
          delay: int = 0, done: Callable[[], None] | None = None) -> Tween:
    return Tween(duration, step, group, ease, delay, done)


def cancel(group: str) -> None:
    """Stop every running tween of a group (prefix match: 'eval' also stops 'eval:detail')."""
    for name in [g for g in _groups if g == group or g.startswith(group + ":")]:
        for tw in list(_groups.pop(name, ())):
            tw.cancel()


def fade_color(apply: Callable[[str], None], start: str, end: str, duration: int = 160,
               group: str = "hover") -> Tween:
    """Tween a colour from start to end, calling apply(colour) each frame."""
    cancel(group)
    return tween(duration, lambda t: apply(theme.mix(start, end, t)), group=group)


def count_up(label: tk.Label, value: float, fmt: Callable[[float], str], group: str,
             duration: int = 600, delay: int = 0) -> Tween:
    """Animate a label's number from 0 to value."""
    label.configure(text=fmt(0))
    return tween(duration, lambda t: label.configure(text=fmt(value * t)), group=group, delay=delay,
                 done=lambda: label.configure(text=fmt(value)))
