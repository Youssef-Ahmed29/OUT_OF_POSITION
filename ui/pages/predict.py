"""Position Prediction: live result with a pitch, probability breakdown, and slider inputs.

Every change (slider, typed value, sample player, CSV, model) re-runs the selected model
after a short pause, so the result always matches the inputs on screen.
"""
from __future__ import annotations

import math
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

from .. import animations as anim
from .. import assets
from .. import theme as T
from ..charts import ProbabilityBars
from ..models import ModelHub
from ..pitch import Pitch
from ..player_csv import read_player
from ..theme import px
from ..widgets import (Badge, Button, Card, Dropdown, LinkButton, MetricSlider, ResponsiveGrid, ScrollPage, Table,
                       WrapLabel, divider, eyebrow, label, round_rect)

# input columns, in Tab order (features missing from the dataset are skipped, extra ones go last)
GROUPS = (
    ("Profile & time", ("Age", "Height", "Matches", "Minutes/Match")),
    ("Attacking", ("Goals/Match", "Assists/Match", "Shots/Match")),
    ("Passing, duels & cards", ("Pass Success Rate", "Aerials Won", "Yellow Cards/Match", "Red Cards/Match")),
)
SHORT = {"Age": "Age", "Height": "Height", "Matches": "Matches", "Minutes/Match": "Minutes",
         "Yellow Cards/Match": "Yellow Cards", "Red Cards/Match": "Red Cards",
         "Goals/Match": "Goals", "Assists/Match": "Assists", "Shots/Match": "Shots",
         "Pass Success Rate": "Pass Success", "Aerials Won": "Aerials Won"}
# units from the dataset header (all rates are per-match averages); decimals as stored in the dataset
UNITS = {"Age": "years", "Height": "cm", "Matches": "games", "Minutes/Match": "min", "Pass Success Rate": "%"}
DECIMALS = {"Age": 0, "Height": 0, "Matches": 0, "Pass Success Rate": 1}
SAMPLES = (("ATT", "Attacker"), ("MID", "Midfielder"), ("DEF", "Defender"), ("GK", "Goalkeeper"))
ORDER = ("Goalkeeper", "Defender", "Midfielder", "Attacker")   # back to front, like the pitch
LIVE = "predict-live"   # not under the page key: switching pages must not freeze a half-done update
LIVE_DELAY = 120        # ms after the last change
PANEL = T.mix(T.SURFACE, T.BG, 0.35)   # inner panels of the input card


def framed(parent: tk.Misc, glow: bool = False) -> tuple[tk.Frame, Card]:
    """A card inside a 1-px ring: an emerald glow for the result card, invisible otherwise
    (so glowing and plain cards stay the same size and line up)."""
    ring = tk.Frame(parent, bg=T.mix(T.BG, T.ACCENT, 0.3) if glow else parent.cget("bg"))
    card = Card(ring, padding=(T.LG + 4, T.LG))
    card.pack(fill="both", expand=True, padx=1, pady=1)
    if glow:
        edge = T.mix(T.SURFACE, T.ACCENT, 0.6)
        card.configure(highlightbackground=edge, highlightcolor=edge)
    return ring, card


class PredictPage(ScrollPage):
    PAD_Y = 16

    def __init__(self, parent: tk.Misc, hub: ModelHub) -> None:
        super().__init__(parent, "predict")
        self.hub = hub
        self.medians = dict(zip(hub.features, hub.medians))
        self.sample: tuple[str, tuple[str, ...]] | None = None   # (actual position, inputs as loaded)
        self.last: dict | None = None                            # the prediction on screen
        self.compare = False
        self._job: str | None = None

        self._build_header()
        self.top = ResponsiveGrid(self.body, min_width=380, max_cols=2, gap=T.LG, weights=(31, 19))
        self.top.pack(fill="x")
        ring, self.result = framed(self.top, glow=True)
        self.top.add(ring)
        ring, breakdown = framed(self.top)
        self.top.add(ring)
        self._build_result(self.result.body)
        self._build_breakdown(breakdown.body)
        ring, inputs = framed(self.body)
        ring.pack(fill="x", pady=(px(T.MD), 0))
        self._build_inputs(inputs.body)
        self._show_empty()

    # ---- layout -------------------------------------------------------------------
    def _build_header(self) -> None:
        head = tk.Frame(self.body, bg=T.BG)
        head.pack(fill="x", pady=(0, px(T.MD)))
        head.columnconfigure(0, weight=1)
        titles = tk.Frame(head, bg=T.BG)
        titles.grid(row=0, column=0, sticky="w")
        label(titles, "Predict a Player's Position", "h1").pack(anchor="w")
        label(titles, "Analyze per-match statistics to predict primary pitch role", "small", T.MUTED).pack(
            anchor="w", pady=(px(2), 0))

        controls = tk.Frame(head, bg=T.BG)
        self._sample_picker(controls).pack(side="left")
        Button(controls, "Upload Player CSV", self.upload_csv, variant="outline", icon="upload", height=32,
               pad_x=12, role="small").pack(side="left", padx=(px(T.SM), 0))

        def reflow(event: tk.Event) -> None:   # controls beside the title, or under it when narrow
            if event.width >= titles.winfo_reqwidth() + controls.winfo_reqwidth() + px(T.XL):
                controls.grid(row=0, column=1, sticky="ne", pady=(px(2), 0))
            else:
                controls.grid(row=1, column=0, sticky="w", pady=(px(T.MD), 0))
        head.bind("<Configure>", reflow)

    def _sample_picker(self, parent: tk.Misc) -> tk.Canvas:
        """'Sample Players: ATT • MID • DEF • GK' in one rounded pill; each code loads a player."""
        h = px(32)
        c = tk.Canvas(parent, height=h, bg=parent.cget("bg"), highlightthickness=0, bd=0)
        font, bold = T.font("small"), T.font("small_bold")
        x = px(12)
        c.create_text(x, h / 2, text="Sample Players:", anchor="w", font=font, fill=T.MUTED)
        x += font.measure("Sample Players:") + px(6)
        for i, (code, position) in enumerate(SAMPLES):
            if i:
                c.create_text(x, h / 2, text="•", anchor="w", font=font, fill=T.SUBTLE)
                x += font.measure("•") + px(6)
            tag = f"sample-{code}"
            width = bold.measure(code)
            c.create_rectangle(x - px(3), 0, x + width + px(3), h, fill="", outline="", tags=(tag,))
            text = c.create_text(x, h / 2, text=code, anchor="w", font=bold, fill=T.TEXT, tags=(tag,))
            c.tag_bind(tag, "<Button-1>", lambda _e, p=position: self.fill_position(p))
            c.tag_bind(tag, "<Enter>", lambda _e, t=text: (c.itemconfigure(t, fill=T.ACCENT_HOVER),
                                                           c.configure(cursor="hand2")))
            c.tag_bind(tag, "<Leave>", lambda _e, t=text: (c.itemconfigure(t, fill=T.TEXT), c.configure(cursor="")))
            x += width + px(6)
        width = x + px(6)
        c.configure(width=width)
        frame = round_rect(c, 1, 1, width - 1, h - 1, px(8), fill=T.mix(T.BG, T.SURFACE, 0.7),
                           outline=T.mix(T.BORDER, T.MUTED, 0.25))
        c.tag_lower(frame)
        return c

    def _build_result(self, body: tk.Frame) -> None:
        head = tk.Frame(body, bg=T.SURFACE)
        head.pack(fill="x")
        eyebrow(head, "Live prediction result").pack(side="left")
        self.badge = label(head, "", "small_bold", T.WARNING)
        self.badge.pack(side="right")

        title_row = tk.Frame(body, bg=T.SURFACE)
        title_row.pack(fill="x", pady=(px(T.SM), 0))
        self._logo = assets.logo(px(30), T.SURFACE)
        self.logo = tk.Label(title_row, image=self._logo, bg=T.SURFACE, bd=0) if self._logo else None
        self.position = label(title_row, "", "h1")
        self.position.configure(font=T.sized_font(24, "bold"))
        self.position.pack(side="left")
        self.truth = Badge(title_row, role="small_bold", pad=(10, 3))

        sub = tk.Frame(body, bg=T.SURFACE)
        sub.pack(fill="x", pady=(px(2), 0))
        self.conf_row = tk.Frame(sub, bg=T.SURFACE)
        self.conf = label(self.conf_row, "", "small_bold", T.TEXT)
        self.conf.pack(side="left")
        self.model_label = label(self.conf_row, "", "small", T.MUTED)
        self.model_label.pack(side="left")
        self.best_badge = Badge(self.conf_row, "BEST", border=T.mix(T.ACCENT_DARK, T.ACCENT, 0.4))
        self.hint = label(sub, "Move a slider, pick a sample player or upload a CSV, then press Predict Position.",
                          "small", T.MUTED)

        self.pitch = Pitch(body, height=152)
        self.pitch.pack(fill="both", expand=True, pady=(px(T.SM), 0))

    def _build_breakdown(self, body: tk.Frame) -> None:
        self.breakdown_title = eyebrow(body, "Probability breakdown")
        self.breakdown_title.pack(anchor="w", pady=(0, px(T.MD)))
        footer = tk.Frame(body, bg=T.SURFACE)
        footer.pack(side="bottom", fill="x", pady=(px(T.SM), 0))
        divider(footer, (0, T.MD))
        self.link = LinkButton(footer, "Compare All Models  →", self.toggle_compare, color=T.ACCENT,
                               hover=T.ACCENT_HOVER)
        self.link.configure(padx=0)
        self.link.pack(side="left")
        icons = self._mini_charts(footer)
        icons.pack(side="right")
        icons.bind("<Button-1>", lambda _e: self.toggle_compare())
        self.bars = ProbabilityBars(body, ORDER, row_h=40)
        self.bars.pack(fill="x")
        self.compare_box = tk.Frame(body, bg=T.SURFACE)

    @staticmethod
    def _mini_charts(parent: tk.Misc) -> tk.Canvas:
        """Three tiny chart glyphs (line, bars, trend) beside the compare link."""
        c = tk.Canvas(parent, width=px(96), height=px(20), bg=parent.cget("bg"), highlightthickness=0, bd=0,
                      cursor="hand2")
        line = {"fill": T.ACCENT, "width": px(1.6), "capstyle": "round", "joinstyle": "round"}
        c.create_line(*[px(v) for v in (1, 15, 7, 9, 12, 12, 18, 4, 24, 7)], **line)
        for i, hgt in enumerate((6, 11, 8, 15, 10, 13)):
            x = px(38 + i * 4)
            c.create_line(x, px(18), x, px(18 - hgt), fill=T.mix(T.SURFACE, T.ACCENT, 0.7), width=px(1.6))
        c.create_line(*[px(v) for v in (70, 16, 77, 12, 83, 13, 94, 3)], **line)
        return c

    def _build_inputs(self, body: tk.Frame) -> None:
        eyebrow(body, "Player metrics & predictor input").pack(anchor="w", pady=(0, px(T.MD)))
        grid = ResponsiveGrid(body, min_width=250, max_cols=3, gap=T.MD)
        grid.pack(fill="x")
        grouped = [(title, [f for f in feats if f in self.hub.features]) for title, feats in GROUPS]
        known = {f for _t, feats in grouped for f in feats}
        grouped.append(("Other", [f for f in self.hub.features if f not in known]))
        self.sliders: dict[str, MetricSlider] = {}
        for title, feats in grouped:
            if not feats:
                continue
            panel = grid.add(tk.Frame(grid, bg=PANEL, highlightthickness=1, highlightbackground=T.BORDER))
            inner = tk.Frame(panel, bg=PANEL)
            inner.pack(fill="both", expand=True, padx=px(14), pady=(px(8), px(8)))
            eyebrow(inner, title).pack(anchor="w", pady=(0, px(2)))
            for feature in feats:
                median = self.medians[feature]
                bounds = self.hub.valid_ranges.get(feature) or (0.0, max(median * 3, 1.0))
                slider = MetricSlider(inner, SHORT.get(feature, feature), UNITS.get(feature, "/ match"), bounds,
                                      decimals=DECIMALS.get(feature, 2), value=median, on_change=self._edited)
                slider.pack(fill="x", pady=(px(T.XS), 0))
                self.sliders[feature] = slider

        divider(body, (T.SM, T.MD))
        actions = tk.Frame(body, bg=T.SURFACE)
        actions.pack(fill="x")
        self.model_var = tk.StringVar(value=self.hub.best)
        Dropdown(actions, self.hub.model_names, self.model_var, badges={self.hub.best: "BEST MODEL"},
                 command=lambda _v: self._edited(), width=270, height=36).pack(side="left")
        Button(actions, "Clear Data", self.clear, variant="outline", height=36, pad_x=16, role="small").pack(
            side="right", padx=(px(T.SM), 0))
        Button(actions, "PREDICT POSITION", self.predict, height=36, pad_x=20, role="small_bold", icon="ball",
               glow=True).pack(side="right")
        self.status = WrapLabel(actions, "", "small", T.MUTED)
        self.status.pack(side="left", fill="x", expand=True, padx=px(T.MD))

    # ---- state --------------------------------------------------------------------
    def _raw(self) -> tuple[str, ...]:
        return tuple(self.sliders[f].raw() for f in self.hub.features)

    def _say(self, text: str, error: bool = False) -> None:
        color = T.ERROR if error else T.MUTED
        if (text, color) != (self.status.cget("text"), str(self.status.cget("fg"))):   # no needless re-layout
            self.status.configure(text=text, fg=color)

    def _edited(self) -> None:
        """Any input changed: drop a stale 'ground truth' label and re-predict shortly."""
        self._say("")
        if self.sample and self._raw() != self.sample[1]:
            self.sample = None
            self.truth.pack_forget()
        self._cancel_live()
        self._job = self.after(LIVE_DELAY, lambda: self._run(announce=False))

    def _cancel_live(self) -> None:
        if self._job:
            self.after_cancel(self._job)
            self._job = None

    # ---- actions ------------------------------------------------------------------
    def on_return(self) -> None:
        self.predict()

    def predict(self) -> None:
        self._cancel_live()
        self._run(announce=True)

    def _run(self, announce: bool) -> bool:
        """Validate and predict. announce: the user asked (button / Enter / file), so explain problems."""
        self._job = None
        values = [self.sliders[f].value() for f in self.hub.features]
        bad = [f for f, v in zip(self.hub.features, values) if v is None]
        if bad:
            if announce:
                self.sliders[bad[0]].focus()
                self._say(f"Please fix {len(bad)} highlighted value{'s' if len(bad) > 1 else ''}.", error=True)
            if self.last:
                self.badge.configure(text="● Fix highlighted values to update")
            return False
        model = self.model_var.get()
        try:
            prediction, confidence, ranking = self.hub.predict(model, values)
        except Exception as exc:  # noqa: BLE001 - shown to the user instead of crashing
            self._say(f"Prediction failed: {exc}", error=True)
            return False
        self._say("")
        self._show_result(model, values, prediction, confidence, ranking, announce)
        return True

    def fill_position(self, position: str) -> None:
        """Load a random REAL held-out player of that position."""
        pool = self.hub.examples.get(position)
        if pool is None or pool.empty:
            self._say(f"No {position} players in the test set.", error=True)
            return
        row = pool.sample(1).iloc[0]
        self._load({f: float(row[f]) for f in self.hub.features}, position)
        self._run(announce=False)
        self._say(f"Loaded a real {position} from the test set. Click again for another.")

    def upload_csv(self) -> None:
        path = filedialog.askopenfilename(parent=self, title="Upload player CSV",
                                          filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if path:
            self.load_csv(path)

    def load_csv(self, path: str) -> None:
        try:
            values, truth, rows = read_player(path, self.hub.features, SHORT)
        except ValueError as exc:
            self._say(str(exc), error=True)
            return
        self._load(values, truth)
        name = Path(path).name + (f" (row 1 of {rows})" if rows > 1 else "")
        if self._run(announce=True):
            self._say(f"Loaded {name}.")
        else:
            self._say(f"Loaded {name}, but some values are outside the valid range.", error=True)

    def _load(self, values: dict[str, float], truth: str | None) -> None:
        self._cancel_live()
        for feature, value in values.items():
            slider = self.sliders[feature]
            if math.isfinite(value):
                slider.set(value)
            else:
                slider.set_text("")
        self.sample = (truth, self._raw()) if truth else None

    def clear(self) -> None:
        """Back to the typical (median) player and the empty result."""
        self._cancel_live()
        for feature, slider in self.sliders.items():
            slider.set(self.medians[feature])
        self.sample = None
        self._say("")
        self._show_empty()
        self.focus_set()

    def toggle_compare(self) -> None:
        if not self.compare and self.last is None and not self._run(announce=True):
            return
        self.compare = not self.compare
        self.link.configure(text="←  Probability Breakdown" if self.compare else "Compare All Models  →")
        self.breakdown_title.configure(text="MODEL COMPARISON" if self.compare else "PROBABILITY BREAKDOWN")
        if self.compare:
            self.bars.pack_forget()
            self.compare_box.pack(fill="x")
            self._fill_compare()
        else:
            self.compare_box.pack_forget()
            self.bars.pack(fill="x")

    # ---- result -------------------------------------------------------------------
    def _show_empty(self) -> None:
        self.last = None
        self.badge.configure(text="")
        if self.logo:
            self.logo.pack(side="left", padx=(0, px(T.SM)), before=self.position)
        self.position.configure(text="No prediction yet", fg=T.MUTED)
        self.truth.pack_forget()
        self.conf_row.pack_forget()
        self.hint.pack(anchor="w")
        self.pitch.show(None, f"{LIVE}:pitch")
        self.bars.set(None, f"{LIVE}:bars")
        if self.compare:
            self.toggle_compare()

    def _show_result(self, model: str, values: list[float], prediction: str, confidence: float,
                     ranking: list[tuple[str, float]], announce: bool) -> None:
        previous = self.last
        self.last = {"model": model, "values": values, "prediction": prediction, "confidence": confidence,
                     "ranking": ranking}
        self.badge.configure(text="")
        if previous is None:
            if self.logo:
                self.logo.pack_forget()
            self.hint.pack_forget()
            self.conf_row.pack(anchor="w")

        self.position.configure(text=prediction)
        if previous is None or previous["prediction"] != prediction:
            anim.fade_color(lambda c: self.position.configure(fg=c), T.SURFACE, T.TEXT, 300, f"{LIVE}:title")

        if self.sample and self.sample[1] == self._raw():
            right = self.sample[0] == prediction
            color = T.BRIGHT if right else T.ERROR
            self.truth.set(f"{'✓' if right else '✗'}  Ground Truth: {self.sample[0]}", color,
                           T.mix(T.SURFACE, color, 0.12), T.mix(T.SURFACE, color, 0.5))
            self.truth.pack(side="left", padx=(px(T.MD), 0))
        else:
            self.truth.pack_forget()

        start = previous["confidence"] if previous else 0.0
        anim.cancel(f"{LIVE}:conf")
        anim.tween(450, lambda t: self.conf.configure(text=f"{start + (confidence - start) * t:.1f}%"),
                   group=f"{LIVE}:conf")
        self.model_label.configure(text=f" confidence score  •  {model} Classifier")
        if model == self.hub.best:
            self.best_badge.pack(side="left", padx=(px(T.SM), 0))
        else:
            self.best_badge.pack_forget()

        self.pitch.show(prediction, f"{LIVE}:pitch")
        self.bars.set(dict(ranking), f"{LIVE}:bars")
        if self.compare:
            self._fill_compare()
        if announce and self.top.cols == 1:      # stacked layout: bring the result into view
            self.after(30, lambda: self.scroll_into_view(self.result))

    def _fill_compare(self) -> None:
        for child in self.compare_box.winfo_children():
            child.destroy()
        rows, votes = [], {}
        for name in self.hub.model_names:
            try:
                prediction, confidence, _ = self.hub.predict(name, self.last["values"])
            except Exception as exc:  # noqa: BLE001 - one failing model should not hide the others
                prediction, confidence = f"error: {exc}"[:28], math.nan
            votes[prediction] = votes.get(prediction, 0) + 1
            star = "  ★" if name == self.hub.best else ""
            rows.append((name + star, prediction, "–" if math.isnan(confidence) else f"{confidence:.1f}%"))
        table = Table(self.compare_box, ("Model", "Prediction", "Conf."), rows, weights=(5, 4, 2),
                      accent_col=1, role="small", row_pad=2, cell_pad=T.XS)
        table.pack(fill="x")
        table.select(self.hub.model_names.index(self.last["model"]))
        top, count = max(votes.items(), key=lambda kv: kv[1])
        label(self.compare_box, f"{count} of {len(rows)} models predict {top}.", "small", T.MUTED).pack(
            anchor="w", pady=(px(T.XS), 0))
