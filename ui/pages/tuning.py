"""Hyperparameter Tuning: 5-fold CV curve, selected value, justification and the tested values."""
from __future__ import annotations

import tkinter as tk

from .. import theme as T
from ..charts import LineChart
from ..models import ModelHub, fmt_value
from ..theme import px
from ..widgets import (Card, ResponsiveGrid, ScrollPage, Table, WrapLabel, eyebrow, label, page_header,
                       section_title)


class TuningPage(ScrollPage):
    def __init__(self, parent: tk.Misc, hub: ModelHub) -> None:
        super().__init__(parent, "tuning")
        page_header(self.body, "Hyperparameter Tuning",
                    "5-fold stratified cross-validation on the training set, scored by accuracy. "
                    "The test set is not used here.")
        self.charts: list[LineChart] = []
        for i, name in enumerate(hub.TUNED):
            self._experiment(name, hub.tuning[name], first=i == 0)

    def _experiment(self, name: str, t: dict, first: bool) -> None:
        rows, lab = t["rows"], t["label"]
        values = [r["mean_accuracy"] for r in rows]
        labels = [fmt_value(r["value"]) for r in rows]
        best_i = next(i for i, r in enumerate(rows) if r["value"] == t["best"])

        section_title(self.body, f"{name}  ·  {lab}", top=0 if first else T.XL)
        card = Card(self.body, padding=(T.XL - 4, T.LG + 2))
        card.pack(fill="x")
        head = tk.Frame(card.body, bg=T.SURFACE)
        head.pack(fill="x")
        eyebrow(head, "Selected value").pack(anchor="w")
        row = tk.Frame(head, bg=T.SURFACE)
        row.pack(anchor="w", pady=(px(2), 0))
        label(row, f"{lab} = {fmt_value(t['best'])}", "stat", T.ACCENT).pack(side="left")
        label(row, f"{values[best_i]:.2f}% mean CV accuracy", "body", T.MUTED).pack(
            side="left", padx=(px(T.MD), 0), pady=(px(6), 0))

        chart = LineChart(card.body, labels, values, best_i, x_title=lab)
        chart.pack(fill="x", pady=(px(T.MD), px(T.SM)))
        self.charts.append(chart)

        details = ResponsiveGrid(card.body, min_width=380, max_cols=2, gap=T.XL)
        details.pack(fill="x", pady=(px(T.SM), 0))
        why = details.add(tk.Frame(details, bg=T.SURFACE))
        label(why, "Why this value", "body_bold").pack(anchor="w", pady=(0, px(T.XS)))
        WrapLabel(why, t["justification"], "small", T.MUTED).pack(fill="x")

        tested = details.add(tk.Frame(details, bg=T.SURFACE))
        label(tested, "Tested values", "body_bold").pack(anchor="w", pady=(0, px(T.XS)))
        blocks = ResponsiveGrid(tested, min_width=120, max_cols=3, gap=T.MD)
        blocks.pack(fill="x")
        per_block = -(-len(rows) // 3)                       # ceil: three side-by-side blocks
        for b in range(3):
            chunk = list(range(b * per_block, min((b + 1) * per_block, len(rows))))
            if not chunk:
                continue
            table = Table(blocks, [lab, "Mean", "Std"],
                          [[labels[i], f"{values[i]:.2f}%", f"{rows[i]['std_accuracy']:.2f}"] for i in chunk],
                          weights=[1, 1, 1], accent_col=1, role="small", row_pad=2, bold_first=False,
                          cell_pad=T.SM)
            if best_i in chunk:
                table.select(chunk.index(best_i))
            blocks.add(table)

    def on_show(self) -> None:
        for i, chart in enumerate(self.charts):
            chart.animate(self.key, delay=i * 90)
