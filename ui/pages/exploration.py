"""Data Exploration: data-quality checks, class balance and preprocessing decisions."""
from __future__ import annotations

import tkinter as tk

from .. import theme as T
from ..charts import BarChart
from ..models import ModelHub
from ..theme import px
from ..widgets import (Card, ResponsiveGrid, ScrollPage, StatCard, WrapLabel, card_title, divider, label,
                       page_header)


class ExplorationPage(ScrollPage):
    def __init__(self, parent: tk.Misc, hub: ModelHub) -> None:
        super().__init__(parent, "exploration")
        q = hub.quality
        body = self.body
        page_header(body, "Data Exploration",
                    "Data-quality checks, target class distribution and the preprocessing applied.")

        stats = ResponsiveGrid(body, min_width=210, max_cols=4)
        stats.pack(fill="x")
        self.stats = [
            stats.add(StatCard(stats, "Rows", q["n_rows"], f"{q['n_columns']} columns")),
            stats.add(StatCard(stats, "Missing values", q["n_missing"], "in the raw file")),
            stats.add(StatCard(stats, "Duplicate rows", q["n_duplicates"], "exact duplicates")),
            stats.add(StatCard(stats, "Invalid zeros", q["n_zero_pass"], "Pass Success Rate = 0")),
        ]

        dist = Card(body, padding=(T.XL - 4, T.LG + 2))
        dist.pack(fill="x", pady=(px(T.LG), 0))
        card_title(dist.body, "Target class distribution", "Players per position in the cleaned dataset")
        total = sum(c for _, c in hub.class_counts)
        top = max(c for _, c in hub.class_counts)
        self.chart = BarChart(dist.body, [(n, c, f"{c:,}  ({c / total * 100:.1f}%)") for n, c in hub.class_counts],
                              max_value=top, highlight=None)
        self.chart.pack(fill="x")
        smallest = min(hub.class_counts, key=lambda r: r[1])
        WrapLabel(dist.body, f"Largest / smallest class = {top / smallest[1]:.2f}×. {smallest[0]} is the rarest "
                             "position, so the split and every CV fold are stratified.",
                  "small", T.MUTED).pack(fill="x", pady=(px(T.MD), 0))

        panels = ResponsiveGrid(body, min_width=420, max_cols=2, gap=T.LG)
        panels.pack(fill="x", pady=(px(T.LG), 0))

        checks = panels.add(Card(panels, padding=(T.XL - 4, T.LG + 2)))
        card_title(checks.body, "Data-quality issues", "What was found in the raw file, and what was done")
        for k, (check, found, action) in enumerate(q["checks"]):
            if k:
                divider(checks.body)
            label(checks.body, check, "body_bold", T.ACCENT).pack(anchor="w")
            WrapLabel(checks.body, found, "body", T.TEXT).pack(fill="x", pady=(px(2), 0))
            WrapLabel(checks.body, "Action: " + action, "small", T.MUTED).pack(fill="x", pady=(px(T.XS), 0))

        steps = panels.add(Card(panels, padding=(T.XL - 4, T.LG + 2)))
        card_title(steps.body, "Preprocessing decisions", "Applied identically by every model script")
        for k, (title, text) in enumerate(hub.steps):
            if k:
                divider(steps.body)
            label(steps.body, title, "body_bold", T.TEXT).pack(anchor="w")
            WrapLabel(steps.body, text, "small", T.MUTED).pack(fill="x", pady=(px(2), 0))

    def on_show(self) -> None:
        for i, card in enumerate(self.stats):
            card.animate(self.key, delay=i * 60)
        self.chart.animate(self.key, delay=150)
