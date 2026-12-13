"""Dashboard: headline numbers, model accuracy and class balance."""
from __future__ import annotations

import tkinter as tk

from .. import theme as T
from ..charts import BarChart
from ..models import ModelHub
from ..theme import px
from ..widgets import Card, ResponsiveGrid, ScrollPage, StatCard, WrapLabel, card_title, page_header


class DashboardPage(ScrollPage):
    def __init__(self, parent: tk.Misc, hub: ModelHub) -> None:
        super().__init__(parent, "dashboard")
        body = self.body
        page_header(body, "Dashboard", "Overview of the dataset and the trained classification models.")

        stats = ResponsiveGrid(body, min_width=210, max_cols=4)
        stats.pack(fill="x")
        best_acc = hub.metrics[hub.best]["accuracy"]
        self.stats = [
            stats.add(StatCard(stats, "Players", hub.n_players, f"{hub.n_train:,} train · {hub.n_test:,} test")),
            stats.add(StatCard(stats, "Features", len(hub.features), "used by every model")),
            stats.add(StatCard(stats, "Positions", len(hub.class_counts), "classes to predict")),
            stats.add(StatCard(stats, "Best model", hub.best, f"{best_acc:.2f}% test accuracy", accent=True)),
        ]

        panels = ResponsiveGrid(body, min_width=400, max_cols=2, gap=T.LG)
        panels.pack(fill="x", pady=(px(T.LG), 0))

        accuracy = panels.add(Card(panels, padding=(T.XL - 4, T.LG + 2)))
        card_title(accuracy.body, "Model accuracy", "Test-set accuracy on the 20 % stratified hold-out")
        ranked = sorted(hub.metrics.items(), key=lambda kv: -kv[1]["accuracy"])
        self.accuracy_chart = BarChart(accuracy.body, [(n, m["accuracy"], f"{m['accuracy']:.2f}%") for n, m in ranked])
        self.accuracy_chart.pack(fill="x")

        balance = panels.add(Card(panels, padding=(T.XL - 4, T.LG + 2)))
        card_title(balance.body, "Players per position", "Target class distribution after cleaning")
        top = max(c for _, c in hub.class_counts)
        total = sum(c for _, c in hub.class_counts)
        self.class_chart = BarChart(balance.body, [(n, c, f"{c:,}") for n, c in hub.class_counts],
                                    max_value=top, highlight=None)
        self.class_chart.pack(fill="x")
        largest = max(hub.class_counts, key=lambda r: r[1])
        smallest = min(hub.class_counts, key=lambda r: r[1])
        WrapLabel(balance.body, f"{largest[0]} is the largest class ({largest[1] / total:.1%}), "
                                f"{smallest[0]} the smallest ({smallest[1] / total:.1%}).",
                  "small", T.MUTED).pack(fill="x", pady=(px(T.MD), 0))

    def on_show(self) -> None:
        for i, card in enumerate(self.stats):
            card.animate(self.key, delay=i * 60)
        self.accuracy_chart.animate(self.key, delay=120)
        self.class_chart.animate(self.key, delay=200)
