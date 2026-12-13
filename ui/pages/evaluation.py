"""Model Evaluation: comparison table, per-model metrics, confusion matrix, per-position results."""
from __future__ import annotations

import tkinter as tk

from .. import animations as anim
from .. import theme as T
from ..charts import Heatmap
from ..models import ModelHub
from ..theme import px
from ..widgets import (Card, Dropdown, ResponsiveGrid, ScrollPage, StatCard, Table, WrapLabel, card_title, eyebrow,
                       page_header, section_title)

METRICS = (("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
           ("F1-Score", "f1"), ("Log loss", "log_loss"))


class EvaluationPage(ScrollPage):
    def __init__(self, parent: tk.Misc, hub: ModelHub) -> None:
        super().__init__(parent, "evaluation")
        self.hub = hub
        body = self.body
        page_header(body, "Model Evaluation",
                    "Test-set results of every model (20 % stratified hold-out). KNN, Decision Tree and "
                    "Random Forest use the CV-selected hyperparameters.")

        section_title(body, "Comparison", top=0)
        table_card = Card(body, padding=(T.SM, T.MD))
        table_card.pack(fill="x")
        self.ranked = [n for n, _ in sorted(hub.metrics.items(), key=lambda kv: -kv[1]["accuracy"])]
        rows = []
        for name in self.ranked:
            m = hub.metrics[name]
            rows.append([name + ("  ★" if name == hub.best else ""), f"{m['accuracy']:.2f}%",
                         f"{m['precision']:.2f}%", f"{m['recall']:.2f}%", f"{m['f1']:.2f}%",
                         f"{m['log_loss']:.4f}"])
        self.table = Table(table_card.body, ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "Log loss"],
                           rows, weights=[3, 2, 2, 2, 2, 2], accent_col=1,
                           on_click=lambda i: self.select(self.ranked[i]))
        self.table.pack(fill="x")
        WrapLabel(body, "Click a row to see its details. Precision, recall and F1 are weighted averages; "
                        "log loss: lower is better.", "small", T.SUBTLE).pack(fill="x", pady=(px(T.SM), 0))

        section_title(body, "Model details")
        controls = tk.Frame(body, bg=T.BG)
        controls.pack(fill="x")
        eyebrow(controls, "Model").pack(anchor="w", pady=(0, px(T.XS + 1)))
        self.model_var = tk.StringVar(value=hub.best)
        Dropdown(controls, hub.model_names, self.model_var, badges={hub.best: "BEST"},
                 command=self.select, width=300).pack(anchor="w")
        self.settings = WrapLabel(controls, "", "small", T.MUTED)
        self.settings.pack(fill="x", pady=(px(T.SM), 0))

        self.detail = tk.Frame(body, bg=T.BG)
        self.detail.pack(fill="x", pady=(px(T.MD), 0))
        self.metric_cards: list[StatCard] = []
        self.heatmap: Heatmap | None = None
        self.select(hub.best, animate=False)

    def select(self, name: str, animate: bool = True) -> None:
        self.model_var.set(name)
        self.table.select(self.ranked.index(name))
        self._render_detail(name)
        if animate:
            self._animate_detail()

    def _render_detail(self, name: str) -> None:
        anim.cancel(f"{self.key}:detail")
        for child in self.detail.winfo_children():
            child.destroy()
        m = self.hub.metrics[name]
        self.settings.configure(text=f"Settings: {m['settings']}")

        cards = ResponsiveGrid(self.detail, min_width=150, max_cols=5)
        cards.pack(fill="x")
        self.metric_cards = []
        for title, key in METRICS:
            if key == "log_loss":
                card = StatCard(cards, title, m[key], "lower is better", fmt=lambda v: f"{v:.4f}", size=18)
            else:
                card = StatCard(cards, title, m[key], fmt=lambda v: f"{v:.2f}%", accent=key == "accuracy", size=18)
            self.metric_cards.append(cards.add(card))

        panels = ResponsiveGrid(self.detail, min_width=440, max_cols=2, gap=T.LG)
        panels.pack(fill="x", pady=(px(T.LG), 0))
        cm = panels.add(Card(panels, padding=(T.XL - 4, T.LG + 2)))
        card_title(cm.body, f"Confusion matrix · {name}", "Rows: actual position · columns: predicted. "
                                                          "Small % = share of that actual position.")
        self.heatmap = Heatmap(cm.body, m["classes"], m["cm"])
        self.heatmap.pack(fill="x")

        per = panels.add(Card(panels, padding=(T.XL - 4, T.LG + 2)))
        card_title(per.body, "Per-position results", f"{name} on the test set")
        Table(per.body, ["Position", "Precision", "Recall", "F1-Score", "Support"],
              [[cls, f"{p:.2f}%", f"{rc:.2f}%", f"{f1:.2f}%", str(sup)] for cls, p, rc, f1, sup in m["per_class"]],
              weights=[3, 2, 2, 2, 2], row_pad=8, cell_pad=T.SM).pack(fill="x")

    def _animate_detail(self) -> None:
        group = f"{self.key}:detail"
        for i, card in enumerate(self.metric_cards):
            card.animate(group, delay=i * 50)
        if self.heatmap:
            self.heatmap.animate(group, delay=120)

    def on_show(self) -> None:
        self._animate_detail()
