"""Collects the trained models and their results from the project's own scripts.

Nothing is trained here: importing supervised/knn.py, Logistic.py, ... trains each model
exactly as the scripts do. This module only reads what they built.
"""
from __future__ import annotations

import importlib
import sys
import warnings
from typing import Callable

import matplotlib

matplotlib.use("Agg")  # the scripts import pyplot; no chart windows from the GUI

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402

from .assets import PROJECT_DIR  # noqa: E402

warnings.filterwarnings("ignore", message=".*non-interactive.*")

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# class codes in the dataset -> names shown in the interface
# (dataset header: 0 Defender, 1 Forward, 2 Goalkeeper, 3 Midfielder; "Forward" is shown as "Attacker")
POSITION_NAMES = {"0": "Defender", "1": "Attacker", "2": "Goalkeeper", "3": "Midfielder"}

Progress = Callable[[str, float], None]   # (status text, fraction 0..1)


def pct(value: float) -> float:
    return round(float(value) * 100, 2)


def fmt_value(value: object) -> str:
    return "None" if value is None else str(value)


def position_name(label: object) -> str:
    text = str(label).strip()
    try:
        text = str(int(float(text)))  # "2", 2 and 2.0 all become "2"
    except ValueError:
        pass
    return POSITION_NAMES.get(text, text)


class ModelHub:
    """Trained models, test metrics, tuning results and dataset facts."""

    # display name -> (script module, fitted Pipeline variable, status text, share of load time)
    SOURCES = {
        "KNN": ("supervised.knn", "knn_model", "Loading dataset · tuning K for KNN", 6.2),
        "Logistic Regression": ("supervised.Logistic", "logistic_model", "Training Logistic Regression", 0.2),
        "Decision Tree": ("supervised.tree", "decision_tree", "Tuning Decision Tree depth", 0.8),
        "Random Forest": ("supervised.random_forest", "random_forest", "Tuning Random Forest", 6.6),
        "Gradient Boosting": ("supervised.gradient_boost", "gradient_boosting", "Training Gradient Boosting", 1.3),
        "Naive Bayes": ("supervised.naive_bayes", "model", "Training Naive Bayes", 0.2),
    }
    TUNED = ("KNN", "Decision Tree", "Random Forest")

    def __init__(self, progress: Progress | None = None) -> None:
        report = progress or (lambda _text, _fraction: None)
        total = sum(s[3] for s in self.SOURCES.values()) + 0.5
        done = 0.0

        self.models = {}   # name -> fitted Pipeline
        self.metrics = {}  # name -> dict
        modules = {}
        for name, (module_name, model_attr, status, weight) in self.SOURCES.items():
            report(status, done / total)
            module = importlib.import_module(module_name)
            modules[name] = module
            model = getattr(module, model_attr)
            self.models[name] = model
            self.metrics[name] = self._evaluate(module, model)
            done += weight

        plt.close("all")  # drop the figures the scripts built on import
        report("Running data-quality checks", done / total)

        self.tuning = {
            name: {
                "label": modules[name].tuning_label,
                "rows": modules[name].tuning_rows,
                "best": modules[name].best_value,
                "justification": modules[name].tuning_text,
            }
            for name in self.TUNED
        }

        import positions  # data exploration script (imports the model scripts, already loaded)

        self.quality = positions.data_quality_report(positions.load_raw())
        self.steps = positions.PREPROCESSING_STEPS

        import setup as ref  # the shared data preparation used by every script
        self._data = ref
        self.features = list(ref.X.columns)
        self.medians = [float(v) for v in ref.X.median()]
        self.valid_ranges = {f: positions.VALID_RANGES.get(f) for f in self.features}
        # Examples for the Predict page: REAL players held out of training.
        held_out = self._held_out_players(ref)
        self.examples = {
            position_name(code): group[self.features].reset_index(drop=True)
            for code, group in held_out.groupby("class")
        }
        self.n_players = len(ref.df)
        self.n_train = len(ref.y_train)
        self.n_test = len(ref.y_test)
        counts = ref.df["class"].astype(str).value_counts().sort_index()
        self.class_counts = [(position_name(k), int(v)) for k, v in counts.items()]

        self.model_names = list(self.models.keys())
        self.best = max(self.metrics, key=lambda n: (self.metrics[n]["accuracy"],
                                                      -self.metrics[n]["log_loss"]))
        report("Models ready", 1.0)

    @staticmethod
    def _evaluate(module, model) -> dict:
        """Test-set metrics from the script's own run_model()."""
        y_test, y_pred, y_proba = module.run_model()
        y_true = [str(v) for v in y_test]
        y_hat = [str(v) for v in y_pred]
        classes = [str(c) for c in model.classes_]
        report = classification_report(y_true, y_hat, labels=classes, output_dict=True, zero_division=0)
        return {
            "accuracy": pct(accuracy_score(y_true, y_hat)),
            "precision": pct(precision_score(y_true, y_hat, average="weighted", zero_division=0)),
            "recall": pct(recall_score(y_true, y_hat, average="weighted", zero_division=0)),
            "f1": pct(f1_score(y_true, y_hat, average="weighted", zero_division=0)),
            "log_loss": round(float(log_loss(y_test, y_proba, labels=list(model.classes_))), 4),
            "settings": module.settings_text,
            "classes": [position_name(c) for c in classes],
            "cm": confusion_matrix(y_true, y_hat, labels=classes).tolist(),
            "per_class": [
                (position_name(c), pct(report[c]["precision"]), pct(report[c]["recall"]),
                 pct(report[c]["f1-score"]), int(report[c]["support"]))
                for c in classes
            ],
        }

    @staticmethod
    def _held_out_players(ref) -> pd.DataFrame:
        """Dataset rows that were NOT used to train the models (the test split)."""
        try:
            held = ref.df.loc[ref.y_test.index]
            if len(held) == len(ref.y_test) and (held["class"].values == ref.y_test.values).all():
                return held
        except (AttributeError, KeyError, TypeError):
            pass
        # fallback: rebuild the same 80/20 stratified split the scripts use
        _, held = train_test_split(ref.df, test_size=0.2, random_state=42, stratify=ref.df["class"])
        return held

    def predict(self, model_name: str, values: list[float]) -> tuple[str, float, list[tuple[str, float]]]:
        """(predicted position, confidence %, [(position, probability %)] best first)."""
        model = self.models[model_name]
        # raw values -> same imputer + scaler the models were trained with (setup.py)
        sample = self._data.prepare(pd.DataFrame([values], columns=self.features))
        # a model fitted on a DataFrame remembers its own column order - give it exactly that
        names = getattr(model, "feature_names_in_", None)
        if names is not None and set(names) <= set(self.features):
            sample = sample[list(names)]
        label = position_name(model.predict(sample)[0])
        probs = model.predict_proba(sample)[0]
        ranking = sorted(((position_name(c), pct(p)) for c, p in zip(model.classes_, probs)),
                         key=lambda r: -r[1])
        return label, pct(probs.max()), ranking
