import pandas as pd
import numpy as np
from pathlib import Path
from io import StringIO

import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)
from sklearn.ensemble import GradientBoostingClassifier

POSITION_NAMES = {0: "Defender", 1: "Attacker", 2: "Goalkeeper", 3: "Midfielder"}


# ==========================================
# 1. LOAD DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
file_path = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

with open(file_path, "r") as file:
    lines = file.readlines()

data_start = next(
    i for i, line in enumerate(lines)
    if line.strip().upper() == "@DATA"
)

columns = [
    "Age",
    "Height",
    "Matches",
    "Minutes/Match",
    "Goals/Match",
    "Assists/Match",
    "Yellow Cards/Match",
    "Red Cards/Match",
    "Shots/Match",
    "Pass Success Rate",
    "Aerials Won",
    "class"
]

df = pd.read_csv(
    StringIO("".join(lines[data_start + 1:])),
    header=None,
    names=columns,
    comment="%",
    na_values=["?", "", " "]
)


# ==========================================
# 2. CLEAN DATASET
# ==========================================
# (the dataset has no missing values and no duplicates, but the checks are
#  kept so the script stays safe if the file changes)

df = df.apply(pd.to_numeric, errors="coerce")      # everything must be numeric
df = df.dropna(subset=["class"])                   # a row without a label is useless
df = df.drop_duplicates()                          # duplicates could leak into the test set
df["class"] = df["class"].astype(int)              # class was stored as float (0.0 ... 3.0)
df = df.reset_index(drop=True)

# Pass Success Rate = 0 only happens for players with 1-2 matches and a few
# minutes: it means "no data", not "every pass failed" -> treat as missing.
# The missing values are filled with the median INSIDE each pipeline, so the
# median is learned from the training data only (no leakage).
df.loc[df["Pass Success Rate"] == 0, "Pass Success Rate"] = np.nan


# ==========================================
# 3. SEPARATE FEATURES AND TARGET
# ==========================================

# Age and Matches describe career length (not playing style) and
# Red Cards/Match is 0 for about two thirds of the players -> removed
X = df.drop(columns=[
    "Age",
    "Matches",
    "Red Cards/Match",
    "class"
])

y = df["class"]


# ==========================================
# 4. SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==========================================
# 5. GRADIENT BOOSTING
# ==========================================

gradient_boosting = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("boosting", GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    ))
])

gradient_boosting.fit(X_train, y_train)


settings_text = "n_estimators = 100, learning_rate = 0.1, max_depth = 3"


# ==========================================
# 6. TEST-SET METRICS
# ==========================================

y_pred = gradient_boosting.predict(X_test)
y_proba = gradient_boosting.predict_proba(X_test)
classes = list(gradient_boosting.classes_)
class_names = [POSITION_NAMES[c] for c in classes]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
loss = log_loss(y_test, y_proba, labels=classes)


# ==========================================
# 7. EVALUATION
# ==========================================

def report():
    print("\n========== GRADIENT BOOSTING ==========")
    print("Settings:", settings_text)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    print(f"Precision    : {precision * 100:.2f}%  (weighted)")
    print(f"Recall       : {recall * 100:.2f}%  (weighted)")
    print(f"F1-Score     : {f1 * 100:.2f}%  (weighted)")
    print(f"Log Loss     : {loss:.4f}  (lower is better)")

    print("\n========== CLASSIFICATION REPORT ==========")
    print(classification_report(y_test, y_pred, labels=classes,
                                target_names=class_names, zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=classes)

    print("\n========== CONFUSION MATRIX ==========")
    print(cm)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    disp.plot(cmap="Blues", values_format="d")
    plt.title("Gradient Boosting Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix_gradient_boosting.png", dpi=150)


def run_model():
    # used by positions.py and gui.py
    return y_test, y_pred, y_proba


if __name__ == "__main__":
    report()
    plt.show()
