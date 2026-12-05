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
from sklearn.neighbors import KNeighborsClassifier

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
# 5. HYPERPARAMETER TUNING (K, 5-Fold Cross-Validation, accuracy)
# ==========================================
# Only the TRAINING data is used here - the test set stays untouched.

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

param_values = list(range(1, 31))

tuning_rows = []

for value in param_values:
    candidate = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=value))
    ])
    scores = cross_val_score(
        candidate, X_train, y_train,
        cv=cv, scoring="accuracy", n_jobs=-1
    )
    tuning_rows.append({
        "value": value,
        "mean_accuracy": scores.mean() * 100,
        "std_accuracy": scores.std() * 100
    })

tuning_label = "K"


def _fmt(value):
    return "None" if value is None else str(value)


# table of the tested values (values stored as text so None stays "None")
tuning_df = pd.DataFrame([{**r, "value": _fmt(r["value"])} for r in tuning_rows])


def _simplicity(value):
    # only used to break exact ties: bigger = simpler model
    return value        # larger K = smoother = simpler


# highest mean accuracy wins, exact ties go to the simpler model
best_row = max(
    tuning_rows,
    key=lambda r: (round(r["mean_accuracy"], 9), _simplicity(r["value"]))
)
best_value = best_row["value"]

runner_up = max(
    (r for r in tuning_rows if r is not best_row),
    key=lambda r: r["mean_accuracy"]
)
gap = best_row["mean_accuracy"] - runner_up["mean_accuracy"]
first_row, last_row = tuning_rows[0], tuning_rows[-1]

tuning_text = (
    f"{tuning_label} = {_fmt(best_value)} has the highest mean 5-fold CV accuracy "
    f"({best_row['mean_accuracy']:.2f}%). The runner-up, {tuning_label} = "
    f"{_fmt(runner_up['value'])}, is {gap:.2f} points lower."
)
if best_row is not first_row:
    tuning_text += (
        f" The smallest tested value ({tuning_label} = {_fmt(first_row['value'])}) "
        f"reaches only {first_row['mean_accuracy']:.2f}%."
    )
if best_row is not last_row:
    tuning_text += (
        f" The largest tested value ({tuning_label} = {_fmt(last_row['value'])}) "
        f"reaches {last_row['mean_accuracy']:.2f}%, so going further does not improve accuracy."
    )
if gap < best_row["std_accuracy"]:
    tuning_text += (
        f" The gap to the runner-up is smaller than the fold-to-fold standard deviation "
        f"(+/-{best_row['std_accuracy']:.2f}), so neighbouring values are practically equal; "
        "the best mean was still chosen."
    )


# ==========================================
# 6. KNN
# ==========================================

# imputer -> scaler -> KNN, all inside one pipeline
knn_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=best_value))
])

knn_model.fit(X_train, y_train)


settings_text = f"K = {best_value}"


# ==========================================
# 7. TEST-SET METRICS
# ==========================================

y_pred = knn_model.predict(X_test)
y_proba = knn_model.predict_proba(X_test)
classes = list(knn_model.classes_)
class_names = [POSITION_NAMES[c] for c in classes]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
loss = log_loss(y_test, y_proba, labels=classes)


def plot_tuning():
    xs = list(range(len(tuning_rows)))
    ys = [r["mean_accuracy"] for r in tuning_rows]
    sd = [r["std_accuracy"] for r in tuning_rows]
    best_i = next(i for i, r in enumerate(tuning_rows) if r["value"] == best_value)

    plt.figure(figsize=(10, 5))
    plt.plot(xs, ys, marker="o", color="#4c72b0", label="Mean CV accuracy")
    plt.fill_between(
        xs, [a - b for a, b in zip(ys, sd)], [a + b for a, b in zip(ys, sd)],
        color="#4c72b0", alpha=0.15, label="+/- 1 std over the 5 folds"
    )
    plt.scatter(
        [best_i], [ys[best_i]], s=140, color="#c44e52", zorder=5,
        label=f"Selected: {tuning_label} = {_fmt(best_value)} ({ys[best_i]:.2f}%)"
    )
    plt.xticks(xs, [_fmt(r["value"]) for r in tuning_rows], fontsize=8)
    plt.xlabel(tuning_label)
    plt.ylabel("Mean accuracy (%)")
    plt.title("KNN: K vs 5-Fold CV Accuracy")
    plt.grid(alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "tuning_knn.png", dpi=150)


def report_tuning():
    print("\n========== KNN: K TUNING (5-Fold CV) ==========")
    table = tuning_df.copy()
    table["value"] = table["value"].map(_fmt)
    table["mean_accuracy"] = table["mean_accuracy"].map("{:.2f}%".format)
    table["std_accuracy"] = table["std_accuracy"].map("{:.2f}".format)
    table["selected"] = ["<-- selected" if v == _fmt(best_value) else "" for v in table["value"]]
    table.columns = [tuning_label, "Mean Accuracy", "Std", ""]
    print(table.to_string(index=False))
    print(f"\nSELECTED: {tuning_label} = {_fmt(best_value)}")
    print("WHY:", tuning_text)
    plot_tuning()


# ==========================================
# 8. EVALUATION
# ==========================================

def report():
    print("\n========== KNN ==========")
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
    plt.title("KNN Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix_knn.png", dpi=150)


def run_model():
    # used by positions.py and gui.py
    return y_test, y_pred, y_proba




def report_smote():
    from sklearn.model_selection import cross_validate, cross_val_predict
    from imblearn.pipeline import Pipeline as ImbPipeline   # pip install imbalanced-learn
    from imblearn.over_sampling import SMOTE

    # ---- class distribution ----
    print("\n========== CLASS DISTRIBUTION ==========")
    counts = df["class"].value_counts().sort_index()
    dist = pd.DataFrame({
        "Position": [POSITION_NAMES[c] for c in counts.index],
        "Count": counts.values,
        "Share (%)": (counts.values / counts.sum() * 100).round(2),
    })
    print(dist.to_string(index=False))
    print(f"Imbalance ratio (largest / smallest): {counts.max() / counts.min():.2f} : 1")

    def plain(k):
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=k))
        ])

    def with_smote(k):
        return ImbPipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=42)),
            ("knn", KNeighborsClassifier(n_neighbors=k))
        ])

    # ---- re-tune K with SMOTE (same rule as section 5: best mean accuracy) ----
    smote_acc = []
    for value in param_values:
        s = cross_val_score(with_smote(value), X_train, y_train,
                            cv=cv, scoring="accuracy", n_jobs=-1)
        smote_acc.append(s.mean() * 100)
    best_smote_k = param_values[int(np.argmax(smote_acc))]

    # ---- compare with the same CV folds ----
    scoring = ["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted"]
    models = {
        f"No SMOTE (K={best_value})": plain(best_value),
        f"SMOTE (K={best_value})": with_smote(best_value),
        f"SMOTE (re-tuned K={best_smote_k})": with_smote(best_smote_k),
    }

    rows, cms = {}, {}
    for name, model in models.items():
        res = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        row = {m: f"{res['test_' + m].mean() * 100:.2f} +/- {res['test_' + m].std() * 100:.2f}"
               for m in scoring}
        oof = cross_val_predict(model, X_train, y_train, cv=cv, n_jobs=-1)
        rec = recall_score(y_train, oof, labels=classes, average=None) * 100
        for c, r in zip(class_names, rec):
            row[f"recall {c}"] = f"{r:.2f}"
        rows[name] = row
        cms[name] = confusion_matrix(y_train, oof, labels=classes)

    print(f"\n========== SMOTE: best K = {best_smote_k} "
          f"({max(smote_acc):.2f}% mean CV accuracy) ==========")
    print("\n========== BEFORE vs AFTER SMOTE (5-Fold CV, training data) ==========")
    print(pd.DataFrame(rows).to_string())

    for name, cm_ in cms.items():
        print(f"\nOut-of-fold confusion matrix - {name}")
        print(cm_)

    print("\nDECISION: SMOTE is NOT used in the final model.")
    print(" - The imbalance is moderate (about 4.6 : 1).")
    print(" - The smallest class (Goalkeeper) is already recognised ~97% of the time.")
    print(" - SMOTE raises Attacker recall but lowers Midfielder recall by about the")
    print("   same amount: it moves Attacker/Midfielder errors instead of removing them.")
    print(" - Accuracy and macro F1 drop; the balanced-accuracy gain is about one std.")
    print(" - Real data (and the test set) keeps the unbalanced distribution.")

    # ---- plot ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["#4c72b0", "#dd8452", "#55a868"]
    w = 0.25
    overall = ["accuracy", "balanced_accuracy", "f1_macro"]
    for i, name in enumerate(rows):
        vals = [float(rows[name][m].split()[0]) for m in overall]
        errs = [float(rows[name][m].split()[-1]) for m in overall]
        axes[0].bar(np.arange(3) + (i - 1) * w, vals, w, yerr=errs, capsize=3,
                    color=colors[i], label=name)
        recs = [float(rows[name][f"recall {c}"]) for c in class_names]
        axes[1].bar(np.arange(len(class_names)) + (i - 1) * w, recs, w,
                    color=colors[i], label=name)
    axes[0].set_xticks(range(3), ["Accuracy", "Balanced acc.", "Macro F1"])
    axes[0].set_title("5-Fold CV: overall metrics")
    axes[1].set_xticks(range(len(class_names)), class_names)
    axes[1].set_title("5-Fold CV: recall per position")
    for ax in axes:
        ax.set_ylabel("%")
        ax.set_ylim(40, 100)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "smote_comparison_knn.png", dpi=150)


if __name__ == "__main__":
    report_tuning()
    report()
    report_smote()
    plt.show()
