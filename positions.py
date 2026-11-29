import pandas as pd
import numpy as np
from pathlib import Path
from io import StringIO

import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    ConfusionMatrixDisplay
)

import knn
import Logistic
import tree
import random_forest
import gradient_boost


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

POSITION_NAMES = {0: "Defender", 1: "Attacker", 2: "Goalkeeper", 3: "Midfielder"}

COLUMNS = [
    "Age", "Height", "Matches", "Minutes/Match", "Goals/Match",
    "Assists/Match", "Yellow Cards/Match", "Red Cards/Match",
    "Shots/Match", "Pass Success Rate", "Aerials Won", "class"
]
ALL_FEATURES = COLUMNS[:-1]
DROPPED_FEATURES = ["Age", "Matches", "Red Cards/Match"]
FEATURES = [c for c in ALL_FEATURES if c not in DROPPED_FEATURES]

# physically plausible ranges - anything outside would be invalid
VALID_RANGES = {
    "Age": (14, 50), "Height": (140, 220), "Matches": (0, 1000),
    "Minutes/Match": (0, 120), "Goals/Match": (0, 5), "Assists/Match": (0, 5),
    "Yellow Cards/Match": (0, 2), "Red Cards/Match": (0, 1),
    "Shots/Match": (0, 15), "Pass Success Rate": (0, 100), "Aerials Won": (0, 20)
}


# ==========================================
# 1. DATASET EXPLORATION AND PREPARATION
# ==========================================

def load_raw():
    """Read the dataset exactly as stored (no cleaning at all)."""
    with open(BASE_DIR / "dataset", "r") as file:
        lines = file.readlines()

    data_start = next(
        i for i, line in enumerate(lines)
        if line.strip().upper() == "@DATA"
    )

    return pd.read_csv(
        StringIO("".join(lines[data_start + 1:])),
        header=None,
        names=COLUMNS,
        comment="%",
        na_values=["?", "", " "]
    )


def data_quality_report(raw):
    """Find the data-quality problems (plain python types, also used by gui.py)."""
    numeric = raw.apply(pd.to_numeric, errors="coerce")
    n_missing = int(raw.isna().sum().sum())
    non_numeric = int(numeric.isna().sum().sum()) - n_missing

    out_of_range = {
        c: int(((numeric[c] < lo) | (numeric[c] > hi)).sum())
        for c, (lo, hi) in VALID_RANGES.items()
    }
    zero_pass = numeric[numeric["Pass Success Rate"] == 0]

    outliers = {}
    for c in FEATURES:
        q1, q3 = numeric[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers[c] = int(((numeric[c] < q1 - 1.5 * iqr) | (numeric[c] > q3 + 1.5 * iqr)).sum())

    counts = numeric["class"].value_counts().sort_index()

    report = {
        "n_rows": int(len(raw)),
        "n_columns": int(raw.shape[1]),
        "n_missing": n_missing,
        "missing_by_column": {c: int(v) for c, v in raw.isna().sum().items()},
        "non_numeric": non_numeric,
        "n_duplicates": int(numeric.duplicated().sum()),
        "n_feature_duplicates": int(numeric.duplicated(subset=ALL_FEATURES).sum()),
        "bad_labels": int((~numeric["class"].isin(list(POSITION_NAMES))).sum()),
        "n_out_of_range": int(sum(out_of_range.values())),
        "n_zero_pass": int(len(zero_pass)),
        "zero_pass_max_matches": int(zero_pass["Matches"].max()) if len(zero_pass) else 0,
        "n_few_matches": int((numeric["Matches"] <= 3).sum()),
        "zero_share": {c: float((numeric[c] == 0).mean()) for c in ALL_FEATURES},
        "outliers_iqr": outliers,
        "class_counts": {int(k): int(v) for k, v in counts.items() if k in POSITION_NAMES},
    }
    report["checks"] = quality_checks(report)
    return report


def quality_checks(r):
    """(check, what was found, what was done about it)"""
    n = r["n_rows"]
    counts = r["class_counts"]
    smallest = min(counts, key=counts.get)
    top_out = sorted(r["outliers_iqr"].items(), key=lambda kv: -kv[1])[:3]

    return [
        ("Missing values",
         f"{r['n_missing']} missing cells and {r['non_numeric']} non-numeric entries in {n:,} rows.",
         "Nothing had to be dropped. A median imputer is still the first step of every model "
         "pipeline, so a blank value can never crash training or prediction."),
        ("Duplicate rows",
         f"{r['n_duplicates']} exact duplicates and {r['n_feature_duplicates']} rows that repeat "
         "another player's features.",
         "No rows removed (the scripts still call drop_duplicates in case the file changes). "
         "Duplicates would be harmful because the same player could land in both train and test."),
        ("Target label type",
         "The class column is stored as a float (0.0 - 3.0)"
         + (f" and {r['bad_labels']} labels are not in 0-3." if r["bad_labels"]
            else "; every label is one of 0-3."),
         "Cast to integer so confusion matrices, log loss and the GUI use clean labels."),
        ("Impossible values",
         f"{r['n_out_of_range']} values outside plausible ranges (e.g. height 140-220 cm, "
         "pass success 0-100 %).",
         "Nothing to fix in this file."),
        ("Pass Success Rate = 0",
         f"{r['n_zero_pass']} players have exactly 0 % pass success, and none of them played more "
         f"than {r['zero_pass_max_matches']} matches - it means 'no data', not 'every pass failed'.",
         "Replaced by missing and median-imputed (fitted on training data only)."),
        ("Tiny samples",
         f"{r['n_few_matches']} players have 3 or fewer matches, so their per-match rates are noisy.",
         "Kept. Removing them would also remove real players of the smaller classes, and the "
         "test set should look like real data."),
        ("Outliers (IQR rule)",
         "Most flagged: " + ", ".join(f"{c} ({v})" for c, v in top_out) + ".",
         "Kept. They are genuine football values (strikers with many shots, centre-backs with "
         "many aerial duels). Trees ignore them; KNN and Logistic Regression use StandardScaler."),
        ("Class imbalance",
         "; ".join(f"{POSITION_NAMES[k]} {counts[k]:,} ({counts[k] / n * 100:.1f}%)"
                   for k in sorted(counts)) + ".",
         f"{POSITION_NAMES[smallest]} is the rarest class, so the split and every CV fold are "
         "stratified and per-class precision/recall is reported, not just accuracy.")
    ]


PREPROCESSING_STEPS = [
    ("1. Parse and type-cast",
     "The ARFF header is skipped, every column is converted to numbers and the class column is "
     "cast from float to int (0 Defender, 1 Attacker, 2 Goalkeeper, 3 Midfielder)."),
    ("2. Invalid values become missing",
     "Pass Success Rate = 0 is not a real measurement, so it is turned into NaN instead of being "
     "fed to the models."),
    ("3. Median imputation inside the pipeline",
     "The imputer is the first step of every Pipeline, so inside cross-validation it is fitted on "
     "the training folds only. The median is used because the features are skewed."),
    ("4. Feature selection (Age, Matches, Red Cards/Match removed)",
     "Age and Matches describe career length, not playing style. Red Cards/Match is 0 for about "
     "two thirds of players and has the lowest importance. The check in this file shows that "
     "cross-validated accuracy is essentially unchanged without them, so the simpler "
     "8-feature set is kept."),
    ("5. Scaling only where it matters",
     "StandardScaler is used for KNN (distance based), Logistic Regression and Naive Bayes. "
     "Tree models are scale-invariant, so they get no scaler."),
    ("6. Stratified 80/20 split, then CV on the 80% only",
     "A stratified split (random_state=42) keeps the class proportions equal in train and test. "
     "All hyperparameters are chosen with 5-fold CV on the training part, so the test set is "
     "used only once, for the final evaluation."),
    ("7. No resampling and no outlier removal",
     "Class imbalance is moderate (rarest class about 10%), so no oversampling is used. "
     "Per-class metrics are reported instead.")
]


def clean_dataset(raw):
    """Same cleaning that every model script applies."""
    df = raw.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["class"]).drop_duplicates()
    df["class"] = df["class"].astype(int)
    df = df.reset_index(drop=True)
    df.loc[df["Pass Success Rate"] == 0, "Pass Success Rate"] = np.nan
    return df


def explore_dataset():
    raw = load_raw()

    print("\n========== DATASET OVERVIEW ==========")
    print(f"Rows: {raw.shape[0]:,}   Columns: {raw.shape[1]}")
    print(raw.head().to_string())
    print("\nSummary statistics:")
    print(raw.describe().T.round(3).to_string())

    print("\n========== DATA-QUALITY CHECKS ==========")
    report = data_quality_report(raw)
    print("Missing values per column:")
    print(pd.Series(report["missing_by_column"]).to_string())
    print(f"\nDuplicate rows: {report['n_duplicates']}")
    print("\nShare of zeros per feature:")
    print((pd.Series(report["zero_share"]) * 100).round(1).astype(str).add(" %").to_string())
    print("\nIQR outliers per feature:")
    print(pd.Series(report["outliers_iqr"]).to_string())
    print()
    for check, found, action in report["checks"]:
        print(f"* {check}\n    found : {found}\n    action: {action}")

    print("\n========== PREPROCESSING DECISIONS ==========")
    for title, text in PREPROCESSING_STEPS:
        print(f"{title}\n    {text}")

    df = clean_dataset(raw)
    print(f"\nRows after cleaning: {len(df):,}   "
          f"values left to impute (Pass Success Rate): {int(df['Pass Success Rate'].isna().sum())}")

    print("\n========== TARGET CLASS DISTRIBUTION ==========")
    counts = df["class"].value_counts().sort_index()
    names = [POSITION_NAMES[c] for c in counts.index]
    table = pd.DataFrame({
        "Class": counts.index,
        "Position": names,
        "Players": counts.values,
        "Share (%)": (counts.values / len(df) * 100).round(2)
    })
    print(table.to_string(index=False))
    print(f"\nImbalance ratio (largest / smallest): {counts.max() / counts.min():.2f}")

    print("\n========== FEATURE SELECTION CHECK (Random Forest, 5-fold CV on training data) ==========")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    idx = knn.X_train.index
    for title, cols in (("all 11 features", ALL_FEATURES),
                        (f"{len(FEATURES)} selected features", FEATURES)):
        acc = cross_val_score(
            random_forest.random_forest, df.loc[idx, cols], knn.y_train,
            cv=cv, scoring="accuracy", n_jobs=-1
        )
        print(f"{title:<24} mean accuracy = {acc.mean() * 100:.2f}% (+/- {acc.std() * 100:.2f})")

    # ---- charts ----
    plt.figure(figsize=(7, 4.5))
    bars = plt.bar(names, counts.values, color=["#4c72b0", "#dd8452", "#55a868", "#c44e52"])
    for b, v in zip(bars, counts.values):
        plt.text(b.get_x() + b.get_width() / 2, v + 15, f"{v:,}\n({v / len(df) * 100:.1f}%)",
                 ha="center", fontsize=9)
    plt.title("Target Class Distribution")
    plt.ylabel("Players")
    plt.ylim(0, counts.max() * 1.18)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=150)

    fig, axes = plt.subplots(3, 4, figsize=(15, 9))
    for ax, col in zip(axes.ravel(), ALL_FEATURES):
        ax.hist(df[col].dropna(), bins=30, color="#4c72b0")
        dropped = col in DROPPED_FEATURES
        ax.set_title(col + ("  (dropped)" if dropped else ""),
                     color="grey" if dropped else "black")
    axes.ravel()[-1].axis("off")
    fig.suptitle("Feature Distributions")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_distributions.png", dpi=150)

    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), FEATURES):
        ax.boxplot([df.loc[df["class"] == c, col].dropna() for c in POSITION_NAMES])
        ax.set_xticklabels(list(POSITION_NAMES.values()), rotation=25, fontsize=8)
        ax.set_title(col)
    fig.suptitle("Selected Features by Position")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "features_by_position.png", dpi=150)

    corr = df[ALL_FEATURES + ["class"]].corr()
    plt.figure(figsize=(9, 7.5))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=8)
    plt.yticks(range(len(corr)), corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    plt.colorbar()
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)


# ==========================================
# 2. HYPERPARAMETER TUNING SUMMARY
# ==========================================
# (the experiments themselves run inside knn.py, tree.py and random_forest.py)

tuned_modules = {
    "KNN": knn,
    "Decision Tree": tree,
    "Random Forest": random_forest
}


def tuning_summary():
    for name, module in tuned_modules.items():
        module.report_tuning()


# ==========================================
# 3. RUN ALL MODELS AND COMPARE THEM
# ==========================================

models = {
    "KNN": knn.run_model,
    "Logistic Regression": Logistic.run_model,
    "Decision Tree": tree.run_model,
    "Random Forest": random_forest.run_model,
    "Gradient Boosting": gradient_boost.run_model
}

settings = {
    "KNN": knn.settings_text,
    "Logistic Regression": Logistic.settings_text,
    "Decision Tree": tree.settings_text,
    "Random Forest": random_forest.settings_text,
    "Gradient Boosting": gradient_boost.settings_text
}

fitted = {
    "KNN": knn.knn_model,
    "Logistic Regression": Logistic.logistic_model,
    "Decision Tree": tree.decision_tree,
    "Random Forest": random_forest.random_forest,
    "Gradient Boosting": gradient_boost.gradient_boosting
}


def compare_models():
    results = []

    for name, run in models.items():

        y_test, y_pred, y_proba = run()

        results.append({
            "Model": name,
            "Settings": settings[name],
            "Accuracy": accuracy_score(y_test, y_pred) * 100,
            "Precision": precision_score(
                y_test, y_pred, average="weighted", zero_division=0
            ) * 100,
            "Recall": recall_score(
                y_test, y_pred, average="weighted", zero_division=0
            ) * 100,
            "F1-Score": f1_score(
                y_test, y_pred, average="weighted", zero_division=0
            ) * 100,
            "Log Loss": log_loss(y_test, y_proba, labels=list(fitted[name].classes_))
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Accuracy",
        ascending=False
    )

    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    print("\n========== MODEL COMPARISON (test set) ==========")

    print(results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.2f}%".format,
            "Precision": "{:.2f}%".format,
            "Recall": "{:.2f}%".format,
            "F1-Score": "{:.2f}%".format,
            "Log Loss": "{:.4f}".format
        }
    ))
    print("\n(Precision / Recall / F1 are weighted averages. Log Loss: lower is better.)")

    best_model = results_df.iloc[0]
    lowest_loss = results_df.sort_values("Log Loss").iloc[0]

    print("\n========== BEST MODEL ==========")
    print("Model:", best_model["Model"])
    print(f"Accuracy: {best_model['Accuracy']:.2f}%")
    print(f"Lowest Log Loss: {lowest_loss['Model']} ({lowest_loss['Log Loss']:.4f})")

    # ---- confusion matrices of the five models ----
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
    for ax, name in zip(axes, models):
        y_test, y_pred, _ = models[name]()
        classes = list(fitted[name].classes_)
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, labels=classes,
            display_labels=[POSITION_NAMES[c] for c in classes],
            cmap="Blues", colorbar=False, ax=ax
        )
        acc = accuracy_score(y_test, y_pred) * 100
        ax.set_title(f"{name} ({acc:.1f}%)")
        ax.tick_params(axis="x", rotation=25)
    axes[-1].axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=150)

    # ---- metric charts ----
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [3, 1.3]}
    )
    order = list(results_df["Model"])
    x = np.arange(len(order))
    width = 0.2
    for i, metric in enumerate(["Accuracy", "Precision", "Recall", "F1-Score"]):
        ax1.bar(x + (i - 1.5) * width, results_df[metric], width, label=metric)
    ax1.set_xticks(x)
    ax1.set_xticklabels(order, rotation=20)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("%")
    ax1.set_title("Accuracy, Precision, Recall, F1 (higher is better)")
    ax1.legend(loc="lower right")

    by_loss = results_df.sort_values("Log Loss")
    ax2.bar(by_loss["Model"], by_loss["Log Loss"], color="#c44e52")
    ax2.set_xticks(range(len(by_loss)))
    ax2.set_xticklabels(by_loss["Model"], rotation=30, ha="right")
    ax2.set_title("Log Loss (lower is better)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_comparison.png", dpi=150)

    return results_df


if __name__ == "__main__":
    explore_dataset()
    tuning_summary()
    compare_models()
    print(f"\nCharts and tables saved in: {OUTPUT_DIR}")
    plt.show()
